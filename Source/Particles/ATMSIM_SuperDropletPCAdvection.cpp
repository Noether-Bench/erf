#include "ATMSIM_CloudDropPC.H"


#include <AMReX_TracerParticle_mod_K.H>
#include "AtmSim_IndexMap.H"
#include "ATMSIM_FallSpeed.H"
#include "ATMSIM_InterpolationUtils.H"
#include "ATMSIM_TerrainCoordMap.H"

using namespace amrex;
using namespace CloudDropPCDefn;

AMREX_ENUM(TransportField, density, pressure, temperature, FIELD_COUNT);

void CloudDropPC::TransportDroplets ( int                   a_lev,
                                       double                 a_sim_time,
                                       double                               a_step_size,
                                       const MultiFab* const a_fluid_velocity,
                                       const MultiFab&       a_fluid_density,
                                       const MultiFab&       a_press_mf,
                                       const MultiFab&       a_temp_mf,
                                       const Vector<UniqueFabPtr>&  a_nodal_z_coords,
                                       const FaceBoundaryArr&      a_face_bc_kinds,
                                       const bool            a_replenish )
{
    BL_PROFILE("CloudDropPC::TransportDroplets()");
    AMREX_ALWAYS_ASSERT((a_lev >= 0) && (a_lev <= finestLevel()));

    const UniqueFabPtr& phys_z_nodes = a_nodal_z_coords[a_lev];

    AMREX_ASSERT(OK(a_lev, a_lev, a_fluid_velocity[0].nGrow()-1));
    AMREX_D_TERM(AMREX_ASSERT(a_fluid_velocity[0].nGrow() >= 1);,
                 AMREX_ASSERT(a_fluid_velocity[1].nGrow() >= 1);,
                 AMREX_ASSERT(a_fluid_velocity[2].nGrow() >= 1););
    AMREX_D_TERM(AMREX_ASSERT(!a_fluid_velocity[0].contains_nan());,
                 AMREX_ASSERT(!a_fluid_velocity[1].contains_nan());,
                 AMREX_ASSERT(!a_fluid_velocity[2].contains_nan()););

    const auto process_context = assembleProcessContext(a_lev);
    const Geometry& geom = m_gdb->Geom(a_lev);
    const Box dom = geom.Domain();
    const int k_max = dom.bigEnd(AMREX_SPACEDIM-1) - dom.smallEnd(AMREX_SPACEDIM-1);
    const GpuArray<bool, AMREX_SPACEDIM> is_per {{
        AMREX_D_DECL(geom.isPeriodic(0), geom.isPeriodic(1), geom.isPeriodic(2))
    }};

    const bool use_vertical_flow = m_transport_by_flow;
    const bool transport_by_gravity = m_transport_by_gravity;
    const bool use_imposed_w = m_use_imposed_velocity;
    const Real imposed_w = m_imposed_vertical_velocity;
    const DropNormalScheme wall_normal_scheme = m_wall_normal_scheme;
    const DropTangentialScheme wall_tangent_scheme = m_wall_tangential_scheme;
    const DropTimeStepper time_scheme = m_advection_scheme;

    const auto water_fall_type = m_terminal_velocity_water;
    const auto ice_fall_type = m_terminal_velocity_ice;

    Real ice_mat_density = std::numeric_limits<Real>::max();
    if (process_context.ice_idx >= 0) { ice_mat_density = m_species_material[m_ice_slot]->m_mass_density; }

    FallSpeed<ParticleReal> fall_speed_model { ParticleReal(process_context.liquid_rho_val), ParticleReal(ice_mat_density) };

    visitParticleTiles(a_lev, process_context,
        [&](ParIterType&  , int grid, ParticleType* p_pbox,
            const DropletProcess::ParticleFieldPtrs& ptrs,
            const DropletProcess::ProcessSetup& ctx)
    {
        auto zheight_fn = (*phys_z_nodes)[grid].array();

        const FArrayBox* fab[AMREX_SPACEDIM] = { AMREX_D_DECL(&(a_fluid_velocity[0][grid]),
                                                              &(a_fluid_velocity[1][grid]),
                                                              &(a_fluid_velocity[2][grid])) };
        amrex::GpuArray<amrex::Array4<const Real>, AMREX_SPACEDIM>
            const umacarr {{AMREX_D_DECL((*fab[0]).array(),
                                         (*fab[1]).array(),
                                         (*fab[2]).array() )}};

        const auto& gas_density_arr = a_fluid_density[grid].array();
        const auto& temp_fab_view = a_temp_mf[grid].array();
        const auto& press_arr = a_press_mf[grid].array();

        ParallelFor(ptrs.num_particles, [=] AMREX_GPU_DEVICE (int i)
        {
            ParticleType& p = p_pbox[i];
            if (p.id() <= 0) { return; }
            if (ptrs.live_tag_ptr[i] == 0) { return; }

            ParticleReal v[AMREX_SPACEDIM];
            v[0] = v[1] = v[2] = zero;

            DropAdvection::sample_mac_velocity(
                p, ctx.plo, ctx.dxi, umacarr, v,
                dom, is_per, a_face_bc_kinds, wall_normal_scheme, wall_tangent_scheme);
            if (amrex::isnan(v[0]) || amrex::isnan(v[1]) || amrex::isnan(v[2])) {
                v[0] = zero; v[1] = zero; v[2] = zero;
            }

            constexpr int nf = static_cast<int>(TransportField::FIELD_COUNT);
            ParticleReal fv[nf];
            const Array4<const Real> fa[nf] = {
                gas_density_arr, press_arr, temp_fab_view
            };
            ATMSIM::Interpolation::sampleFields(
                p, ctx.plo, ctx.dxi, fa, fv, nf
            );
            const auto density     = fv[static_cast<int>(TransportField::density)];
            const auto pressure    = fv[static_cast<int>(TransportField::pressure)];
            const auto temperature = fv[static_cast<int>(TransportField::temperature)];

            if (use_imposed_w) {
               if (imposed_w != Real(0.0)) {
                   v[2] = static_cast<ParticleReal>(imposed_w);
               } else if (a_sim_time < 600) {
                   v[2] = two*sin(PI*a_sim_time/600)/density;
               } else {
                   v[2] = zero;
               }
            }

            auto effective_radius = drop_eff_radius( i, ctx.water_idx,
                                              ctx.liquid_rho_val,
                                              ctx.n_species, ctx.num_aerosol_kinds,
                                              ptrs.species_solubility_arr, ptrs.aerosol_solubility_arr,
                                              ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs,
                                              ptrs.species_density_arr, ptrs.aerosol_density_arr );

            ParticleReal settling_speed = zero;
            auto droplet_phase = drop_phase(i, ctx.water_idx, ctx.ice_idx, ptrs.species_mass_ptrs);
            if (droplet_phase == DropletPhase::water) {
                if (water_fall_type == CloudDropTerminalVelocityType::PowerLawRain) {
                    settling_speed = fall_speed_model.PowerLawRain( effective_radius );
                } else if (water_fall_type == CloudDropTerminalVelocityType::SquareRadiusLaw) {
                    settling_speed = fall_speed_model.SquareRadiusLaw( effective_radius );
                } else if (water_fall_type == CloudDropTerminalVelocityType::DragRegimeRain) {
                    settling_speed = fall_speed_model.DragRegimeRain( effective_radius,
                                                            density,
                                                            pressure,
                                                            temperature );
                } else {
                    amrex::Abort("Invalid option for water droplet terminal velocity model");
                }
            } else if ((droplet_phase == DropletPhase::ice) || (droplet_phase == DropletPhase::mixed)) {
                AMREX_ALWAYS_ASSERT(ctx.ice_idx >= 0);
                if (ice_fall_type == CloudDropTerminalVelocityType::PowerLawRain) {
                    settling_speed = fall_speed_model.PowerLawRain( effective_radius );
                } else if (ice_fall_type == CloudDropTerminalVelocityType::SquareRadiusLaw) {
                    settling_speed = fall_speed_model.SquareRadiusLaw( effective_radius );
                } else if (ice_fall_type == CloudDropTerminalVelocityType::IceCrystalFall) {
                    auto m_layer_ice   = ptrs.species_mass_ptrs[ctx.ice_idx][i];
                    auto m_liquid_mass = ptrs.species_mass_ptrs[ctx.water_idx][i];
                    auto m_mass_sum = drop_total_mass( i, ctx.n_species, ctx.num_aerosol_kinds,
                                                  ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs);
                    auto ice_term_vel = fall_speed_model.IceCrystalFall( m_mass_sum - m_liquid_mass,
                                                   ptrs.a_ptr[i], ptrs.c_ptr[i],
                                                   ice_particle_density(ptrs.a_ptr[i], ptrs.c_ptr[i], m_layer_ice),
                                                   density, temperature );
                    if (m_liquid_mass > zero) {
                        auto m_w    = m_layer_ice + m_liquid_mass;
                        auto equiv_radius   = std::cbrt( m_w / (sphere_volume_factor * ctx.liquid_rho_val) );
                        auto rain_fall_speed = fall_speed_model.DragRegimeRain( equiv_radius, density, pressure, temperature );
                        auto ell    = m_liquid_mass / m_w;
                        settling_speed = fall_speed_model.MixedPhaseSpeed( ice_term_vel, rain_fall_speed, ell );
                    } else {
                        settling_speed = ice_term_vel;
                    }
                } else {
                    amrex::Abort("Invalid option for ice particle terminal velocity model");
                }
            } else {
                amrex::Abort("Unknown value for particle phase (must be ice or water)");
            }

            for (int dim=0; dim < AMREX_SPACEDIM; dim++) {
                ptrs.vel_comp_ptrs[dim][i] = v[dim];
            }
            ptrs.fall_speed_ptr[i] = settling_speed;

            if (use_vertical_flow || transport_by_gravity) {
                const Real x0 = static_cast<Real>(p.pos(0));
                const Real y0 = static_cast<Real>(p.pos(1));
                const Real z_phys_start = static_cast<Real>(ATMSIM::ParticleCoordMap::height_from_zeta(
                    x0, y0, p.pos(AMREX_SPACEDIM-1), ctx.plo, ctx.dxi, zheight_fn));

                ParticleReal advect_velocity[AMREX_SPACEDIM] = { v[0], v[1], v[AMREX_SPACEDIM-1] };

                if (time_scheme == DropTimeStepper::rk2 && use_vertical_flow) {
                    const Real half_step = Real(0.5) * static_cast<Real>(a_step_size);
                    Real x_h = x0 + half_step * static_cast<Real>(v[0]);
                    Real y_h = y0 + half_step * static_cast<Real>(v[1]);
                    Real z_h = z_phys_start + half_step * static_cast<Real>(v[AMREX_SPACEDIM-1]);
                    if (transport_by_gravity) {
                        z_h -= half_step * static_cast<Real>(settling_speed);
                    }

                    ParticleType p_h = p;
                    p_h.pos(0) = static_cast<ParticleReal>(x_h);
                    p_h.pos(1) = static_cast<ParticleReal>(y_h);
                    p_h.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                        ATMSIM::ParticleCoordMap::coord_from_height(x_h, y_h, z_h, ctx.plo, ctx.dxi, zheight_fn, k_max));
                    DropAdvection::clampParticleToVelDomain(
                        p_h, ctx.plo, ctx.dxi, dom, is_per, umacarr);

                    ParticleReal mid_velocity[AMREX_SPACEDIM] = { zero, zero, zero };
                    DropAdvection::sample_mac_velocity(
                        p_h, ctx.plo, ctx.dxi, umacarr, mid_velocity,
                        dom, is_per, a_face_bc_kinds, wall_normal_scheme, wall_tangent_scheme);
                    if (amrex::isnan(mid_velocity[0]) || amrex::isnan(mid_velocity[1]) || amrex::isnan(mid_velocity[2])) {
                        mid_velocity[0] = v[0];
                        mid_velocity[1] = v[1];
                        mid_velocity[2] = v[2];
                    }

                    if (use_imposed_w) {
                        const double mid_time = a_sim_time + 0.5 * a_step_size;
                        if (imposed_w != Real(0.0)) {
                            mid_velocity[2] = static_cast<ParticleReal>(imposed_w);
                        } else if (mid_time < 600.0) {
                            ParticleReal mid_density = density;
                            if (!ATMSIM::Interpolation::stencilBeyondZ(p_h, ctx.plo, ctx.dxi, gas_density_arr)) {
                                cic_interpolate(p_h, ctx.plo, ctx.dxi, gas_density_arr, &mid_density, 1);
                            }
                            mid_velocity[2] = two * sin(PI * mid_time / 600.0) / mid_density;
                        } else {
                            mid_velocity[2] = zero;
                        }
                    }

                    for (int dim = 0; dim < AMREX_SPACEDIM; ++dim) {
                        advect_velocity[dim] = mid_velocity[dim];
                    }
                }

                Real x_n = x0;
                Real y_n = y0;
                Real z_n = z_phys_start;
                if (use_vertical_flow) {
                    x_n += static_cast<Real>(a_step_size * advect_velocity[0]);
                    y_n += static_cast<Real>(a_step_size * advect_velocity[1]);
                    z_n += static_cast<Real>(a_step_size * advect_velocity[AMREX_SPACEDIM-1]);
                }
                if (transport_by_gravity) {
                    z_n -= static_cast<Real>(a_step_size * settling_speed);
                }
                AMREX_ASSERT(amrex::Math::isfinite(x_n) && amrex::Math::isfinite(y_n) && amrex::Math::isfinite(z_n));
                p.pos(0) = static_cast<ParticleReal>(x_n);
                p.pos(1) = static_cast<ParticleReal>(y_n);
                p.pos(AMREX_SPACEDIM-1) = static_cast<ParticleReal>(
                    ATMSIM::ParticleCoordMap::coord_from_height(x_n, y_n, z_n, ctx.plo, ctx.dxi, zheight_fn, k_max));
            }
        });
        Gpu::synchronize();
    });

    applyEdgeRules(a_lev, a_nodal_z_coords, a_face_bc_kinds, a_replenish);
}

