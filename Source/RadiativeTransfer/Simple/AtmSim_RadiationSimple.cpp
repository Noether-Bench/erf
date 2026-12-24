
#include <AtmSim_RadiationSimple.H>
#include "AtmSim_Constants.H"
#include "ATMSIM_TerrainGeometry.H"

#include <AMReX_MFIter.H>

#include <limits>

using namespace amrex;

void BulkFluxRadiation::Init (const amrex::Geometry& geom,
                            const amrex::BoxArray &ba,
                            amrex::MultiFab* state_working)
{
    m_geom = geom;
    m_ba = ba;

    m_columns_split = !rad_boxes_cover_column(ba, geom.Domain());

    DistributionMapping dm = state_working->DistributionMap();
    absorber_delta.define(ba, dm, 1, 0);
    flux.define(ba, dm, 1, IntVect(0, 0, 1));
    absorber_delta.setVal(zero);
    flux.setVal(zero);

    if (datalog_int > 0 && !m_columns_split) {
        history_mf.define(ba, dm, n_history_comp, 0);
        history_mf.setVal(zero);

        BoxList bl_thin_slab = ba.boxList();
        for (auto& b : bl_thin_slab) { b.setRange(2, 0, 1); }
        edge_history_mf.define(BoxArray(std::move(bl_thin_slab)), dm, n_edge_history_comp, 0);
        edge_history_mf.setVal(zero);
    } else {
        history_mf.clear();
        edge_history_mf.clear();
    }
}

void BulkFluxRadiation::Run (int& level,
                           int&  ,
                           double&  ,
                           const double&  ,
                           const amrex::BoxArray&  ,
                           amrex::Geometry& geom,
                           amrex::MultiFab* state_working,
                           amrex::iMultiFab*  ,
                           amrex::MultiFab*  ,
                           const amrex::Vector<const amrex::MultiFab*>&  ,
                           const amrex::Vector<amrex::MultiFab*>&  ,
                           amrex::MultiFab* heat_rate_mf,
                           amrex::MultiFab*  ,
                           amrex::MultiFab* z_phys_mf,
                           amrex::MultiFab* z_sfc_val,
                           amrex::MultiFab*  ,
                           amrex::MultiFab*  ,
                           const bool  ,
                           amrex::Real&  ,
                           amrex::Real&  )
{
    if (m_columns_split) {
        AMREX_ASSERT(level > 0);
        amrex::ignore_unused(level);
        return;
    }

    constexpr amrex::Real air_spec_heat = 1015.0;
    constexpr amrex::Real coef = 70.0;
    constexpr amrex::Real heat_term = 22.0;
    constexpr amrex::Real f0=3.75e-6;
    constexpr amrex::Real xk = 85.0;

    const Real uniform_dz = geom.CellSize(2);
    const int nz = geom.Domain().length(2);

    flux.setVal(zero);
    absorber_delta.setVal(zero);

    const bool vapor_present = m_has_vapor;
    const bool cloud_water_present = m_has_cloud_water;
    const bool ice     = m_layer_ice;
    const int  vap_comp_index = m_vapor_comp;
    const int  cloud_water_comp = m_cloud_water_comp;
    const int  ice_idx_slot = m_cloud_ice_comp;

    const bool do_history = (datalog_int > 0);

    const bool has_coords = (z_phys_mf != nullptr) && (z_sfc_val != nullptr);

    for (MFIter mfi(*state_working, TileXYOnly()); mfi.isValid(); ++mfi)
    {
        Box box = mfi.tilebox();
        box.makeSlab(2, 0);

        const Array4<const Real>& cell_state_arr = state_working->const_array(mfi);
        const Array4<const Real>& z_node_arr = (z_phys_mf) ? z_phys_mf->const_array(mfi) : Array4<const Real>{};
        const Array4<Real>& absorber_delta_arr = absorber_delta.array(mfi);
        const Array4<Real>& interface_flux_arr = flux.array(mfi);
        const Array4<Real>& heating_rate_arr = heat_rate_mf->array(mfi);
        const Array4<const Real>& zsfc_view = (has_coords) ? z_sfc_val->const_array(mfi) : Array4<const Real>{};
        const Array4<Real>& history_arr  = (do_history) ? history_mf.array(mfi)     : Array4<Real>{};
        const Array4<Real>& edge_arr = (do_history) ? edge_history_mf.array(mfi) : Array4<Real>{};
        const CloudFieldRef sgc = m_cloud_ref;
        const Array4<const Real>& cloud_arr = sgc.active() ? sgc.mf->const_array(mfi) : Array4<const Real>{};

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            int cloud_top = 0;
            Real absorber_above = 0.0;
            Real absorber_below = 0.0;

            for (int k = 0; k < nz; k++)
            {
                Real rho = cell_state_arr(i, j, k, ConsDensity_comp);
                Real qv = (vapor_present) ? cell_state_arr(i, j, k, vap_comp_index) / rho : zero;
                Real qc = (cloud_water_present) ? cell_state_arr(i, j, k, cloud_water_comp) / rho : zero;
                Real qi = (ice)     ? cell_state_arr(i, j, k, ice_idx_slot) / rho : zero;
                if (cloud_arr) {
                    merge_cloud_condensate(qv, qc, qi, cloud_arr(i,j,k,sgc.cloud_frac_comp), cloud_arr(i,j,k,sgc.cloud_water_comp),
                                        (sgc.ice_idx_slot >= 0) ? cloud_arr(i,j,k,sgc.ice_idx_slot) : zero);
                }

                Real dz = (z_node_arr) ? Real(0.25) * ( (z_node_arr(i  ,j  ,k+1) - z_node_arr(i  ,j  ,k))
                                            + (z_node_arr(i+1,j  ,k+1) - z_node_arr(i+1,j  ,k))
                                            + (z_node_arr(i  ,j+1,k+1) - z_node_arr(i  ,j+1,k))
                                            + (z_node_arr(i+1,j+1,k+1) - z_node_arr(i+1,j+1,k)) ) : uniform_dz;

                if (qc + qi > 0.0)
                {
                    absorber_delta_arr(i, j, k) = xk * rho * (qc + qi) * dz;
                }

                if (qv + qc + qi > 0.008)
                {
                    cloud_top = max(cloud_top, k+1);
                }

                absorber_above = absorber_above + absorber_delta_arr(i, j, k);
            }


            for (int k = 0; k <= amrex::min(cloud_top, nz - 1); k++)
            {
                interface_flux_arr(i, j, k) = coef*exp(-absorber_above) + heat_term*exp(-absorber_below);
                absorber_above = absorber_above - absorber_delta_arr(i, j, k);
                absorber_below = absorber_below + absorber_delta_arr(i, j, k);
            }

            Real z_itop_val = (z_node_arr) ? z_node_arr(i, j, cloud_top) : cloud_top * uniform_dz;
            for (int k = cloud_top + 1; k < nz; k++) {
                Real rho_node_avg = 0.5 * (cell_state_arr(i, j, k - 1, ConsDensity_comp) + cell_state_arr(i, j, k, ConsDensity_comp));
                Real zi = (z_node_arr) ? z_node_arr(i, j, k) : k * uniform_dz;
                interface_flux_arr(i, j, k) = coef * exp(-absorber_above) + heat_term * exp(-absorber_below)
                                    + air_spec_heat * rho_node_avg * f0 * (0.25 * zi + 0.75 * z_itop_val)
                                    * pow(zi - z_itop_val, 1.0 / 3.0);
                absorber_above = absorber_above - absorber_delta_arr(i, j, k);
                absorber_below = absorber_below + absorber_delta_arr(i, j, k);
            }
            Real rho_node_avg = 0.5 * (cell_state_arr(i, j, nz - 1, ConsDensity_comp) + cell_state_arr(i, j, nz, ConsDensity_comp));
            Real zi = (z_node_arr) ? z_node_arr(i, j, nz) : nz * uniform_dz;
            interface_flux_arr(i, j, nz) = coef * exp(-absorber_above) + heat_term * exp(-absorber_below)
                                 + air_spec_heat * rho_node_avg * f0 * (0.25 * zi + 0.75 * z_itop_val)
                                 * pow(zi - z_itop_val, 1.0 / 3.0);


            for (int k = 0; k < nz; k++)
            {
                Real dz = (z_node_arr) ? 0.25 * ( (z_node_arr(i  ,j  ,k+1) - z_node_arr(i  ,j  ,k))
                                            + (z_node_arr(i+1,j  ,k+1) - z_node_arr(i+1,j  ,k))
                                            + (z_node_arr(i  ,j+1,k+1) - z_node_arr(i  ,j+1,k))
                                            + (z_node_arr(i+1,j+1,k+1) - z_node_arr(i+1,j+1,k)) ) : uniform_dz;

                Real layer_heat_cap = air_spec_heat * cell_state_arr(i, j, k, ConsDensity_comp) * dz;
                Real HEAT_RATE = -(interface_flux_arr(i, j, k+1) - interface_flux_arr(i, j, k)) / layer_heat_cap;
                Real vap_sounding_k = (vapor_present) ? cell_state_arr(i,j,k,vap_comp_index)/cell_state_arr(i,j,k,ConsDensity_comp) : zero;
                Real pres = getPressureFromRhoTheta(cell_state_arr(i,j,k,RhoPotTemp_comp), vap_sounding_k);
                Real pressure_ratio_pow = getExnerFromPressure(pres, R_d/dry_spheat);
                HEAT_RATE /= pressure_ratio_pow;
                heating_rate_arr(i, j, k, 1) = HEAT_RATE;

                if (do_history) {
                    history_arr(i, j, k, history_z_comp)       = (has_coords) ? Compute_AGL_AtCellCenter(i,j,k,zsfc_view,z_node_arr)
                                                               : (k + half_value)*uniform_dz;
                    history_arr(i, j, k, history_flux_comp)    = half_value * (interface_flux_arr(i, j, k) + interface_flux_arr(i, j, k+1));
                    history_arr(i, j, k, history_heating_comp) = HEAT_RATE;
                }

            }

            if (do_history) {
                edge_arr(i, j, 0, edge_ground_comp)  = interface_flux_arr(i, j, 0);
                edge_arr(i, j, 0, edge_space_comp)  = interface_flux_arr(i, j, nz);
                edge_arr(i, j, 0, edge_lid_comp) = (has_coords) ?
                    fourth*( z_node_arr(i,j,nz) + z_node_arr(i+1,j,nz) + z_node_arr(i,j+1,nz) + z_node_arr(i+1,j+1,nz) )
                  - fourth*( zsfc_view(i,j,0) + zsfc_view(i+1,j,0) + zsfc_view(i,j+1,0) + zsfc_view(i+1,j+1,0) )
                  : nz*uniform_dz;
            }
        });
    }
}

void BulkFluxRadiation::WriteHistory (const double &time)
{
    auto domain = m_geom.Domain();
    const Real slab_area = static_cast<Real>(domain.length(0)*domain.length(1));
    const int nz = domain.length(2);

    Vector<Gpu::HostVector<Real>> level_avg(n_history_comp);
    for (int n = 0; n < n_history_comp; ++n) {
        level_avg[n] = sumToLine(history_mf, n, 1, domain, 2);
        for (auto& val : level_avg[n]) { val /= slab_area; }
    }

    Vector<Real> edge_avg(n_edge_history_comp);
    for (int n = 0; n < n_edge_history_comp; ++n) { edge_avg[n] = edge_history_mf.sum(n, true); }
    ParallelDescriptor::ReduceRealSum(edge_avg.data(), n_edge_history_comp);
    for (auto& val : edge_avg) { val /= slab_area; }

    if (ParallelDescriptor::IOProcessor()) {
        std::ostream& log = *datalog;
        if (log.good()) {
            log.seekp(0, std::ios::end);
            if (log.tellp() == 0) {
                log << "# Planar averages; each output is a block of nz+2 rows: the surface face,\n"
                    << "# the nz cell centers, then the top-of-atmosphere face. z_above_terrain is the height\n"
                    << "# above ground. The layer_heating_rate rate exists only at cell centers and is nan on\n"
                    << "# the face rows.\n"
                    << "# time z_above_terrain lw_flux_net thermal_ir_heating" << std::endl;
            }

            const Real nan = std::numeric_limits<Real>::quiet_NaN();

            for (int row = -1; row <= nz; ++row)
            {
                Real z_above_terrain, longwave_flux, thermal_ir_heating;
                if (row < 0) {
                    z_above_terrain      = zero;
                    longwave_flux    = edge_avg[edge_ground_comp];
                    thermal_ir_heating = nan;
                } else if (row == nz) {
                    z_above_terrain      = edge_avg[edge_lid_comp];
                    longwave_flux    = edge_avg[edge_space_comp];
                    thermal_ir_heating = nan;
                } else {
                    z_above_terrain      = level_avg[history_z_comp][row];
                    longwave_flux    = level_avg[history_flux_comp][row];
                    thermal_ir_heating = level_avg[history_heating_comp][row];
                }

                log << std::setw(datalog_field_width) << std::setprecision(datalog_time_digits) << time << " "
                    << std::setw(datalog_field_width) << std::setprecision(datalog_digits) << z_above_terrain << " "
                    << longwave_flux << " "
                    << thermal_ir_heating << std::endl;
            }
        }
    }
}
