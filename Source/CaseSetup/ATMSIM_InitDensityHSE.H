
#include "AtmSim_HSEUtils.H"

template <int ZLEVELS_CAP>
static void
fill_terrain_hse_density (amrex::MultiFab& rho_base,
                     const amrex::MultiFab& z_phys_center,
                     amrex::Geometry const& geom,
                     amrex::Real rho_sfc_cell, amrex::Real base_pot_temp, amrex::Real gravity)
{
    const int domlo_z = geom.Domain().smallEnd(2);
    const int domhi_z = geom.Domain().bigEnd(2);
    if (domhi_z > ZLEVELS_CAP-1) {
        amrex::Abort("1D Arrays are hard-wired to only " + std::to_string(ZLEVELS_CAP) + " high");
    }

    const amrex::Vector<int> temp_zones = z_band_lower_bounds(rho_base.boxArray());

    for (const int band_k_lo : temp_zones)
    {
        if (band_k_lo != temp_zones[0]) {
            fill_sub_band_cells(rho_base, 0, 1, band_k_lo, amrex::IntVect(1,1,0), geom);
        }

        for ( amrex::MFIter mfi(rho_base, TileXYOnly()); mfi.isValid(); ++mfi )
        {
            amrex::Array4<amrex::Real      > rho_fab_view  = rho_base.array(mfi);
            amrex::Array4<amrex::Real const> center_height_arr = z_phys_center.const_array(mfi);

            const amrex::Box& tbz = mfi.nodaltilebox(2);
            amrex::Box b2d = tbz;
            b2d.grow(0,1); b2d.grow(1,1);
            b2d.setRange(2,0);

            const int klo = tbz.smallEnd(2);
            const int khi = tbz.bigEnd(2)-1;

            if (klo != band_k_lo) { continue; }

            amrex::ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                const amrex::Real rho_surface_local = (klo == 0) ? rho_sfc_cell : rho_fab_view(i,j,klo-1);

                amrex::Array1D<amrex::Real,0,ZLEVELS_CAP-1> r;
                amrex::Array1D<amrex::Real,0,ZLEVELS_CAP-1> p;
                HydrostaticUtils::init_isentropic_hse_column(i,j,rho_surface_local,base_pot_temp,&(r(0)),&(p(0)),center_height_arr,klo,khi,gravity);

                for (int k = klo; k <= khi; k++) {
                   rho_fab_view(i,j,k) = r(k);
                }

                if (klo == domlo_z) {
                    rho_fab_view(i,j,domlo_z-1) = rho_fab_view(i,j,domlo_z);
                }
                if (khi == domhi_z) {
                    rho_fab_view(i,j,domhi_z+1) = rho_fab_view(i,j,domhi_z);
                }
            });
        }
    }
}

void
atmsim_init_hydrostatic_dry_density (amrex::MultiFab& rho_base,
                       std::unique_ptr<amrex::MultiFab>&  ,
                       std::unique_ptr<amrex::MultiFab>& z_phys_center,
                       amrex::Geometry const& geom,
                       const amrex::Vector<amrex::Real>& stretch_dz_host,
                       bool has_uniform_dz, bool has_stretched_dz,
                       amrex::Real gravity) override
{
    const amrex::Real ref_surface_temp    = amrex::Real(300.);
    const amrex::Real rho_sfc_cell  = p_0 / (R_d*ref_surface_temp);
    const amrex::Real base_pot_temp = ref_surface_temp;

    if (!has_uniform_dz && !has_stretched_dz) {

        if (geom.Domain().bigEnd(2) > 255) {
            fill_terrain_hse_density<512>(rho_base, *z_phys_center, geom, rho_sfc_cell, base_pot_temp, gravity);
        } else {
            fill_terrain_hse_density<256>(rho_base, *z_phys_center, geom, rho_sfc_cell, base_pot_temp, gravity);
        }


    } else {


        const int klo = geom.Domain().smallEnd(2);
        const int khi = geom.Domain().bigEnd(2);

        amrex::Vector<amrex::Real> h_r(khi+2);
        amrex::Vector<amrex::Real> h_p(khi+2);

        amrex::Gpu::DeviceVector<amrex::Real> d_r(khi+2);
        amrex::Gpu::DeviceVector<amrex::Real> d_p(khi+2);

        if (has_uniform_dz) {
            const amrex::Real dz = geom.CellSize()[2];
            HydrostaticUtils::init_isentropic_hse_uniform_dz(rho_sfc_cell,base_pot_temp,h_r.data(),h_p.data(),dz,geom.ProbLo(2),klo,khi,gravity);
        } else {
            HydrostaticUtils::init_isentropic_hse_graded_dz(rho_sfc_cell,base_pot_temp,h_r.data(),h_p.data(),stretch_dz_host.data(),geom.ProbLo(2),klo,khi,gravity);
        }

        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_r.begin(), h_r.end(), d_r.begin());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, h_p.begin(), h_p.end(), d_p.begin());

        amrex::Real* r = d_r.data();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( amrex::MFIter mfi(rho_base, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
        {
            const amrex::Box& bx = mfi.growntilebox(1);
            const amrex::Array4<amrex::Real> rho_base_arr = rho_base[mfi].array();
            amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                int kk = std::max(k,0);
                rho_base_arr(i,j,k) = r[kk];
            });
        }

        amrex::Gpu::streamSynchronize();
    }
}

void
atmsim_init_hydrostatic_moist_density (amrex::MultiFab& rho_base,
                         std::unique_ptr<amrex::MultiFab>&  ,
                         amrex::Geometry const& geom,
                         const amrex::Vector<amrex::Real>& level_heights_stag,
                         amrex::Real gravity) override
{
    const amrex::Real dz        = geom.CellSize()[2];
    const int khi        = geom.Domain().bigEnd()[2];

    amrex::Vector<amrex::Real> h_r(khi+2);
    amrex::Vector<amrex::Real> h_p(khi+2);
    amrex::Vector<amrex::Real> h_t(khi+2);
    amrex::Vector<amrex::Real> host_vapor(khi+2);

    amrex::ParmParse pp("prob");
    amrex::Real q_t = amrex::Real(0.02);
    pp.query("total_water_init",q_t);

    amrex::Real equiv_theta = amrex::Real(320.0);
    pp.query("equiv_theta",equiv_theta);

    bool use_fitted_sat = false;
    pp.query("use_empirical_psat",use_fitted_sat);
    const SaturationFormula saturation_formula = use_fitted_sat ? SaturationFormula::FitCurve : SolverSettings::saturation_scheme;

    amrex::Real tropo_height_first = -one;
    amrex::Real tropo_height_second = -one;
    pp.query("height", tropo_height_first);
    pp.query("tropopause_height", tropo_height_second);

    amrex::Real tropopause_temp = amrex::Real(300), tropopause_theta = amrex::Real(300), theta_init_val = amrex::Real(300);

    bool use_theta_for_temp = false;
    pp.query("T_from_theta_in_moist_init", use_theta_for_temp);

    if (use_theta_for_temp) {
        pp.get("tropopause_theta",tropopause_theta); pp.get("theta_init_val",theta_init_val);
        pp.get("tropopause_temp",tropopause_temp);
    }

    if (is_stretched_mesh()) {
        HydrostaticUtils::build_hse_flat( h_t.data(), h_r.data(), h_p.data(),
                                                  host_vapor.data(), level_heights_stag.data(), khi, q_t, equiv_theta,
                                                  saturation_formula, gravity, use_theta_for_temp, tropo_height_first, tropo_height_second,
                                                  theta_init_val, tropopause_theta, tropopause_temp);
    } else {
        HydrostaticUtils::build_hse_flat( h_t.data(), h_r.data(), h_p.data(),
                                                  host_vapor.data(), dz, geom.ProbLo(2), khi, q_t, equiv_theta, saturation_formula,
                                                  gravity, use_theta_for_temp, tropo_height_first, tropo_height_second,
                                                  theta_init_val, tropopause_theta, tropopause_temp);
    }

    amrex::Gpu::DeviceVector<amrex::Real> d_r(khi+2);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, h_r.begin(), h_r.end(), d_r.begin());
    amrex::Real* r = d_r.data();

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( amrex::MFIter mfi(rho_base,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.growntilebox(1);
        const amrex::Array4<amrex::Real> rho_base_arr   = rho_base[mfi].array();
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            int kk = std::max(k,0);
            rho_base_arr(i,j,k) = r[kk];
        });
    }

    amrex::Gpu::streamSynchronize();
}

void
atmsim_init_hydrostatic_const_density (amrex::MultiFab& rho_base) override
{
    amrex::Real ref_density = reference_values.ref_density;
    for ( amrex::MFIter mfi(rho_base, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
       amrex::Array4<amrex::Real> rho_base_arr = rho_base.array(mfi);
       const amrex::Box& gbx = mfi.growntilebox(1);
       ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
       {
           rho_base_arr(i,j,k) = ref_density;
       });
    }
}
void
atmsim_init_hydrostatic_const_density_theta (amrex::MultiFab& rho_base, amrex::MultiFab&  hydrostatic_pressure,
                                amrex::MultiFab&  exner_base, amrex::MultiFab& th_hse_state,
                                amrex::MultiFab&  vap_hse_base, amrex::Real rd_cp_ratio) override
{
    amrex::Real ref_density = reference_values.ref_density;
    amrex::Real   T_0 = reference_values.T_0;

    amrex::ParmParse problem_parms("prob");
    amrex::Real theta_grad_z = zero; problem_parms.query("theta_grad_z",theta_grad_z);

    rho_base.setVal(ref_density);
    th_hse_state.setVal(T_0);

    amrex::Real rt0 = ref_density * T_0;

    amrex::Real p0  = getPressureFromRhoTheta(rt0);
    hydrostatic_pressure.setVal(p0);

    amrex::Real pi0 = getExnerFromRhoTheta(rt0, rd_cp_ratio);

    exner_base.setVal(pi0);

    vap_hse_base.setVal(0.0);
}

void
atmsim_init_hydrostatic_const_density_linear_theta (amrex::MultiFab& rho_base, amrex::MultiFab&  hydrostatic_pressure,
                                       amrex::MultiFab&  exner_base, amrex::MultiFab& th_hse_state,
                                       amrex::MultiFab&  vap_hse_base, amrex::Real rd_cp_ratio,
                                       std::unique_ptr<amrex::MultiFab>& z_phys_center) override
{
    amrex::Real ref_density = reference_values.ref_density;
    amrex::Real   T_0 = reference_values.T_0;

    amrex::ParmParse problem_parms("prob");
    amrex::Real theta_grad_z = zero; problem_parms.query("theta_grad_z",theta_grad_z);

    rho_base.setVal(ref_density);

    for ( amrex::MFIter mfi(th_hse_state, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        amrex::Array4<amrex::Real> hse_potential_arr  = th_hse_state.array(mfi);
        amrex::Array4<amrex::Real>  hse_pressure_arr  = hydrostatic_pressure.array(mfi);
        amrex::Array4<amrex::Real> hse_exner_arr  = exner_base.array(mfi);
        amrex::Array4<amrex::Real const> z_field_view = z_phys_center->array(mfi);
        const amrex::Box& gbx = mfi.growntilebox(1);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            hse_potential_arr(i,j,k) = T_0 + theta_grad_z * (z_field_view(i,j,k)- z_field_view(i,j,0));
             hse_pressure_arr(i,j,k) = getPressureFromRhoTheta(ref_density*hse_potential_arr(i,j,k));
            hse_exner_arr(i,j,k) = getExnerFromRhoTheta(ref_density*hse_potential_arr(i,j,k), rd_cp_ratio);
        });
    }

    vap_hse_base.setVal(0.0);
}
