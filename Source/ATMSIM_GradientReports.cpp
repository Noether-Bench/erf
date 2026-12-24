
#include <limits>

#include "ATMSIM.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "ATMSIM_Utils.H"

using namespace amrex;

void
ATMSIM::report_peak_pressure_gradient (int lev)
{
    if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) return;

    auto& state_vec_new = vars_next[lev];

    int ng = (solveConfig.terrain_mode == TerrainKind::EB) ? 3 : 1;

    const Real gravitational_accel = solveConfig.gravity;

    Vector<MultiFab> press_grad_temp;  press_grad_temp.resize(AMREX_SPACEDIM);
    press_grad_temp[0].define(vars_next[lev][Vars::xvel].boxArray(), state_vec_new[Vars::xvel].DistributionMap(), 1, 0);
    press_grad_temp[0].setVal(0.);
    press_grad_temp[1].define(vars_next[lev][Vars::yvel].boxArray(), state_vec_new[Vars::yvel].DistributionMap(), 1, 0);
    press_grad_temp[1].setVal(0.);
    press_grad_temp[2].define(vars_next[lev][Vars::zvel].boxArray(), state_vec_new[Vars::zvel].DistributionMap(), 1, 0);
    press_grad_temp[2].setVal(0.);

    int comp = 0;

    Box x_face_domain_box = surroundingNodes(geom[lev].Domain(), 0);
    Box y_face_domain_box = surroundingNodes(geom[lev].Domain(), 1);


    Box z_face_domain_box = surroundingNodes(geom[lev].Domain(), 2);
    int klo = z_face_domain_box.smallEnd(2);
    int khi = z_face_domain_box.bigEnd(2);

    z_face_domain_box.growLo(2,-1);
    z_face_domain_box.growHi(2,-1);


    Print() << " " << std::endl;

    MultiFab  hydrostatic_density(background_state[lev], make_alias, ReferenceProfile::base_density_comp , 1);
    MultiFab  hydrostatic_pressure(background_state[lev], make_alias, ReferenceProfile::pbase_comp , 1);
    MultiFab vap_hse_base(background_state[lev], make_alias, ReferenceProfile::base_vapor_comp , 1);
    MultiFab th_hse_state(background_state[lev], make_alias, ReferenceProfile::base_theta_comp, 1);

    MultiFab dp(hydrostatic_pressure.boxArray(), hydrostatic_pressure.DistributionMap(), 1, 0);

    dp.setVal(0.);

    for (MFIter mfi(dp); mfi.isValid(); ++mfi) {
        Box bx = mfi.validbox();
        auto const  rho_hse_diag  =  hydrostatic_density.const_array(mfi);
        auto const  base_press_arr  =  hydrostatic_pressure.const_array(mfi);
        auto const base_vapor_arr  = vap_hse_base.const_array(mfi);
        auto const base_theta_arr  = th_hse_state.const_array(mfi);
        auto       eos_mismatch_arr  = dp.array(mfi);

        if (solveConfig.terrain_mode != TerrainKind::EB) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                Real masstheta = rho_hse_diag(i,j,k) * base_theta_arr(i,j,k);
                eos_mismatch_arr(i,j,k) = std::abs(getPressureFromRhoTheta(masstheta, base_vapor_arr(i,j,k)) - base_press_arr(i,j,k));
            });
        } else {
            Array4<const Real> volfrac = (get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac().const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (volfrac(i,j,k) > zero) {
                    Real masstheta = rho_hse_diag(i,j,k) * base_theta_arr(i,j,k);
                    eos_mismatch_arr(i,j,k) = std::abs(getPressureFromRhoTheta(masstheta, base_vapor_arr(i,j,k)) - base_press_arr(i,j,k));
                }
            });
        }
    }
#ifdef AMREX_USE_FLOAT
    const Real eos_relative_limit = Real(1.e-5);
#else
    const Real eos_relative_limit = Real(1.e-13);
#endif
    const Real base_pressure_max = hydrostatic_pressure.max(0);
    const Real eos_limit = eos_relative_limit * base_pressure_max;

    Real max_diff = dp.max(0);
    if (max_diff > eos_limit) {
        IntVect peak_cell = dp.maxIndex(0);
        Print() << "Max value of |hydrostatic_pressure - p_from_eos| is " << max_diff << std::endl;
        Print() << " with max in cell " << peak_cell << std::endl;
        Abort("Base state violates EOS ");
    } else {
        Print() << "Max value of |hydrostatic_pressure - p_from_eos| is " << max_diff
                << ", less than the tolerance " << eos_limit << std::endl;
    }


    compute_pressure_gradient(lev, hydrostatic_pressure, geom[lev], *z_phys_center[lev].get(), mapfac[lev],
                  get_level_embedded_boundary(lev), press_grad_temp, solveConfig);

    Real min_grad_x = press_grad_temp[0].min(x_face_domain_box,comp);
    Real max_grad_x = press_grad_temp[0].max(x_face_domain_box,comp);
    if (max_grad_x != zero || min_grad_x != zero) {
        Print() << "Min/max value of dp0/dx            are " << min_grad_x << " " << max_grad_x << std::endl;
        IntVect min_loc = press_grad_temp[0].minIndex(comp);
        IntVect peak_cell = press_grad_temp[0].maxIndex(comp);
        amrex::Print() << " with min at face " << min_loc;
        amrex::Print() << " with max at face " << peak_cell;
        Print() << std::endl;
    } else {
        Print() << "Min/max value of dp0/dx            are zero " << std::endl;
    }

    Real min_grad_y = press_grad_temp[1].min(y_face_domain_box,comp);
    Real max_grad_y = press_grad_temp[1].max(y_face_domain_box,comp);
    if (max_grad_y != zero || min_grad_y != zero) {
        Print() << "Min/max value of dp0/dy            are " << min_grad_y << " " << max_grad_y << std::endl;
        IntVect min_loc = press_grad_temp[1].minIndex(comp);
        IntVect peak_cell = press_grad_temp[1].maxIndex(comp);
        amrex::Print() << " with min at face " << min_loc;
        amrex::Print() << " with max at face " << peak_cell;
        Print() << std::endl;
    } else {
        Print() << "Min/max value of dp0/dy            are zero " << std::endl;
    }

    if (solveConfig.terrain_mode != TerrainKind::EB) {
        for (MFIter mfi(press_grad_temp[2]); mfi.isValid(); ++mfi) {
            Box bx = mfi.validbox();
            if (bx.bigEnd(2)   == khi) bx.growHi(2,-1);
            if (bx.smallEnd(2) == 0  ) bx.growLo(2,-1);
            auto        press_grad_z_arr  = press_grad_temp[2].array(mfi);
            auto const  rho_hse_diag  =  hydrostatic_density.const_array(mfi);
            auto const base_vapor_arr  = vap_hse_base.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                press_grad_z_arr(i,j,k) += gravitational_accel * half_value * ( rho_hse_diag(i,j,k  ) * (one + base_vapor_arr(i,j,k  ))
                                                   +rho_hse_diag(i,j,k-1) * (one + base_vapor_arr(i,j,k-1)) );
            });
        }
    } else {
        for (MFIter mfi(press_grad_temp[2]); mfi.isValid(); ++mfi) {
            Box bx = mfi.validbox();
            if (bx.bigEnd(2)   == khi) bx.growHi(2,-1);
            if (bx.smallEnd(2) == 0  ) bx.growLo(2,-1);
            auto        press_grad_z_arr  = press_grad_temp[2].array(mfi);
            auto const  rho_hse_diag  =  hydrostatic_density.const_array(mfi);
            auto const base_vapor_arr  = vap_hse_base.const_array(mfi);
            Array4<const Real> w_face_volume_frac = (get_level_embedded_boundary(lev).fetch_w_face_factory())->getVolFrac().const_array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (w_face_volume_frac(i,j,k) > zero) {
                    press_grad_z_arr(i,j,k) += gravitational_accel * half_value * ( rho_hse_diag(i,j,k  ) * (one + base_vapor_arr(i,j,k  ))
                                                       +rho_hse_diag(i,j,k-1) * (one + base_vapor_arr(i,j,k-1)) );
                }
            });
        }
    }

    const Real fixed_tolerance = (solveConfig.terrain_mode == TerrainKind::EB) ? Real(1.e-4)
                                                                         : Real(1.e-8);

    const Real min_layer_thickness = (lev < static_cast<int>(min_vert_spacing.size()) && min_vert_spacing[lev] > Real(0))
                          ? min_vert_spacing[lev] : geom[lev].CellSize(2);

    const Real tol_eps_term = Real(16) * std::numeric_limits<Real>::epsilon()
                            * base_pressure_max / min_layer_thickness;

    const Real tol = std::max(fixed_tolerance, tol_eps_term);

    Real min_grad_z = press_grad_temp[2].min(z_face_domain_box,comp);
    Real max_grad_z = press_grad_temp[2].max(z_face_domain_box,comp);

    if (std::abs(max_grad_z) > tol || std::abs(min_grad_z) > tol) {
        IntVect min_loc = press_grad_temp[2].minIndex(comp);
        IntVect peak_cell = press_grad_temp[2].maxIndex(comp);
        Print() << "Min/max value of dp0/dz + rho0*|g| are " << min_grad_z << " " << max_grad_z;
        if (min_loc[2] != klo && min_loc[2] != khi) amrex::Print() << " with min at face " << min_loc;
        if (peak_cell[2] != klo && peak_cell[2] != khi) amrex::Print() << " with max at face " << peak_cell;
        amrex::Abort("Base state is too far out of HSE");
    } else {
        Print() << "Min/max value of dp0/dz + rho0*|g| are less than " << tol << std::endl;
    }
    Print() << " " << std::endl;

    if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving) {


        MultiFab p(hydrostatic_pressure.boxArray(), hydrostatic_pressure.DistributionMap(), 1, ng);
        MultiFab rho(state_vec_new[Vars::cons], make_alias, ConsDensity_comp , 1);

        if (solveConfig.moist_physics_kind != MoistureScheme::None) {

            set_pressure_from_state(state_vec_new[Vars::cons], p, ng, true, geom[lev].Domain().smallEnd(2));
            compute_pressure_gradient(lev, p, geom[lev], *z_phys_center[lev].get(), mapfac[lev],
                          get_level_embedded_boundary(lev), press_grad_temp, solveConfig);

            min_grad_x = press_grad_temp[0].min(x_face_domain_box,comp);
            max_grad_x = press_grad_temp[0].max(x_face_domain_box,comp);
            if (max_grad_x != zero || min_grad_x != zero) {
                Print() << "Min/Max value of x-gradient of full (moisture_flag) pressure are " << min_grad_x << " " << max_grad_x;
                IntVect min_loc = press_grad_temp[0].minIndex(comp);
                IntVect peak_cell = press_grad_temp[0].maxIndex(comp);
                amrex::Print() << " with min at face " << min_loc;
                amrex::Print() << " with max at face " << peak_cell;
                Print() << std::endl;
            } else {
                Print() << "Min/max value of x-gradient of full (moisture_flag) pressure are zero " << std::endl;
            }

            min_grad_y = press_grad_temp[1].min(y_face_domain_box,comp);
            max_grad_y = press_grad_temp[1].max(y_face_domain_box,comp);
            if (max_grad_y != zero || min_grad_y != zero) {
                Print() << "Min/Max value of y-gradient of full (moisture_flag) pressure are " << min_grad_y << " " << max_grad_y;
                IntVect min_loc = press_grad_temp[1].minIndex(comp);
                IntVect peak_cell = press_grad_temp[1].maxIndex(comp);
                amrex::Print() << " with min at face " << min_loc;
                amrex::Print() << " with max at face " << peak_cell;
                Print() << std::endl;
            } else {
                Print() << "Min/max value of y-gradient of full (moisture_flag) pressure are zero " << std::endl;
            }

            MultiFab qt(rho.boxArray(), rho.DistributionMap(), 1, 1);
            int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
            make_total_water(state_vec_new[Vars::cons], qt, n_moist_total_comps);

            for (MFIter mfi(press_grad_temp[2]); mfi.isValid(); ++mfi)
            {
                Box bx = mfi.validbox();
                if (bx.bigEnd(2)   == khi) bx.growHi(2,-1);
                if (bx.smallEnd(2) == 0  ) bx.growLo(2,-1);
                auto      press_grad_z_arr   = press_grad_temp[2].array(mfi);
                auto const  rho_const_view   = rho.const_array(mfi);
                auto const total_water_arr   =  qt.const_array(mfi);

                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    press_grad_z_arr(i,j,k) += gravitational_accel * half_value * (rho_const_view(i,j,k  )*(one+total_water_arr(i,j,k  )) +
                                                       rho_const_view(i,j,k-1)*(one+total_water_arr(i,j,k-1)) );
                });
            }

            min_grad_z = press_grad_temp[2].min(z_face_domain_box,comp);
            max_grad_z = press_grad_temp[2].max(z_face_domain_box,comp);
            if (max_grad_z != zero || min_grad_z != zero) {
                IntVect min_loc = press_grad_temp[2].minIndex(comp);
                IntVect peak_cell = press_grad_temp[2].maxIndex(comp);
                Print() << "Min/max value of moisture_flag dp/dz + rho_m*|g|             are " << min_grad_z << " " << max_grad_z;
                if (min_loc[2] != klo && min_loc[2] != khi) amrex::Print() << " with min at face " << min_loc;
                if (peak_cell[2] != klo && peak_cell[2] != khi) amrex::Print() << " with max at face " << peak_cell;
            } else {
                Print() << "Min/max value of moisture_flag dp/dz + rho_m*|g|  are zero " << std::endl;
            }
            Print() << " " << std::endl;
        }
    }
}

void
ATMSIM::report_peak_buoyancy_gradp (int lev)
{
    if (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) return;

    auto& state_vec_new = vars_next[lev];

    const BoxArray&            ba = state_vec_new[Vars::cons].boxArray();
    const DistributionMapping& dm = state_vec_new[Vars::cons].DistributionMap();


    Vector<MultiFab> press_grad_new;  press_grad_new.resize(AMREX_SPACEDIM);
    press_grad_new[PressureGradIds::gpx].define(state_vec_new[Vars::xvel].boxArray(), state_vec_new[Vars::xvel].DistributionMap(), 1, 0);
    press_grad_new[PressureGradIds::gpx].setVal(0.);
    press_grad_new[PressureGradIds::gpy].define(state_vec_new[Vars::yvel].boxArray(), state_vec_new[Vars::yvel].DistributionMap(), 1, 0);
    press_grad_new[PressureGradIds::gpy].setVal(0.);
    press_grad_new[PressureGradIds::gpz].define(state_vec_new[Vars::zvel].boxArray(), state_vec_new[Vars::zvel].DistributionMap(), 1, 0);
    press_grad_new[PressureGradIds::gpz].setVal(0.);

    MultiFab qt(ba, dm, 1, 1);
    qt.setVal(0.);
    int n_moist_total_comps = micro->Get_Field_Moist_Size() - micro->Get_Field_Moist_NumConc_Size();
    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        make_total_water(state_vec_new[Vars::cons], qt, n_moist_total_comps);
    }

    make_pressure_grad_pert(lev, solveConfig, geom[lev], state_vec_new, background_state[lev], qt,
                    *z_phys_center[lev].get(), mapfac[lev],
                    get_level_embedded_boundary(lev), press_grad_new);


    MultiFab primitive_state(ba, dm, state_vec_new[Vars::cons].nComp()-1, 1);
    conserved_to_primitive(state_vec_new[Vars::cons], primitive_state, 1);

    MultiFab buoy_force(press_grad_new[PressureGradIds::gpz].boxArray(), press_grad_new[PressureGradIds::gpz].DistributionMap(), 1, 0);
    buoy_force.setVal(0.);

    build_buoyancy(lev, state_vec_new, primitive_state, qt, buoy_force, geom[lev], solveConfig, background_state[lev],
                  n_moist_total_comps, get_level_embedded_boundary(lev), solveConfig.compressibility_mode[lev] == CompressionMode::BaseDensityWeighted);


    MultiFab combined(press_grad_new[PressureGradIds::gpz].boxArray(), press_grad_new[PressureGradIds::gpz].DistributionMap(), 1, 0);
    combined.setVal(0.);

    MultiFab::Copy    (combined, buoy_force          , 0, 0, 1, 0);
    MultiFab::Subtract(combined, press_grad_new[PressureGradIds::gpz], 0, 0, 1, 0);

    Box z_face_domain_box = surroundingNodes(geom[lev].Domain(), 2);
    int klo = z_face_domain_box.smallEnd(2);
    int khi = z_face_domain_box.bigEnd(2);
    z_face_domain_box.growLo(2,-1);
    z_face_domain_box.growHi(2,-1);

    int comp = 0;
    Real min_val = combined.min(z_face_domain_box,comp);
    Real max_val = combined.max(z_face_domain_box,comp);

    Print() << " " << std::endl;
    if (max_val != zero || min_val != zero) {
        IntVect min_loc = combined.minIndex(comp);
        IntVect peak_cell = combined.maxIndex(comp);
        Print() << "Min/max value of -dp'/dz + buoy_force are " << min_val << " " << max_val;
        if (min_loc[2] != klo && min_loc[2] != khi) Print() << " with min at face " << min_loc;
        if (peak_cell[2] != klo && peak_cell[2] != khi) Print() << " with max at face " << peak_cell;
        Print() << std::endl;
    } else {
        Print() << "Min/max value of -dp'/dz + buoy_force are zero " << std::endl;
    }
    Print() << " " << std::endl;
}

void
ATMSIM::find_nans_in_state (MultiFab const& S)
{
    amrex::Gpu::DeviceScalar<int> d_hit_flag(0);

    amrex::Gpu::DeviceVector<int> d_cell_info(4, -1);

    for (MFIter mfi(S,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        auto const& s_arr = S.const_array(mfi);

        const int ncomp = S.nComp();

        int* found = d_hit_flag.dataPtr();
        int* info  = d_cell_info.dataPtr();

        ParallelFor(bx,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (*found) return;

            for (int n = 0; n < ncomp; ++n)
            {
                Real val = s_arr(i,j,k,n);

                if (val != val)
                {
                    if (amrex::Gpu::Atomic::CAS(found,0,1) == 0)
                    {
                        info[0] = n;
                        info[1] = i;
                        info[2] = j;
                        info[3] = k;
                    }
                    return;
                }
            }
        });
    }

    amrex::Gpu::streamSynchronize();

    if (d_hit_flag.dataValue())
    {
        amrex::Vector<int> h_cell_info(4);
        amrex::Print() << "Found flag = " << d_hit_flag.dataValue() << "\n";

        amrex::Gpu::copy(
            amrex::Gpu::deviceToHost,
            d_cell_info.begin(),
            d_cell_info.end(),
            h_cell_info.begin());

        std::cout << "NaN found in component " << h_cell_info[0]
            << " at (i,j,k) = ("
            << h_cell_info[1] << ", "
            << h_cell_info[2] << ", "
            << h_cell_info[3] << ")\n";

        amrex::Abort("NaN detected in state");
    }
}

void
ATMSIM::find_nans_in_velocities (MultiFab const& xvel, MultiFab const& yvel, MultiFab const& zvel)
{
    std::string nan_list;
    if (xvel.contains_nan(0,1,0)) { nan_list += " x-velocity"; }
    if (yvel.contains_nan(0,1,0)) { nan_list += " y-velocity"; }
    if (zvel.contains_nan(0,1,0)) { nan_list += " z-velocity"; }
    if (!nan_list.empty()) {
        amrex::Abort("NaNs found in" + nan_list);
    }
}

void
ATMSIM::scan_low_temperature (amrex::MultiFab& S)
{
    Real temp_floor  = fit_min_t;
    Real temp_warn = fit_warn_t;
    amrex::Gpu::DeviceScalar<int> d_hit_flag(0);

    amrex::Gpu::DeviceVector<int>  d_cell_info(3, -1);

    amrex::Gpu::DeviceVector<Real> d_cell_state(4, 0.);

    amrex::Gpu::DeviceScalar<int>  d_low_t_flag(0);
    amrex::Gpu::DeviceVector<int>  d_low_t_loc(3, -1);
    amrex::Gpu::DeviceVector<Real> d_low_t_value(1, 0.);

    for (MFIter mfi(S); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();
        const Array4<Real> &s_arr  = S.array(mfi);

        int*  found = d_hit_flag.dataPtr();
        int*  info  = d_cell_info.dataPtr();
        Real* state = d_cell_state.dataPtr();

        int*  low_t_flag      = d_low_t_flag.dataPtr();
        int*  low_t_loc = d_low_t_loc.dataPtr();
        Real* low_t_value = d_low_t_value.dataPtr();

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (*found) { return; }

            const Real rho      = s_arr(i, j, k, ConsDensity_comp);
            const Real masstheta = s_arr(i, j, k, RhoPotTemp_comp);
            const Real qv       = s_arr(i, j, k, RhoMoist1_comp) / rho;

            Real temp = getTempFromRhoRhoTheta(rho, masstheta, qv);

            if (!(temp >= temp_floor)) {
                if (amrex::Gpu::Atomic::CAS(found,0,1) == 0)
                {
                    info[0]  = i;
                    info[1]  = j;
                    info[2]  = k;
                    state[0] = temp;
                    state[1] = masstheta;
                    state[2] = rho;
                    state[3] = qv;
                }
            } else if (temp < temp_warn && *low_t_flag == 0) {
                if (amrex::Gpu::Atomic::CAS(low_t_flag,0,1) == 0)
                {
                    low_t_loc[0] = i;
                    low_t_loc[1] = j;
                    low_t_loc[2] = k;
                    low_t_value[0] = temp;
                }
            }
        });
    }

    amrex::Gpu::streamSynchronize();

    if (d_hit_flag.dataValue())
    {
        amrex::Vector<int>  h_cell_info(3);
        amrex::Vector<Real> h_cell_state(4);
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_cell_info.begin(),  d_cell_info.end(),  h_cell_info.begin());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_cell_state.begin(), d_cell_state.end(), h_cell_state.begin());

        std::cout << "Temperature too low or not finite in cell: "
                  << h_cell_info[0] << " " << h_cell_info[1] << " " << h_cell_info[2] << "\n";
        std::cout << "Based on temp / masstheta / rho / qv "
                  << h_cell_state[0] << " " << h_cell_state[1] << " "
                  << h_cell_state[2] << " " << h_cell_state[3] << "\n";

        amrex::Abort("Temperature too low or not finite in scan_low_temperature");
    }

    static bool warned_low_t = false;
    if (!warned_low_t && d_low_t_flag.dataValue())
    {
        amrex::Vector<int>  h_low_t_loc(3);
        amrex::Vector<Real> h_low_t_value(1);
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_low_t_loc.begin(), d_low_t_loc.end(), h_low_t_loc.begin());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_low_t_value.begin(), d_low_t_value.end(), h_low_t_value.begin());

        amrex::AllPrint() << "WARNING: temperature " << h_low_t_value[0] << " K is below " << temp_warn
                          << " K in cell " << h_low_t_loc[0] << " " << h_low_t_loc[1] << " " << h_low_t_loc[2]
                          << "; the run aborts below " << temp_floor << " K."
                          << " This warning is not repeated." << std::endl;
        warned_low_t = true;
    }
}

void
ATMSIM::scan_negative_theta (amrex::MultiFab& S)
{
    amrex::Gpu::DeviceScalar<int> d_hit_flag(0);

    amrex::Gpu::DeviceVector<int>  d_cell_info(4, -1);

    amrex::Gpu::DeviceVector<Real> d_cell_state(1, 0.);

    for (MFIter mfi(S); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();
        const Array4<Real> &s_arr  = S.array(mfi);

        int*  found = d_hit_flag.dataPtr();
        int*  info  = d_cell_info.dataPtr();
        Real* state = d_cell_state.dataPtr();

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (*found) { return; }

            const Real rho      = s_arr(i, j, k, ConsDensity_comp);
            const Real masstheta = s_arr(i, j, k, RhoPotTemp_comp);

            const int which = !(rho      > zero) ? 0 :
                              !(masstheta > zero) ? 1 : -1;

            if (which >= 0) {
                if (amrex::Gpu::Atomic::CAS(found,0,1) == 0)
                {
                    info[0]  = which;
                    info[1]  = i;
                    info[2]  = j;
                    info[3]  = k;
                    state[0] = (which == 0) ? rho : masstheta;
                }
            }
        });
    }

    amrex::Gpu::streamSynchronize();

    if (d_hit_flag.dataValue())
    {
        amrex::Vector<int>  h_cell_info(4);
        amrex::Vector<Real> h_cell_state(1);
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_cell_info.begin(),  d_cell_info.end(),  h_cell_info.begin());
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_cell_state.begin(), d_cell_state.end(), h_cell_state.begin());

        const bool rho_nonpositive = (h_cell_info[0] == 0);

        std::cout << (rho_nonpositive ? "Rho is not positive at " : "MassTheta is not positive at ")
                  << h_cell_info[1] << " " << h_cell_info[2] << " " << h_cell_info[3] << " "
                  << h_cell_state[0] << "\n";

        amrex::Abort(rho_nonpositive ? "Bad rho in scan_negative_theta"
                             : "Bad pottemp in scan_negative_theta");
    }
}
