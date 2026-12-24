

#include <ATMSIM.H>
#include <AtmSim_NumConst.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AtmSim_ProbCommon.H>

using namespace amrex;

void
ATMSIM::apply_custom_initial_state (int lev)
{
    auto& state_vec_new = vars_next[lev];

    MultiFab hydrostatic_density(background_state[lev], make_alias, ReferenceProfile::base_density_comp, 1);
    MultiFab hydrostatic_pressure(background_state[lev], make_alias, ReferenceProfile::pbase_comp, 1);

    MultiFab conserved_offset(state_vec_new[Vars::cons].boxArray(), state_vec_new[Vars::cons].DistributionMap(),
                       state_vec_new[Vars::cons].nComp()   , state_vec_new[Vars::cons].nGrow());
    MultiFab xvel_pert_mf(state_vec_new[Vars::xvel].boxArray(), state_vec_new[Vars::xvel].DistributionMap(), 1, state_vec_new[Vars::xvel].nGrowVect());
    MultiFab yvel_pert_mf(state_vec_new[Vars::yvel].boxArray(), state_vec_new[Vars::yvel].DistributionMap(), 1, state_vec_new[Vars::yvel].nGrowVect());
    MultiFab zvel_pert_mf(state_vec_new[Vars::zvel].boxArray(), state_vec_new[Vars::zvel].DistributionMap(), 1, state_vec_new[Vars::zvel].nGrowVect());

    conserved_offset.setVal(0.);
    xvel_pert_mf.setVal(0.);
    yvel_pert_mf.setVal(0.);
    zvel_pert_mf.setVal(0.);

    const BoxArray& ba = state_vec_new[Vars::cons].boxArray();
    const DistributionMapping& dm = state_vec_new[Vars::cons].DistributionMap();
    const int klo = geom[lev].Domain().smallEnd(2);

    BoxList surface_box_list(IndexType::TheNodeType());
    BoxList bl_ground_node(IndexType::TheNodeType());
    Vector<int> ground_proc_map;
    Vector<int> ground_box_index;
    for (int ib = 0; ib < ba.size(); ++ib) {
        Box b = amrex::surroundingNodes(ba[ib]);
        b.setRange(2, klo);
        surface_box_list.push_back(b);
        if (ba[ib].smallEnd(2) == klo) {
            bl_ground_node.push_back(b);
            ground_proc_map.push_back(dm[ib]);
            ground_box_index.push_back(ib);
        }
    }

    MultiFab z_sfc_loc_mf(BoxArray(std::move(surface_box_list)), dm, 1, 0);
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        z_sfc_loc_mf.setVal(zero);
    } else {
        z_sfc_loc_mf.setVal(level_heights_stag[lev][0]);
        if (!bl_ground_node.isEmpty()) {
            MultiFab z_gnd_mf(BoxArray(std::move(bl_ground_node)), DistributionMapping(std::move(ground_proc_map)), 1, 0);
            for (MFIter mfi(z_gnd_mf); mfi.isValid(); ++mfi) {
                const Array4<Real const> z_node_heights = z_phys_nd[lev]->const_array(ground_box_index[mfi.index()]);
                const Array4<Real      > zg   = z_gnd_mf.array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    zg(i,j,k) = z_node_heights(i,j,k);
                });
            }
            z_sfc_loc_mf.ParallelCopy(z_gnd_mf);
        }
    }

    const bool use_problem_perturbation = (solveConfig.startup_mode != InitialSource::RawBinary);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(state_vec_new[Vars::cons], TileXYOnly()); use_problem_perturbation && mfi.isValid(); ++mfi)
    {
        const Box &bx  = mfi.tilebox();
        const Box &xbx = mfi.tilebox(IntVect(1,0,0));
        const Box &ybx = mfi.tilebox(IntVect(0,1,0));
        const Box &zbx = mfi.tilebox(IntVect(0,0,1));

        const auto &conserved_offset_arr = conserved_offset.array(mfi);
        const auto &x_velocity_offset_arr = xvel_pert_mf.array(mfi);
        const auto &y_velocity_offset_arr = yvel_pert_mf.array(mfi);
        const auto &z_velocity_offset_arr = zvel_pert_mf.array(mfi);

        Array4<Real const> cell_state_arr = state_vec_new[Vars::cons].const_array(mfi);
        Array4<Real const> z_node_arr = (z_phys_nd[lev]) ? z_phys_nd[lev]->const_array(mfi) : Array4<Real const>{};
        Array4<Real const> center_height_arr = (z_phys_center[lev]) ? z_phys_center[lev]->const_array(mfi) : Array4<Real const>{};
        Array4<Real const> surface_height_arr = z_sfc_loc_mf.const_array(mfi.index());

        Array4<Real const> mf_m     = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        Array4<Real const> map_factor_u     = mapfac[lev][MapFactorField::u_x]->const_array(mfi);
        Array4<Real const> mf_v     = mapfac[lev][MapFactorField::v_y]->const_array(mfi);

        Array4<Real> hse_rho_view = hydrostatic_density.array(mfi);
        Array4<Real> hse_pressure_arr = hydrostatic_pressure.array(mfi);

        prob->init_state_disturbance(bx, cell_state_arr, conserved_offset_arr,
                               hse_rho_view, hse_pressure_arr, z_node_arr, center_height_arr, surface_height_arr,
                               geom[lev].data(), mf_m, solveConfig, lev);
        prob->init_velocity_disturbance(xbx, ybx, zbx,
                                    x_velocity_offset_arr, y_velocity_offset_arr, z_velocity_offset_arr,
                                    z_node_arr, surface_height_arr, geom[lev].data(), map_factor_u, mf_v,
                                    solveConfig, lev);

        if (solveConfig.terrain_mode == TerrainKind::EB) {

            Array4<const EBCellFlag> center_cell_flags = (get_level_embedded_boundary(lev).get_readonly_eb_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> u_cell_flag = (get_level_embedded_boundary(lev).get_xface_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> v_cell_flag = (get_level_embedded_boundary(lev).get_yface_factory())->getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> w_cell_flag = (get_level_embedded_boundary(lev).fetch_w_face_factory())->getMultiEBCellFlagFab()[mfi].const_array();

            ParallelFor(bx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (center_cell_flags(i,j,k).isCovered()) {
                    conserved_offset_arr(i,j,k,RhoPotTemp_comp) = 0.0;
                }
            });

            ParallelFor(xbx, ybx, zbx,
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (u_cell_flag(i,j,k).isCovered()) {
                    x_velocity_offset_arr(i,j,k) = 0.0;
                }
            },
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (v_cell_flag(i,j,k).isCovered()) {
                    y_velocity_offset_arr(i,j,k) = 0.0;
                }
            },
            [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                if (w_cell_flag(i,j,k).isCovered()) {
                    z_velocity_offset_arr(i,j,k) = 0.0;
                }
            });
        }

    }


    if (!solveConfig.density_pinned[lev]) {
        MultiFab::Add(state_vec_new[Vars::cons], conserved_offset, ConsDensity_comp,      ConsDensity_comp,             1, conserved_offset.nGrow());
    }
    MultiFab::Add(state_vec_new[Vars::cons], conserved_offset, RhoPotTemp_comp, RhoPotTemp_comp,        1, conserved_offset.nGrow());
    MultiFab::Add(state_vec_new[Vars::cons], conserved_offset, RhoTracer_comp,RhoTracer_comp,NTRACERS, conserved_offset.nGrow());

    if (solveConfig.turbSettings[lev].has_tke_field) {
        state_vec_new[Vars::cons].setVal(solveConfig.turbSettings[lev].tke_init_value, RhoTurbEnergy_comp, 1);
        MultiFab::Multiply(state_vec_new[Vars::cons],state_vec_new[Vars::cons],ConsDensity_comp,RhoTurbEnergy_comp,1,state_vec_new[Vars::cons].nGrowVect());
        MultiFab::Add(state_vec_new[Vars::cons], conserved_offset, RhoTurbEnergy_comp,    RhoTurbEnergy_comp,    1, conserved_offset.nGrow());
    }

    if (solveConfig.moist_physics_kind != MoistureScheme::None) {
        int n_moisture_comps = micro->Get_Total_Comp_Count();
        for (int moisture_loop_index(0); moisture_loop_index<n_moisture_comps; ++moisture_loop_index) {
            int qstate_slot = RhoMoist1_comp+moisture_loop_index;
            MultiFab::Add(state_vec_new[Vars::cons], conserved_offset, qstate_slot, qstate_slot, 1, conserved_offset.nGrow());
        }
    }

    static std::string velocity_checkpoint_path;
    ParmParse pp("sim");
    if (pp.queryAdd("velocity_checkpoint_path",velocity_checkpoint_path)) {
        LoadVelocityOnlyRestart(lev,velocity_checkpoint_path);
    } else {
        MultiFab::Add(state_vec_new[Vars::xvel], xvel_pert_mf, 0,             0,             1, xvel_pert_mf.nGrowVect());
        MultiFab::Add(state_vec_new[Vars::yvel], yvel_pert_mf, 0,             0,             1, yvel_pert_mf.nGrowVect());
        MultiFab::Add(state_vec_new[Vars::zvel], zvel_pert_mf, 0,             0,             1, zvel_pert_mf.nGrowVect());
    }


    if(solveConfig.is_ensemble_member_init) {
        Vector<std::string> varnames = {"density","pottemp", "x_velocity","y_velocity","z_velocity", "qv", "qc", "qrain"};
        MultiFab mf_cc_perturbation;
        sample_noise_perturbations(lev, mf_cc_perturbation);
        smooth_perturbation_field(lev, mf_cc_perturbation);
        build_ensemble_base_state(lev, mf_cc_perturbation, state_vec_new[Vars::cons], state_vec_new[Vars::xvel], state_vec_new[Vars::yvel], state_vec_new[Vars::zvel]);
    }
}

void
ATMSIM::make_low_mach_initial_state (int lev)
{
    BL_PROFILE("ATMSIM::make_low_mach_initial_state()");
    MultiFab& cons = vars_next[lev][Vars::cons];
    const int ncomp = cons.nComp();
    const IntVect ng = amrex::min(cons.nGrowVect(), background_state[lev].nGrowVect());

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for (MFIter mfi(cons, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.growntilebox(ng);
        const Array4<Real      >& s  = cons.array(mfi);
        const Array4<Real const>& b0 = background_state[lev].const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real rho = s(i,j,k,ConsDensity_comp);
            if (rho <= zero) { return; }
            const Real advanced_density = b0(i,j,k,ReferenceProfile::base_density_comp) * b0(i,j,k,ReferenceProfile::base_theta_comp)
                               * rho / s(i,j,k,RhoPotTemp_comp);
            const Real fac = advanced_density / rho;
            for (int n = 0; n < ncomp; ++n) {
                s(i,j,k,n) *= fac;
            }
        });
    }
}
