

#include <memory>
#include "AtmSim_Constants.H"

#include "AMReX_buildInfo.H"

#include "AtmSim_ProbCommon.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM.H"
#include "ATMSIM_Utils.H"
#include "ATMSIM_TerrainGeometry.H"
#include "AtmSim_ParFunctions.H"


using namespace amrex;

namespace {

void
init_blocked_face_vel (MultiFab& velocity_new, MultiFab& velocity_old,
                           const MultiFab& volfrac, int dir)
{
    const IntVect offset = IntVect::TheDimensionVector(dir);
    const int di = offset[0], dj = offset[1], dk = offset[2];
    for (MFIter mfi(velocity_new); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.fabbox();
        Box face_index_box = convert(volfrac[mfi].box(), velocity_new.ixType());
        face_index_box.grow(dir, -1);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(face_index_box.contains(bx),
            "Covered-face velocity initialization requires both adjacent cell volumes");
        const auto vf = volfrac.const_array(mfi);
        const auto vel_next_view = velocity_new.array(mfi);
        const auto vold = velocity_old.array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (vf(i,j,k) == zero && vf(i-di,j-dj,k-dk) == zero) {
                vel_next_view(i,j,k) = zero;
                vold(i,j,k) = zero;
            }
        });
    }
}

void
fill_test_scale (MultiFab& mf, const Geometry& geom, const Real amp)
{
    const auto dx  = geom.CellSizeArray();
    const auto plo = geom.ProbLoArray();
    const auto phi = geom.ProbHiArray();
    const IntVect nodal = mf.ixType().toIntVect();
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const Array4<Real> field_view_arr = mf.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int ii, int jj, int kk) noexcept
        {
            const Real x = plo[0] + (ii + (nodal[0] ? Real(0) : Real(0.5))) * dx[0];
            const Real y = plo[1] + (jj + (nodal[1] ? Real(0) : Real(0.5))) * dx[1];
            field_view_arr(ii,jj,kk) = Real(1) + amp * std::sin(Real(2)*PI*(x-plo[0])/(phi[0]-plo[0]))
                                            * std::cos(Real(2)*PI*(y-plo[1])/(phi[1]-plo[1]));
        });
    }
}

void
grow_edge_blanking (MultiFab& cell, MultiFab* xface, MultiFab* yface,
                                MultiFab* z_face_mf, const BoxArray& ba2d,
                                const Geometry& geom, int width)
{
    int ng = cell.nGrow();
    if (xface) { ng = std::max(ng, xface->nGrow()); }
    if (yface) { ng = std::max(ng, yface->nGrow()); }
    if (z_face_mf) { ng = std::max(ng, z_face_mf->nGrow()); }

    iMultiFab covered(ba2d, cell.DistributionMap(), 1,
                     IntVect(width + ng + 1, width + ng + 1, 0));
    covered.setVal(0);
    covered.setVal(1, 0, 1, 0);
    covered.FillBoundary(geom.periodicity());

    iMultiFab keep(ba2d, cell.DistributionMap(), 1, IntVect(ng + 1, ng + 1, 0));
    for (MFIter mfi(keep); mfi.isValid(); ++mfi) {
        const auto cov = covered.const_array(mfi);
        const auto dst = keep.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept {
            int active = cov(i,j,0);
            for (int d = 1; d <= width && active; ++d) {
                active = cov(i-d,j,0) && cov(i+d,j,0) &&
                         cov(i,j-d,0) && cov(i,j+d,0);
            }
            dst(i,j,0) = active;
        });
    }

    for (MFIter mfi(cell); mfi.isValid(); ++mfi) {
        const auto mask = keep.const_array(mfi);
        const auto blank = cell.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            if (!mask(i,j,0)) { blank(i,j,k) = 0.0; }
        });
    }
    auto zero_blanked_faces = [&] (MultiFab* face, int dir) {
        if (!face) { return; }
        for (MFIter mfi(*face); mfi.isValid(); ++mfi) {
            const auto mask = keep.const_array(mfi);
            const auto blank = face->array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                bool active = mask(i,j,0);
                if (dir == 0) { active = active && mask(i-1,j,0); }
                if (dir == 1) { active = active && mask(i,j-1,0); }
                if (!active) { blank(i,j,k) = 0.0; }
            });
        }
        face->FillBoundary(geom.periodicity());
    };
    zero_blanked_faces(xface, 0);
    zero_blanked_faces(yface, 1);
    zero_blanked_faces(z_face_mf, 2);
    cell.FillBoundary(geom.periodicity());
}

}

void
ATMSIM::allocate_level_state (int lev, const BoxArray& ba, const DistributionMapping& dm,
                 Vector<MultiFab>& state_vec_new, Vector<MultiFab>& state_vec_old,
                 MultiFab& init_base_out,
                 std::unique_ptr<MultiFab>& scratch_zphys_nd)
{
    int ngb = NeededGhostWidth(solveConfig) + 1;
    init_base_out.define(ba,dm,ReferenceProfile::num_comps,ngb);
    init_base_out.setVal(zero);

    if (solveConfig.terrain_mode == TerrainKind::DeformingMesh) {
        reference_state_new[lev].define(ba,dm,ReferenceProfile::num_comps,background_state[lev].nGrowVect());
        reference_state_new[lev].setVal(zero);
    }


    BoxArray ba_nodal(ba);
    ba_nodal.surroundingNodes();


    int ngrow = NeededGhostWidth(solveConfig) + 2;
    scratch_zphys_nd = std::make_unique<MultiFab>(ba_nodal,dm,1,IntVect(ngrow,ngrow,ngrow));

    Real height_shift = zero;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        ParmParse eb2_pp("eb2");
        std::string geometry;
        eb2_pp.queryAdd("geometry", geometry);
        if (geometry == "plane") {
            RealArray plane_point{zero, zero, zero};
            eb2_pp.queryAdd("plane_point", plane_point);
            height_shift = plane_point[2];
        }
    }

    z_phys_center[lev] = std::make_unique<MultiFab>(ba,dm,1,2);
    fill_base_heights(lev, geom[lev], *scratch_zphys_nd, *z_phys_center[lev], height_shift);

    if (solveConfig.terrain_mode == TerrainKind::DeformingMesh)
    {
        jacobian_cc_new[lev] = std::make_unique<MultiFab>(ba,dm,1,1);
        jacobian_cc_src[lev] = std::make_unique<MultiFab>(ba,dm,1,1);

        xarea_src[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(1,0,0)),dm,1,1);
        yarea_src[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(0,1,0)),dm,1,1);
        zarea_src[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(0,0,1)),dm,1,1);

        z_t_rk_mf[lev] = std::make_unique<MultiFab>( convert(ba, IntVect(0,0,1)), dm, 1, 1 );

        z_node_new_mf[lev] = std::make_unique<MultiFab>(ba_nodal,dm,1,IntVect(ngrow,ngrow,ngrow));
        z_node_src_mf[lev] = std::make_unique<MultiFab>(ba_nodal,dm,1,IntVect(ngrow,ngrow,ngrow));
        z_cc_src_mf[lev] = std::make_unique<MultiFab>(ba,dm,1,1);
    }
    else
    {
        z_node_new_mf[lev] = nullptr;
          jacobian_cc_new[lev] = nullptr;

        z_node_src_mf[lev] = nullptr;
        z_cc_src_mf[lev] = nullptr;
          jacobian_cc_src[lev] = nullptr;

               z_t_rk_mf[lev] = nullptr;
    }

    if (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
        solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing)
    {
        blank_mf_list[lev] = std::make_unique<MultiFab>(ba,dm,1,ngrow);
        blank_mf_list[lev]->setVal(one);

        if (native_fc_factories_on()) {
            blank_xface_list[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(1,0,0)),dm,1,ngrow);
            blank_yface_list[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(0,1,0)),dm,1,ngrow);
            blank_zface_list[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(0,0,1)),dm,1,ngrow);
            blank_xface_list[lev]->setVal(one);
            blank_yface_list[lev]->setVal(one);
            blank_zface_list[lev]->setVal(one);
        } else {
            blank_xface_list[lev].reset();
            blank_yface_list[lev].reset();
            blank_zface_list[lev].reset();
        }

        Box domain = geom[lev].Domain();
        Box padded_domain = domain; padded_domain.grow(2, 1);
        density_plane_avg[lev].resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
        temp_horiz_mean[lev].resize({padded_domain.smallEnd(2)}, {padded_domain.bigEnd(2)});
    }

    jacobian_cc[lev] = std::make_unique<MultiFab>(ba,dm,1,1);
         ax[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(1,0,0)),dm,1,1);
         ay[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(0,1,0)),dm,1,1);
         az[lev] = std::make_unique<MultiFab>(convert(ba,IntVect(0,0,1)),dm,1,1);

    jacobian_cc[lev]->setVal(one);
         ax[lev]->setVal(one);
         ay[lev]->setVal(one);
         az[lev]->setVal(one);

    if (solveConfig.turbSettings[lev].rans_model != ClosureType::None) {
        wall_dist_mf[lev] = std::make_unique<MultiFab>(ba,dm,1,1);
        wall_dist_mf[lev]->setVal(sentinel_large_value);
    } else {
        wall_dist_mf[lev] = nullptr;
    }

    int ncomp;
    if (lev > 0) {
        ncomp = vars_next[lev-1][Vars::cons].nComp();
    } else {
        int n_micro_vars   = micro->Get_Total_Comp_Count();
        ncomp = NUM_DRY_COMPS + NTRACERS + n_micro_vars;
    }

    int ngrow_cons = NeededGhostWidth(solveConfig) + 1;
    int ngrow_velocity  = NeededGhostWidth(solveConfig);

    if (solveConfig.terrain_mode != TerrainKind::EB) {
        state_vec_new[Vars::cons].define(ba, dm, ncomp, ngrow_cons);
        state_vec_old[Vars::cons].define(ba, dm, ncomp, ngrow_cons);
    } else {
        state_vec_new[Vars::cons].define(ba, dm, ncomp, ngrow_cons, MFInfo(), EBFactory(lev));
        state_vec_old[Vars::cons].define(ba, dm, ncomp, ngrow_cons, MFInfo(), EBFactory(lev));
    }

    state_vec_new[Vars::cons].setVal(zero);
    state_vec_old[Vars::cons].setVal(zero);

    state_vec_new[Vars::xvel].define(convert(ba, IntVect(1,0,0)), dm, 1, ngrow_velocity);
    state_vec_old[Vars::xvel].define(convert(ba, IntVect(1,0,0)), dm, 1, ngrow_velocity);

    state_vec_new[Vars::yvel].define(convert(ba, IntVect(0,1,0)), dm, 1, ngrow_velocity);
    state_vec_old[Vars::yvel].define(convert(ba, IntVect(0,1,0)), dm, 1, ngrow_velocity);

    state_vec_new[Vars::xvel].setVal(sentinel_large_value);
    state_vec_old[Vars::xvel].setVal(sentinel_large_value);
    state_vec_new[Vars::yvel].setVal(sentinel_large_value);
    state_vec_old[Vars::yvel].setVal(sentinel_large_value);

    state_vec_new[Vars::zvel].define(convert(ba, IntVect(0,0,1)), dm, 1, ngrow_velocity);
    state_vec_old[Vars::zvel].define(convert(ba, IntVect(0,0,1)), dm, 1, ngrow_velocity);
    state_vec_new[Vars::zvel].setVal(sentinel_large_value);
    state_vec_old[Vars::zvel].setVal(sentinel_large_value);

    if (solveConfig.terrain_mode == TerrainKind::EB) {
        const MultiFab& volfrac = EBFactory(lev).getVolFrac();
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            const int comp_var_idx = Vars::xvel + dir;
            init_blocked_face_vel(state_vec_new[comp_var_idx], state_vec_old[comp_var_idx], volfrac, dir);
        }
    }

    pressure_grad[lev][PressureGradIds::gpx].define(convert(ba, IntVect(1,0,0)), dm, 1, 1); pressure_grad[lev][PressureGradIds::gpx].setVal(zero);
    pressure_grad[lev][PressureGradIds::gpy].define(convert(ba, IntVect(0,1,0)), dm, 1, 1); pressure_grad[lev][PressureGradIds::gpy].setVal(zero);
    pressure_grad[lev][PressureGradIds::gpz].define(convert(ba, IntVect(0,0,1)), dm, 1, 1); pressure_grad[lev][PressureGradIds::gpz].setVal(zero);

    if ( (solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving) || (solveConfig.enforce_initial_divergence_free[lev] == 1) ) {
        pp_incr[lev].define(ba, dm, 1, 1);
        pp_incr[lev].setVal(zero);
    }

    if (solveConfig.compressibility_mode[lev] == CompressionMode::DensityEvolving) {
        lagged_rt_increment[lev].define(ba, dm, 1, 1);
        lagged_rt_increment[lev].setVal(zero);
    }

    if (solveConfig.lagged_microphys_heating) {
        microphys_heating[lev] = std::make_unique<MultiFab>(ba, dm, 1, 0);
        microphys_heating[lev]->setVal(zero);
    }

    mean_xmom[lev].define(convert(ba, IntVect(1,0,0)), dm, 1, 1);
    mean_ymom[lev].define(convert(ba, IntVect(0,1,0)), dm, 1, 1);
    mean_zmom[lev].define(convert(ba, IntVect(0,0,1)), dm, 1, 1);
    mean_xmom[lev].setVal(0); mean_ymom[lev].setVal(0); mean_zmom[lev].setVal(zero);

    if (solveConfig.terrain_mode != TerrainKind::EB) {
        mom_x_old[lev].define(convert(ba, IntVect(1,0,0)), dm, 1, ngrow_velocity);
        mom_x_new[lev].define(convert(ba, IntVect(1,0,0)), dm, 1, ngrow_velocity);

        mom_y_old[lev].define(convert(ba, IntVect(0,1,0)), dm, 1, ngrow_velocity);
        mom_y_new[lev].define(convert(ba, IntVect(0,1,0)), dm, 1, ngrow_velocity);

        mom_z_old[lev].define(convert(ba, IntVect(0,0,1)), dm, 1, ngrow_velocity);
        mom_z_new[lev].define(convert(ba, IntVect(0,0,1)), dm, 1, ngrow_velocity);
    } else {
        mom_x_old[lev].define(convert(ba, IntVect(1,0,0)), dm, 1, ngrow_velocity, MFInfo(), EBFactory(lev));
        mom_x_new[lev].define(convert(ba, IntVect(1,0,0)), dm, 1, ngrow_velocity, MFInfo(), EBFactory(lev));

        mom_y_old[lev].define(convert(ba, IntVect(0,1,0)), dm, 1, ngrow_velocity, MFInfo(), EBFactory(lev));
        mom_y_new[lev].define(convert(ba, IntVect(0,1,0)), dm, 1, ngrow_velocity, MFInfo(), EBFactory(lev));

        mom_z_old[lev].define(convert(ba, IntVect(0,0,1)), dm, 1, ngrow_velocity, MFInfo(), EBFactory(lev));
        mom_z_new[lev].define(convert(ba, IntVect(0,0,1)), dm, 1, ngrow_velocity, MFInfo(), EBFactory(lev));
    }

    if (lev > 0) {
        zmom_crse_mf[lev].define(convert(ba, IntVect(0,0,1)), dm, 1, IntVect{0});
    }

    mom_x_old[lev].setVal(sentinel_large_value);
    mom_y_old[lev].setVal(sentinel_large_value);
    mom_z_old[lev].setVal(sentinel_large_value);
    mom_x_new[lev].setVal(sentinel_large_value);
    mom_y_new[lev].setVal(sentinel_large_value);
    mom_z_new[lev].setVal(sentinel_large_value);


    vel_time_mean[lev] = nullptr;
    if (solveConfig.time_avg_velocity) {
        vel_time_mean[lev] = std::make_unique<MultiFab>(ba, dm, 4, 0);
        vel_time_mean[lev]->setVal(zero);
        t_avg_count[lev] = zero;
    }

    interval_averages[lev] = nullptr;
    if (solveConfig.accumulate_mean_vars) {
        interval_averages[lev] = std::make_unique<MultiFab>(ba, dm, 10, 0);
        interval_averages[lev]->setVal(zero);
        t_mean_count[lev] = 0.0;
    }

    make_reflux_buffer(lev);

    pot_temp_prim[lev] = nullptr;
    vapor_mix_prim[lev]    = nullptr;
    rain_mix_prim[lev]    = nullptr;

    for (OrientationIter oit; oit; ++oit) {
        Orientation ori = oit();
        const bool eb_sfc_layer = static_cast<int>(ori) == Orientation::zlo() && eb_sfc_layer_on();
        if ((physical_bc_kind[ori] == ATMSIM_BC::sfc_layer) || eb_sfc_layer) {
            amrex::Print() << " Found SIMILARITY at face " << ori << " : Constructing primitive_values_arr vars for SIMILARITY.." << std::endl;
            pot_temp_prim[lev] = std::make_unique<MultiFab>(ba,dm,1,IntVect(ngrow_cons,ngrow_cons,1));
            if (solveConfig.moist_physics_kind != MoistureScheme::None) {
                vapor_mix_prim[lev]    = std::make_unique<MultiFab>(ba,dm,1,IntVect(ngrow_cons,ngrow_cons,1));
                rain_mix_prim[lev]    = std::make_unique<MultiFab>(ba,dm,1,IntVect(ngrow_cons,ngrow_cons,1));
            } else {
                vapor_mix_prim[lev]    = nullptr;
                rain_mix_prim[lev]    = nullptr;
            }
            break;
        }
    }



    BoxList bl2d = ba.boxList();
    for (auto& b : bl2d) {
        b.setRange(2,0);
    }
    ba2d[lev]  = BoxArray(std::move(bl2d));

    BoxList boxes_1d = ba.boxList();
    for (auto& b : boxes_1d) {
        b.setRange(0,0);
        b.setRange(1,0);
    }
    ba_line[lev]  = BoxArray(std::move(boxes_1d));

    compute_column_k_span(lev, ba, dm);

    mapfac[lev].resize(MapFactorField::num);
    mapfac[lev][MapFactorField::m_x] = std::make_unique<MultiFab>(                        ba2d[lev],dm,1,IntVect(3,3,0));
    mapfac[lev][MapFactorField::u_x] = std::make_unique<MultiFab>(convert(ba2d[lev],IntVect(1,0,0)),dm,1,IntVect(3,3,0));
    mapfac[lev][MapFactorField::v_x] = std::make_unique<MultiFab>(convert(ba2d[lev],IntVect(0,1,0)),dm,1,IntVect(3,3,0));


    if (solveConfig.probe_mapfactor) {
        for (int i = 0; i < 3; i++) {
            mapfac[lev][i]->setVal(half_value);
        }
        for (int i = 3; i < mapfac[lev].size(); i++) {
            mapfac[lev][i]->setVal(fourth);
        }
    } else if (solveConfig.probe_mapfactor_amp != zero && lev == 0) {
        for (int i = 0; i < mapfac[lev].size(); i++) {
            fill_test_scale(*mapfac[lev][i], geom[lev], solveConfig.probe_mapfactor_amp);
        }
    } else {
        for (int i = 0; i < mapfac[lev].size(); i++) {
            mapfac[lev][i]->setVal(one);
        }
    }

    if (solveConfig.land_model_type == LandModelScheme::SLM) {
        BoxList sfc_boxes = ba.boxList();
        for (auto& b : sfc_boxes) { b.setRange(2, b.smallEnd(2)); }
        surface_precip_mf[lev] = std::make_unique<MultiFab>(BoxArray(std::move(sfc_boxes)), dm, 1, ngrow_cons);
        surface_precip_mf[lev]->setVal(0.0);
    }

    if (solveConfig.relax_from_input_sounding) {
        nudging_ref_fields[lev] = std::make_unique<MultiFab>(ba, dm, 4, ngrow_cons);
        nudging_ref_fields[lev]->setVal(0.0);
    }

    if (solveConfig.synoptic_forcing) {
        lsforce_data[lev] = std::make_unique<MultiFab>(ba, dm, 8, ngrow_cons);
        lsforce_data[lev]->setVal(0.0);
    }


    IntVect ng  = vars_next[lev][Vars::cons].nGrowVect();

    if (lev == 0) {
        meso_C1H  = std::make_unique<MultiFab>(ba_line[lev],dm,1,IntVect(ng[0],ng[1],ng[2]));
        meso_C2H  = std::make_unique<MultiFab>(ba_line[lev],dm,1,IntVect(ng[0],ng[1],ng[2]));
        meso_C1F  = std::make_unique<MultiFab>(convert(ba_line[lev],IntVect(0,0,1)),dm,1,IntVect(ng[0],ng[1],0));
        meso_C2F  = std::make_unique<MultiFab>(convert(ba_line[lev],IntVect(0,0,1)),dm,1,IntVect(ng[0],ng[1],0));
        meso_C1F->setVal(one);
        meso_C2F->setVal(zero);
        meso_RDNW = std::make_unique<MultiFab>(ba_line[lev],dm,1,IntVect(ng[0],ng[1],ng[2]));
        meso_MUB  = std::make_unique<MultiFab>(ba2d[lev],dm,1,IntVect(ng[0],ng[1],ng[2]));
        meso_PHB  = std::make_unique<MultiFab>(convert(ba,IntVect(0,0,1)),dm,1,IntVect(ngrow+1,ngrow+1,0));
    }

    mf_surface_pressure[lev] = std::make_unique<MultiFab>(ba2d[lev],dm,1,ng);

    if (solveConfig.turbine_array_type == WindParkKind::DiskAreaTke){
        windfarm_vars[lev].define(ba, dm, 5, ngrow_cons);
    }
    if (solveConfig.turbine_array_type == WindParkKind::EWP){
        windfarm_vars[lev].define(ba, dm, 3, ngrow_cons);
    }
    if (solveConfig.turbine_array_type == WindParkKind::UniformDisk) {
        windfarm_vars[lev].define(ba, dm, 2, ngrow_cons);
    }
    if (solveConfig.turbine_array_type == WindParkKind::BladeElemDisk) {
        windfarm_vars[lev].define(ba, dm, 3, ngrow_cons);
    }
        WindTurbineField[lev].define(ba, dm, 1, ngrow_cons);
        CellMarkers[lev].define(ba, dm, 2, 1);

    if (solveConfig.packed_input_lateral_forcing) {

        int ncomp_lateral = 2;
        int nvars = vars_next[lev].size();

        forecast_buffer_1[lev].resize(nvars + 1);
        forecast_buffer_2[lev].resize(nvars + 1);
        forecast_buffer_interp[lev].resize(nvars + 1);

        for (int comp = 0; comp < nvars; ++comp) {
            const MultiFab& src = vars_next[lev][comp];
            ncomp = src.nComp();
            const BoxArray boxes_comp = convert(ba, src.ixType());

            forecast_buffer_1[lev][comp].define(boxes_comp, dm, ncomp, ng);
            forecast_buffer_2[lev][comp].define(boxes_comp, dm, ncomp, ng);
            forecast_buffer_interp[lev][comp].define(boxes_comp, dm, ncomp, ng);
        }

        {
            const MultiFab& src0 = vars_next[lev][0];
            ngrow = src0.nGrow();
            int idx = nvars;

            forecast_buffer_1[lev][idx].define(ba, dm, ncomp_lateral, ngrow);
            forecast_buffer_2[lev][idx].define(ba, dm, ncomp_lateral, ngrow);
            forecast_buffer_interp[lev][idx].define(ba, dm, ncomp_lateral, ngrow);
        }
        bool regrid_force_reload = true;
        InterpForcingFields(lev, t_new[0],z_phys_nd, regrid_force_reload);
    }


    if (solveConfig.packed_input_surface_forcing)

    {
        const MultiFab& src = vars_next[lev][0];
        const amrex::DistributionMapping& src_distmap = src.DistributionMap();

        sfc_state_a[lev].define(ba2d[lev], src_distmap, 2, src.nGrow());
        sfc_state_b[lev].define(ba2d[lev], src_distmap, 2, src.nGrow());
        sfc_state_mid[lev].define(ba2d[lev], src_distmap, 2, src.nGrow());

        bool regrid_force_reload = true;
        InterpolateSurfaceForcing(lev, t_new[0], z_phys_nd, regrid_force_reload);
    }

    const bool waves_active = m_driver_provides_waves && lev == 0;
    if (waves_active) {
        auto wave_height_new = std::make_unique<MultiFab>(ba2d[lev],dm,1,IntVect(3,3,0));
        auto wave_length_new = std::make_unique<MultiFab>(ba2d[lev],dm,1,IntVect(3,3,0));
        wave_height_new->setVal(0.);
        wave_length_new->setVal(0.);
        if (sig_wave_height[lev] && WaveLength[lev]) {
            wave_height_new->ParallelCopy(*sig_wave_height[lev]);
            wave_length_new->ParallelCopy(*WaveLength[lev]);
            wave_height_new->FillBoundary(geom[lev].periodicity());
            wave_length_new->FillBoundary(geom[lev].periodicity());
        }
        sig_wave_height[lev] = std::move(wave_height_new);
        WaveLength[lev] = std::move(wave_length_new);
    }



    if (solveConfig.radiation_type != RadiationKind::None)
    {
        heat_rate_mf[lev] = std::make_unique<MultiFab>(ba, dm, 2, 1);
        rad_flux_mf[lev]     = std::make_unique<MultiFab>(ba, dm, 4, IntVect(1,1,1));
        heat_rate_mf[lev]->setVal(zero);
        rad_flux_mf[lev]->setVal(zero);
    }

    if (solveConfig.topoShadeSettings.active()) {
        terrain_shade_obj.allocate_level_flags(lev, ba2d[lev], dm, geom[lev]);
    }

    validate_ibebal_level_grid(lev, ba);
    validate_radiation_grids(lev, ba);

    if (solveConfig.radiation_type == RadiationKind::BiStream)
    {
        twostream_solver.allocate_level_flags(lev, solveConfig.radiationSettings, solveConfig.rdOverCp, ba2d[lev], dm,
                                    ba, geom[lev].Domain(), solveConfig.rad_feeds_landmodel(),
                                    solveConfig.land_model_type == LandModelScheme::SLM ||
                                    solveConfig.topoShadeSettings.active());
    }
    land_relaxation_model.allocate_level_flags(lev, solveConfig.radiationSettings, ba2d[lev], dm);
    rrtmgp_lsm_obj.allocate_level_flags(lev, ba2d[lev], dm);

    if (solveConfig.perturb_active(lev))
    {
        turb_pert_obj.init_inflow_type(lev, solveConfig.disturb_type[lev], max_level);
        turb_pert_obj.init_inflow(lev, subdomains[lev], geom[lev].CellSizeArray(),
                          ba, dm, ngrow_cons, input_namespace, refRatio(), max_level,
                          solveConfig.perturb_auto);
    }

    {
    land_flag_lev[lev].resize(1);
    auto ngv = state_vec_new[Vars::cons].nGrowVect(); ngv[2] = 0;
    land_flag_lev[lev][0] = std::make_unique<iMultiFab>(ba2d[lev],dm,1,ngv);
    land_flag_lev[lev][0]->setVal(solveConfig.on_land[lev]);
    land_flag_lev[lev][0]->FillBoundary(geom[lev].periodicity());
    if (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
        snapshot_underlying_mask(lev);
    }

    vegetation_class_lev[lev].resize(1);
    vegetation_class_lev[lev][0] = std::make_unique<iMultiFab>(ba2d[lev],dm,1,ngv);
    vegetation_class_lev[lev][0]->setVal(0);
    vegetation_class_lev[lev][0]->FillBoundary(geom[lev].periodicity());

    soil_class_lev[lev].resize(1);
    soil_class_lev[lev][0] = std::make_unique<iMultiFab>(ba2d[lev],dm,1,ngv);
    soil_class_lev[lev][0]->setVal(0);
    soil_class_lev[lev][0]->FillBoundary(geom[lev].periodicity());

    urban_share_lev[lev].resize(1);
    urban_share_lev[lev][0] = std::make_unique<MultiFab>(ba2d[lev],dm,1,ngv);
    urban_share_lev[lev][0]->setVal(one);
    urban_share_lev[lev][0]->FillBoundary(geom[lev].periodicity());
    }


    if (lev > 0) {
        fine_mask[lev] = std::make_unique<MultiFab>(grids[lev-1], dmap[lev-1], 1, 0);
        fill_cover_mask(lev, *fine_mask[lev].get());
    }


    mfs_surface_fluxes[lev].define(ba2d[lev],dm,2,0);
    mfs_surface_fluxes[lev].setVal(0.0);
}

bool
ATMSIM::is_vertically_partitioned (const BoxArray& ba)
{
    BoxList bl(ba.ixType());
    for (int i(0); i < ba.size(); ++i) {
        Box b(ba[i]); b.setRange(2,0);
        bl.push_back(b);
    }
    return !(BoxArray(std::move(bl)).isDisjoint());
}

void
ATMSIM::compute_column_k_span (int lev, const BoxArray& ba, const DistributionMapping& dm)
{
    if (is_vertically_partitioned(ba))
    {
        bool implicit_diffusion_on   = (solveConfig.run_implicit_thermal_mixing(lev) ||
                               solveConfig.run_implicit_momentum_mixing(lev));
        bool any_stage_implicit = false;
        if (lev < solveConfig.vert_implicit_factor.size()) {
            for (int nrk(0); nrk < solveConfig.vert_implicit_factor[lev].size(); ++nrk) {
                if (solveConfig.vert_implicit_factor[lev][nrk] > zero) { any_stage_implicit = true; }
            }
        }
        if (implicit_diffusion_on && any_stage_implicit) {
            Abort("The grids at level " + std::to_string(lev) + " are decomposed in the vertical, "
                  "which cannot be combined with implicit vertical diffusion: the solve inverts one "
                  "tridiagonal system per column, and a column split across boxes would instead be "
                  "solved piecewise with spurious internal boundaries, giving an answer that depends "
                  "on the grid decomposition.  Either set sim.vert_implicit_factor = 0 0 0 (or turn off "
                  "sim.implicit_thermal_mixing and sim.implicit_momentum_mixing), or choose "
                  "grids that are not split in z.");
        }
    }

    column_k_range[lev] = std::make_unique<iMultiFab>(ba2d[lev], dm, 2, IntVect(1,1,0));

    column_k_range[lev]->setVal(column_k_range_lo_sentinel, 0, 1, IntVect(1,1,0));
    column_k_range[lev]->setVal(column_k_range_hi_sentinel, 1, 1, IntVect(1,1,0));

    for (MFIter mfi(*column_k_range[lev]); mfi.isValid(); ++mfi)
    {
        const Box& vbx  = mfi.validbox();
        const Box& bx_fab = ba[mfi.index()];
        IArrayBox& k_range_fab = (*column_k_range[lev])[mfi];
        k_range_fab.setVal<RunOn::Device>(bx_fab.smallEnd(2), vbx, 0, 1);
        k_range_fab.setVal<RunOn::Device>(bx_fab.bigEnd(2)  , vbx, 1, 1);
    }

    column_k_range[lev]->FillBoundary(geom[lev].periodicity());
}

void
ATMSIM::make_reflux_buffer (int lev)
{
    if (solveConfig.coupling_mode != FeedbackMode::Feedback || lev == 0) {
        advective_flux_register[lev].reset();
        make_sbm_reflux_buffer(lev);
        return;
    }
    int ncomp_flux_reg = vars_next[0][Vars::cons].nComp();
    advective_flux_register[lev] = std::make_unique<YAFluxRegister>(grids[lev], grids[lev-1],
                                                        dmap[lev] ,  dmap[lev-1],
                                                        geom[lev] ,  geom[lev-1],
                                                        ref_ratio[lev-1], lev, ncomp_flux_reg);
    make_sbm_reflux_buffer(lev);
}

void
ATMSIM::refresh_diffusive_fabs (int lev, const BoxArray& ba, const DistributionMapping& dm)
{
    bool l_use_cutcell = (SolverSettings::terrain_mode == TerrainKind::EB);
    bool l_fitted_terrain = (SolverSettings::terrain_mode != TerrainKind::None && !l_use_cutcell);
    bool l_use_eddy_visc   = solveConfig.turbSettings[lev].use_eddy_diffusivity;
    bool l_diffusion_on    = ( (solveConfig.diffusionSettings.transport_coeff_mode != TransportCoeffMode::None) ||
                           l_use_eddy_visc );
    bool l_need_strain_sq = solveConfig.turbSettings[lev].use_k_equation;
    bool l_humid_on   = (  solveConfig.moist_physics_kind != MoistureScheme::None  );
    bool l_sfc_rotated      = (  solveConfig.rotate_surface_flux  );
    bool l_SfcLayer_X      = physical_bc_kind[Orientation::xlo()] == ATMSIM_BC::sfc_layer || physical_bc_kind[Orientation::xhi()] == ATMSIM_BC::sfc_layer;
    bool l_SfcLayer_Y      = physical_bc_kind[Orientation::ylo()] == ATMSIM_BC::sfc_layer || physical_bc_kind[Orientation::yhi()] == ATMSIM_BC::sfc_layer;


    bool l_vert_implicit_on = (solveConfig.vert_implicit_factor[lev][0] > 0 ||
                            solveConfig.vert_implicit_factor[lev][1] > 0 ||
                            solveConfig.vert_implicit_factor[lev][2] > 0);

    bool l_cutcell_sfc_layer = (l_use_cutcell && solveConfig.ebSettings.eb_wall_condition == EBWallCondition::SurfaceBoundary);

    BoxArray boxes_xy = convert(ba, IntVect(1,1,0));
    BoxArray boxes_xz = convert(ba, IntVect(1,0,1));
    BoxArray boxes_yz = convert(ba, IntVect(0,1,1));

    Tau[lev].resize(9);
    Stress_adjust[lev].resize(2);

    embedded_stress[lev].resize(2);
    for (int comp = 0; comp < 2; ++comp) {
        embedded_stress[lev][comp].resize(3);
    }

    if (l_diffusion_on) {
        Tau[lev][StressIndex::stress_xx] = std::make_unique<MultiFab>( ba  , dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_xx]->setVal(zero);
        Tau[lev][StressIndex::stress_yy] = std::make_unique<MultiFab>( ba  , dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_yy]->setVal(zero);
        Tau[lev][StressIndex::stress_zz] = std::make_unique<MultiFab>( ba  , dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_zz]->setVal(zero);

        Tau[lev][StressIndex::shear_stress_12] = std::make_unique<MultiFab>( boxes_xy, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::shear_stress_12]->setVal(zero);
        Tau[lev][StressIndex::stress13_mf] = std::make_unique<MultiFab>( boxes_xz, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress13_mf]->setVal(zero);
        Tau[lev][StressIndex::stress23_mf] = std::make_unique<MultiFab>( boxes_yz, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress23_mf]->setVal(zero);
        if (l_fitted_terrain || SolverSettings::grid_kind == MeshType::GradedSpacing || (l_SfcLayer_X || l_SfcLayer_Y)) {
            Tau[lev][StressIndex::stress_yx] = std::make_unique<MultiFab>( boxes_xy, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_yx]->setVal(zero);
            Tau[lev][StressIndex::stress_zx] = std::make_unique<MultiFab>( boxes_xz, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_zx]->setVal(zero);
            Tau[lev][StressIndex::stress_zy] = std::make_unique<MultiFab>( boxes_yz, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_zy]->setVal(zero);
        } else if (l_vert_implicit_on) {
            Tau[lev][StressIndex::stress_zx] = std::make_unique<MultiFab>( boxes_xz, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_zx]->setVal(zero);
            Tau[lev][StressIndex::stress_zy] = std::make_unique<MultiFab>( boxes_yz, dm, 1, IntVect(1,1,1) ); Tau[lev][StressIndex::stress_zy]->setVal(zero);
        } else {
            Tau[lev][StressIndex::stress_yx] = nullptr;
            Tau[lev][StressIndex::stress_zx] = nullptr;
            Tau[lev][StressIndex::stress_zy] = nullptr;
        }

        if (l_cutcell_sfc_layer) {
            embedded_stress[lev][EBStressComponent::tau_cutcell13][EBFaceDirection::xface] = std::make_unique<MultiFab>( convert(ba,IntVect(1,0,0)), dm, 1, IntVect(1,1,1) );
            embedded_stress[lev][EBStressComponent::tau_cutcell13][EBFaceDirection::yface] = std::make_unique<MultiFab>( convert(ba,IntVect(0,1,0)), dm, 1, IntVect(1,1,1) );
            embedded_stress[lev][EBStressComponent::tau_cutcell13][EBFaceDirection::z_face_mf] = std::make_unique<MultiFab>( convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,1) );
            embedded_stress[lev][EBStressComponent::tau_cutcell13][EBFaceDirection::xface]->setVal(0.);
            embedded_stress[lev][EBStressComponent::tau_cutcell13][EBFaceDirection::yface]->setVal(0.);
            embedded_stress[lev][EBStressComponent::tau_cutcell13][EBFaceDirection::z_face_mf]->setVal(0.);

            embedded_stress[lev][EBStressComponent::tau_cutcell23][EBFaceDirection::xface] = std::make_unique<MultiFab>( convert(ba,IntVect(1,0,0)), dm, 1, IntVect(1,1,1) );
            embedded_stress[lev][EBStressComponent::tau_cutcell23][EBFaceDirection::yface] = std::make_unique<MultiFab>( convert(ba,IntVect(0,1,0)), dm, 1, IntVect(1,1,1) );
            embedded_stress[lev][EBStressComponent::tau_cutcell23][EBFaceDirection::z_face_mf] = std::make_unique<MultiFab>( convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,1) );
            embedded_stress[lev][EBStressComponent::tau_cutcell23][EBFaceDirection::xface]->setVal(0.);
            embedded_stress[lev][EBStressComponent::tau_cutcell23][EBFaceDirection::yface]->setVal(0.);
            embedded_stress[lev][EBStressComponent::tau_cutcell23][EBFaceDirection::z_face_mf]->setVal(0.);
        } else {
            for (int comp = 0; comp < 2; ++comp) {
                for (int grid = 0; grid < 3; ++grid) {
                    embedded_stress[lev][comp][grid] = nullptr;
                }
            }
        }

        if (l_vert_implicit_on && solveConfig.run_implicit_momentum_mixing(lev))
        {
            Stress_adjust[lev][0] = std::make_unique<MultiFab>( boxes_xz, dm, 1, IntVect(1,1,1) );
            Stress_adjust[lev][1] = std::make_unique<MultiFab>( boxes_yz, dm, 1, IntVect(1,1,1) );
            Stress_adjust[lev][0]->setVal(zero);
            Stress_adjust[lev][1]->setVal(zero);
        } else {
            Stress_adjust[lev][0] = nullptr;
            Stress_adjust[lev][1] = nullptr;
        }

        subfilter_hfx1_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(1,0,0)), dm, 1, IntVect(1,1,1) );
        subfilter_hfx2_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(0,1,0)), dm, 1, IntVect(1,1,1) );
        subfilter_hfx3_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,1) );
        subfilter_diss_lev[lev] = std::make_unique<MultiFab>( ba  , dm, 1, IntVect(1,1,1) );
        subfilter_hfx1_lev[lev]->setVal(zero);
        subfilter_hfx2_lev[lev]->setVal(zero);
        subfilter_hfx3_lev[lev]->setVal(zero);
        subfilter_diss_lev[lev]->setVal(zero);

        if (l_use_cutcell) {
            heat_flux_zface_eb[lev] = std::make_unique<MultiFab>( ba, dm, 1, IntVect(1,1,1) );
            heat_flux_zface_eb[lev]->setVal(zero);
        } else {
            heat_flux_zface_eb[lev] = nullptr;
        }

        if (l_humid_on) {
            subfilter_q1fx3_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,1) );
            subfilter_q2fx3_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,1) );
            subfilter_q1fx3_lev[lev]->setVal(zero);
            subfilter_q2fx3_lev[lev]->setVal(zero);
            if (l_sfc_rotated || (l_SfcLayer_X || l_SfcLayer_Y)) {
                subfilter_q1fx1_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(1,0,0)), dm, 1, IntVect(1,1,1) );
                subfilter_q1fx2_lev[lev] = std::make_unique<MultiFab>( convert(ba,IntVect(0,1,0)), dm, 1, IntVect(1,1,1) );
                subfilter_q1fx1_lev[lev]->setVal(zero);
                subfilter_q1fx2_lev[lev]->setVal(zero);
            } else {
                subfilter_q1fx1_lev[lev] = nullptr;
                subfilter_q1fx2_lev[lev] = nullptr;
            }
        } else {
            subfilter_q1fx1_lev[lev] = nullptr;
            subfilter_q1fx2_lev[lev] = nullptr;
            subfilter_q1fx3_lev[lev] = nullptr;
            subfilter_q2fx3_lev[lev] = nullptr;
        }
    } else {
        for (int i = 0; i < 9; i++) {
            Tau[lev][i] = nullptr;
        }
        subfilter_hfx1_lev[lev] = nullptr; subfilter_hfx2_lev[lev] = nullptr; subfilter_hfx3_lev[lev] = nullptr;
        subfilter_q1fx1_lev[lev] = nullptr; subfilter_q1fx2_lev[lev] = nullptr; subfilter_q1fx3_lev[lev] = nullptr;
        subfilter_q2fx3_lev[lev] = nullptr;
        subfilter_diss_lev[lev] = nullptr;
    }

    if (l_use_eddy_visc) {
        turbDiffusivity_lev[lev] = std::make_unique<MultiFab>(ba, dm, EddyCoeffIds::NumEddyCoeffs, 2);
        turbDiffusivity_lev[lev]->setVal(zero);
        if(l_need_strain_sq) {
            strain_sq_lev[lev] = std::make_unique<MultiFab>( ba, dm, 1, 0 );
            strain_sq_lev[lev]->setVal(zero);
        } else {
            strain_sq_lev[lev] = nullptr;
        }
    } else {
        turbDiffusivity_lev[lev] = nullptr;
        strain_sq_lev[lev]    = nullptr;
    }
}

void
ATMSIM::fill_terrain_height_grid (int lev, MultiFab& z_phys_mf, double time_from_origin)
{
    int ngrow = NeededGhostWidth(solveConfig) + 2;
    Box bx(surroundingNodes(Geom(lev).Domain())); bx.grow(ngrow);
    FArrayBox terrain_height_fab(makeSlab(bx,2,0),1);

    if (solveConfig.terrain_mode != TerrainKind::StaticConforming &&
        solveConfig.terrain_mode != TerrainKind::DeformingMesh) {
            terrain_height_fab.template setVal<RunOn::Device>(level_heights_stag[lev][0]);
    } else if (!prob->has_user_terrain()) {
            terrain_height_fab.template setVal<RunOn::Device>(level_heights_stag[lev][0]);
    } else {
        prob->set_terrain_height(geom[lev],terrain_height_fab,time_from_origin);
    }

    for (MFIter mfi(z_phys_mf,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box isect = terrain_height_fab.box() & z_phys_mf[mfi].box();
        if (!isect.isEmpty()) {
            z_phys_mf[mfi].template copy<RunOn::Device>(terrain_height_fab,isect,0,isect,0,1);
        }
    }
}

void
ATMSIM::assemble_node_heights (int lev, const MultiFab* coarse_node_heights, MultiFab& dst, double time)
{
    if (lev > 0) {
        AMREX_ALWAYS_ASSERT(coarse_node_heights != nullptr);
        InterpFromCoarseLevel(dst, dst.nGrowVect(),
                              IntVect(0,0,0),
                              *coarse_node_heights, 0, 0, 1,
                              geom[lev-1], geom[lev],
                              refRatio(lev-1), &node_bilinear_interp,
                              domain_bc_records, BoundaryFieldIds::state_bc);
    }

    ParmParse pp("sim");
    int smooth_flag = 0;
    pp.query("smooth_flag", smooth_flag);

    FineGridMode refine_mode = (lev > 0 && smooth_flag != 0) ? pick_refine_mode()
                                                                  : FineGridMode::None;

    MultiFab heights_interp;
    if (refine_mode == FineGridMode::Transform) {
        heights_interp.define(dst.boxArray(), dst.DistributionMap(), 1, dst.nGrowVect());
        MultiFab::Copy(heights_interp, dst, 0, 0, 1, dst.nGrowVect());
    }

    if (refine_mode != FineGridMode::Interpolate) {
        fill_terrain_height_grid(lev, dst, time);
    }

    build_fitted_heights(lev,geom[lev],dst,level_heights_stag[lev],physical_bc_kind,
                               refine_mode,
                               (refine_mode == FineGridMode::Transform) ? &heights_interp : nullptr,
                               (solveConfig.terrain_mode == TerrainKind::DeformingMesh));
}

void
ATMSIM::build_physical_heights (int lev, double time_from_origin, bool with_immersed_shape)
{
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        Real min_vert_spacing_terrain = find_terrain_min_dz(*z_phys_nd[lev]);
        micro->Set_min_spacing(lev, min_vert_spacing_terrain);
        return;
    }

    if (solveConfig.startup_mode != InitialSource::MESOInput && solveConfig.startup_mode != InitialSource::PreprocFiles)
    {
        assemble_node_heights(lev, (lev > 0) ? z_phys_nd[lev-1].get() : nullptr, *z_phys_nd[lev], time_from_origin);

        IntVect xy_period_iv = geom[lev].periodicity().intVect();
        xy_period_iv[2] = 0;
        z_phys_nd[lev]->FillBoundary(Periodicity(xy_period_iv));

        if (lev == 0) {
            Real zmax = z_phys_nd[0]->max(0,0,false);
            Real rel_diff = (zmax - level_heights_stag[0][level_heights_stag[0].size()-1]) / zmax;
            if (rel_diff > Real(1.e-8)) {
                amrex::Print() << "max of zphys_nd " << zmax << std::endl;
                amrex::Print() << "max of zlev_vec  " << level_heights_stag[0][level_heights_stag[0].size()-1] << std::endl;
                amrex::Warning("Terrain is taller than domain top!");
            }
        }

    } else {
        if ( (lev > 0) && init_data_paths[lev].empty() ) {
            InterpFromCoarseLevel(*z_phys_nd[lev], z_phys_nd[lev]->nGrowVect(),
                                  z_phys_nd[lev]->nGrowVect(),
                                  *z_phys_nd[lev-1], 0, 0, 1,
                                  geom[lev-1], geom[lev],
                                  refRatio(lev-1), &node_bilinear_interp,
                                  domain_bc_records, BoundaryFieldIds::state_bc);
        }
    }

    if (solveConfig.terrain_is_flat) {
        check_no_relief(lev, *z_phys_nd[lev], level_heights_stag[lev]);
    }

    if (with_immersed_shape &&
        (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
         solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing)) {
        if (is_fitted_building_eb_postponed()) { build_fitted_obstacle_eb(lev); }
        build_immersed_obstacle_heights(lev);
        make_terrain_masking(lev);
        flag_iface_mismatch(lev);
        const bool immersed_forcing_on = embedded_forcing_enabled(lev);

        if (immersed_forcing_on &&
            solveConfig.startup_mode != InitialSource::MESOInput &&
            solveConfig.startup_mode != InitialSource::PreprocFiles) {
            setup_embedded_forcing(lev);
        }

        if (immersed_forcing_on) { sync_immersed_mask(lev); }
    }

    Real min_vert_spacing_terrain = find_terrain_min_dz(*z_phys_nd[lev]);
    micro->Set_min_spacing(lev, min_vert_spacing_terrain);
}

void
ATMSIM::rebuild_zphys (int lev, Real time, std::unique_ptr<MultiFab>& zphys_nd_scratch)
{
    if (solveConfig.startup_mode != InitialSource::MESOInput && solveConfig.startup_mode != InitialSource::PreprocFiles)
    {
        if (lev == 0) {
            zphys_nd_scratch->ParallelCopy(*z_phys_nd[lev], 0, 0, 1, z_phys_nd[lev]->nGrowVect(), z_phys_nd[lev]->nGrowVect());
        } else {
            assemble_node_heights(lev, z_phys_nd[lev-1].get(), *zphys_nd_scratch, time);
        }

        std::swap(zphys_nd_scratch, z_phys_nd[lev]);

    } else {
        if (lev == 0) {
            zphys_nd_scratch->ParallelCopy(*z_phys_nd[lev], 0, 0, 1, z_phys_nd[lev]->nGrowVect(), z_phys_nd[lev]->nGrowVect());
        } else {
            InterpFromCoarseLevel(*zphys_nd_scratch, z_phys_nd[lev]->nGrowVect(),
                                  z_phys_nd[lev]->nGrowVect(),
                                  *z_phys_nd[lev-1], 0, 0, 1,
                                  geom[lev-1], geom[lev],
                                  refRatio(lev-1), &node_bilinear_interp,
                                  domain_bc_records, BoundaryFieldIds::state_bc);

            if (!init_data_paths[lev].empty()) {
                zphys_nd_scratch->ParallelCopy(*z_phys_nd[lev], 0, 0, 1,
                                            z_phys_nd[lev]->nGrowVect(), z_phys_nd[lev]->nGrowVect());
            }

        }

        std::swap(zphys_nd_scratch, z_phys_nd[lev]);
    }

    if (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
        solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing) {
        if (is_fitted_building_eb_postponed()) { build_fitted_obstacle_eb(lev); }
        build_immersed_obstacle_heights(lev);
        make_terrain_masking(lev);
        if (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing &&
            embedded_forcing_enabled(lev)) { sync_immersed_mask(lev); }
        flag_iface_mismatch(lev);
    }

    Real min_vert_spacing_terrain = find_terrain_min_dz(*z_phys_nd[lev]);
    micro->Set_min_spacing(lev, min_vert_spacing_terrain);
}

void
ATMSIM::snapshot_underlying_mask (int lev)
{
    if (land_flag_lev[lev].empty() || !land_flag_lev[lev][0]) { return; }

    const auto& mask = *land_flag_lev[lev][0];
    base_lmask_lev[lev] = std::make_unique<iMultiFab>(
        mask.boxArray(), mask.DistributionMap(), 1, mask.nGrowVect());
    iMultiFab::Copy(*base_lmask_lev[lev], mask, 0, 0, 1, mask.nGrowVect());
}

void
ATMSIM::sync_immersed_mask (int lev)
{
    if (land_flag_lev[lev].empty() || !land_flag_lev[lev][0]) { return; }
    const bool building = solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing;
    if (building && !base_lmask_lev[lev]) {
        snapshot_underlying_mask(lev);
    }
    const int k_surface = geom[lev].Domain().smallEnd(2);
    for (MFIter mfi(*land_flag_lev[lev][0]); mfi.isValid(); ++mfi) {
        if (grids[lev][mfi.index()].smallEnd(2) != k_surface) { continue; }
        const auto land = land_flag_lev[lev][0]->array(mfi);
        const auto blank = blank_mf_list[lev]->const_array(mfi);
        if (building) {
            const auto underlying = base_lmask_lev[lev]->const_array(mfi);
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                land(i,j,k) = (blank(i,j,0) > 0.0) ? 2 : underlying(i,j,k);
            });
        } else {
            ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (blank(i,j,0) > 0.0) { land(i,j,k) = 2; }
            });
        }
    }
    land_flag_lev[lev][0]->FillBoundary(geom[lev].periodicity());
}

void
ATMSIM::make_terrain_masking (int lev)
{
    if (solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing &&
        !embedded_forcing_enabled(lev)) {
        blank_mf_list[lev]->setVal(zero);
        if (blank_xface_list[lev]) { blank_xface_list[lev]->setVal(zero); }
        if (blank_yface_list[lev]) { blank_yface_list[lev]->setVal(zero); }
        if (blank_zface_list[lev]) { blank_zface_list[lev]->setVal(zero); }
        return;
    }

    const Real small_volfrac = solveConfig.immersed_small_volfrac;

    blank_mf_list[lev]->setVal(one);
    const int ngrow_blank = std::min(NeededGhostWidth(solveConfig) + 2, EBFactory(lev).getVolFrac().nGrow());
    MultiFab::Subtract(*blank_mf_list[lev], EBFactory(lev).getVolFrac(), 0, 0, 1, ngrow_blank);

    if (small_volfrac > zero) {
        for (MFIter mfi(*blank_mf_list[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            auto const& blank_fab_view = blank_mf_list[lev]->array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                if (blank_fab_view(i,j,k) < small_volfrac) { blank_fab_view(i,j,k) = zero; }
            });
        }
    }
    blank_mf_list[lev]->FillBoundary(geom[lev].periodicity());

#if USE_FACE_CENTERED_FACTORY
    if (native_fc_factories_on()) {

    blank_xface_list[lev]->setVal(one);
    blank_yface_list[lev]->setVal(one);
    blank_zface_list[lev]->setVal(one);

    auto const* xface_factory = eb[lev]->get_xface_factory();
    auto const* yface_factory = eb[lev]->get_yface_factory();
    auto const* zface_factory = eb[lev]->fetch_w_face_factory();

    if (xface_factory && yface_factory && zface_factory) {
        MultiFab::Subtract(*blank_xface_list[lev], xface_factory->getVolFrac(), 0, 0, 1, ngrow_blank);
        MultiFab::Subtract(*blank_yface_list[lev], yface_factory->getVolFrac(), 0, 0, 1, ngrow_blank);
        MultiFab::Subtract(*blank_zface_list[lev], zface_factory->getVolFrac(), 0, 0, 1, ngrow_blank);

        if (small_volfrac > zero) {
            for (MFIter mfi(*blank_xface_list[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& xbx = mfi.tilebox();
                auto const& blank_x_arr = blank_xface_list[lev]->array(mfi);
                ParallelFor(xbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (blank_x_arr(i,j,k) < small_volfrac) { blank_x_arr(i,j,k) = zero; }
                });
            }
            for (MFIter mfi(*blank_yface_list[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& ybx = mfi.tilebox();
                auto const& blank_y_arr = blank_yface_list[lev]->array(mfi);
                ParallelFor(ybx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (blank_y_arr(i,j,k) < small_volfrac) { blank_y_arr(i,j,k) = zero; }
                });
            }
            for (MFIter mfi(*blank_zface_list[lev], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& zbx = mfi.tilebox();
                auto const& blank_z_arr = blank_zface_list[lev]->array(mfi);
                ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                    if (blank_z_arr(i,j,k) < small_volfrac) { blank_z_arr(i,j,k) = zero; }
                });
            }
        }
    }

    blank_xface_list[lev]->FillBoundary(geom[lev].periodicity());
    blank_yface_list[lev]->FillBoundary(geom[lev].periodicity());
    blank_zface_list[lev]->FillBoundary(geom[lev].periodicity());
    }
#endif

    if (lev > 0 && solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing &&
        solveConfig.terrain_mode != TerrainKind::BodyForcing &&
        solveConfig.immersed_building_edge_cells > 0) {
        grow_edge_blanking(*blank_mf_list[lev],
                                       blank_xface_list[lev].get(),
                                       blank_yface_list[lev].get(),
                                       blank_zface_list[lev].get(),
                                       ba2d[lev], geom[lev], solveConfig.immersed_building_edge_cells);
    }
}

void
ATMSIM::refresh_terrain_fabs (int lev)
{
    if (SolverSettings::grid_kind == MeshType::GradedSpacing ||
        SolverSettings::grid_kind == MeshType::VaryingSpacing) {
        check_top_planar(lev, geom[lev], *z_phys_nd[lev]);
        build_jacobian(geom[lev],*z_phys_nd[lev],*jacobian_cc[lev]);
        build_face_areas(geom[lev],*z_phys_nd[lev],*ax[lev],*ay[lev],*az[lev]);
        build_cell_z(geom[lev],*z_phys_nd[lev],*z_phys_center[lev]);
        if (metrics_inherited(lev)) {
            make_metrics_inherited(lev);
        }
    } else {
        if (SolverSettings::terrain_mode == TerrainKind::EB) {
            const auto& ebfact = *eb[lev]->get_readonly_eb_factory();
            const MultiFab& volfrac = ebfact.getVolFrac();
            jacobian_cc[lev] = std::make_unique<MultiFab>(volfrac, amrex::make_alias, 0, volfrac.nComp());
        }
    }
    refresh_zsfc_node(lev);
}

bool
ATMSIM::metrics_inherited (int lev)
{
    if (lev >= max_level) { return false; }
    if (solveConfig.terrain_mode != TerrainKind::StaticConforming) { return false; }
    if (SolverSettings::grid_kind != MeshType::VaryingSpacing) { return false; }
    if (solveConfig.startup_mode == InitialSource::MESOInput ||
        solveConfig.startup_mode == InitialSource::PreprocFiles) { return false; }
    if (!prob->has_user_terrain()) { return false; }

    ParmParse pp("sim");
    int smooth_flag = 0;
    pp.query("smooth_flag", smooth_flag);
    if (smooth_flag != 0) { return false; }

    return true;
}

void
ATMSIM::make_metrics_inherited (int lev)
{
    AMREX_ALWAYS_ASSERT(lev < max_level);

    const BoxArray& ba            = jacobian_cc[lev]->boxArray();
    const DistributionMapping& dm = jacobian_cc[lev]->DistributionMap();
    const Real time               = t_new[lev];

    std::unique_ptr<MultiFab> heights_crse;
    const MultiFab* coarse_node_heights = z_phys_nd[lev].get();
    IntVect cum_ref_ratio(1);
    for (int l = lev+1; l <= max_level; ++l) {
        cum_ref_ratio *= refRatio(l-1);
        auto heights_fine = std::make_unique<MultiFab>(convert(amrex::refine(ba, cum_ref_ratio), IntVect(1)),
                                                   dm, 1, z_phys_nd[lev]->nGrowVect());
        assemble_node_heights(l, coarse_node_heights, *heights_fine, time);
        heights_fine->FillBoundary(geom[l].periodicity());
        heights_crse = std::move(heights_fine);
        coarse_node_heights = heights_crse.get();
    }

    const BoxArray ba_f = amrex::refine(ba, cum_ref_ratio);
    auto J_f  = std::make_unique<MultiFab>(ba_f, dm, 1, jacobian_cc[lev]->nGrowVect());
    auto xarea_f = std::make_unique<MultiFab>(convert(ba_f, IntVect(1,0,0)), dm, 1, ax[lev]->nGrowVect());
    auto yarea_f = std::make_unique<MultiFab>(convert(ba_f, IntVect(0,1,0)), dm, 1, ay[lev]->nGrowVect());
    MultiFab zarea_f(convert(ba_f, IntVect(0,0,1)), dm, 1, az[lev]->nGrowVect());
    build_jacobian(geom[max_level], *heights_crse, *J_f);
    build_face_areas(geom[max_level], *heights_crse, *xarea_f, *yarea_f, zarea_f);
    heights_crse.reset();

    for (int l = max_level; l > lev; --l) {
        const IntVect& rr = refRatio(l-1);
        cum_ref_ratio /= rr;
        std::unique_ptr<MultiFab> J_c, xarea_c, yarea_c;
        MultiFab* jacobian_dst  = jacobian_cc[lev].get();
        MultiFab* xarea_dst = ax[lev].get();
        MultiFab* yarea_dst = ay[lev].get();
        if (l-1 > lev) {
            const BoxArray ba_c = amrex::refine(ba, cum_ref_ratio);
            J_c  = std::make_unique<MultiFab>(ba_c, dm, 1, J_f->nGrowVect());
            xarea_c = std::make_unique<MultiFab>(convert(ba_c, IntVect(1,0,0)), dm, 1, xarea_f->nGrowVect());
            yarea_c = std::make_unique<MultiFab>(convert(ba_c, IntVect(0,1,0)), dm, 1, yarea_f->nGrowVect());
            jacobian_dst = J_c.get(); xarea_dst = xarea_c.get(); yarea_dst = yarea_c.get();
        }
        average_down      (*J_f , *jacobian_dst , 0, 1, rr);
        average_down_faces(*xarea_f, *xarea_dst, rr);
        average_down_faces(*yarea_f, *yarea_dst, rr);
        if (l-1 > lev) {
            J_f = std::move(J_c); xarea_f = std::move(xarea_c); yarea_f = std::move(yarea_c);
        }
    }

    jacobian_cc[lev]->FillBoundary(geom[lev].periodicity());
    ax[lev]->FillBoundary(geom[lev].periodicity());
    ay[lev]->FillBoundary(geom[lev].periodicity());
}

void
ATMSIM::refresh_zsfc_node (int lev)
{
    BoxArray boxes_2d_nodal(ba2d[lev]);
    boxes_2d_nodal.surroundingNodes(0); boxes_2d_nodal.surroundingNodes(1);
    const IntVect ng(z_phys_nd[lev]->nGrowVect()[0], z_phys_nd[lev]->nGrowVect()[1], 0);
    if (!z_surface_node[lev] || z_surface_node[lev]->boxArray() != boxes_2d_nodal ||
        z_surface_node[lev]->DistributionMap() != dmap[lev] || z_surface_node[lev]->nGrowVect() != ng) {
        z_surface_node[lev] = std::make_unique<MultiFab>(boxes_2d_nodal, dmap[lev], 1, ng);
    }
    if (lev > 0) {
        build_surface_z_nodes(geom[lev], *z_phys_nd[lev], *z_surface_node[lev], z_surface_node[lev-1].get(), ref_ratio[lev-1]);
    } else {
        build_surface_z_nodes(geom[lev], *z_phys_nd[lev], *z_surface_node[lev]);
    }
}

void
ATMSIM::initialize_integrator (int lev, MultiFab& init_state_mf, MultiFab& vel_stack_mf)
{
    const BoxArray& ba(init_state_mf.boxArray());
    const DistributionMapping& dm(init_state_mf.DistributionMap());

    int state_ncomp = init_state_mf.nComp();

    Vector<MultiFab> interp_state;
    interp_state.push_back(MultiFab(init_state_mf, make_alias, 0, state_ncomp));
    interp_state.push_back(MultiFab(convert(ba,IntVect(1,0,0)), dm, 1, vel_stack_mf.nGrow()));
    interp_state.push_back(MultiFab(convert(ba,IntVect(0,1,0)), dm, 1, vel_stack_mf.nGrow()));
    interp_state.push_back(MultiFab(convert(ba,IntVect(0,0,1)), dm, 1, vel_stack_mf.nGrow()));

    multirate_integrators[lev] = std::make_unique<MultirateSplitIntegrator<Vector<MultiFab> > >(interp_state);
    multirate_integrators[lev]->setInnerSteppingOff((solveConfig.stepping_scheme[lev] != IntegratorKind::Split_Implicit));
    multirate_integrators[lev]->setReducedCompr(solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving);
    multirate_integrators[lev]->setSteppingScheme(solveConfig.stepping_scheme[lev]);
    multirate_integrators[lev]->setConsCompCount(state_ncomp);
    multirate_integrators[lev]->setFirstStageSingleInnerStep(solveConfig.force_stage1_single_cycle);
}

void
ATMSIM::Construct_AtmSimFillPatchers (int lev)
{
    auto& fine_state_new = vars_next[lev];
    auto& coarser_vars_new = vars_next[lev-1];
    auto& ba_fine  = fine_state_new[Vars::cons].boxArray();
    auto& ba_parent  = coarser_vars_new[Vars::cons].boxArray();
    auto& fine_distmap  = fine_state_new[Vars::cons].DistributionMap();
    auto& coarse_distmap  = coarser_vars_new[Vars::cons].DistributionMap();

    int ncomp = vars_next[lev][Vars::cons].nComp();

    CellPatchers.emplace_back(ba_fine, fine_distmap, geom[lev]  ,
                       ba_parent, coarse_distmap, geom[lev-1],
                       -iface_fill_width, -iface_fill_set_width, ncomp, &cell_cons_interp);
    XFacePatchers.emplace_back(convert(ba_fine, IntVect(1,0,0)), fine_distmap, geom[lev]  ,
                       convert(ba_parent, IntVect(1,0,0)), coarse_distmap, geom[lev-1],
                       -iface_fill_width, -iface_fill_set_width, 1, &face_cons_linear_interp);
    YFacePatchers.emplace_back(convert(ba_fine, IntVect(0,1,0)), fine_distmap, geom[lev]  ,
                       convert(ba_parent, IntVect(0,1,0)), coarse_distmap, geom[lev-1],
                       -iface_fill_width, -iface_fill_set_width, 1, &face_cons_linear_interp);
    ZFacePatchers.emplace_back(convert(ba_fine, IntVect(0,0,1)), fine_distmap, geom[lev]  ,
                       convert(ba_parent, IntVect(0,0,1)), coarse_distmap, geom[lev-1],
                       -iface_fill_width, -iface_fill_set_width, 1, &face_cons_linear_interp);
}

void
ATMSIM::Define_AtmSimFillPatchers (int lev)
{
    auto& fine_state_new = vars_next[lev];
    auto& coarser_vars_new = vars_next[lev-1];
    auto& ba_fine  = fine_state_new[Vars::cons].boxArray();
    auto& ba_parent  = coarser_vars_new[Vars::cons].boxArray();
    auto& fine_distmap  = fine_state_new[Vars::cons].DistributionMap();
    auto& coarse_distmap  = coarser_vars_new[Vars::cons].DistributionMap();

    int ncomp = fine_state_new[Vars::cons].nComp();

    CellPatchers[lev-1].Define(ba_fine, fine_distmap, geom[lev]  ,
                        ba_parent, coarse_distmap, geom[lev-1],
                        -iface_fill_width, -iface_fill_set_width, ncomp, &cell_cons_interp);
    XFacePatchers[lev-1].Define(convert(ba_fine, IntVect(1,0,0)), fine_distmap, geom[lev]  ,
                        convert(ba_parent, IntVect(1,0,0)), coarse_distmap, geom[lev-1],
                        -iface_fill_width, -iface_fill_set_width, 1, &face_cons_linear_interp);
    YFacePatchers[lev-1].Define(convert(ba_fine, IntVect(0,1,0)), fine_distmap, geom[lev]  ,
                        convert(ba_parent, IntVect(0,1,0)), coarse_distmap, geom[lev-1],
                        -iface_fill_width, -iface_fill_set_width, 1, &face_cons_linear_interp);
    ZFacePatchers[lev-1].Define(convert(ba_fine, IntVect(0,0,1)), fine_distmap, geom[lev]  ,
                        convert(ba_parent, IntVect(0,0,1)), coarse_distmap, geom[lev-1],
                        -iface_fill_width, -iface_fill_set_width, 1, &face_cons_linear_interp);

    const bool is_feedback = (solveConfig.coupling_mode == FeedbackMode::Feedback);
    XFacePatchers[lev-1].SetIgnoreCoveredSlopes(is_feedback);
    YFacePatchers[lev-1].SetIgnoreCoveredSlopes(is_feedback);
    ZFacePatchers[lev-1].SetIgnoreCoveredSlopes(is_feedback);
}

void
ATMSIM::make_boundary_functors (int lev)
{
    if (SolverSettings::grid_kind == MeshType::VaryingSpacing) {
        AMREX_ALWAYS_ASSERT(z_phys_nd[lev] != nullptr);
    }

    bool l_use_meso_bcs = (solveConfig.use_file_driven_bcs && (lev == 0));

    bcfuncs_cons[lev] = std::make_unique<AtmSimBoundaryFiller_cons> (lev, geom[lev], domain_bc_records, domain_bc_records_d,
                                                               m_bc_fixed_vals, m_bc_gradient_vals,
                                                               solveConfig.terrain_mode, mapfac[lev],
                                                               z_phys_nd[lev], l_use_meso_bcs, th_bc_list[lev].data(),
                                                               m_theta_from_file);
    bcfuncs_u[lev]    = std::make_unique<AtmSimBoundaryFiller_u> (lev, geom[lev], domain_bc_records, domain_bc_records_d,
                                                            m_bc_fixed_vals, m_bc_gradient_vals,
                                                            solveConfig.terrain_mode, mapfac[lev],
                                                            z_phys_nd[lev], l_use_meso_bcs, xvel_bc_buf[lev].data());
    bcfuncs_v[lev]    = std::make_unique<AtmSimBoundaryFiller_v> (lev, geom[lev], domain_bc_records, domain_bc_records_d,
                                                            m_bc_fixed_vals, m_bc_gradient_vals,
                                                            solveConfig.terrain_mode, mapfac[lev],
                                                            z_phys_nd[lev], l_use_meso_bcs, yvel_bc_buf[lev].data());
    bcfuncs_w[lev]    = std::make_unique<AtmSimBoundaryFiller_w> (lev, geom[lev], domain_bc_records, domain_bc_records_d,
                                                            m_bc_fixed_vals, m_bc_gradient_vals,
                                                            solveConfig.terrain_mode, mapfac[lev], z_phys_nd[lev],
                                                            l_use_meso_bcs, zvel_bc_buf[lev].data());
    bcfuncs_cons[lev]->set_inlet_table(&m_inlet_profiles);
    bcfuncs_cons[lev]->set_ref_state((solveConfig.terrain_mode == TerrainKind::DeformingMesh)
                                      ? &reference_state_new[lev] : &background_state[lev]);
    {
        GpuArray<int,AMREX_SPACEDIM*2>  pseudo_incomp_inflow_mode{};
        GpuArray<Real,AMREX_SPACEDIM*2> face_inflow_theta{};
        if (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted) {
            for (OrientationIter oit; oit; ++oit) {
                const Orientation ori = oit();
                pseudo_incomp_inflow_mode[ori] = theta_inflow_face_index(ori);
                if (pseudo_incomp_inflow_mode[ori] == 0) { continue; }
                face_inflow_theta[ori] = m_bc_fixed_vals[BoundaryFieldIds::RhoPotTemp_bc_comp][ori];
                if (m_theta_from_file[ori] != 2 && !(face_inflow_theta[ori] > Real(0.0))) {
                    Abort("The inflow pottemp of a pseudo-incompressible face must be positive");
                }
            }
        }
        bcfuncs_cons[lev]->set_pressure_inflow_faces(pseudo_incomp_inflow_mode, face_inflow_theta);
    }
    bcfuncs_u[lev]->set_inlet_table(&m_inlet_profiles);
    bcfuncs_v[lev]->set_inlet_table(&m_inlet_profiles);
    const bool is_moving_grid = (solveConfig.terrain_mode == TerrainKind::DeformingMesh);
    auto build_base_bc = [&] (std::unique_ptr<MultiFab>& z_node_heights) {
        return std::make_unique<AtmSimBoundaryFiller_base> (lev, geom[lev], domain_bc_records, domain_bc_records_d, z_node_heights,
                                                      is_moving_grid,
                                                      (solveConfig.grid_kind != MeshType::UniformSpacing),
                                                      solveConfig.rdOverCp, solveConfig.gravity);
    };
    bcfuncs_base[lev] = build_base_bc(z_phys_nd[lev]);
    bcfuncs_base_new[lev] = (is_moving_grid) ? build_base_bc(z_node_new_mf[lev]) : nullptr;
}

void
ATMSIM::flag_iface_mismatch (int lev)
{
    const Real warn = solveConfig.immersed_coarse_fine_warn;
    if (lev < 1 || !(warn > zero) || !blank_mf_list[lev]) { return; }
    const auto [flagged_count, worst] = scan_cf_surface_offsets(*blank_mf_list[lev], grids[lev],
                                                          grids[lev-1], dmap[lev-1], geom[lev-1],
                                                          refRatio(lev-1), warn);
    if (flagged_count > 0) {
        amrex::Print() << "WARNING: immersed_somewhere forcing, level " << lev << ": " << flagged_count
                       << " coarse cells along the lateral coarse/fine faces hold fine cells whose solid "
                       << "fractions spread by " << warn << " or more (largest spread " << worst
                       << "); the levels describe the surface differently there, and the coarse/fine "
                       << "fill errors are largest there (sim.immersed_coarse_fine_warn, 0 turns this off)."
                       << std::endl;
    }
}
