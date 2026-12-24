#include <ATMSIM_STATE_LAW.H>
#include "AtmSim_Constants.H"
#include <ATMSIM.H>
#include <ATMSIM_HorizontalTiles.H>
#include <AtmSim_ProbCommon.H>
#include <AtmSim_ParFunctions.H>
#include <ATMSIM_Utils.H>

#include <AtmSim_Interpolation_1D.H>

using namespace amrex;

void
ATMSIM::setupHydrostaticState (int lev)
{

    MultiFab hydrostatic_density (background_state[lev], make_alias, ReferenceProfile::base_density_comp, 1);
    MultiFab hydrostatic_pressure (background_state[lev], make_alias, ReferenceProfile::pbase_comp, 1);
    MultiFab exner_base(background_state[lev], make_alias, ReferenceProfile::ref_exner_comp, 1);
    MultiFab th_hse_state(background_state[lev], make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab vap_hse_base(background_state[lev], make_alias, ReferenceProfile::base_vapor_comp, 1);

    bool all_boxes_at_bottom = true;
    Box domain(geom[lev].Domain());

    if (lev == 0) {
        BoxArray ba(background_state[lev].boxArray());
        for (int i = 0; i < ba.size(); i++) {
            if (ba[i].smallEnd(2) != domain.smallEnd(2)) {
                all_boxes_at_bottom = false;
            }
        }
    }
    else
    {
        resample_base_state_from_coarse(lev);
    }

    bool has_uniform_dz  = (solveConfig.grid_kind == MeshType::UniformSpacing);
    bool has_stretched_dz = (solveConfig.grid_kind == MeshType::GradedSpacing);

    auto fill_base_state =
        [this, lev, has_uniform_dz, has_stretched_dz]
        (MultiFab& dens, MultiFab& pres, MultiFab& pi, MultiFab& pottemp, MultiFab& qv,
         std::unique_ptr<MultiFab>& z_phys_nd_given, std::unique_ptr<MultiFab>& z_phys_cc_given)
    {
        if (solveConfig.startup_mode == InitialSource::MoistHydrostatic)
        {
            prob->atmsim_init_hydrostatic_moist_density(dens, z_phys_nd_given, geom[lev], level_heights_stag[lev],
                                          solveConfig.gravity);
        }
        else if (solveConfig.startup_mode == InitialSource::HomogeneousDensity)
        {
            prob->atmsim_init_hydrostatic_const_density(dens);
        }
        else if (solveConfig.startup_mode == InitialSource::Sounding_File &&
                 solveConfig.sounding_profile_type == ProfileKind::HomogeneousDensity)
        {
            dens.setVal(one);
        }
        else if (solveConfig.startup_mode == InitialSource::Uniform)
        {
            AMREX_ALWAYS_ASSERT(!solveConfig.apply_gravity || solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving);
            prob->atmsim_init_hydrostatic_const_density_theta(dens, pres, pi, pottemp, qv, solveConfig.rdOverCp);
        }
        else if (solveConfig.startup_mode == InitialSource::HomogeneousDensityLinearTheta)
        {
            AMREX_ALWAYS_ASSERT(!solveConfig.apply_gravity || solveConfig.compressibility_mode[lev] != CompressionMode::DensityEvolving);
            prob->atmsim_init_hydrostatic_const_density_linear_theta(dens, pres, pi, pottemp, qv,
                                                        solveConfig.rdOverCp, z_phys_cc_given);
        }
        else
        {
            prob->atmsim_init_hydrostatic_dry_density(dens, z_phys_nd_given, z_phys_cc_given, geom[lev],
                                        stretch_dz_host[lev], has_uniform_dz, has_stretched_dz,
                                        solveConfig.gravity);
        }

        if (solveConfig.startup_mode != InitialSource::Uniform &&
            solveConfig.startup_mode != InitialSource::HomogeneousDensityLinearTheta)
        {
            atmsim_enforce_hse(lev, dens, pres, pi, pottemp, qv, z_phys_cc_given);
        }
    };

    if (lev > 0) {

        const IntVect ngb = background_state[lev].nGrowVect();
        AMREX_ALWAYS_ASSERT(ngb[0] == ngb[1]);
        const IntVect base_ghost_vect(1, 1, ngb[2]);

        MultiFab grid_ref_mf;
        std::unique_ptr<MultiFab> z_node_g_mf, z_cc_grown_mf;
        make_base_state_padded(lev, background_state[lev], ngb[0], base_ghost_vect, grid_ref_mf, z_node_g_mf, z_cc_grown_mf);

        MultiFab r_g (grid_ref_mf, make_alias, ReferenceProfile::base_density_comp, 1);
        MultiFab p_g (grid_ref_mf, make_alias, ReferenceProfile::pbase_comp, 1);
        MultiFab exner_g(grid_ref_mf, make_alias, ReferenceProfile::ref_exner_comp, 1);
        MultiFab theta_g(grid_ref_mf, make_alias, ReferenceProfile::base_theta_comp, 1);
        MultiFab vapor_g(grid_ref_mf, make_alias, ReferenceProfile::base_vapor_comp, 1);

        fill_base_state(r_g, p_g, exner_g, theta_g, vapor_g, z_node_g_mf, z_cc_grown_mf);

        transfer_base_state_from_grown(lev, background_state[lev], grid_ref_mf);

        (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());

    } else if (all_boxes_at_bottom) {

        fill_base_state(hydrostatic_density, hydrostatic_pressure, exner_base, th_hse_state, vap_hse_base,
                              z_phys_nd[lev], z_phys_center[lev]);

        (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());

    } else {

        BoxArray regrid_boxes(domain);

        SplitBoxes2D(regrid_boxes, domain, ParallelDescriptor::NProcs());

        DistributionMapping regrid_distmap(regrid_boxes);

        MultiFab regrid_base_state(regrid_boxes, regrid_distmap, ReferenceProfile::num_comps, background_state[lev].nGrowVect());
        regrid_base_state.ParallelCopy(background_state[lev],0,0,background_state[lev].nComp(),
                                    background_state[lev].nGrowVect(),background_state[lev].nGrowVect());

        MultiFab regrid_density_hse (regrid_base_state, make_alias, ReferenceProfile::base_density_comp, 1);
        MultiFab regrid_pressure_hse (regrid_base_state, make_alias, ReferenceProfile::pbase_comp, 1);
        MultiFab regrid_exner_hse(regrid_base_state, make_alias, ReferenceProfile::ref_exner_comp, 1);
        MultiFab regrid_theta_hse(regrid_base_state, make_alias, ReferenceProfile::base_theta_comp, 1);
        MultiFab regrid_vapor_hse(regrid_base_state, make_alias, ReferenceProfile::base_vapor_comp, 1);

        std::unique_ptr<MultiFab> regrid_z_phys_cc;
        std::unique_ptr<MultiFab> regrid_z_phys_nd;
        if (solveConfig.grid_kind != MeshType::UniformSpacing ||
            solveConfig.startup_mode == InitialSource::HomogeneousDensityLinearTheta)
        {
            regrid_z_phys_cc = std::make_unique<MultiFab>(regrid_boxes,regrid_distmap,1,1);
            regrid_z_phys_cc->ParallelCopy(*z_phys_center[lev],0,0,1,1,1);
        }

        if (solveConfig.grid_kind != MeshType::UniformSpacing) {
            BoxArray regrid_boxes_nodal(regrid_boxes);
            regrid_boxes_nodal.surroundingNodes();
            regrid_z_phys_nd = std::make_unique<MultiFab>(regrid_boxes_nodal,regrid_distmap,1,1);
            regrid_z_phys_nd->ParallelCopy(*z_phys_nd[lev],0,0,1,1,1);
        }

        fill_base_state(regrid_density_hse, regrid_pressure_hse, regrid_exner_hse, regrid_theta_hse, regrid_vapor_hse,
                              regrid_z_phys_nd, regrid_z_phys_cc);

        AtmSimBoundaryFiller_base scratch_phys_bc_base(lev, geom[lev], domain_bc_records, domain_bc_records_d, regrid_z_phys_nd,
                                    (solveConfig.terrain_mode == TerrainKind::DeformingMesh),
                                    (solveConfig.grid_kind != MeshType::UniformSpacing),
                                    solveConfig.rdOverCp, solveConfig.gravity);
        scratch_phys_bc_base(regrid_base_state,0,regrid_base_state.nComp(),regrid_base_state.nGrowVect());

        background_state[lev].ParallelCopy(regrid_base_state,0,0,background_state[lev].nComp(),
                                     background_state[lev].nGrowVect(),background_state[lev].nGrowVect());
    }

    extend_hydrostatic_profile_vertical(lev, background_state[lev]);

    if (has_nest_base_state(lev)) {
        build_nested_reference_state(lev, background_state[lev]);
    }

    (*bcfuncs_base[lev])(background_state[lev],0,background_state[lev].nComp(),background_state[lev].nGrowVect());
}

void
ATMSIM::resample_base_state_from_coarse (int lev)
{
    AMREX_ALWAYS_ASSERT(lev > 0);

    int icomp = 0; int ncomp = ReferenceProfile::num_comps;

    background_state[lev-1].FillBoundary(geom[lev-1].periodicity());
    InterpFromCoarseLevel(background_state[lev], background_state[lev].nGrowVect(),
                          IntVect(0,0,0),
                          background_state[lev-1], icomp, icomp, ncomp,
                          geom[lev-1], geom[lev],
                          refRatio(lev-1), &cell_cons_interp,
                          domain_bc_records, BoundaryFieldIds::state_bc);

    (*bcfuncs_base[lev])(background_state[lev],icomp,ncomp,background_state[lev].nGrowVect());
}

void
ATMSIM::setupHydrostaticState ()
{
    for (int lev = 0; lev <= finest_level; lev++)
    {
        setupHydrostaticState(lev);
    }
}

void
ATMSIM::atmsim_enforce_hse (int lev,
                      MultiFab& dens, MultiFab& pres, MultiFab& pi, MultiFab& pottemp, MultiFab& qv,
                      std::unique_ptr<MultiFab>& z_cc_field)
{
    Real grav_accel = solveConfig.gravity;
    bool l_fitted_terrain = (solveConfig.grid_kind != MeshType::UniformSpacing);

    const auto geomdata = geom[lev].data();
    const Real dz = geomdata.CellSize(2);
    const Real z_domain_bottom = geomdata.ProbLo(2);

    const Vector<int> temp_zones = z_band_lower_bounds(dens.boxArray());

    for (const int band_k_lo : temp_zones)
    {
        if (band_k_lo != temp_zones[0]) {
            fill_sub_band_cells(dens, 0, 1, band_k_lo, IntVect(1,1,0), geom[lev]);
            fill_sub_band_cells(pres, 0, 1, band_k_lo, IntVect(1,1,0), geom[lev]);
        }

        for ( MFIter mfi(dens, TileXYOnly()); mfi.isValid(); ++mfi )
        {
            const Box& tbz = mfi.nodaltilebox(2);
            int klo = tbz.smallEnd(2);
            int khi = tbz.bigEnd(2);

            if (klo != band_k_lo) { continue; }

            Box b2d = tbz;
            b2d.grow(0,1);
            b2d.grow(1,1);
            b2d.setRange(2,0);

            Box domain_clip_box = convert(geom[lev].Domain(),tbz.ixType());
            b2d &= domain_clip_box;



            Array4<Real>  rho_fab_view = dens.array(mfi);
            Array4<Real> pres_arr = pres.array(mfi);
            Array4<Real>   exner_field_arr =   pi.array(mfi);
            Array4<Real>   th_view_arr = pottemp.array(mfi);
            Array4<Real> z_center_arr;
            if (l_fitted_terrain) {
               z_center_arr = z_cc_field->array(mfi);
            }

            const Real rdOverCp = solveConfig.rdOverCp;

            ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                if (klo == 0)
                {
                    Real hz, height_below;
                    if (l_fitted_terrain) {
                        hz       = z_center_arr(i,j,klo);
                        height_below = z_center_arr(i,j,klo-1);
                    } else {
                        hz       = z_domain_bottom + half_value*dz;
                        height_below = z_domain_bottom - half_value*dz;
                    }

                    pres_arr(i,j,klo) = p_0 - hz * rho_fab_view(i,j,klo) * grav_accel;
                      exner_field_arr(i,j,klo) = getExnerFromPressure(pres_arr(i,j,klo), rdOverCp);
                      th_view_arr(i,j,klo) = getRhoThetaFromPressure(pres_arr(i,j,klo)) / rho_fab_view(i,j,klo);

                    pres_arr(i,j,klo-1) = p_0 - height_below * rho_fab_view(i,j,klo) * grav_accel;
                      exner_field_arr(i,j,klo-1) = getExnerFromPressure(pres_arr(i,j,klo-1), rdOverCp);
                      th_view_arr(i,j,klo-1) = getRhoThetaFromPressure(pres_arr(i,j,klo-1)) / rho_fab_view(i,j,klo-1);

                } else {

                    Real local_height_step;
                    if (l_fitted_terrain) {
                        local_height_step = (z_center_arr(i,j,klo) - z_center_arr(i,j,klo-1));
                    } else {
                        local_height_step = dz;
                    }

                    Real face_density_avg = half_value*(rho_fab_view(i,j,klo) + rho_fab_view(i,j,klo-1));
                    pres_arr(i,j,klo) = pres_arr(i,j,klo-1) - local_height_step * face_density_avg * grav_accel;

                    exner_field_arr(i,j,klo  ) = getExnerFromPressure(pres_arr(i,j,klo  ), rdOverCp);
                    th_view_arr(i,j,klo  ) = getRhoThetaFromPressure(pres_arr(i,j,klo  )) / rho_fab_view(i,j,klo  );

                    exner_field_arr(i,j,klo-1) = getExnerFromPressure(pres_arr(i,j,klo-1), rdOverCp);
                    th_view_arr(i,j,klo-1) = getRhoThetaFromPressure(pres_arr(i,j,klo-1)) / rho_fab_view(i,j,klo-1);
                }

                Real face_density_avg;
                if (l_fitted_terrain) {
                    for (int k = klo+1; k <= khi; k++) {
                        Real local_height_step = (z_center_arr(i,j,k) - z_center_arr(i,j,k-1));
                        face_density_avg = half_value*(rho_fab_view(i,j,k) + rho_fab_view(i,j,k-1));
                        pres_arr(i,j,k) = pres_arr(i,j,k-1) - local_height_step * face_density_avg * grav_accel;
                        exner_field_arr(i,j,k) = getExnerFromPressure(pres_arr(i,j,k), rdOverCp);
                        th_view_arr(i,j,k) = getRhoThetaFromPressure(pres_arr(i,j,k)) / rho_fab_view(i,j,k);
                    }
                } else {
                    for (int k = klo+1; k <= khi; k++) {
                        face_density_avg = half_value*(rho_fab_view(i,j,k) + rho_fab_view(i,j,k-1));
                        pres_arr(i,j,k) = pres_arr(i,j,k-1) - dz * face_density_avg * grav_accel;
                        exner_field_arr(i,j,k) = getExnerFromPressure(pres_arr(i,j,k), rdOverCp);
                        th_view_arr(i,j,k) = getRhoThetaFromPressure(pres_arr(i,j,k)) / rho_fab_view(i,j,k);
                    }
                }
            });

        }
    }

     dens.FillBoundary(geom[lev].periodicity());
     pres.FillBoundary(geom[lev].periodicity());
       pi.FillBoundary(geom[lev].periodicity());
    pottemp.FillBoundary(geom[lev].periodicity());
       qv.FillBoundary(geom[lev].periodicity());
}
