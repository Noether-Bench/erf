#include "ATMSIM.H"
#include "ATMSIM_Utils.H"

using namespace amrex;

namespace {
Vector<Vector<int>>
join_periodic_regions (const Geometry& lev_geom, const Vector<BoxArray>& regions)
{
    const int num_regions = static_cast<int>(regions.size());
    Vector<int> parent(num_regions);
    for (int i = 0; i < num_regions; ++i) { parent[i] = i; }
    auto find = [&parent] (int i) {
        while (parent[i] != i) { i = parent[i] = parent[parent[i]]; }
        return i;
    };

    if (lev_geom.isAnyPeriodic()) {
        const Box& domain = lev_geom.Domain();
        Vector<IntVect> pshifts;
        for (int i = 0; i < num_regions; ++i) {
            for (int ib = 0; ib < static_cast<int>(regions[i].size()); ++ib) {
                const Box gbx = amrex::grow(regions[i][ib], 1);
                lev_geom.periodicShift(domain, gbx, pshifts);
                for (const auto& iv : pshifts) {
                    const Box sbx = amrex::shift(gbx, iv);
                    for (int j = 0; j < num_regions; ++j) {
                        if (find(j) != find(i) && regions[j].intersects(sbx)) {
                            parent[find(j)] = find(i);
                        }
                    }
                }
            }
        }
    }

    Vector<Vector<int>> groups;
    std::map<int,int> root_group_map;
    for (int i = 0; i < num_regions; ++i) {
        const int root = find(i);
        auto it = root_group_map.find(root);
        if (it == root_group_map.end()) {
            root_group_map[root] = static_cast<int>(groups.size());
            groups.push_back({i});
        } else {
            groups[it->second].push_back(i);
        }
    }
    return groups;
}
}

void
solve_multigrid    (int lev,
                    Vector<amrex::MultiFab>& rhs, Vector<MultiFab>& p,
                    Vector<amrex::Array<MultiFab,AMREX_SPACEDIM>>& fluxes,
                    const Geometry& geom,
                    const amrex::Vector<amrex::IntVect>& ref_ratio,
                    Array<std::string,2*AMREX_SPACEDIM> proj_face_bc_labels,
                    int mg_verbose, Real reltol, Real abstol);
template <typename T>
void
solve_with_embedded_mlmg (int lev,
                    Vector<amrex::MultiFab>& rhs, Vector<MultiFab>& p,
                    Vector<amrex::Array<MultiFab,AMREX_SPACEDIM>>& fluxes,
                    EBFArrayBoxFactory const& ebfact,
                    T const& embedded_face_factory_u,
                    T const& embedded_face_factory_v,
                    T const& embedded_face_factory_w,
                    const Geometry& geom,
                    const amrex::Vector<amrex::IntVect>& ref_ratio,
                    Array<std::string,2*AMREX_SPACEDIM> proj_face_bc_labels,
                    int mg_verbose, Real reltol, Real abstol,
                    const Array<MultiFab,AMREX_SPACEDIM>* beta);

bool ATMSIM::any_mapfac_not_unity (int lev) const
{
    int nonunity_found = 0;
    for (int i = 0; i < MapFactorField::num && nonunity_found == 0; ++i) {
        const MultiFab& mf = *mapfac[lev][i];
        if (mf.local_size() > 0 && (mf.min(0, 0, true) != one || mf.max(0, 0, true) != one)) {
            nonunity_found = 1;
        }
    }
    ParallelAllReduce::Max(nonunity_found, ParallelContext::CommunicatorSub());
    return nonunity_found != 0;
}

bool ATMSIM::requires_terrain_solver (int lev) const
{
    if (solveConfig.terrain_mode == TerrainKind::EB) { return false; }
    if (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted) { return true; }
    return (solveConfig.grid_kind == MeshType::VaryingSpacing) || any_mapfac_not_unity(lev);
}

void ATMSIM::enforce_initial_divergence_free (int lev, double time, double step_size)
{
    BL_PROFILE("ATMSIM::enforce_initial_divergence_free()");
    vars_next[lev][Vars::cons].FillBoundary(geom[lev].periodicity());

    const MultiFab* cell_vol_frac = nullptr;
    if (solveConfig.terrain_mode == TerrainKind::EB) {
        cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
    }

    ComposeMomentumComps(vars_next[lev][Vars::xvel], IntVect{0},
                       vars_next[lev][Vars::yvel], IntVect{0},
                       vars_next[lev][Vars::zvel], IntVect{0},
                       vars_next[lev][Vars::cons],
                       mom_x_new[lev], mom_y_new[lev], mom_z_new[lev],
                       Geom(lev).Domain(), domain_bc_records, cell_vol_frac);

    Vector<MultiFab> scratch_momentum;

    scratch_momentum.push_back(MultiFab(vars_next[lev][Vars::cons],make_alias,0,1));
    scratch_momentum.push_back(MultiFab(mom_x_new[lev],make_alias,0,1));
    scratch_momentum.push_back(MultiFab(mom_y_new[lev],make_alias,0,1));
    scratch_momentum.push_back(MultiFab(mom_z_new[lev],make_alias,0,1));

    if (lev > 0) {
        int levc = lev-1;

        const MultiFab* coarse_vol_frac = nullptr;
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            coarse_vol_frac = &((get_level_embedded_boundary(levc).get_readonly_eb_factory())->getVolFrac());
        }

        MultiFab& coarse_state_new = vars_next[levc][Vars::cons];
        MultiFab& coarse_xvel_new = vars_next[levc][Vars::xvel];
        MultiFab& coarse_yvel_new = vars_next[levc][Vars::yvel];
        MultiFab& coarse_zvel_new = vars_next[levc][Vars::zvel];

        ComposeMomentumComps(coarse_xvel_new, IntVect{0}, coarse_yvel_new, IntVect{0}, coarse_zvel_new, IntVect{0}, coarse_state_new,
                           mom_x_new[levc], mom_y_new[levc], mom_z_new[levc],
                           Geom(levc).Domain(), domain_bc_records, coarse_vol_frac);

        mom_x_new[levc].FillBoundary(geom[levc].periodicity());
        mom_y_new[levc].FillBoundary(geom[levc].periodicity());
        RegisterCoarseMomentumSeam(levc, mom_x_new[levc], mom_x_new[levc], mom_y_new[levc], mom_y_new[levc], {time, time+step_size});

        mom_z_new[levc].FillBoundary(geom[levc].periodicity());
        RegisterCoarseZMomentumSeam(levc, mom_z_new[levc], mom_z_new[levc], {time, time+step_size});
    }

    apply_momentum_projection(lev, time, step_size, scratch_momentum, false);

    VelocityFromMomentum(vars_next[lev][Vars::xvel],
                       vars_next[lev][Vars::yvel],
                       vars_next[lev][Vars::zvel],
                       vars_next[lev][Vars::cons],
                       mom_x_new[lev], mom_y_new[lev], mom_z_new[lev],
                       Geom(lev).Domain(), domain_bc_records, cell_vol_frac);
 }

void ATMSIM::setup_upwind_direction (int lev)
{
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        const BoxArray ba = convert(grids[lev], IntVect::TheDimensionVector(idim));
        for (auto* d : {&exner_upw_dir[lev][idim], &exner_upw_dir_stage[lev][idim]}) {
            if (!*d || (*d)->boxArray() != ba || (*d)->DistributionMap() != dmap[lev]) {
                *d = std::make_unique<MultiFab>(ba, dmap[lev], 1, 0);
                (*d)->setVal(zero);
            }
        }
    }
}

void ATMSIM::apply_momentum_projection (int lev, double proj_time, double proj_time_step, Vector<MultiFab>& momentum_mf,
                           bool enable_drag_projection)
{
    BL_PROFILE("ATMSIM::apply_momentum_projection()");
    Real step_size = static_cast<Real>(proj_time_step);
    if (side_bc_kind[0] == "Inflow" || side_bc_kind[3] == "Inflow") {
        (*bcfuncs_u[lev])(vars_next[lev][Vars::xvel],vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],
                        IntVect{1,0,0},t_new[lev],BoundaryFieldIds::x_vel_bc,false);
    }

    if (side_bc_kind[1] == "Inflow" || side_bc_kind[4] == "Inflow") {
        (*bcfuncs_v[lev])(vars_next[lev][Vars::yvel],vars_next[lev][Vars::xvel],vars_next[lev][Vars::yvel],
                          IntVect{0,1,0},t_new[lev],BoundaryFieldIds::y_vel_bc,false);
    }

    if (side_bc_kind[0] == "Inflow" || side_bc_kind[3] == "Inflow" ||
        side_bc_kind[1] == "Inflow" || side_bc_kind[4] == "Inflow") {

        const MultiFab* cell_vol_frac = nullptr;
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
        }

        ComposeMomentumComps(vars_next[lev][Vars::xvel], IntVect{0},
                           vars_next[lev][Vars::yvel], IntVect{0},
                           vars_next[lev][Vars::zvel], IntVect{0},
                           vars_next[lev][Vars::cons],
                           momentum_mf[InteriorVarIds::xmom],
                           momentum_mf[InteriorVarIds::ymom],
                           momentum_mf[InteriorVarIds::zmom],
                           Geom(lev).Domain(),
                           domain_bc_records, cell_vol_frac);
    }

    if (lev > 0) {
        const Box& domain = Geom(lev).Domain();
        Array<MultiFab,2> momentum_bc;
        Array<Array<bool,2>,2> inflow_face_flags;
        Array<bool,2> has_inflow;
        for (int dir = 0; dir < 2; ++dir) {
            inflow_face_flags[dir][0] = (side_bc_kind[dir  ] == "Inflow");
            inflow_face_flags[dir][1] = (side_bc_kind[dir+3] == "Inflow");
            has_inflow[dir] = (inflow_face_flags[dir][0] || inflow_face_flags[dir][1]);
            if (has_inflow[dir]) {
                const MultiFab& mom = momentum_mf[InteriorVarIds::xmom+dir];
                momentum_bc[dir].define(mom.boxArray(), mom.DistributionMap(), 1, 0);
                MultiFab::Copy(momentum_bc[dir], mom, 0, 0, 1, 0);
            }
        }

        set_cf_fill_flag(lev, true);
        FillSetHorizontalMomentaSeam(lev, proj_time, momentum_mf[InteriorVarIds::xmom], momentum_mf[InteriorVarIds::ymom]);
        FillSetZMomentumSeam(lev, proj_time, momentum_mf[InteriorVarIds::zmom]);
        set_cf_fill_flag(lev, false);

        for (int dir = 0; dir < 2; ++dir) {
            if (!has_inflow[dir]) { continue; }
            const Array<int,2> domain_face_planes = {domain.smallEnd(dir), domain.bigEnd(dir)+1};
            for (MFIter mfi(momentum_mf[InteriorVarIds::xmom+dir]); mfi.isValid(); ++mfi) {
                const Box& vbx = mfi.validbox();
                const Array4<Real>& momentum_arr = momentum_mf[InteriorVarIds::xmom+dir].array(mfi);
                const Array4<const Real>& boundary_data_arr = momentum_bc[dir].const_array(mfi);
                for (int side = 0; side < 2; ++side) {
                    const int face_plane = (side == 0) ? vbx.smallEnd(dir) : vbx.bigEnd(dir);
                    if (inflow_face_flags[dir][side] && face_plane == domain_face_planes[side]) {
                        ParallelFor(makeSlab(vbx,dir,domain_face_planes[side]), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                            momentum_arr(i,j,k) = boundary_data_arr(i,j,k);
                        });
                    }
                }
            }
        }
    }

    Vector<BoxArray>            scratch_boxarrays;   scratch_boxarrays.push_back(momentum_mf[Vars::cons].boxArray());
    Vector<DistributionMapping> scratch_dmaps;   scratch_dmaps.push_back(momentum_mf[Vars::cons].DistributionMap());
    Vector<Geometry>          scratch_geoms; scratch_geoms.push_back(geom[lev]);

    Box domain = geom[lev].Domain();

    MultiFab hydrostatic_density(background_state[lev], make_alias, ReferenceProfile::base_density_comp, 1);

    Vector<MultiFab> rhs;
    Vector<MultiFab> phi;

    if (solveConfig.terrain_mode == TerrainKind::EB)
    {
        rhs.resize(1); rhs[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 0, MFInfo(), EBFactory(lev));
        phi.resize(1); phi[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 1, MFInfo(), EBFactory(lev));
    } else {
        rhs.resize(1); rhs[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 0);
        phi.resize(1); phi[0].define(scratch_boxarrays[0], scratch_dmaps[0], 1, 1);
    }

    MultiFab rhs_level_alias(rhs[0], make_alias, 0, 1);
    MultiFab phi_level_alias(phi[0], make_alias, 0, 1);

    auto dx    = geom[lev].CellSizeArray();
    auto dxInv = geom[lev].InvCellSizeArray();

    const bool is_pseudo_incompressible = (solveConfig.compressibility_mode[lev] == CompressionMode::BasePressureWeighted);
    Array<MultiFab,AMREX_SPACEDIM> pi_face_coeff;
    if (!is_pseudo_incompressible && !solveConfig.density_pinned[lev]) {
        BuildProjectionFields(momentum_mf[Vars::cons], hydrostatic_density,
                             momentum_mf[InteriorVarIds::xmom],
                             momentum_mf[InteriorVarIds::ymom],
                             momentum_mf[InteriorVarIds::zmom],
                             Geom(lev).Domain(),
                             domain_bc_records);
    }

    if (solveConfig.grid_kind == MeshType::VaryingSpacing)
    {
        AMREX_ALWAYS_ASSERT(momentum_mf[InteriorVarIds::xmom].nGrowVect()[2] >= 1 &&
                            momentum_mf[InteriorVarIds::ymom].nGrowVect()[2] >= 1);
        MultiFab ghost_omega_mf;
        Vector<int> ghost_slab_box;
        if (lev > 0) {
            set_seam_zghost_projection(lev, proj_time, momentum_mf[InteriorVarIds::xmom], momentum_mf[InteriorVarIds::ymom],
                                     ghost_omega_mf, ghost_slab_box);
        }
        momentum_mf[InteriorVarIds::xmom].FillBoundary(IntVect(0,0,1), geom[lev].periodicity());
        momentum_mf[InteriorVarIds::ymom].FillBoundary(IntVect(0,0,1), geom[lev].periodicity());

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for ( MFIter mfi(rhs_level_alias,TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Array4<Real const>& ref_momentum_u_arr = momentum_mf[InteriorVarIds::xmom].const_array(mfi);
            const Array4<Real const>& ref_momentum_v_arr = momentum_mf[InteriorVarIds::ymom].const_array(mfi);
            const Array4<Real      >& ref_momentum_w_arr = momentum_mf[InteriorVarIds::zmom].array(mfi);

            const Array4<Real const>&     z_node_heights = z_phys_nd[lev]->const_array(mfi);
            const Array4<Real const>&     map_factor_u =  mapfac[lev][MapFactorField::u_x]->const_array(mfi);
            const Array4<Real const>&     mf_v =  mapfac[lev][MapFactorField::v_y]->const_array(mfi);

            Box tbz = mfi.nodaltilebox(2);
            ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (k == 0) {
                    ref_momentum_w_arr(i,j,k) = zero;
                } else {
                    Real base_rhow_val = ref_momentum_w_arr(i,j,k);
                    ref_momentum_w_arr(i,j,k) = ContravariantVelFromW(i,j,k,base_rhow_val,
                                                  ref_momentum_u_arr,ref_momentum_v_arr,
                                                  map_factor_u,mf_v,z_node_heights,dxInv);
                }
            });
        }

        if (lev > 0) {
            set_seam_zface_omega(lev, momentum_mf[InteriorVarIds::zmom], ghost_omega_mf, ghost_slab_box);
        }
    }

    if (is_pseudo_incompressible) {
        const IntVect base_grow_vect = background_state[lev].nGrowVect();
        MultiFab base_rhotheta(background_state[lev].boxArray(), background_state[lev].DistributionMap(), 1, base_grow_vect);
        MultiFab::Copy    (base_rhotheta, background_state[lev], ReferenceProfile::base_density_comp , 0, 1, base_grow_vect);
        MultiFab::Multiply(base_rhotheta, background_state[lev], ReferenceProfile::base_theta_comp, 0, 1, base_grow_vect);
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            ComputeFaceWeights(momentum_mf[Vars::cons], base_rhotheta,
                                  momentum_mf[InteriorVarIds::xmom], momentum_mf[InteriorVarIds::ymom], momentum_mf[InteriorVarIds::zmom],
                                  pi_face_coeff, Geom(lev).Domain(), domain_bc_records);
        } else {
            const IntVect ng_c = amrex::min(momentum_mf[Vars::cons].nGrowVect(), base_grow_vect);
            MultiFab pi_conserved(momentum_mf[Vars::cons].boxArray(), momentum_mf[Vars::cons].DistributionMap(),
                             RhoPotTemp_comp+1, ng_c);
            MultiFab::Copy(pi_conserved, momentum_mf[Vars::cons], ConsDensity_comp, ConsDensity_comp, 1, ng_c);
            MultiFab::Copy(pi_conserved, base_rhotheta, 0, RhoPotTemp_comp, 1, ng_c);
            if (lev > 0 && !disturbance_interp) {
                const IntVect coarse_base_ghosts = background_state[lev-1].nGrowVect();
                MultiFab coarse_base_rhotheta(background_state[lev-1].boxArray(), background_state[lev-1].DistributionMap(), 1, coarse_base_ghosts);
                MultiFab::Copy    (coarse_base_rhotheta, background_state[lev-1], ReferenceProfile::base_density_comp , 0, 1, coarse_base_ghosts);
                MultiFab::Multiply(coarse_base_rhotheta, background_state[lev-1], ReferenceProfile::base_theta_comp, 0, 1, coarse_base_ghosts);
                MultiFab fine_base_rhotheta(base_rhotheta.boxArray(), base_rhotheta.DistributionMap(), 1, ng_c);
                Vector<MultiFab*> cmf = {&coarse_base_rhotheta};
                Vector<MultiFab*> fmf = {&base_rhotheta};
                Vector<Real> ctime = {zero};
                Vector<Real> ftime = {zero};
                FillPatchTwoLevels(fine_base_rhotheta, ng_c, IntVect(0,0,0), zero,
                                   cmf, ctime, fmf, ftime, 0, 0, 1,
                                   geom[lev-1], geom[lev], refRatio(lev-1), &cell_cons_interp,
                                   domain_bc_records, BoundaryFieldIds::state_bc + RhoPotTemp_comp);
                const Box& dom = geom[lev].Domain();
                for (MFIter mfi(pi_conserved); mfi.isValid(); ++mfi) {
                    const Box gbx = mfi.growntilebox(ng_c);
                    const Array4<      Real>& pc = pi_conserved.array(mfi);
                    const Array4<const Real>& fq = fine_base_rhotheta.const_array(mfi);
                    ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        if (dom.contains(IntVect(AMREX_D_DECL(i,j,k)))) {
                            pc(i,j,k,RhoPotTemp_comp) = fq(i,j,k);
                        }
                    });
                }
            }
            (*bcfuncs_cons[lev])(pi_conserved, momentum_mf[InteriorVarIds::xmom], momentum_mf[InteriorVarIds::ymom],
                                 ConsDensity_comp, 2, ng_c, proj_time, BoundaryFieldIds::state_bc,
                                 true, (lev == 0));
            MultiFab base_rhotheta_bc(pi_conserved, amrex::make_alias, RhoPotTemp_comp, 1);

            const auto& adv = solveConfig.advectionSettings;
            ComputeAdvectiveFaceWeights(pi_conserved, base_rhotheta_bc,
                                           momentum_mf[InteriorVarIds::xmom], momentum_mf[InteriorVarIds::ymom], momentum_mf[InteriorVarIds::zmom],
                                           pi_face_coeff,
                                           adv.dynamics_horizontal_scheme, adv.dynamics_vertical_scheme,
                                           adv.dynamics_horizontal_upwind_fraction, adv.dynamics_vertical_upwind_fraction,
                                           geom[lev].periodicity());

            setup_upwind_direction(lev);
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                MultiFab& dir = *exner_upw_dir[lev][idim];
                const MultiFab& mom = momentum_mf[InteriorVarIds::xmom + idim];
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
                for (MFIter mfi(dir,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const Box& nbx = mfi.tilebox();
                    const Array4<      Real>& d = dir.array(mfi);
                    const Array4<const Real>& m = mom.const_array(mfi);
                    ParallelFor(nbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                        d(i,j,k) = (m(i,j,k) > zero) ? one : ((m(i,j,k) < zero) ? -one : zero);
                    });
                }
            }
        }
        MultiFab::Multiply(momentum_mf[InteriorVarIds::xmom], pi_face_coeff[0], 0, 0, 1, 0);
        MultiFab::Multiply(momentum_mf[InteriorVarIds::ymom], pi_face_coeff[1], 0, 0, 1, 0);
        MultiFab::Multiply(momentum_mf[InteriorVarIds::zmom], pi_face_coeff[2], 0, 0, 1, 0);
    }

    MultiFab pi_source;
    if (is_pseudo_incompressible && solveConfig.terrain_mode != TerrainKind::EB &&
        momentum_mf[Vars::cons].nComp() > RhoPotTemp_comp)
    {
        pi_source.define(grids[lev], dmap[lev], 1, 0);
        const Real drift_gain = solveConfig.pressure_drift_factor;
        const Real inv_dt  = (dt[lev] > 0.0) ? static_cast<Real>(1.0 / dt[lev]) : zero;
        const bool pi_src_usable  = exner_src[lev] && exner_src[lev]->boxArray() == grids[lev] &&
                             exner_src[lev]->DistributionMap() == dmap[lev];
#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(pi_source,TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            const Array4<      Real>& s_arr  = pi_source.array(mfi);
            const Array4<const Real>& surf_heat_arr  = momentum_mf[Vars::cons].const_array(mfi);
            const Array4<const Real>& base_view_arr  = background_state[lev].const_array(mfi);
            const Array4<const Real>& jacobian_arr = jacobian_cc[lev]->const_array(mfi);
            const Array4<const Real>  moisture_arr  = pi_src_usable ? exner_src[lev]->const_array(mfi) : Array4<const Real>{};
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (jacobian_arr(i,j,k) <= zero) { s_arr(i,j,k) = zero; return; }
                const Real rt0 = base_view_arr(i,j,k,ReferenceProfile::base_density_comp) * base_view_arr(i,j,k,ReferenceProfile::base_theta_comp);
                s_arr(i,j,k) = (pi_src_usable ? moisture_arr(i,j,k) : zero)
                             + drift_gain * (surf_heat_arr(i,j,k,RhoPotTemp_comp) - rt0) * inv_dt;
            });
        }
    }

    const bool implicit_drag_active = solveConfig.immersed_implicit_projection && enable_drag_projection;
    Array<MultiFab,AMREX_SPACEDIM> drag_sigma;
    if (implicit_drag_active) {
        make_immersed_projection_sigma(lev, step_size, drag_sigma);
        MultiFab::Multiply(momentum_mf[InteriorVarIds::xmom], drag_sigma[0], 0, 0, 1, 0);
        MultiFab::Multiply(momentum_mf[InteriorVarIds::ymom], drag_sigma[1], 0, 0, 1, 0);
        MultiFab::Multiply(momentum_mf[InteriorVarIds::zmom], drag_sigma[2], 0, 0, 1, 0);
    }

    Vector<Array<MultiFab,AMREX_SPACEDIM> > fluxes;
    fluxes.resize(1);
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (solveConfig.terrain_mode == TerrainKind::EB) {
            fluxes[0][idim].define(convert(scratch_boxarrays[0], IntVect::TheDimensionVector(idim)), scratch_dmaps[0], 1, 0, MFInfo(), EBFactory(lev));
        } else {
            fluxes[0][idim].define(convert(scratch_boxarrays[0], IntVect::TheDimensionVector(idim)), scratch_dmaps[0], 1, 0);
        }
        fluxes[0][idim].setVal(0.0);
    }

    phi_level_alias.setVal(0.0);


    std::map<int,int> index_map;

    BoxArray ba(grids[lev]);

    Vector<MultiFab> rhs_piece; rhs_piece.resize(1);
    Vector<MultiFab> phi_piece; phi_piece.resize(1);
    Vector<Array<MultiFab,AMREX_SPACEDIM>> fluxes_piece; fluxes_piece.resize(1);

    MultiFab xarea_sub, yarea_sub, zarea_sub, jacobian_det_sub, znd_sub_mf;
    MultiFab mapfac_mx_piece, mapfac_my_piece, mapfac_vx_piece, mapfac_uy_piece, sub_u_xface, sub_v_yface;

    Array<MultiFab,AMREX_SPACEDIM> piece_base_momentum;
    Array<MultiFab const*, AMREX_SPACEDIM> rho0_face_const;
    Array<MultiFab,AMREX_SPACEDIM> beta_piece;
    Array<MultiFab,AMREX_SPACEDIM> sigma_piece;

    const bool terrain_solver_active = requires_terrain_solver(lev) ||
                                    (solveConfig.immersed_drag_in_projection(lev) &&
                                     solveConfig.grid_kind == MeshType::GradedSpacing);
    const bool fixed_dz_terrain_solve = terrain_solver_active && (solveConfig.grid_kind != MeshType::VaryingSpacing);
    const bool areas_are_scaled = is_pseudo_incompressible || (implicit_drag_active && terrain_solver_active);

    Vector<BoxArray> regions;
    Vector<int> group_first_piece;
    Vector<int> region_crosses_period;
    for (const auto& group : join_periodic_regions(geom[lev], subdomains[lev])) {
        BoxList region_boxlist;
        for (int jsub : group) { region_boxlist.join(subdomains[lev][jsub].boxList()); }
        regions.push_back(BoxArray(std::move(region_boxlist)));
        group_first_piece.push_back(group[0]);
        region_crosses_period.push_back(group.size() > 1 ? 1 : 0);
    }

    bool will_solve_multigrid = false;
    if (solveConfig.grid_kind == MeshType::UniformSpacing && !terrain_solver_active) {
        will_solve_multigrid = true;
        if (fft_enabled) {
            amrex::Warning("You set fft_enabled=true but didn't build with USE_FFT = TRUE; defaulting to MLMG");
        }
    }

    bool drag_uses_multigrid = false;
    if (implicit_drag_active && solveConfig.grid_kind == MeshType::UniformSpacing && !terrain_solver_active) {
        drag_uses_multigrid = true;
    }

    for (int region_index = 0; region_index < regions.size(); ++region_index)
    {
        const BoxArray& region = regions[region_index];
        const bool wraps = (region_crosses_period[region_index] != 0);

        BoxList piece_boxlist;
        Vector<int> piece_dmap;

        for (int j = 0; j < ba.size(); j++)
        {
            if (region.intersects(ba[j]))
            {
                index_map[piece_boxlist.size()] = j;

                piece_boxlist.push_back(grids[lev][j]);
                piece_dmap.push_back(dmap[lev][j]);
            }
        }

        BoxArray piece_boxes(piece_boxlist);

        BoxList piece_boxlist_2d = piece_boxes.boxList();
        for (auto& b : piece_boxlist_2d) {
            b.setRange(2,0);
        }
        BoxArray piece_boxes_2d(std::move(piece_boxlist_2d));

        if (solveConfig.terrain_mode == TerrainKind::EB) {
            if (piece_boxes != ba) {
                amrex::Print() << "EB Solves with multiple regions is not yet supported" << std::endl;
            }
            rhs_piece[0].define(piece_boxes, DistributionMapping(piece_dmap), 1, rhs_level_alias.nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            phi_piece[0].define(piece_boxes, DistributionMapping(piece_dmap), 1, phi_level_alias.nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));

            mapfac_mx_piece.define(piece_boxes_2d, DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::m_x]->nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            mapfac_my_piece.define(piece_boxes_2d, DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::m_y]->nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            mapfac_vx_piece.define(convert(piece_boxes_2d, IntVect(0,1,0)), DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::v_x]->nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            mapfac_uy_piece.define(convert(piece_boxes_2d, IntVect(1,0,0)), DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::u_y]->nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
              jacobian_det_sub.define(piece_boxes, DistributionMapping(piece_dmap), 1, jacobian_cc[lev]->nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));

            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                fluxes_piece[0][idim].define(convert(piece_boxes, IntVect::TheDimensionVector(idim)), DistributionMapping(piece_dmap), 1,
                                                   IntVect::TheZeroVector(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            }
            piece_base_momentum[0].define(convert(piece_boxes, IntVect::TheDimensionVector(0)), DistributionMapping(piece_dmap), 1,
                                         momentum_mf[InteriorVarIds::xmom].nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            piece_base_momentum[1].define(convert(piece_boxes, IntVect::TheDimensionVector(1)), DistributionMapping(piece_dmap), 1,
                                         momentum_mf[InteriorVarIds::ymom].nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
            piece_base_momentum[2].define(convert(piece_boxes, IntVect::TheDimensionVector(2)), DistributionMapping(piece_dmap), 1,
                                         momentum_mf[InteriorVarIds::zmom].nGrowVect(), MFInfo{}.SetAlloc(false), EBFactory(lev));
        } else {
            rhs_piece[0].define(piece_boxes, DistributionMapping(piece_dmap), 1, rhs_level_alias.nGrowVect(), MFInfo{}.SetAlloc(false));
            phi_piece[0].define(piece_boxes, DistributionMapping(piece_dmap), 1, phi_level_alias.nGrowVect(), MFInfo{}.SetAlloc(false));

            mapfac_mx_piece.define(piece_boxes_2d, DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::m_x]->nGrowVect(), MFInfo{}.SetAlloc(false));
            mapfac_my_piece.define(piece_boxes_2d, DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::m_y]->nGrowVect(), MFInfo{}.SetAlloc(false));
            mapfac_vx_piece.define(convert(piece_boxes_2d, IntVect(0,1,0)), DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::v_x]->nGrowVect(), MFInfo{}.SetAlloc(false));
            mapfac_uy_piece.define(convert(piece_boxes_2d, IntVect(1,0,0)), DistributionMapping(piece_dmap), 1, mapfac[lev][MapFactorField::u_y]->nGrowVect(), MFInfo{}.SetAlloc(false));
              jacobian_det_sub.define(piece_boxes, DistributionMapping(piece_dmap), 1, jacobian_cc[lev]->nGrowVect(), MFInfo{}.SetAlloc(false));

            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                fluxes_piece[0][idim].define(convert(piece_boxes, IntVect::TheDimensionVector(idim)), DistributionMapping(piece_dmap), 1,
                                                   IntVect::TheZeroVector(), MFInfo{}.SetAlloc(false));
            }
            piece_base_momentum[0].define(convert(piece_boxes, IntVect::TheDimensionVector(0)), DistributionMapping(piece_dmap), 1,
                                         momentum_mf[InteriorVarIds::xmom].nGrowVect(), MFInfo{}.SetAlloc(false));
            piece_base_momentum[1].define(convert(piece_boxes, IntVect::TheDimensionVector(1)), DistributionMapping(piece_dmap), 1,
                                         momentum_mf[InteriorVarIds::ymom].nGrowVect(), MFInfo{}.SetAlloc(false));
            piece_base_momentum[2].define(convert(piece_boxes, IntVect::TheDimensionVector(2)), DistributionMapping(piece_dmap), 1,
                                         momentum_mf[InteriorVarIds::zmom].nGrowVect(), MFInfo{}.SetAlloc(false));
        }

        for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi)
        {
            int source_box_index = index_map[mfi.index()];
            rhs_piece[0].setFab(mfi, FArrayBox(rhs_level_alias[source_box_index], amrex::make_alias, 0, 1));
            phi_piece[0].setFab(mfi, FArrayBox(phi_level_alias[source_box_index], amrex::make_alias, 0, 1));

            mapfac_mx_piece.setFab(mfi, FArrayBox((*mapfac[lev][MapFactorField::m_x])[source_box_index], amrex::make_alias, 0, 1));
            mapfac_my_piece.setFab(mfi, FArrayBox((*mapfac[lev][MapFactorField::m_y])[source_box_index], amrex::make_alias, 0, 1));
            mapfac_vx_piece.setFab(mfi, FArrayBox((*mapfac[lev][MapFactorField::v_x])[source_box_index], amrex::make_alias, 0, 1));
            mapfac_uy_piece.setFab(mfi, FArrayBox((*mapfac[lev][MapFactorField::u_y])[source_box_index], amrex::make_alias, 0, 1));

            fluxes_piece[0][0].setFab(mfi,FArrayBox(fluxes[0][0][source_box_index], amrex::make_alias, 0, 1));
            fluxes_piece[0][1].setFab(mfi,FArrayBox(fluxes[0][1][source_box_index], amrex::make_alias, 0, 1));
            fluxes_piece[0][2].setFab(mfi,FArrayBox(fluxes[0][2][source_box_index], amrex::make_alias, 0, 1));

            piece_base_momentum[0].setFab(mfi,FArrayBox(momentum_mf[InteriorVarIds::xmom][source_box_index], amrex::make_alias, 0, 1));
            piece_base_momentum[1].setFab(mfi,FArrayBox(momentum_mf[InteriorVarIds::ymom][source_box_index], amrex::make_alias, 0, 1));
            piece_base_momentum[2].setFab(mfi,FArrayBox(momentum_mf[InteriorVarIds::zmom][source_box_index], amrex::make_alias, 0, 1));
        }

        rho0_face_const[0] = &piece_base_momentum[0];
        rho0_face_const[1] = &piece_base_momentum[1];
        rho0_face_const[2] = &piece_base_momentum[2];

        if (implicit_drag_active) {
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                sigma_piece[idim].define(convert(piece_boxes, IntVect::TheDimensionVector(idim)), DistributionMapping(piece_dmap), 1,
                                       IntVect::TheZeroVector(), MFInfo{}.SetAlloc(false));
            }
            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi) {
                int source_box_index = index_map[mfi.index()];
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    sigma_piece[idim].setFab(mfi, FArrayBox(drag_sigma[idim][source_box_index], amrex::make_alias, 0, 1));
                }
            }
        }

        if (is_pseudo_incompressible && terrain_solver_active) {
            for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                beta_piece[idim].define(convert(piece_boxes, IntVect::TheDimensionVector(idim)), DistributionMapping(piece_dmap), 1,
                                      IntVect::TheZeroVector(), MFInfo{}.SetAlloc(false));
            }
            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi) {
                int source_box_index = index_map[mfi.index()];
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    beta_piece[idim].setFab(mfi, FArrayBox(pi_face_coeff[idim][source_box_index], amrex::make_alias, 0, 1));
                }
            }
        }

        if (solveConfig.grid_kind != MeshType::UniformSpacing || terrain_solver_active) {
            xarea_sub.define(convert(piece_boxes,IntVect(1,0,0)), DistributionMapping(piece_dmap), 1,
                          ax[lev]->nGrowVect(), MFInfo{}.SetAlloc(areas_are_scaled));
            yarea_sub.define(convert(piece_boxes,IntVect(0,1,0)), DistributionMapping(piece_dmap), 1,
                          ay[lev]->nGrowVect(), MFInfo{}.SetAlloc(areas_are_scaled));
            zarea_sub.define(convert(piece_boxes,IntVect(0,0,1)), DistributionMapping(piece_dmap), 1,
                          az[lev]->nGrowVect(), MFInfo{}.SetAlloc(areas_are_scaled));
            znd_sub_mf.define(convert(piece_boxes,IntVect(1,1,1)), DistributionMapping(piece_dmap), 1,
                           z_phys_nd[lev]->nGrowVect(), MFInfo{}.SetAlloc(false));
            sub_u_xface.define(mapfac_uy_piece.boxArray(), mapfac_uy_piece.DistributionMap(), 1,
                            mapfac[lev][MapFactorField::u_x]->nGrowVect(), MFInfo{}.SetAlloc(false));
            sub_v_yface.define(mapfac_vx_piece.boxArray(), mapfac_vx_piece.DistributionMap(), 1,
                            mapfac[lev][MapFactorField::v_y]->nGrowVect(), MFInfo{}.SetAlloc(false));

            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi) {
                int source_box_index = index_map[mfi.index()];
                if (areas_are_scaled) {
                    xarea_sub[mfi].copy<RunOn::Device>((*ax[lev])[source_box_index]);
                    yarea_sub[mfi].copy<RunOn::Device>((*ay[lev])[source_box_index]);
                    zarea_sub[mfi].copy<RunOn::Device>((*az[lev])[source_box_index]);
                } else {
                    xarea_sub.setFab(mfi, FArrayBox((*ax[lev])[source_box_index], amrex::make_alias, 0, 1));
                    yarea_sub.setFab(mfi, FArrayBox((*ay[lev])[source_box_index], amrex::make_alias, 0, 1));
                    zarea_sub.setFab(mfi, FArrayBox((*az[lev])[source_box_index], amrex::make_alias, 0, 1));
                }
                znd_sub_mf.setFab(mfi, FArrayBox((*z_phys_nd[lev])[source_box_index], amrex::make_alias, 0, 1));
                jacobian_det_sub.setFab(mfi, FArrayBox((*jacobian_cc[lev])[source_box_index], amrex::make_alias, 0, 1));
                sub_u_xface.setFab(mfi, FArrayBox((*mapfac[lev][MapFactorField::u_x])[source_box_index], amrex::make_alias, 0, 1));
                sub_v_yface.setFab(mfi, FArrayBox((*mapfac[lev][MapFactorField::v_y])[source_box_index], amrex::make_alias, 0, 1));
            }
        }

        if (solveConfig.terrain_mode == TerrainKind::EB) {
            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi) {
                int source_box_index = index_map[mfi.index()];
                jacobian_det_sub.setFab(mfi, FArrayBox((*jacobian_cc[lev])[source_box_index], amrex::make_alias, 0, 1));
            }
        }


        evaluate_flux_divergence(lev, rhs_piece[0], rho0_face_const, mapfac_mx_piece, mapfac_my_piece, mapfac_vx_piece, mapfac_uy_piece,
                           xarea_sub, yarea_sub, jacobian_det_sub, scratch_geoms[0]);

        Real rhs_max_norm;

        rhs_max_norm = rhs_piece[0].norm0();

        if (mg_verbose > 0) {
            bool local = false;
            Real sum = densWeightedSumMF(lev,rhs_piece[0],0,jacobian_det_sub,mapfac_mx_piece,mapfac_my_piece,false,local);
            Print() << "Max/L2 norm of divergence before solve in subdomain " << region_index << " at level " << lev << " : " << rhs_max_norm << " " <<
                        rhs_piece[0].norm2() << " and volume-weighted sum " << sum << std::endl;
        }

        if (lev == 0 && solveConfig.use_file_driven_bcs)
        {
            AMREX_ALWAYS_ASSERT(solveConfig.grid_kind == MeshType::VaryingSpacing);

            Array<MultiFab*, AMREX_SPACEDIM> momentum_ptrs =
               {&momentum_mf[InteriorVarIds::xmom], &momentum_mf[InteriorVarIds::ymom], &momentum_mf[InteriorVarIds::zmom]};
            Array<MultiFab*, AMREX_SPACEDIM> face_areas = {ax[lev].get(), ay[lev].get(), az[lev].get()};
            for (MFIter mfi(rhs_level_alias); mfi.isValid(); ++mfi)
            {
                Box xbx = mfi.nodaltilebox(0);
                Box ybx = mfi.nodaltilebox(1);
                Box zbx = mfi.nodaltilebox(2);
                const Array4<Real      >& area_x_arr = ax[lev]->array(mfi);
                const Array4<Real      >& area_y_arr = ay[lev]->array(mfi);
                const Array4<Real      >& area_z_arr = az[lev]->array(mfi);
                const Array4<Real const>& mf_u_yface = mapfac[lev][MapFactorField::u_y]->const_array(mfi);
                const Array4<Real const>& mf_v_xface = mapfac[lev][MapFactorField::v_x]->const_array(mfi);
                const Array4<Real const>& mf_scale_x = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
                const Array4<Real const>& mf_scale_y = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
                ParallelFor(xbx,ybx,zbx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_x_arr(i,j,k) /= mf_u_yface(i,j,0);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_y_arr(i,j,k) /= mf_v_xface(i,j,0);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_z_arr(i,j,k) /= (mf_scale_x(i,j,0)*mf_scale_y(i,j,0));
                });
            }

            if (mg_verbose > 0) {
                Print() << "Calling balanceInOutFlux" << std::endl;
            }
            balanceInOutFlux(lev, momentum_ptrs, face_areas, geom[lev]);

            for (MFIter mfi(rhs_level_alias); mfi.isValid(); ++mfi)
            {
                Box xbx = mfi.nodaltilebox(0);
                Box ybx = mfi.nodaltilebox(1);
                Box zbx = mfi.nodaltilebox(2);
                const Array4<Real      >& area_x_arr = ax[lev]->array(mfi);
                const Array4<Real      >& area_y_arr = ay[lev]->array(mfi);
                const Array4<Real      >& area_z_arr = az[lev]->array(mfi);
                const Array4<Real const>& mf_u_yface = mapfac[lev][MapFactorField::u_y]->const_array(mfi);
                const Array4<Real const>& mf_v_xface = mapfac[lev][MapFactorField::v_x]->const_array(mfi);
                const Array4<Real const>& mf_scale_x = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
                const Array4<Real const>& mf_scale_y = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
                ParallelFor(xbx,ybx,zbx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_x_arr(i,j,k) *= mf_u_yface(i,j,0);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_y_arr(i,j,k) *= mf_v_xface(i,j,0);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_z_arr(i,j,k) *= (mf_scale_x(i,j,0)*mf_scale_y(i,j,0));
                });
            }

            evaluate_flux_divergence(lev, rhs_level_alias, rho0_face_const, *mapfac[lev][MapFactorField::m_x],
                               *mapfac[lev][MapFactorField::m_y], *mapfac[lev][MapFactorField::v_x],
                               *mapfac[lev][MapFactorField::u_y], *ax[lev], *ay[lev],
                               *jacobian_cc[lev], scratch_geoms[0]);

            rhs_max_norm = rhs_level_alias.norm0();

            if (mg_verbose > 0)
            {
                bool local = false;
                Real sum = densWeightedSumMF(lev,rhs_piece[0],0,jacobian_det_sub,mapfac_mx_piece,mapfac_my_piece,false,local);
                Print() << "Max/L2 norm of divergence before solve at level " << lev << " : " << rhs_max_norm << " " <<
                            rhs_level_alias.norm2() << " and volume-weighted sum " << sum << std::endl;
            }
        }

        if (pi_source.ok()) {
            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi) {
                const int source_box_index = index_map[mfi.index()];
                const Box& bx = mfi.validbox();
                const Array4<      Real>& rho_const_view = rhs_piece[0].array(mfi);
                const Array4<const Real>& s_arr = pi_source.const_array(source_box_index);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                    rho_const_view(i,j,k) -= s_arr(i,j,k);
                });
            }
        }

        bool is_singular = true;
        {
            const Box region_bounding_box(region.minimalBox());
            for (OrientationIter oit; oit; ++oit) {
                const Orientation ori = oit();
                const int dir = ori.coordDir();
                const bool reaches = ori.isLow() ? (region_bounding_box.smallEnd(dir) == domain.smallEnd(dir))
                                                 : (region_bounding_box.bigEnd(dir)   == domain.bigEnd(dir));
                const std::string& bc_type = side_bc_kind[ori];
                if (reaches && (bc_type == "Outflow" || bc_type == "Open") &&
                    (dir == 2 || !solveConfig.use_file_driven_bcs)) {
                    is_singular = false;
                }
            }
        }

        if (is_singular)
        {
            bool local = false;
            Real sum = densWeightedSumMF(lev,rhs_piece[0],0,jacobian_det_sub,mapfac_mx_piece,mapfac_my_piece,false,local);

            Real vol;
            if (terrain_solver_active) {
                MultiFab wgt(jacobian_det_sub.boxArray(), jacobian_det_sub.DistributionMap(), 1, 0);
                for (MFIter mfi(wgt); mfi.isValid(); ++mfi) {
                    const Array4<Real      >& w_comp_view  = wgt.array(mfi);
                    const Array4<Real const>& jacobian_arr = jacobian_det_sub.const_array(mfi);
                    const Array4<Real const>& map_x_scale_arr = mapfac_mx_piece.const_array(mfi);
                    const Array4<Real const>& map_y_scale_arr = mapfac_my_piece.const_array(mfi);
                    ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                    {
                        w_comp_view(i,j,k) = jacobian_arr(i,j,k) / (map_x_scale_arr(i,j,0) * map_y_scale_arr(i,j,0));
                    });
                }
                vol = wgt.sum();
            } else if (solveConfig.grid_kind == MeshType::UniformSpacing) {
                vol = rhs_piece[0].boxArray().numPts();
            } else {
                vol = jacobian_det_sub.sum();
            }

            sum /= (vol * dx[0] * dx[1] * dx[2]);

            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi)
            {
                rhs_piece[0][mfi.index()].template minus<RunOn::Device>(sum);
            }
            if (mg_verbose > 0) {
                amrex::Print() << " Subtracting " << sum << " from rhs in subdomain " << region_index << std::endl;

                sum = densWeightedSumMF(lev,rhs_piece[0],0,jacobian_det_sub,mapfac_mx_piece,mapfac_my_piece,false,local);
                Print() << "Sum after subtraction " << sum << " in subdomain " << region_index << std::endl;
            }

        }

        rhs_max_norm = rhs_piece[0].norm0();

        if (rhs_max_norm <= solveConfig.elliptic_abs_tol) continue;

        double start_step = ParallelDescriptor::second();

        if (mg_verbose > 0) {
            amrex::Print() << " Solving in subdomain " << region_index << " of " << regions.size() << " bins at level " << lev << std::endl;
        }

        if (terrain_solver_active) {
            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi)
            {
                const Array4<Real      >& rhs_arr = rhs_piece[0].array(mfi);
                const Array4<Real const>& map_x_scale_arr  = mapfac_mx_piece.const_array(mfi);
                const Array4<Real const>& map_y_scale_arr  = mapfac_my_piece.const_array(mfi);
                ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    rhs_arr(i,j,k) /= (map_x_scale_arr(i,j,0) * map_y_scale_arr(i,j,0));
                });
            }
            if (is_pseudo_incompressible) {
                MultiFab::Multiply(xarea_sub, beta_piece[0], 0, 0, 1, 0);
                MultiFab::Multiply(yarea_sub, beta_piece[1], 0, 0, 1, 0);
                MultiFab::Multiply(zarea_sub, beta_piece[2], 0, 0, 1, 0);
            }
            if (implicit_drag_active) {
                MultiFab::Multiply(xarea_sub, sigma_piece[0], 0, 0, 1, 0);
                MultiFab::Multiply(yarea_sub, sigma_piece[1], 0, 0, 1, 0);
                MultiFab::Multiply(zarea_sub, sigma_piece[2], 0, 0, 1, 0);
            }
            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi)
            {
                Box xbx = mfi.nodaltilebox(0);
                Box ybx = mfi.nodaltilebox(1);
                Box zbx = mfi.nodaltilebox(2);
                const Array4<Real      >& area_x_arr = xarea_sub.array(mfi);
                const Array4<Real      >& area_y_arr = yarea_sub.array(mfi);
                const Array4<Real      >& area_z_arr = zarea_sub.array(mfi);
                const Array4<Real const>& mapfac_ux = sub_u_xface.const_array(mfi);
                const Array4<Real const>& mf_u_yface = mapfac_uy_piece.const_array(mfi);
                const Array4<Real const>& mf_v_xface = mapfac_vx_piece.const_array(mfi);
                const Array4<Real const>& mapfac_vy = sub_v_yface.const_array(mfi);
                const Array4<Real const>& mf_scale_x = mapfac_mx_piece.const_array(mfi);
                const Array4<Real const>& mf_scale_y = mapfac_my_piece.const_array(mfi);
                ParallelFor(xbx,ybx,zbx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_x_arr(i,j,k) *= (mapfac_ux(i,j,0) / mf_u_yface(i,j,0));
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_y_arr(i,j,k) *= (mapfac_vy(i,j,0) / mf_v_xface(i,j,0));
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_z_arr(i,j,k) /= (mf_scale_x(i,j,0)*mf_scale_y(i,j,0));
                });
            }
        }

        if (solveConfig.terrain_mode != TerrainKind::EB) {

        Box region_bounding_box(region.minimalBox());
        bool region_is_rectangle = (region_bounding_box.numPts() == region.numPts());

        if (solveConfig.grid_kind == MeshType::UniformSpacing && !terrain_solver_active) {
            if (implicit_drag_active && (drag_uses_multigrid || wraps)) {
                solve_if_mlmg(lev, rhs_piece, phi_piece, fluxes_piece,
                                   {&sigma_piece[0], &sigma_piece[1], &sigma_piece[2]});
            } else if (implicit_drag_active) {
                solve_immersed_gmres(lev, region_bounding_box, rhs_piece[0], phi_piece[0], fluxes_piece[0],
                                    {&sigma_piece[0], &sigma_piece[1], &sigma_piece[2]});
            } else if (will_solve_multigrid || wraps) {
                solve_multigrid(lev, rhs_piece, phi_piece, fluxes_piece, geom[lev], ref_ratio, side_bc_kind,
                                mg_verbose, solveConfig.elliptic_rel_tol, solveConfig.elliptic_abs_tol);
            } else {
            }
        }
        else if (solveConfig.grid_kind == MeshType::GradedSpacing && !terrain_solver_active) {
            if (geom[lev].isPeriodic(2)) {
                amrex::Abort("The projection (sim.compressibility_mode or sim.enforce_initial_divergence_free) on a "
                             "stretched mesh (sim.grid_expansion_ratio, sim.initial_dz or "
                             "sim.terrain_z_levels) needs a non-periodic z direction");
            }
            if (!region_is_rectangle || wraps) {
                solve_flat_mlmg(lev, region_bounding_box, rhs_piece[0], phi_piece[0], fluxes_piece[0],
                                     xarea_sub, yarea_sub, zarea_sub, jacobian_det_sub, znd_sub_mf);
            } else {
                amrex::Abort("Rebuild with USE_FFT = TRUE so you can use the FFT solver");
            }
        }

        else if (terrain_solver_active) {
            if (fixed_dz_terrain_solve && (!region_is_rectangle || wraps)) {
                solve_flat_mlmg(lev, region_bounding_box, rhs_piece[0], phi_piece[0], fluxes_piece[0],
                                     xarea_sub, yarea_sub, zarea_sub, jacobian_det_sub, znd_sub_mf);
            } else if (wraps) {
                amrex::Abort("The projection on a terrain-fitted mesh: two refined regions of level " + std::to_string(lev) +
                             " meet across the periodic boundary, which is not supported; keep the refinement on one side of it");
            } else if (fixed_dz_terrain_solve || solveConfig.terrain_elliptic_method != TerrainEllipticMethod::krylov_fft) {
                if (!region_is_rectangle) {
                    amrex::Abort("sim.terrain_elliptic_method = mlmg or krylov_mlmg needs the boxes of each "
                                 "region of a level to make a rectangle");
                }
                solve_terrain_system(lev, region_bounding_box, rhs_piece[0], phi_piece[0], fluxes_piece[0],
                                        xarea_sub, yarea_sub, zarea_sub, jacobian_det_sub, znd_sub_mf,
                                        !fixed_dz_terrain_solve &&
                                        solveConfig.terrain_elliptic_method == TerrainEllipticMethod::krylov_mlmg);
            } else {
                amrex::Abort("Rebuild with USE_FFT = TRUE so you can use the FFT preconditioner for GMRES, "
                             "or set sim.terrain_elliptic_method = mlmg");
            }

            for (MFIter mfi(rhs_piece[0]); mfi.isValid(); ++mfi)
            {
                Box xbx = mfi.nodaltilebox(0);
                Box ybx = mfi.nodaltilebox(1);
                const Array4<Real      >& flux_x_arr = fluxes_piece[0][0].array(mfi);
                const Array4<Real      >& flux_y_arr = fluxes_piece[0][1].array(mfi);
                const Array4<Real const>& mapfac_ux = sub_u_xface.const_array(mfi);
                const Array4<Real const>& mapfac_vy = sub_v_yface.const_array(mfi);
                ParallelFor(xbx,ybx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    flux_x_arr(i,j,k) *= mapfac_ux(i,j,0);
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    flux_y_arr(i,j,k) *= mapfac_vy(i,j,0);
                });
            }

            for (MFIter mfi(rhs_piece[0]); !areas_are_scaled && mfi.isValid(); ++mfi)
            {
                Box xbx = mfi.nodaltilebox(0);
                Box ybx = mfi.nodaltilebox(1);
                Box zbx = mfi.nodaltilebox(2);
                const Array4<Real      >& area_x_arr = xarea_sub.array(mfi);
                const Array4<Real      >& area_y_arr = yarea_sub.array(mfi);
                const Array4<Real      >& area_z_arr = zarea_sub.array(mfi);
                const Array4<Real const>& mapfac_ux = sub_u_xface.const_array(mfi);
                const Array4<Real const>& mf_u_yface = mapfac_uy_piece.const_array(mfi);
                const Array4<Real const>& mf_v_xface = mapfac_vx_piece.const_array(mfi);
                const Array4<Real const>& mapfac_vy = sub_v_yface.const_array(mfi);
                const Array4<Real const>& mf_scale_x = mapfac_mx_piece.const_array(mfi);
                const Array4<Real const>& mf_scale_y = mapfac_my_piece.const_array(mfi);
                ParallelFor(xbx,ybx,zbx,
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_x_arr(i,j,k) *= (mf_u_yface(i,j,0) / mapfac_ux(i,j,0));
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_y_arr(i,j,k) *= (mf_v_xface(i,j,0) / mapfac_vy(i,j,0));
                },
                [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    area_z_arr(i,j,k) *= (mf_scale_x(i,j,0)*mf_scale_y(i,j,0));
                });
            }

        }

        double finish_step = ParallelDescriptor::second();
        if (mg_verbose > 0) {
            amrex::Print() << "Time in solve " << finish_step - start_step << std::endl;
        }

        }
    }

    if (solveConfig.terrain_mode == TerrainKind::EB) {
        double eb_solve_start_time = ParallelDescriptor::second();
        solve_with_embedded_mlmg(lev, rhs_piece, phi_piece, fluxes_piece,
                           *(get_level_embedded_boundary(lev).get_readonly_eb_factory()),
                           *(get_level_embedded_boundary(lev).get_xface_factory()),
                           *(get_level_embedded_boundary(lev).get_yface_factory()),
                           *(get_level_embedded_boundary(lev).fetch_w_face_factory()),
                           geom[lev], ref_ratio, side_bc_kind,
                           mg_verbose, solveConfig.elliptic_rel_tol, solveConfig.elliptic_abs_tol,
                           is_pseudo_incompressible ? &pi_face_coeff : nullptr);
        double eb_solve_end_time = ParallelDescriptor::second();
        if (mg_verbose > 0) {
            amrex::Print() << "Time in solve " << eb_solve_end_time - eb_solve_start_time << std::endl;
        }
    }

    MultiFab::Saxpy(pressure_grad[lev][PressureGradIds::gpx],-one/step_size,fluxes[0][0],0,0,1,0);
    MultiFab::Saxpy(pressure_grad[lev][PressureGradIds::gpy],-one/step_size,fluxes[0][1],0,0,1,0);
    MultiFab::Saxpy(pressure_grad[lev][PressureGradIds::gpz],-one/step_size,fluxes[0][2],0,0,1,0);

    auto weight_face_fluxes = [&] (const auto& face_factor)
    {
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            MultiFab::Multiply(fluxes[0][idim], face_factor[idim], 0, 0, 1, 0);
        }
    };
    if (implicit_drag_active) {
        weight_face_fluxes(drag_sigma);
    }
    if (is_pseudo_incompressible) {
        weight_face_fluxes(pi_face_coeff);
    }
    MultiFab::Add(momentum_mf[InteriorVarIds::xmom],fluxes[0][0],0,0,1,0);
    MultiFab::Add(momentum_mf[InteriorVarIds::ymom],fluxes[0][1],0,0,1,0);
    MultiFab::Add(momentum_mf[InteriorVarIds::zmom],fluxes[0][2],0,0,1,0);

    pressure_grad[lev][PressureGradIds::gpx].FillBoundary(scratch_geoms[0].periodicity());
    pressure_grad[lev][PressureGradIds::gpy].FillBoundary(scratch_geoms[0].periodicity());
    pressure_grad[lev][PressureGradIds::gpz].FillBoundary(scratch_geoms[0].periodicity());

    if (mg_verbose > 0)
    {
        rho0_face_const[0] = &momentum_mf[InteriorVarIds::xmom];
        rho0_face_const[1] = &momentum_mf[InteriorVarIds::ymom];
        rho0_face_const[2] = &momentum_mf[InteriorVarIds::zmom];

        evaluate_flux_divergence(lev, rhs_level_alias, rho0_face_const, *mapfac[lev][MapFactorField::m_x],
                           *mapfac[lev][MapFactorField::m_y], *mapfac[lev][MapFactorField::v_x],
                           *mapfac[lev][MapFactorField::u_y], *ax[lev], *ay[lev],
                           *jacobian_cc[lev], scratch_geoms[0]);

        bool local = false;
        Real sum = densWeightedSumMF(lev,rhs_level_alias,0,*jacobian_cc[lev],*mapfac[lev][MapFactorField::m_x],*mapfac[lev][MapFactorField::m_y],false,local);

        if (mg_verbose > 0) {
            Print() << "Max/L2 norm of divergence after  solve at level " << lev << " : " << rhs_level_alias.norm0() << " " <<
                        rhs_level_alias.norm2() << " and volume-weighted sum " << sum << std::endl;
        }


    }

    if (is_pseudo_incompressible) {
        MultiFab::Divide(momentum_mf[InteriorVarIds::xmom], pi_face_coeff[0], 0, 0, 1, 0);
        MultiFab::Divide(momentum_mf[InteriorVarIds::ymom], pi_face_coeff[1], 0, 0, 1, 0);
        MultiFab::Divide(momentum_mf[InteriorVarIds::zmom], pi_face_coeff[2], 0, 0, 1, 0);
    }

    if (solveConfig.grid_kind == MeshType::VaryingSpacing)
    {
        momentum_mf[InteriorVarIds::xmom].FillBoundary(IntVect(0,0,1), geom[lev].periodicity());
        momentum_mf[InteriorVarIds::ymom].FillBoundary(IntVect(0,0,1), geom[lev].periodicity());

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
        for (MFIter mfi(momentum_mf[Vars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
             Box tbz = mfi.nodaltilebox(2);
             const Array4<Real      >& ref_momentum_u_arr = momentum_mf[InteriorVarIds::xmom].array(mfi);
             const Array4<Real      >& ref_momentum_v_arr = momentum_mf[InteriorVarIds::ymom].array(mfi);
             const Array4<Real      >& ref_momentum_w_arr = momentum_mf[InteriorVarIds::zmom].array(mfi);
             const Array4<Real const>&      z_node_heights = z_phys_nd[lev]->const_array(mfi);
             const Array4<Real const>&      map_factor_u =  mapfac[lev][MapFactorField::u_x]->const_array(mfi);
             const Array4<Real const>&      mf_v =  mapfac[lev][MapFactorField::v_y]->const_array(mfi);
             ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                 Real omega = ref_momentum_w_arr(i,j,k);
                 ref_momentum_w_arr(i,j,k) = OmegaToWind(i,j,k,omega,
                                               ref_momentum_u_arr,ref_momentum_v_arr,
                                               map_factor_u,mf_v,z_node_heights,dxInv);
             });
        }
    }

    if (!is_pseudo_incompressible && !solveConfig.density_pinned[lev]) {
        BuildProjectionFields(hydrostatic_density, momentum_mf[Vars::cons],
                             momentum_mf[InteriorVarIds::xmom],
                             momentum_mf[InteriorVarIds::ymom],
                             momentum_mf[InteriorVarIds::zmom],
                             Geom(lev).Domain(),
                             domain_bc_records);
    }

    MultiFab::Saxpy(pp_incr[lev], one/step_size, phi_level_alias,0,0,1,1);
}
