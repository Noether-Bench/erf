

#include <ATMSIM.H>
#include <ATMSIM_Utils.H>

using namespace amrex;

void
average_down_faces_map_factor (const MultiFab& fine, MultiFab& crse, const IntVect& rr,
                           const Periodicity& coarse_domain_periodicity,
                           const MultiFab& mf_f, const MultiFab& mf_c,
                           const MultiFab* second_mf_f, const MultiFab* second_mf_c,
                           const MultiFab* area_fine, const MultiFab* area_coarse)
{
    const bool has_second_mf = (second_mf_f != nullptr);
    const bool has_face_area = (area_fine != nullptr);
    MultiFab wf(fine.boxArray(), fine.DistributionMap(), 1, 0);
    for (MFIter mfi(wf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto w_comp_view = wf.array(mfi);
        const auto field_view_arr = fine.const_array(mfi);
        const auto value_arr = mf_f.const_array(mfi);
        const auto aux_arr = (has_second_mf) ? second_mf_f->const_array(mfi) : Array4<const Real>{};
        const auto area_arr = (has_face_area) ? area_fine->const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real mf = (has_second_mf) ? value_arr(i,j,0) * aux_arr(i,j,0) : value_arr(i,j,0);
            const Real a  = (has_face_area) ? area_arr(i,j,k) : one;
            w_comp_view(i,j,k) = field_view_arr(i,j,k) * a / mf;
        });
    }

    const BoxArray cba = amrex::coarsen(fine.boxArray(), rr);
    const DistributionMapping& dm = fine.DistributionMap();
    MultiFab wc(cba, dm, 1, 0);
    amrex::average_down_faces(wf, wc, rr);

    BoxList bl2d = cba.boxList();
    bl2d.convert(IndexType(IntVect(cba.ixType()[0], cba.ixType()[1], 0)));
    for (auto& b : bl2d) {
        b.setRange(2, 0);
    }
    const BoxArray ba2d(std::move(bl2d));
    MultiFab fc(ba2d, dm, 1, 0);
    fc.ParallelCopy(mf_c, 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
    MultiFab gc;
    if (has_second_mf) {
        gc.define(ba2d, dm, 1, 0);
        gc.ParallelCopy(*second_mf_c, 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
    }
    MultiFab ac;
    if (has_face_area) {
        ac.define(cba, dm, 1, 0);
        ac.ParallelCopy(*area_coarse, 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
    }

    for (MFIter mfi(wc, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box bx = mfi.tilebox();
        const auto w_comp_view = wc.array(mfi);
        const auto value_arr = fc.const_array(mfi);
        const auto aux_arr = (has_second_mf) ? gc.const_array(mfi) : Array4<const Real>{};
        const auto area_arr = (has_face_area) ? ac.const_array(mfi) : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real mf = (has_second_mf) ? value_arr(i,j,0) * aux_arr(i,j,0) : value_arr(i,j,0);
            const Real a  = (has_face_area) ? area_arr(i,j,k) : one;
            w_comp_view(i,j,k) *= mf / a;
        });
    }
    crse.ParallelCopy(wc, 0, 0, 1, IntVect(0), IntVect(0), coarse_domain_periodicity);
}

void
ATMSIM::AverageDown ()
{
    AMREX_ALWAYS_ASSERT(solveConfig.coupling_mode == FeedbackMode::Feedback);

    int src_comp, num_comp;
    for (int lev = finest_level-1; lev >= 0; --lev)
    {
        src_comp = (solveConfig.compressibility_mode[lev] == CompressionMode::BaseDensityWeighted) ? 1 : 0;
        num_comp = vars_next[0][Vars::cons].nComp() - src_comp;
        AverageDownTo(lev,src_comp,num_comp);
    }
}

void
ATMSIM::AverageDownTo (int crse_lev, int scomp, int ncomp, bool include_momenta_in_average)
{
    if (include_momenta_in_average) {
        if (solveConfig.compressibility_mode[crse_lev] == CompressionMode::BaseDensityWeighted) {
            AMREX_ALWAYS_ASSERT(scomp == 1);
        } else {
            AMREX_ALWAYS_ASSERT(scomp == 0);
        }
        AMREX_ALWAYS_ASSERT(ncomp == vars_next[crse_lev][Vars::cons].nComp() - scomp);
    } else {
        AMREX_ALWAYS_ASSERT(scomp >= 0);
        AMREX_ALWAYS_ASSERT(ncomp > 0);
        AMREX_ALWAYS_ASSERT(scomp + ncomp <= vars_next[crse_lev][Vars::cons].nComp());
    }
    AMREX_ALWAYS_ASSERT(solveConfig.coupling_mode == FeedbackMode::Feedback);

    const bool use_fluid_mass_average = (solveConfig.immersed_average_down == "fluid_mass") &&
                               (solveConfig.terrain_mode   == TerrainKind::BodyForcing ||
                                solveConfig.buildings_repr_type == BuildingTreatment::BodyForcing);

    const bool disturbance_form = disturbance_avgdown && !use_fluid_mass_average &&
                                (SolverSettings::terrain_mode != TerrainKind::EB);

    for (int lev = crse_lev; lev <= crse_lev+1 && !use_fluid_mass_average && !disturbance_form; lev++) {
      for (MFIter mfi(vars_next[lev][Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real>   cell_state_arr = vars_next[lev][Vars::cons].array(mfi);
        const Array4<const Real> mapfac_x_arr = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mapfac_y_arr = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
            const Array4<const Real>   jac_arr = jacobian_cc[lev]->const_array(mfi);
            ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                cell_state_arr(i,j,k,scomp+n) *= jac_arr(i,j,k) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
            });
        } else {
            ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                cell_state_arr(i,j,k,scomp+n) /= (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
            });
        }
      }
    }

    int fine_lev = crse_lev+1;

    if (use_fluid_mass_average) {
        const MultiFab& fine_cons = vars_next[fine_lev][Vars::cons];
        MultiFab vol_fine(fine_cons.boxArray(), fine_cons.DistributionMap(), 1, 0);
        for (MFIter mfi(vol_fine, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            const Box& bx = mfi.tilebox();
            const Array4<      Real> volume_arr = vol_fine.array(mfi);
            const Array4<const Real> mapfac_x_arr = mapfac[fine_lev][MapFactorField::m_x]->const_array(mfi);
            const Array4<const Real> mapfac_y_arr = mapfac[fine_lev][MapFactorField::m_y]->const_array(mfi);
            if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
                const Array4<const Real> jac_arr = jacobian_cc[fine_lev]->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    volume_arr(i,j,k) = jac_arr(i,j,k) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                });
            } else {
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    volume_arr(i,j,k) = Real(1.0) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                });
            }
        }
        immersed_average_down(fine_cons, vars_next[crse_lev][Vars::cons],
                        *blank_mf_list[fine_lev], *blank_mf_list[crse_lev], vol_fine,
                        scomp, ncomp, refRatio(crse_lev));
    } else if (disturbance_form) {
        CoarsenPerturbedCons(crse_lev, scomp, ncomp);
    } else if (SolverSettings::terrain_mode != TerrainKind::EB) {
        const bool rescale_by_density = solveConfig.compressibility_mode[crse_lev] == CompressionMode::BaseDensityWeighted && (scomp > ConsDensity_comp);

        const bool rescale_by_volume = !rescale_by_density && uses_volume_weighted_avg(crse_lev);
        MultiFab volume_factor;
        if (rescale_by_volume) {
            MultiFab vol[2];
            for (int l = 0; l < 2; ++l) {
                const int lev = crse_lev + l;
                const MultiFab& cons = vars_next[lev][Vars::cons];
                vol[l].define(cons.boxArray(), cons.DistributionMap(), 1, 0);
                for (MFIter mfi(vol[l], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.tilebox();
                    const Array4<      Real> v_comp_view   = vol[l].array(mfi);
                    const Array4<const Real> mapfac_x_arr = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
                    const Array4<const Real> mapfac_y_arr = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
                    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
                        const Array4<const Real> jac_arr = jacobian_cc[lev]->const_array(mfi);
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                        {
                            v_comp_view(i,j,k) = jac_arr(i,j,k) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                        });
                    } else {
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                        {
                            v_comp_view(i,j,k) = one / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                        });
                    }
                }
            }

            volume_factor.define(vol[0].boxArray(), vol[0].DistributionMap(), 1, 0);
            MultiFab::Copy(volume_factor, vol[0], 0, 0, 1, 0);
            average_down(vol[1], vol[0], 0, 1, refRatio(crse_lev));
            MultiFab::Divide(volume_factor, vol[0], 0, 0, 1, 0);
        }

        MultiFab w_density_factor;
        if (rescale_by_density) {
            MultiFab rho_zface_store[2];
            for (int l = 0; l < 2; ++l) {
                const int lev = crse_lev + l;
                const MultiFab& cons = vars_next[lev][Vars::cons];
                rho_zface_store[l].define(cons.boxArray(), cons.DistributionMap(), 1, 0);
                for (MFIter mfi(rho_zface_store[l], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                    const Box& bx = mfi.tilebox();
                    const Array4<      Real> w_density_arr   = rho_zface_store[l].array(mfi);
                    const Array4<const Real> cell_state_arr = cons.const_array(mfi);
                    const Array4<const Real> mapfac_x_arr  = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
                    const Array4<const Real> mapfac_y_arr  = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
                    if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
                        const Array4<const Real> jac_arr = jacobian_cc[lev]->const_array(mfi);
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                        {
                            w_density_arr(i,j,k) = cell_state_arr(i,j,k,ConsDensity_comp) * jac_arr(i,j,k)
                                          / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                        });
                    } else {
                        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                        {
                            w_density_arr(i,j,k) = cell_state_arr(i,j,k,ConsDensity_comp) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
                        });
                    }
                }
            }

            w_density_factor.define(rho_zface_store[0].boxArray(), rho_zface_store[0].DistributionMap(), 1, 0);
            MultiFab::Copy(w_density_factor, rho_zface_store[0], 0, 0, 1, 0);
            average_down(rho_zface_store[1], rho_zface_store[0], 0, 1, refRatio(crse_lev));
            MultiFab::Divide(w_density_factor, rho_zface_store[0], 0, 0, 1, 0);
        }

        average_down(vars_next[crse_lev+1][Vars::cons],vars_next[crse_lev  ][Vars::cons],
                    scomp, ncomp, refRatio(crse_lev));

        if (rescale_by_density) {
            for (int n = 0; n < ncomp; ++n) {
                MultiFab::Multiply(vars_next[crse_lev][Vars::cons], w_density_factor, 0, scomp+n, 1, 0);
            }
        }
        if (rescale_by_volume) {
            for (int n = 0; n < ncomp; ++n) {
                MultiFab::Multiply(vars_next[crse_lev][Vars::cons], volume_factor, 0, scomp+n, 1, 0);
            }
        }
    } else {
        constexpr Real zone_volume = one;
        const BoxArray& ba = vars_next[fine_lev][InteriorVarIds::cons].boxArray();
        const DistributionMapping& dm = vars_next[fine_lev][InteriorVarIds::cons].DistributionMap();
        MultiFab vol_fine(ba, dm, 1, 0);
        vol_fine.setVal(zone_volume);
        EB_average_down(vars_next[fine_lev][Vars::cons],vars_next[crse_lev][Vars::cons],
                    vol_fine, *jacobian_cc[fine_lev],
                    scomp, ncomp, refRatio(crse_lev));
    }

    vars_next[crse_lev][Vars::cons].FillBoundary(geom[crse_lev].periodicity());

    for (int lev = crse_lev; lev <= crse_lev+1 && !use_fluid_mass_average && !disturbance_form; lev++) {
      for (MFIter mfi(vars_next[lev][Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real> cell_state_arr = vars_next[lev][Vars::cons].array(mfi);
        const Array4<const Real> mapfac_x_arr = mapfac[lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mapfac_y_arr = mapfac[lev][MapFactorField::m_y]->const_array(mfi);
        if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
            const Array4<const Real> jac_arr = jacobian_cc[lev]->const_array(mfi);
            ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                cell_state_arr(i,j,k,scomp+n) *= (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0)) / jac_arr(i,j,k);
            });
        } else {
            ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
            {
                cell_state_arr(i,j,k,scomp+n) *= (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
            });
        }
      }
    }

    if (SolverSettings::terrain_mode == TerrainKind::EB) {
        for (int lev = crse_lev; lev <= crse_lev+1; lev++) {
            for (MFIter mfi(vars_next[lev][Vars::cons], TilingIfNotGPU()); mfi.isValid(); ++mfi) {
                const Box& bx = mfi.tilebox();
                const Array4<      Real> q_cell_next = vars_next[lev][Vars::cons].array(mfi);
                const Array4<const Real> q_cell_prev = vars_prev[lev][Vars::cons].array(mfi);
                const Array4<const Real> jac_arr = jacobian_cc[lev]->const_array(mfi);
                ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                {
                    if (jac_arr(i,j,k) == zero) {
                        q_cell_next(i,j,k,scomp+n) = q_cell_prev(i,j,k,scomp+n);
                    }
                });
            }
        }
    }

    if (!include_momenta_in_average) return;

    for (int lev = crse_lev; lev <= crse_lev+1; lev++)
    {
        vars_next[lev][Vars::cons].FillBoundary(geom[lev].periodicity());

        const MultiFab* cell_vol_frac = nullptr;
        if (SolverSettings::terrain_mode == TerrainKind::EB) {
            cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
        }

        ComposeMomentumComps(vars_next[lev][Vars::xvel], IntVect(0,0,0),
                        vars_next[lev][Vars::yvel], IntVect(0,0,0),
                        vars_next[lev][Vars::zvel], IntVect(0,0,0),
                        vars_next[lev][Vars::cons],
                            mom_x_new[lev],
                            mom_y_new[lev],
                            mom_z_new[lev],
                        Geom(lev).Domain(),
                        domain_bc_records,
                        cell_vol_frac, iface_side_arrays(lev, vars_next[lev][Vars::cons]));
    }

    if (SolverSettings::terrain_mode != TerrainKind::EB) {
        if (SolverSettings::grid_kind == MeshType::VaryingSpacing || seam_interp_mass_flux(crse_lev+1)) {
            restrict_mass_flux_to_coarse(crse_lev);
        } else if (any_mapfac_not_unity(crse_lev+1)) {
            const int fl = crse_lev+1;
            const IntVect rr = refRatio(crse_lev);
            const Periodicity coarse_domain_periodicity = geom[crse_lev].periodicity();
            average_down_faces_map_factor(mom_x_new[fl], mom_x_new[crse_lev], rr, coarse_domain_periodicity,
                                      *mapfac[fl][MapFactorField::u_y], *mapfac[crse_lev][MapFactorField::u_y],
                                      nullptr, nullptr, ax[fl].get(), ax[crse_lev].get());
            average_down_faces_map_factor(mom_y_new[fl], mom_y_new[crse_lev], rr, coarse_domain_periodicity,
                                      *mapfac[fl][MapFactorField::v_x], *mapfac[crse_lev][MapFactorField::v_x],
                                      nullptr, nullptr, ay[fl].get(), ay[crse_lev].get());
            average_down_faces_map_factor(mom_z_new[fl], mom_z_new[crse_lev], rr, coarse_domain_periodicity,
                                      *mapfac[fl][MapFactorField::m_x], *mapfac[crse_lev][MapFactorField::m_x],
                                      mapfac[fl][MapFactorField::m_y].get(), mapfac[crse_lev][MapFactorField::m_y].get(),
                                      nullptr, nullptr);
        } else {
            average_down_faces(mom_x_new[crse_lev+1], mom_x_new[crse_lev], refRatio(crse_lev), geom[crse_lev]);
            average_down_faces(mom_y_new[crse_lev+1], mom_y_new[crse_lev], refRatio(crse_lev), geom[crse_lev]);
            average_down_faces(mom_z_new[crse_lev+1], mom_z_new[crse_lev], refRatio(crse_lev), geom[crse_lev]);
        }
    } else {
        EB_average_down_faces({&mom_x_new[crse_lev+1], &mom_y_new[crse_lev+1], &mom_z_new[crse_lev+1]},
                            {&mom_x_new[crse_lev], &mom_y_new[crse_lev], &mom_z_new[crse_lev]},
                            refRatio(crse_lev), 0);
    }

    for (int lev = crse_lev; lev <= crse_lev+1; lev++) {

        const MultiFab* cell_vol_frac = nullptr;
        if (SolverSettings::terrain_mode == TerrainKind::EB) {
            cell_vol_frac = &((get_level_embedded_boundary(lev).get_readonly_eb_factory())->getVolFrac());
        }

        VelocityFromMomentum(vars_next[lev][Vars::xvel],
                        vars_next[lev][Vars::yvel],
                        vars_next[lev][Vars::zvel],
                        vars_next[lev][Vars::cons],
                            mom_x_new[lev],
                            mom_y_new[lev],
                            mom_z_new[lev],
                        Geom(lev).Domain(),
                        domain_bc_records,
                        cell_vol_frac, iface_side_arrays(lev, vars_next[lev][Vars::cons]));
    }
}

void
ATMSIM::CoarsenPerturbedCons (int crse_lev, int scomp, int ncomp)
{
    const int fine_lev = crse_lev + 1;
    const IntVect rr = refRatio(crse_lev);
    const int rx = rr[0];
    const int ry = rr[1];
    const int rz = rr[2];
    const Real n_fine = Real(rx*ry*rz);

    const MultiFab& fine_cons = vars_next[fine_lev][Vars::cons];
          MultiFab& coarse_cons = vars_next[crse_lev][Vars::cons];

    const bool basedensityweighted = (solveConfig.compressibility_mode[crse_lev] == CompressionMode::BaseDensityWeighted);
    AMREX_ALWAYS_ASSERT(!basedensityweighted || scomp > ConsDensity_comp);
    const bool use_jacobian = (SolverSettings::grid_kind != MeshType::UniformSpacing);
    const bool moisture_present  = (solveConfig.moist_physics_kind != MoistureScheme::None);
    const bool fine_vol = uses_volume_weighted_avg(crse_lev);

    const int ir  = (ConsDensity_comp      >= scomp && ConsDensity_comp      < scomp+ncomp) ? ConsDensity_comp      - scomp : -1;
    const int irt = (RhoPotTemp_comp >= scomp && RhoPotTemp_comp < scomp+ncomp) ? RhoPotTemp_comp - scomp : -1;
    const int iqv = (moisture_present &&
                     RhoMoist1_comp    >= scomp && RhoMoist1_comp    < scomp+ncomp) ? RhoMoist1_comp    - scomp : -1;

    BoxArray cba = fine_cons.boxArray();
    cba.coarsen(rr);
    MultiFab sums(cba, fine_cons.DistributionMap(), ncomp+2, 0);

    for (MFIter mfi(sums, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real> s_arr   = sums.array(mfi);
        const Array4<const Real> value_arr   = fine_cons.const_array(mfi);
        const Array4<const Real> base_view_arr   = background_state[fine_lev].const_array(mfi);
        const Array4<const Real> mapfac_x_arr = mapfac[fine_lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mapfac_y_arr = mapfac[fine_lev][MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real> jacobian_arr  = (use_jacobian) ? jacobian_cc[fine_lev]->const_array(mfi)
                                                      : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            for (int n = 0; n <= ncomp+1; ++n) { s_arr(i,j,k,n) = zero; }
            for (int kk = 0; kk < rz; ++kk) {
            for (int jj = 0; jj < ry; ++jj) {
            for (int ii = 0; ii < rx; ++ii) {
                const int fi = i*rx + ii;
                const int fj = j*ry + jj;
                const int fk = k*rz + kk;
                const Real w = ((use_jacobian) ? jacobian_arr(fi,fj,fk) : one)
                             / (mapfac_x_arr(fi,fj,0)*mapfac_y_arr(fi,fj,0));
                const Real r0 = (basedensityweighted) ? value_arr(fi,fj,fk,ConsDensity_comp)
                                            : base_view_arr(fi,fj,fk,ReferenceProfile::base_density_comp);
                for (int n = 0; n < ncomp; ++n) {
                    Real q = value_arr(fi,fj,fk,scomp+n);
                    if (n == ir ) { q -= r0; }
                    if (n == irt) { q -= r0 * base_view_arr(fi,fj,fk,ReferenceProfile::base_theta_comp); }
                    if (n == iqv) { q -= r0 * base_view_arr(fi,fj,fk,ReferenceProfile::base_vapor_comp); }
                    s_arr(i,j,k,n) += w * q;
                }
                s_arr(i,j,k,ncomp  ) += w;
                s_arr(i,j,k,ncomp+1) += w * value_arr(fi,fj,fk,ConsDensity_comp);
            }}}
        });
    }

    MultiFab coarse_sums(coarse_cons.boxArray(), coarse_cons.DistributionMap(), ncomp+2, 0);
    coarse_sums.setVal(zero);
    coarse_sums.ParallelCopy(sums, 0, 0, ncomp+2);

    for (MFIter mfi(coarse_cons, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real> surf_heat_arr   = coarse_cons.array(mfi);
        const Array4<const Real> s_arr   = coarse_sums.const_array(mfi);
        const Array4<const Real> base_view_arr   = background_state[crse_lev].const_array(mfi);
        const Array4<const Real> mapfac_x_arr = mapfac[crse_lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mapfac_y_arr = mapfac[crse_lev][MapFactorField::m_y]->const_array(mfi);
        const Array4<const Real> jacobian_arr  = (use_jacobian) ? jacobian_cc[crse_lev]->const_array(mfi)
                                                      : Array4<const Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const Real wsum = s_arr(i,j,k,ncomp);
            if (wsum <= zero) { return; }
            const Real W = (fine_vol) ? wsum
                                      : n_fine * ((use_jacobian) ? jacobian_arr(i,j,k) : one)
                                               / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
            if (basedensityweighted) {
                const Real coarse_density = surf_heat_arr(i,j,k,ConsDensity_comp);
                const Real mass  = s_arr(i,j,k,ncomp+1);
                for (int n = 0; n < ncomp; ++n) {
                    Real S0 = zero;
                    if (n == irt) { S0 = base_view_arr(i,j,k,ReferenceProfile::base_theta_comp); }
                    if (n == iqv) { S0 = base_view_arr(i,j,k,ReferenceProfile::base_vapor_comp); }
                    surf_heat_arr(i,j,k,scomp+n) = coarse_density * (S0 + s_arr(i,j,k,n) / mass);
                }
                return;
            }
            const Real r0 = base_view_arr(i,j,k,ReferenceProfile::base_density_comp);
            for (int n = 0; n < ncomp; ++n) {
                Real q0 = zero;
                if (n == ir ) { q0 = r0; }
                if (n == irt) { q0 = r0 * base_view_arr(i,j,k,ReferenceProfile::base_theta_comp); }
                if (n == iqv) { q0 = r0 * base_view_arr(i,j,k,ReferenceProfile::base_vapor_comp); }
                surf_heat_arr(i,j,k,scomp+n) = q0 + s_arr(i,j,k,n) / W;
            }
        });
    }
}

void
ATMSIM::CoarsenMoistState (int crse_lev)
{
    AMREX_ALWAYS_ASSERT(solveConfig.coupling_mode == FeedbackMode::Feedback);
    AMREX_ALWAYS_ASSERT(crse_lev >= 0 && crse_lev < finest_level);

    AverageDownTo(crse_lev, RhoPotTemp_comp, 1, false);

    const int moist_count = (micro) ? micro->Get_Total_Comp_Count() : 0;
    if (moist_count > 0) {
        AverageDownTo(crse_lev, RhoMoist1_comp, moist_count, false);
    }
}

bool
ATMSIM::uses_volume_weighted_avg (int crse_lev) const
{
    return SolverSettings::grid_kind != MeshType::VaryingSpacing &&
           SolverSettings::terrain_mode != TerrainKind::EB &&
           any_mapfac_not_unity(crse_lev+1);
}

void
ATMSIM::push_detJ_to_coarse (int crse_lev)
{
    const int fine_lev = crse_lev + 1;
    const MultiFab& fine_jac = *jacobian_cc[fine_lev];
          MultiFab& coarse_jac = *jacobian_cc[crse_lev];

    if (solveConfig.grid_kind == MeshType::GradedSpacing) {
        average_down(fine_jac, coarse_jac, 0, 1, refRatio(crse_lev));
        return;
    }

    MultiFab fine_volume(fine_jac.boxArray(), fine_jac.DistributionMap(), 1, 0);
    for (MFIter mfi(fine_volume, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real> v_comp_view   = fine_volume.array(mfi);
        const Array4<const Real> jacobian_arr  = fine_jac.const_array(mfi);
        const Array4<const Real> mapfac_x_arr = mapfac[fine_lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mapfac_y_arr = mapfac[fine_lev][MapFactorField::m_y]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            v_comp_view(i,j,k) = jacobian_arr(i,j,k) / (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
        });
    }

    MultiFab coarse_volume(coarse_jac.boxArray(), coarse_jac.DistributionMap(), 1, 0);
    coarse_volume.setVal(zero);
    average_down(fine_volume, coarse_volume, 0, 1, refRatio(crse_lev));
    const iMultiFab covered = makeFineMask(coarse_jac, fine_jac.boxArray(), refRatio(crse_lev));

    for (MFIter mfi(coarse_jac, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.tilebox();
        const Array4<      Real> jacobian_arr  = coarse_jac.array(mfi);
        const Array4<const Real> v_comp_view   = coarse_volume.const_array(mfi);
        const Array4<const int > field_view_arr   = covered.const_array(mfi);
        const Array4<const Real> mapfac_x_arr = mapfac[crse_lev][MapFactorField::m_x]->const_array(mfi);
        const Array4<const Real> mapfac_y_arr = mapfac[crse_lev][MapFactorField::m_y]->const_array(mfi);
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (field_view_arr(i,j,k) == 1) {
                jacobian_arr(i,j,k) = v_comp_view(i,j,k) * (mapfac_x_arr(i,j,0)*mapfac_y_arr(i,j,0));
            }
        });
    }
}
