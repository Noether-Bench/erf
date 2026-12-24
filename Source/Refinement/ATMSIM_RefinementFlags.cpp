#include <algorithm>
#include <memory>

#include <ATMSIM.H>
#include <AtmSim_DeriveFields.H>
#include <ATMSIM_TerrainGeometry.H>

using namespace amrex;


void
tag_within_radius (const Geometry& cgeom, TagBoxArray* tags,
                          const Real vortex_center_x, const Real vortex_center_y, const Real tag_radius);

namespace {

bool
is_core_field (const std::string& f)
{
    return f == "density"   || f == "pottemp"    || f == "scalar"           ||
           f == "qv"        || f == "qc"       || f == "qi"               ||
           f == "qr"        || f == "qs"       || f == "qg"               || f == "qt" ||
           f == "vorticity" || f == "helicity" || f == "max_reflectivity" ||
           f == "speed_magnitude"    || f == "u"        || f == "v"                || f == "w"  ||
           f == "omega"     || f == "blank_mf_list" ||
           f == "lateral_convergence" || f == "cyclonic_vert_vorticity";
}

bool
is_moisture_field (const std::string& f)
{
    return f == "qv" || f == "qc" || f == "qi" ||
           f == "qr" || f == "qs" || f == "qg";
}

int
moisture_comp_index (const MoistureSlots& mi, const std::string& f)
{
    if      (f == "qv") { return mi.qv; }
    else if (f == "qc") { return mi.qc; }
    else if (f == "qi") { return mi.qi; }
    else if (f == "qr") { return mi.qr; }
    else if (f == "qs") { return mi.qs; }
    else if (f == "qg") { return mi.qg; }
    return -1;
}

}

void
ATMSIM::ErrorEst (int levc, TagBoxArray& tags, Real time, int  )
{
    const char tagval = TagBox::SET;


    MultiFab& S_new = vars_next[levc][Vars::cons];
    MultiFab& X_vel_new = vars_next[levc][Vars::xvel];
    MultiFab& Y_vel_new = vars_next[levc][Vars::yvel];
    MultiFab& Z_vel_new = vars_next[levc][Vars::zvel];
    if (levc == 0) {
        PopulateCoarseLevelPatch(levc, time, {&S_new, &X_vel_new, &Y_vel_new, &Z_vel_new});
    } else {
        PopulateFineLevelPatch(levc, time, {&S_new, &X_vel_new, &Y_vel_new, &Z_vel_new},
                           {&S_new, &mom_x_new[levc], &mom_y_new[levc], &mom_z_new[levc]},
                           false, true);
    }

    const auto dx      = geom[levc].CellSizeArray();
    const auto prob_lo = geom[levc].ProbLoArray();

    std::unique_ptr<iMultiFab> same_level_neighbor;

    for (auto& refine_rule : refine_criteria_list)
    {
        if (refine_rule.real_box.ok()) {
            std::string refine_key_prefix = input_namespace + "." + refine_rule.name;
            Real offset_x, offset_y;
            refine_box_shift(refine_key_prefix, time, offset_x, offset_y);
            refine_rule.real_box = refine_rule.unshifted_box;
            refine_rule.real_box.setLo(0, refine_rule.unshifted_box.lo(0) + offset_x);
            refine_rule.real_box.setHi(0, refine_rule.unshifted_box.hi(0) + offset_x);
            refine_rule.real_box.setLo(1, refine_rule.unshifted_box.lo(1) + offset_y);
            refine_rule.real_box.setHi(1, refine_rule.unshifted_box.hi(1) + offset_y);
        }

        if (!refine_rule.is_in_window(levc, time)) { continue; }

        iMultiFab mask(grids[levc], dmap[levc], 1, 0);
        mask.setVal((refine_rule.conjunctive || refine_rule.conditions.empty()) ? 1 : 0);

        for (const auto& cond : refine_rule.conditions)
        {
            MultiFab mf(grids[levc], dmap[levc], 1, 1);
            mf.setVal(0.0);

            const bool halo_ready = fill_refinement_field(levc, cond.field, time, mf, tags);

            const auto test        = cond.test;

            const bool stencil_stays_local = (test == FieldTest::Test::NeighborJumpAbove) &&
                                         !halo_ready;
            if (stencil_stays_local) {
                mf.FillBoundary(geom[levc].periodicity(),  true);
                if (!same_level_neighbor) {
                    same_level_neighbor = std::make_unique<iMultiFab>(grids[levc], dmap[levc], 1, 1);
                    same_level_neighbor->BuildMask(geom[levc].Domain(), geom[levc].periodicity(),
                                               1,  0,
                                               0,  1);
                }
            }
            auto const& neighbor_arrays = (stencil_stays_local) ? same_level_neighbor->const_arrays()
                                                   : MultiArray4<int const>{};
            const Real threshold   = cond.threshold(levc);
            const bool conjunctive = refine_rule.conjunctive;

            auto const& mask_ma = mask.arrays();
            auto const& tag_source_arrays  = mf.const_arrays();
            ParallelFor(mask, [=] AMREX_GPU_DEVICE (int bi, int i, int j, int k) noexcept
            {
                auto const& dat = tag_source_arrays[bi];
                bool pass;
                if (test == FieldTest::Test::Greater) {
                    pass = (dat(i,j,k) >= threshold);
                } else if (test == FieldTest::Test::Less) {
                    pass = (dat(i,j,k) <= threshold);
                } else if (!stencil_stays_local) {
                    const Real d = amrex::max(std::abs(dat(i+1,j,k) - dat(i,j,k)), std::abs(dat(i,j,k) - dat(i-1,j,k)),
                                              std::abs(dat(i,j+1,k) - dat(i,j,k)), std::abs(dat(i,j,k) - dat(i,j-1,k)),
                                              std::abs(dat(i,j,k+1) - dat(i,j,k)), std::abs(dat(i,j,k) - dat(i,j,k-1)));
                    pass = (d >= threshold);
                } else {
                    auto const& nbr = neighbor_arrays[bi];
                    const Real c = dat(i,j,k);
                    Real d = Real(0.0);
                    if (nbr(i+1,j,k)) { d = amrex::max(d, std::abs(dat(i+1,j,k) - c)); }
                    if (nbr(i-1,j,k)) { d = amrex::max(d, std::abs(dat(i-1,j,k) - c)); }
                    if (nbr(i,j+1,k)) { d = amrex::max(d, std::abs(dat(i,j+1,k) - c)); }
                    if (nbr(i,j-1,k)) { d = amrex::max(d, std::abs(dat(i,j-1,k) - c)); }
                    if (nbr(i,j,k+1)) { d = amrex::max(d, std::abs(dat(i,j,k+1) - c)); }
                    if (nbr(i,j,k-1)) { d = amrex::max(d, std::abs(dat(i,j,k-1) - c)); }
                    pass = (d >= threshold);
                }
                int& m = mask_ma[bi](i,j,k);
                m = conjunctive ? (m && pass) : (m || pass);
            });
        }

        const bool has_region   = refine_rule.real_box.ok();
        const bool z_grid_pts    = (refine_rule.vert_basis == RefineRule::ZBasis::Grid);
        const bool z_above_surface = (refine_rule.vert_basis == RefineRule::ZBasis::AboveSurface);
        const Real xlo = refine_rule.real_box.lo(0), xhi = refine_rule.real_box.hi(0);
        const Real ylo = refine_rule.real_box.lo(1), yhi = refine_rule.real_box.hi(1);
        const Real zlo = refine_rule.real_box.lo(2), zhi = refine_rule.real_box.hi(2);

        auto const& tag_arrays  = tags.arrays();
        auto const& mask_ma = mask.const_arrays();
        auto const& z_center_arrays  = z_phys_center[levc]->const_arrays();
        auto const& z_surface_arrays = z_surface_node[levc]->const_arrays();
        ParallelFor(mask, [=] AMREX_GPU_DEVICE (int bi, int i, int j, int k) noexcept
        {
            if (!mask_ma[bi](i,j,k)) { return; }
            if (has_region) {
                const Real x = prob_lo[0] + (Real(i) + half_value) * dx[0];
                const Real y = prob_lo[1] + (Real(j) + half_value) * dx[1];
                const Real z = z_grid_pts    ? prob_lo[2] + (Real(k) + half_value) * dx[2]
                             : z_above_surface ? z_center_arrays[bi](i,j,k) - Compute_Height_OnFace(i,j,0,z_surface_arrays[bi])
                                         : z_center_arrays[bi](i,j,k);
                if (x < xlo || x > xhi || y < ylo || y > yhi || z < zlo || z > zhi) { return; }
            }
            tag_arrays[bi](i,j,k) = tagval;
        });
        Gpu::streamSynchronize();
    }

    ParmParse pp(input_namespace);
    Vector<std::string> tag_indicator_names;
    pp.queryarr("tag_indicator_names",tag_indicator_names,0,pp.countval("tag_indicator_names"));
    for (int i=0; i<tag_indicator_names.size(); ++i)
    {
        if ( (tag_indicator_names[i]=="storm_tracker") && (solveConfig.moist_physics_kind != MoistureScheme::None) )
        {
            std::string refine_key_prefix = input_namespace + "." + tag_indicator_names[i];
            ParmParse ppr(refine_key_prefix);

            double refine_begin_time = -1.0;
            ppr.queryAdd("start_time",refine_begin_time);

            if (time >= refine_begin_time) {

                Real radius_cap = -one;
                ppr.get("radius_cap", radius_cap);

                MultiFab mf_qv_int(ba2d[levc], dmap[levc], 1, 0); mf_qv_int.setVal(0.);

                densWeightedColSum(levc, S_new, RhoMoist1_comp, mf_qv_int, *jacobian_cc[levc]);

                IntVect eye = mf_qv_int.maxIndex(0);

                Real vortex_center_x = prob_lo[0] + (eye[0] + half_value) * dx[0];
                Real vortex_center_y = prob_lo[1] + (eye[1] + half_value) * dx[1];

                tag_within_radius(geom[levc], &tags, vortex_center_x, vortex_center_y, radius_cap);
            }
        }
    }
}

bool
ATMSIM::fill_refinement_field (int levc, const std::string& field, Real time, MultiFab& mf, TagBoxArray& tags)
{
    MultiFab& X_vel_new = vars_next[levc][Vars::xvel];
    MultiFab& Y_vel_new = vars_next[levc][Vars::yvel];
    MultiFab& Z_vel_new = vars_next[levc][Vars::zvel];

    const std::string field_lowercase = amrex::toLower(field);

    bool halo_ready = false;

    if (field_lowercase == "density")
    {
        MultiFab::Copy(mf,vars_next[levc][Vars::cons],ConsDensity_comp,0,1,1);
        halo_ready = true;

    } else if (is_moisture_field(field_lowercase))
    {
        const int moisture_comp_id = moisture_comp_index(solveConfig.humid_indices, field_lowercase);
        AMREX_ALWAYS_ASSERT(moisture_comp_id >= 0);
        MultiFab::Copy(  mf, vars_next[levc][Vars::cons], moisture_comp_id,    0, 1, 1);
        MultiFab::Divide(mf, vars_next[levc][Vars::cons], ConsDensity_comp, 0, 1, 1);
        halo_ready = true;

    } else if (field_lowercase == "qt") {
        const auto& mi = solveConfig.humid_indices;
        const int cloud_comp = mi.qc, ice_comp = mi.qi, rain_species_index = mi.qr,
                  snow_species_index = mi.qs, graupel_comp = mi.qg;
        AMREX_ALWAYS_ASSERT(cloud_comp >= 0 || ice_comp >= 0 || rain_species_index >= 0 ||
                            snow_species_index >= 0 || graupel_comp >= 0);
        mf.setVal(0.0);
        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.growntilebox();
            auto total_water_arr   = mf.array(mfi);
            auto cell_state_arr = vars_next[levc][Vars::cons].const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real rho_recip = Real(1.0) / cell_state_arr(i,j,k,ConsDensity_comp);
                Real q = Real(0.0);
                if (cloud_comp >= 0) { q += cell_state_arr(i,j,k,cloud_comp) * rho_recip; }
                if (ice_comp >= 0) { q += cell_state_arr(i,j,k,ice_comp) * rho_recip; }
                if (rain_species_index >= 0) { q += cell_state_arr(i,j,k,rain_species_index) * rho_recip; }
                if (snow_species_index >= 0) { q += cell_state_arr(i,j,k,snow_species_index) * rho_recip; }
                if (graupel_comp >= 0) { q += cell_state_arr(i,j,k,graupel_comp) * rho_recip; }
                total_water_arr(i,j,k) = q;
            });
        }
        halo_ready = true;

    } else if (field_lowercase == "vorticity" ) {
        MultiFab mf_cc_velocity(grids[levc], dmap[levc], AMREX_SPACEDIM, IntVect(1,1,1));
        average_face_to_cellcenter(mf_cc_velocity,0,Array<const MultiFab*,3>{&X_vel_new, &Y_vel_new, &Z_vel_new}, 1);

        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto& dfab = mf[mfi];
            auto& sfab = mf_cc_velocity[mfi];
            auto& zfab = (*z_phys_center[levc])[mfi];
            derived::derive_vorticity_z(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc,
                                  &(*mapfac[levc][MapFactorField::m_x])[mfi],
                                  &(*mapfac[levc][MapFactorField::m_y])[mfi]);
        }

    } else if (field_lowercase == "lateral_convergence" ||
               field_lowercase == "cyclonic_vert_vorticity") {
        MultiFab mf_cc_velocity(grids[levc], dmap[levc], AMREX_SPACEDIM, IntVect(1,1,1));
        average_face_to_cellcenter(mf_cc_velocity,0,Array<const MultiFab*,3>{&X_vel_new, &Y_vel_new, &Z_vel_new}, 1);

        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto& dfab = mf[mfi];
            auto& sfab = mf_cc_velocity[mfi];
            auto& zfab = (*z_phys_center[levc])[mfi];
            const FArrayBox* mfx = &(*mapfac[levc][MapFactorField::m_x])[mfi];
            const FArrayBox* mfy = &(*mapfac[levc][MapFactorField::m_y])[mfi];
            if (field_lowercase == "lateral_convergence") {
                derived::derive_lat_conv(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc,
                                        mfx, mfy);
            } else {
                derived::derive_vorticity_stretching(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc,
                                               mfx, mfy);
            }
        }

    } else if ( (field_lowercase == "scalar"  ) ||
                (field_lowercase == "pottemp"   ) )
    {
        for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto& dfab = mf[mfi];
            auto& sfab = vars_next[levc][Vars::cons][mfi];
            auto& zfab = (*z_phys_center[levc])[mfi];
            if (field_lowercase == "scalar") {
                derived::derive_scalar(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc);
            } else if (field_lowercase == "pottemp") {
                derived::derive_pot_temp(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc);
            }
        }
    } else if (field_lowercase == "helicity")
    {
        MultiFab mf_cc_velocity(grids[levc], dmap[levc], AMREX_SPACEDIM, IntVect(1,1,1));
        average_face_to_cellcenter(mf_cc_velocity,0,Array<const MultiFab*,3>{&X_vel_new, &Y_vel_new, &Z_vel_new}, 1);

        for (MFIter mfi(mf, TileXYOnly()); mfi.isValid(); ++mfi)
        {
            const Box& bx = mfi.tilebox();
            auto& dfab = mf[mfi];
            auto& sfab = mf_cc_velocity[mfi];
            auto& zfab = (*z_phys_center[levc])[mfi];

            derived::derive_helicity(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc,
                                     &(*mapfac[levc][MapFactorField::m_x])[mfi],
                                     &(*mapfac[levc][MapFactorField::m_y])[mfi]);
        }
    } else if (field_lowercase == "max_reflectivity")
    {
        if (solveConfig.humid_indices.has_radar_species()) {
            for (MFIter mfi(mf, TileXYOnly()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto& dfab = mf[mfi];
                auto& sfab = vars_next[levc][Vars::cons][mfi];
                auto& zfab = (*z_phys_center[levc])[mfi];

                derived::derive_max_reflectivity(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc);
            }
        } else {
            Abort("Max reflectivity requires a microphysics model carrying rainfall_src, snowfall_src and soft_ice.");
        }
    } else if ( (SolverSettings::terrain_mode == TerrainKind::BodyForcing) &&
                (field_lowercase == "blank_mf_list") )
    {
        MultiFab::Copy(mf,*blank_mf_list[levc],0,0,1,1);
        halo_ready = true;
    }
    else if (field_lowercase == "speed_magnitude")
    {
        ParmParse pp(input_namespace);
        Vector<std::string> tag_indicator_names;
        pp.queryarr("tag_indicator_names",tag_indicator_names,0,pp.countval("tag_indicator_names"));
        Real wind_mag_thresh;
        bool eye_tracker_active = false;
        for (int i=0; i<tag_indicator_names.size(); ++i)
        {
            if (tag_indicator_names[i]=="hurricane_tracker") {
                eye_tracker_active = true;
                std::string refine_key_prefix = input_namespace + "." + tag_indicator_names[i];
                ParmParse ppr(refine_key_prefix);
                ppr.get("value_greater", wind_mag_thresh);
                break;
            }
        }

        Vector<MultiFab> mf_cc_velocity(1);
        mf_cc_velocity[0].define(grids[levc], dmap[levc], AMREX_SPACEDIM, IntVect(0,0,0));
        average_face_to_cellcenter(mf_cc_velocity[0],0,Array<const MultiFab*,3>{&X_vel_new, &Y_vel_new, &Z_vel_new});

        if (eye_tracker_active) {
            CycloneTracker(levc, time, mf_cc_velocity[0], wind_mag_thresh, &tags);
        } else {
            for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.tilebox();
                auto& dfab = mf[mfi];
                auto& sfab = mf_cc_velocity[0][mfi];
                auto& zfab = (*z_phys_center[levc])[mfi];
                derived::derive_magvel(bx, dfab, 0, 1, sfab, zfab, Geom(levc), time, nullptr, levc);
            }
        }
    }
    else if (field_lowercase == "u" ||
             field_lowercase == "v" ||
             field_lowercase == "w" ||
             field_lowercase == "omega")
    {
        const bool is_terrain_fitted = (SolverSettings::grid_kind != MeshType::UniformSpacing) &&
                                 (SolverSettings::terrain_mode == TerrainKind::StaticConforming ||
                                  SolverSettings::terrain_mode == TerrainKind::DeformingMesh);

        if (field_lowercase != "omega" || !is_terrain_fitted) {
            const int dir = (field_lowercase == "u") ? 0 : (field_lowercase == "v") ? 1 : 2;
            const MultiFab& vel = (dir == 0) ? X_vel_new : (dir == 1) ? Y_vel_new : Z_vel_new;
            const int ioff = (dir == 0), joff = (dir == 1), koff = (dir == 2);
            for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(1);
                const Array4<      Real>& field_arr = mf.array(mfi);
                const Array4<const Real>& v_comp_view = vel.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    field_arr(i,j,k) = half_value * (v_comp_view(i,j,k) + v_comp_view(i+ioff,j+joff,k+koff));
                });
            }
        } else {
            const int klo = geom[levc].Domain().smallEnd(2);
            const int khi = geom[levc].Domain().bigEnd(2);
            const auto dxInv = geom[levc].InvCellSizeArray();

            MultiFab omega(Z_vel_new.boxArray(), dmap[levc], 1, IntVect(1,1,1));
            for (MFIter mfi(omega, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(1);
                const Array4<      Real>& contra_vel_arr = omega.array(mfi);
                const Array4<const Real>& u_comp_view  = X_vel_new.const_array(mfi);
                const Array4<const Real>& v_comp_view  = Y_vel_new.const_array(mfi);
                const Array4<const Real>& w_comp_view  = Z_vel_new.const_array(mfi);
                const Array4<const Real>& z_node_heights   = z_phys_nd[levc]->const_array(mfi);
                const Array4<const Real>& map_factor_u   = mapfac[levc][MapFactorField::u_x]->const_array(mfi);
                const Array4<const Real>& mf_v   = mapfac[levc][MapFactorField::v_y]->const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    contra_vel_arr(i,j,k) = (k <= klo  ) ? zero :
                                    (k >= khi+1) ? w_comp_view(i,j,k) :
                        ContravariantVelFromW(i,j,k,w_comp_view(i,j,k),u_comp_view,v_comp_view,map_factor_u,mf_v,z_node_heights,dxInv);
                });
            }

            for (MFIter mfi(mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                const Box& bx = mfi.growntilebox(1);
                const Array4<      Real>& field_arr  = mf.array(mfi);
                const Array4<const Real>& contra_vel_arr = omega.const_array(mfi);
                ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    field_arr(i,j,k) = half_value * (contra_vel_arr(i,j,k) + contra_vel_arr(i,j,k+1));
                });
            }
        }
        halo_ready = true;

    } else {
        const auto& particle_species_names( particleStore.activeNames() );
        mf.setVal(0.0);
        for (SpeciesNameVector::size_type i = 0; i < particle_species_names.size(); i++)
        {
            auto* pc = particleStore[particle_species_names[i]];
            const std::string& kind_name = particle_species_names[i];

            const std::string count_field_name = kind_name + "_count";
            const std::string prefix    = kind_name + "_";
            std::string grid_field_name;
            if (field != count_field_name
                && field.size() > prefix.size()
                && field.compare(0, prefix.size(), prefix) == 0)
            {
                const std::string suffix = field.substr(prefix.size());
                for (const auto& v : pc->meshFieldLabels()) {
                    if (v == suffix) { grid_field_name = v; break; }
                }
            }
            if (field != count_field_name && grid_field_name.empty()) { continue; }

            pc->resizeData();
            const int particle_level_count = static_cast<int>(pc->GetParticles().size());

            Vector<MultiFab> level_fields(finest_level+1);
            for (int lev = levc; lev <= finest_level; lev++) {
                level_fields[lev].define(grids[lev], dmap[lev], 1, 0);
                level_fields[lev].setVal(0);
                if (field == count_field_name) {
                    if (lev < particle_level_count) {
                        pc->IncrementWithTotal(level_fields[lev], lev);
                    }
                } else {
                    pc->computeMeshField(grid_field_name, level_fields[lev],
                                       *z_phys_nd[lev], lev);
                }
            }

            for (int lev = finest_level; lev > levc; lev--) {
                MultiFab crse_tmp_mf(grids[lev-1], dmap[lev-1], 1, 0);
                crse_tmp_mf.setVal(0);
                average_down(level_fields[lev], crse_tmp_mf,
                             0, 1, ref_ratio[lev-1]);
                MultiFab::Add(level_fields[lev-1], crse_tmp_mf, 0, 0, 1, 0);
            }

            MultiFab::Copy(mf, level_fields[levc], 0, 0, 1, 0);
        }
    }

    return halo_ready;
}


void
ATMSIM::setup_refine_criteria ()
{
    if (max_level > 0)
    {
        ParmParse pp(input_namespace);
        Vector<std::string> tag_indicator_names;
        pp.queryarr("tag_indicator_names",tag_indicator_names,0,pp.countval("tag_indicator_names"));

        Vector<int> index_space_box_count(max_level+1, 0);

        Vector<Vector<int>> level_limited_flags(max_level+1);

        const bool has_eye_tracker =
            std::find(tag_indicator_names.begin(), tag_indicator_names.end(), "hurricane_tracker")
            != tag_indicator_names.end();

        auto validate_tag_field = [&] (const std::string& field, const std::string& indicator)
        {
            const std::string field_lowercase = amrex::toLower(field);
            if (is_core_field(field_lowercase)) {
                const auto& mi = solveConfig.humid_indices;
                bool available = true;
                if (is_moisture_field(field_lowercase)) {
                    available = (moisture_comp_index(mi, field_lowercase) >= 0);
                } else if (field_lowercase == "qt") {
                    available = (mi.qc >= 0 || mi.qi >= 0 || mi.qr >= 0 ||
                                 mi.qs >= 0 || mi.qg >= 0);
                }
                if (!available) {
                    amrex::Abort("Refinement sampled_var_name '" + field +
                                 "' is not available for the configured humidity_in model");
                }
                if (field_lowercase == "blank_mf_list" &&
                    solveConfig.terrain_mode != TerrainKind::BodyForcing) {
                    amrex::Abort("Refinement sampled_var_name '" + field +
                                 "' requires sim.terrain_mode = BodyForcing");
                }
            } else {
                bool is_particle_quantity = false;
                auto species_prefix_match = [&field] (const std::string& kind_name) {
                    const std::string prefix = kind_name + "_";
                    return field.size() > prefix.size() &&
                           field.compare(0, prefix.size(), prefix) == 0;
                };
                for (const auto& kind_name : particleStore.activeNames()) {
                    if (species_prefix_match(kind_name)) { is_particle_quantity = true; }
                }
                for (const auto& kind_name : particleStore.pendingNames()) {
                    if (species_prefix_match(kind_name)) { is_particle_quantity = true; }
                }
                if (!is_particle_quantity) {
                    amrex::Abort("Unrecognized refinement sampled_var_name '" + field +
                                 "' for indicator " + indicator);
                }
            }
        };

        auto parse_condition = [&] (const std::string& prefix, const std::string& indicator,
                                   FieldTest& cond) -> bool
        {
            ParmParse ppc(prefix);
            const std::pair<std::string, FieldTest::Test> tests[] = {
                {"value_greater",               FieldTest::Test::Greater},
                {"value_less",                  FieldTest::Test::Less},
                {"adjacent_difference_greater", FieldTest::Test::NeighborJumpAbove}};

            bool found = false;
            for (const auto& [key, test] : tests) {
                const int num_val = ppc.countval(key.c_str());
                if (num_val > 0) {
                    cond.test = test;
                    ppc.getarr(key.c_str(), cond.values, 0, num_val);
                    found = true;
                    break;
                }
            }

            if (ppc.countval("sampled_var_name") > 0) {
                ppc.get("sampled_var_name", cond.field);
                validate_tag_field(cond.field, indicator);
            } else if (found) {
                amrex::Abort("Refinement condition " + prefix + " gives a test but no sampled_var_name");
            }
            return found;
        };

        for (int i=0; i<tag_indicator_names.size(); ++i)
        {
            std::string refine_key_prefix = input_namespace + "." + tag_indicator_names[i];

            ParmParse ppr(refine_key_prefix);

            RefineRule refine_rule;
            refine_rule.name = tag_indicator_names[i];

            if (ppr.countval("start_time") > 0) {
                double refine_start_time; ppr.get("start_time",refine_start_time);
                refine_rule.min_time = static_cast<Real>(refine_start_time);
            }

            if (ppr.countval("end_time") > 0) {
                double refine_end_time; ppr.get("end_time",refine_end_time);
                refine_rule.max_time = static_cast<Real>(refine_end_time);
            }

            if (ppr.countval("max_level") > 0) {
                ppr.get("max_level",refine_rule.max_level);
            }

            if (ppr.countval("combine") > 0) {
                std::string combine; ppr.get("combine", combine);
                combine = amrex::toLower(combine);
                if (combine != "and" && combine != "or") {
                    amrex::Abort("sim." + refine_rule.name + ".combine must be 'and' or 'or'");
                }
                refine_rule.conjunctive = (combine == "and");
            }

            if (ppr.countval("conditions") > 0) {
                Vector<std::string> condition_name_list;
                ppr.getarr("conditions", condition_name_list, 0, ppr.countval("conditions"));
                for (const auto& cname : condition_name_list) {
                    FieldTest cond;
                    if (!parse_condition(refine_key_prefix + "." + cname, refine_rule.name, cond)) {
                        amrex::Abort("Refinement condition " + refine_key_prefix + "." + cname +
                                     " must give sampled_var_name and one of value_greater, value_less"
                                     " or adjacent_difference_greater");
                    }
                    refine_rule.conditions.push_back(cond);
                }
                FieldTest unused;
                if (ppr.countval("sampled_var_name") > 0 || parse_condition(refine_key_prefix, refine_rule.name, unused)) {
                    amrex::Abort("Refinement indicator " + refine_rule.name + " gives conditions, so its"
                                 " tests must be given under sim." + refine_rule.name + ".<condition>");
                }
            } else {
                FieldTest cond;
                if (parse_condition(refine_key_prefix, refine_rule.name, cond)) {
                    refine_rule.conditions.push_back(cond);
                } else if (ppr.countval("sampled_var_name") > 0) {
                    amrex::Abort("Refinement indicator " + refine_rule.name + " gives sampled_var_name but none of"
                                 " value_greater, value_less or adjacent_difference_greater");
                }
            }

            if (has_eye_tracker) {
                const bool speed_magnitude = std::any_of(refine_rule.conditions.begin(), refine_rule.conditions.end(),
                    [] (const FieldTest& c) { return amrex::toLower(c.field) == "speed_magnitude"; });
                if ( (speed_magnitude || refine_rule.name == "hurricane_tracker") &&
                     (ppr.countval("conditions") > 0 || ppr.countval("in_box_lo") > 0) ) {
                    amrex::Abort("Refinement indicator " + refine_rule.name + ": with hurricane_tracker listed,"
                                 " an indicator testing speed_magnitude (and hurricane_tracker itself) must give a"
                                 " single sampled_var_name and value_greater, with no conditions and no box");
                }
            }

            if (ppr.countval("box_z_coordinate") > 0 &&
                (refine_rule.conditions.empty() || ppr.countval("in_box_lo") == 0)) {
                amrex::Abort("sim." + refine_rule.name + ".box_z_coordinate applies only to an in_box_lo/in_box_hi"
                             " box on an indicator that tests a field");
            }

            if (!refine_rule.conditions.empty())
            {
                if (ppr.countval("in_box_lo_indices")      > 0 || ppr.countval("in_box_hi_indices")      > 0 ||
                    ppr.countval("in_box_lo_indices_crse") > 0 || ppr.countval("in_box_hi_indices_crse") > 0) {
                    amrex::Abort("Refinement indicator " + refine_rule.name + " tests a field, so its region"
                                 " must be given by in_box_lo and in_box_hi");
                }
                const int lo_bound_count = ppr.countval("in_box_lo");
                const int hi_bound_count = ppr.countval("in_box_hi");
                if (lo_bound_count != hi_bound_count || (lo_bound_count > 0 && lo_bound_count < AMREX_SPACEDIM-1)) {
                    amrex::Abort("sim." + refine_rule.name + ".in_box_lo and in_box_hi must each give"
                                 " 2 (x,y) or 3 (x,y,z) values");
                }
                if (lo_bound_count > 0) {
                    Vector<Real> physical_lo, physical_hi;
                    ppr.getarr("in_box_lo", physical_lo, 0, lo_bound_count);
                    ppr.getarr("in_box_hi", physical_hi, 0, hi_bound_count);
                    if (lo_bound_count < AMREX_SPACEDIM) {
                        physical_lo.push_back(std::numeric_limits<Real>::lowest());
                        physical_hi.push_back(std::numeric_limits<Real>::max());
                    }
                    refine_rule.unshifted_box = RealBox(physical_lo.data(), physical_hi.data());
                    if (!refine_rule.unshifted_box.ok()) {
                        amrex::Abort("sim." + refine_rule.name + ".in_box_hi must exceed in_box_lo in every direction");
                    }
                    refine_rule.real_box = refine_rule.unshifted_box;

                    refine_rule.vert_basis = RefineRule::ZBasis::AboveSurface;
                    if (ppr.countval("box_z_coordinate") > 0) {
                        std::string zcoord; ppr.get("box_z_coordinate", zcoord);
                        zcoord = amrex::toLower(zcoord);
                        if (zcoord == "physical") {
                            refine_rule.vert_basis = RefineRule::ZBasis::Physical;
                        } else if (zcoord != "wind_follows_terrain") {
                            amrex::Abort("sim." + refine_rule.name + ".box_z_coordinate must be"
                                         " 'wind_follows_terrain' or 'physical'");
                        }
                    }

                    if (refine_rule.vert_basis == RefineRule::ZBasis::AboveSurface && lo_bound_count == AMREX_SPACEDIM &&
                        (solveConfig.terrain_mode == TerrainKind::BodyForcing ||
                         solveConfig.terrain_mode == TerrainKind::EB)) {
                        amrex::Abort("sim." + refine_rule.name + ".box_z_coordinate = wind_follows_terrain does not follow"
                                     " BodyForcing or EB terrain; set it to physical");
                    }
                }
                refine_criteria_list.push_back(refine_rule);
            }
            else
            {
                RealBox real_box;
                int refine_box_index;

                load_refine_box(refine_key_prefix, refine_box_index, real_box);

                if (real_box.ok())
                {
                    int level_request = refine_box_index;
                    ppr.query("max_level", level_request);
                    const bool clamped = (ppr.countval("in_box_lo") > 0) && (level_request > refine_box_index);

                    if (clamped && files_per_level[refine_box_index] > 0) {
                        saved_boxes_by_level[refine_box_index].pop_back();
                        boxes_per_level[refine_box_index] -= 1;
                        amrex::Print() << "Refinement indicator " << refine_key_prefix << " specifies max_level = "
                                       << level_request << ", above amr.max_level = " << max_level
                                       << ", and level " << refine_box_index << " is read from nc_init_file_"
                                       << refine_box_index << " -- ignoring the box specified there" << std::endl;
                    } else {
                        refine_rule.real_box = real_box;
                        refine_rule.unshifted_box = real_box;
                        refine_criteria_list.push_back(refine_rule);

                        level_limited_flags[refine_box_index].push_back(clamped ? 1 : 0);
                        AMREX_ALWAYS_ASSERT(level_limited_flags[refine_box_index].size() ==
                                            saved_boxes_by_level[refine_box_index].size());

                        const bool index_space = (ppr.countval("in_box_lo_indices")      > 0 ||
                                                  ppr.countval("in_box_lo_indices_crse") > 0);
                        if (index_space) {
                            index_space_box_count[refine_box_index] += 1;
                        }
                    }
                }
                else
                {
                    const bool defines_region = (ppr.countval("in_box_lo")              > 0 ||
                                            ppr.countval("in_box_lo_indices")      > 0 ||
                                            ppr.countval("in_box_lo_indices_crse") > 0);
                    if (!defines_region && tag_indicator_names[i] != "storm_tracker") {
                        Abort(std::string("Unrecognized refinement indicator for " + tag_indicator_names[i]).c_str());
                    }
                }
            }
        }

        for (int lev = 1; lev <= max_level; ++lev) {
            const Vector<Box>& bxs = saved_boxes_by_level[lev];
            const Vector<int>& cl  = level_limited_flags[lev];
            Vector<Box> kept;
            for (int ib = 0; ib < static_cast<int>(bxs.size()); ++ib) {
                bool drop = false;
                if (cl[ib]) {
                    for (int jb = 0; jb < static_cast<int>(bxs.size()) && !drop; ++jb) {
                        if (jb != ib && bxs[jb].contains(bxs[ib]) &&
                            (bxs[jb] != bxs[ib] || jb < ib || !cl[jb])) {
                            drop = true;
                        }
                    }
                }
                if (!drop) { kept.push_back(bxs[ib]); }
            }
            saved_boxes_by_level[lev] = kept;
            boxes_per_level[lev] = static_cast<int>(kept.size());
        }

        if (solveConfig.startup_mode == InitialSource::MESOInput) {
            for (int lev = 1; lev <= max_level; ++lev) {
                const int nfiles = files_per_level[lev];
                const int nboxes = boxes_per_level[lev];
                if (nfiles == 0 || nboxes == 0 || nboxes == nfiles) { continue; }
                amrex::Print() << "Level " << lev << ": " << nboxes << " refinement box(es) for "
                               << nfiles << " nc_init_file_" << lev << " file(s)" << std::endl;
                if (nboxes > nfiles || index_space_box_count[lev] > 0) {
                    amrex::Error("Number of boxes doesn't match number of input files at level " +
                                 std::to_string(lev));
                }
                amrex::Print() << "Files " << nboxes << " to " << nfiles-1
                               << " at this level are refined over the whole region they cover" << std::endl;
            }
        }

        if (solveConfig.startup_mode == InitialSource::MESOInput ||
            solveConfig.startup_mode == InitialSource::PreprocFiles) {
            for (const auto& refine_rule : refine_criteria_list) {
                if (refine_rule.conditions.empty()) { continue; }
                for (int lev = 1; lev <= std::min(refine_rule.max_level, max_level); ++lev) {
                    if (files_per_level[lev] > 0) {
                        amrex::Print() << "WARNING: refinement indicator " << refine_rule.name << " tests a field,"
                                       << " so it does not refine level " << lev << ", which is the nest"
                                       << " read from nc_init_file_" << lev << std::endl;
                    }
                }
            }
        }

        {
            std::string time_varying_indicators;
            for (const auto& name : tag_indicator_names) {
                ParmParse ppr(input_namespace + "." + name);
                const bool uses_field_test = std::any_of(refine_criteria_list.begin(), refine_criteria_list.end(),
                    [&] (const RefineRule& c) { return c.name == name && !c.conditions.empty(); });
                const bool moves = (ppr.countval("drift_velocity_x") > 0 || ppr.countval("drift_velocity_y") > 0);
                if (uses_field_test || moves || name == "storm_tracker") {
                    time_varying_indicators += " " + name;
                }
            }
            const bool grid3d_export_1 = (volume_type_1 == OutputFormat::Arrayfile) &&
                                  (m_volume_plot_stride_1 > 0 || m_volume_plot_period_1 > 0.0);
            const bool grid3d_export_2 = (volume_type_2 == OutputFormat::Arrayfile) &&
                                  (m_volume_plot_stride_2 > 0 || m_volume_plot_period_2 > 0.0);
            if (!time_varying_indicators.empty() && (grid3d_export_1 || grid3d_export_2)) {
                amrex::Abort("ArrayFile 3D plotfiles (sim.plotfile_type" + std::string(grid3d_export_1 ? "_1" : "_2") +
                             " = arrayfile) write only the fixed refinement regions, so they cannot be used"
                             " with refinement that changes during the run; refinement indicator(s)" +
                             time_varying_indicators + " test a field, track storms or move.  Use native AMReX"
                             " plotfiles, or refine only with fixed boxes or nest files");
            }
        }
    }
}
