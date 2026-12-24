#include <ATMSIM.H>

using namespace amrex;

void
ATMSIM::load_refine_box (std::string& refine_key_prefix, int& refine_box_index, RealBox& real_box)
{
    ParmParse ppr(refine_key_prefix);

    int lo_value_count      = ppr.countval("in_box_lo");
    int hi_value_count      = ppr.countval("in_box_hi");

    int lo_index_count      = ppr.countval("in_box_lo_indices");
    int hi_index_count      = ppr.countval("in_box_hi_indices");

    int lo_index_count_coarse = ppr.countval("in_box_lo_indices_crse");
    int hi_index_count_coarse = ppr.countval("in_box_hi_indices_crse");

    AMREX_ALWAYS_ASSERT( (lo_value_count      == hi_value_count)      && (lo_value_count      == 0 || lo_value_count      >= 2) );
    AMREX_ALWAYS_ASSERT( (lo_index_count      == hi_index_count)      && (lo_index_count      == 0 || lo_index_count      >= 2) );
    AMREX_ALWAYS_ASSERT( (lo_index_count_coarse == hi_index_count_coarse) && (lo_index_count_coarse == 0 || lo_index_count_coarse >= 2) );

    const Real* plo = geom[0].ProbLo();
    const Real* phi = geom[0].ProbHi();
    if ( !((lo_value_count >= AMREX_SPACEDIM-1 && lo_index_count == 0 && lo_index_count_coarse == 0) ||
           (lo_index_count >= AMREX_SPACEDIM-1 && lo_value_count == 0 && lo_index_count_coarse == 0) ||
           (lo_index_count ==              0   && lo_value_count == 0 && lo_index_count_coarse == 0) ||
           (lo_index_count_coarse >= AMREX_SPACEDIM-1 && lo_value_count == 0 && lo_index_count == 0)
        ) )
    {
        amrex::Abort("Must only specify box for refinement using real OR index space with fine/coarse grid indices");
    }

    refine_box_index = max_level;
    if (lo_value_count > 0) {
        ppr.queryAdd("max_level",refine_box_index);
    } else if (lo_index_count > 0 || lo_index_count_coarse > 0) {
        ppr.get("max_level",refine_box_index);
    }

    if (lo_value_count == 0 && lo_index_count == 0 && lo_index_count_coarse == 0) {
        return;
    }

    if (refine_box_index > max_level) {
        if (lo_value_count > 0) {
            refine_box_index = max_level;
        } else {
            amrex::Abort("Refinement indicator " + refine_key_prefix + " gives its box in index space at max_level = " +
                         std::to_string(refine_box_index) + ", above amr.max_level = " + std::to_string(max_level) +
                         "; give the box in real space (in_box_lo/in_box_hi), or the indices of a level this run has");
        }
    }

    if (refine_box_index < 1) {
        Print() << "Refinement indicator " << refine_key_prefix << " specifies max_level = " << refine_box_index
                << ", which refines nothing -- ignoring the box specified there" << std::endl;
        return;
    }

    if (lo_value_count > 0) {

        std::vector<Real> physical_lo(3), physical_hi(3);
        if (n_error_buf[0] != IntVect::TheZeroVector()) {
            amrex::Abort("Don't use n_error_buf > 0 when setting the box explicitly");
        }

        ppr.getarr("in_box_lo",physical_lo,0,lo_value_count);
        ppr.getarr("in_box_hi",physical_hi,0,hi_value_count);

        if (physical_lo[0] < plo[0]) physical_lo[0] = plo[0];
        if (physical_lo[1] < plo[1]) physical_lo[1] = plo[1];
        if (physical_hi[0] > phi[0]) physical_hi[0] = phi[0];
        if (physical_hi[1] > phi[1]) physical_hi[1] = phi[1];
        if (lo_value_count < AMREX_SPACEDIM) {
            physical_lo[2] = plo[2];
            physical_hi[2] = phi[2];
        }

        if (!(physical_lo[0] < physical_hi[0]) || !(physical_lo[1] < physical_hi[1]) || !(physical_lo[2] < physical_hi[2]) ||
            !(physical_lo[2] < phi[2]) || !(physical_hi[2] > plo[2])) {
            amrex::Abort("Refinement indicator " + refine_key_prefix + ": in_box_hi must exceed in_box_lo in"
                         " every direction, and the box must overlap the domain");
        }

        const Box& domain = geom[refine_box_index].Domain();

        real_box = RealBox(&(physical_lo[0]),&(physical_hi[0]));

        Print() << "Realbox read in and intersected laterally with domain is " << real_box << std::endl;

        boxes_per_level[refine_box_index] += 1;

        int ilo, jlo, klo;
        int ihi, jhi, khi;
        const auto* dx  = geom[refine_box_index].CellSize();
        ilo = static_cast<int>((physical_lo[0] - plo[0])/dx[0]);
        jlo = static_cast<int>((physical_lo[1] - plo[1])/dx[1]);
        ihi = static_cast<int>((physical_hi[0] - plo[0])/dx[0]-1);
        jhi = static_cast<int>((physical_hi[1] - plo[1])/dx[1]-1);
        if (SolverSettings::grid_kind != MeshType::UniformSpacing) {
            klo = domain.smallEnd(2) - 1;
            khi = domain.smallEnd(2) - 1;

            if (physical_lo[2] <= level_heights_stag[refine_box_index][domain.smallEnd(2)])
            {
                klo = domain.smallEnd(2);
            }
            else
            {
                for (int k=domain.smallEnd(2); k<=domain.bigEnd(2)+1; ++k) {
                    if (level_heights_stag[refine_box_index][k] > physical_lo[2]) {
                        klo = k-1;
                        break;
                    }
                }
            }
            AMREX_ASSERT(klo >= domain.smallEnd(2));

            if (physical_hi[2] >= level_heights_stag[refine_box_index][domain.bigEnd(2)+1])
            {
                khi = domain.bigEnd(2);
            }
            else
            {
                for (int k=klo+1; k<=domain.bigEnd(2)+1; ++k) {
                    if (level_heights_stag[refine_box_index][k] > physical_hi[2]) {
                        khi = k-1;
                        break;
                    }
                }
            }
            AMREX_ASSERT((khi <= domain.bigEnd(2)) && (khi > klo));

            real_box = RealBox(plo[0]+ ilo   *dx[0], plo[1]+ jlo   *dx[1], plo[2]+ klo   *dx[2],
                               plo[0]+(ihi+1)*dx[0], plo[1]+(jhi+1)*dx[1], plo[2]+(khi+1)*dx[2]);
        } else {
            klo = static_cast<int>((physical_lo[2] - plo[2])/dx[2]);
            khi = static_cast<int>((physical_hi[2] - plo[2])/dx[2]-1);
        }

        {
            const auto& rr = ref_ratio[refine_box_index-1];
            auto snap_down = [](int idx, int r) { return idx - (idx % r + r) % r; };
            auto snap_up = [](int exclusive_end, int r) {
                int rem = exclusive_end % r;
                return (rem == 0) ? exclusive_end - 1 : exclusive_end + (r - rem) - 1;
            };
            int ilo_before_snap = ilo, jlo_before_snap = jlo, klo_before_snap = klo;
            int ihi_before_snap = ihi, jhi_before_snap = jhi, khi_before_snap = khi;
            ilo = snap_down(ilo, rr[0]);
            jlo = snap_down(jlo, rr[1]);
            klo = snap_down(klo, rr[2]);
            ihi = snap_up(ihi+1, rr[0]);
            jhi = snap_up(jhi+1, rr[1]);
            khi = snap_up(khi+1, rr[2]);
            if (ilo != ilo_before_snap || ihi != ihi_before_snap ||
                jlo != jlo_before_snap || jhi != jhi_before_snap ||
                klo != klo_before_snap || khi != khi_before_snap) {
                amrex::Print() << "Refinement box indices binarize to ref_ratio alignment:\n"
                               << "  ilo: " << ilo_before_snap << " -> " << ilo
                               << "  ihi: " << ihi_before_snap << " -> " << ihi
                               << "  jlo: " << jlo_before_snap << " -> " << jlo
                               << "  jhi: " << jhi_before_snap << " -> " << jhi
                               << "  klo: " << klo_before_snap << " -> " << klo
                               << "  khi: " << khi_before_snap << " -> " << khi << "\n";
            }
        }

        Box bx(IntVect(ilo,jlo,klo),IntVect(ihi,jhi,khi));

        bool pbl_active = (solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::MYJ      ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::TWOHALF   ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::TWOHALF_EDMF ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::YSU      ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::MRF);

        if ( pbl_active && ( (physical_lo[2] > plo[2]) || (physical_hi[2] < phi[2]) ) ) {
            amrex::Print() << "PBL models need refinement boxes that go from the bottom to the top of the domain for calculation of BL_HEIGHT" << std::endl;
            amrex::Print() << "Please set in_box_lo to geometry.prob_lo in z and in_box_hi to geometry.prob_hi in z and try again" << std::endl;
            amrex::Abort();
        }

        saved_boxes_by_level[refine_box_index].push_back(bx);
        Print() << "Saving in 'boxes at level' as " << bx << std::endl;

    } else if (lo_index_count > 0) {

        std::vector<int> box_lo(3), box_hi(3);
        if (n_error_buf[0] != IntVect::TheZeroVector()) {
            amrex::Abort("Don't use n_error_buf > 0 when setting the box explicitly");
        }

        ppr.getarr("in_box_lo_indices",box_lo,0,lo_index_count);
        ppr.getarr("in_box_hi_indices",box_hi,0,hi_index_count);

        if (lo_index_count < AMREX_SPACEDIM) {
            box_lo[2] = geom[refine_box_index].Domain().smallEnd(2);
            box_hi[2] = geom[refine_box_index].Domain().bigEnd(2);
        }

        Box bx(IntVect(box_lo[0],box_lo[1],box_lo[2]),IntVect(box_hi[0],box_hi[1],box_hi[2]));
        const Box& domain = geom[refine_box_index].Domain();

        if (!bx.ok()) {
            amrex::Abort("Refinement indicator " + refine_key_prefix + ": in_box_hi_indices must be at least"
                         " in_box_lo_indices in every direction");
        }

        if (!domain.contains(bx)) {
            amrex::Print() << "\n";
            amrex::Print() << "Box specified       is " << bx << std::endl;
            amrex::Print() << "But domain at level is " << domain << std::endl;
            amrex::Error("Specified box doesn't fit in the domain");
        }

        const auto* dx  = geom[refine_box_index].CellSize();
        real_box = RealBox(plo[0]+ box_lo[0]   *dx[0], plo[1]+ box_lo[1]   *dx[1], plo[2]+ box_lo[2]   *dx[2],
                           plo[0]+(box_hi[0]+1)*dx[0], plo[1]+(box_hi[1]+1)*dx[1], plo[2]+(box_hi[2]+1)*dx[2]);

        Print() << "Reading " << bx << " at level " << refine_box_index << std::endl;
        boxes_per_level[refine_box_index] += 1;

        {
            const auto& rr = ref_ratio[refine_box_index-1];
            auto snap_down_fn = [](int idx, int r) { return idx - (idx % r + r) % r; };
            auto snap_up_fn = [](int exclusive_end, int r) {
                int rem = exclusive_end % r;
                return (rem == 0) ? exclusive_end - 1 : exclusive_end + (r - rem) - 1;
            };
            int lo_before_snap[3] = {box_lo[0], box_lo[1], box_lo[2]};
            int hi_before_snap[3] = {box_hi[0], box_hi[1], box_hi[2]};
            box_lo[0] = snap_down_fn(box_lo[0], rr[0]);
            box_lo[1] = snap_down_fn(box_lo[1], rr[1]);
            box_lo[2] = snap_down_fn(box_lo[2], rr[2]);
            box_hi[0] = snap_up_fn(box_hi[0]+1, rr[0]);
            box_hi[1] = snap_up_fn(box_hi[1]+1, rr[1]);
            box_hi[2] = snap_up_fn(box_hi[2]+1, rr[2]);
            if (box_lo[0] != lo_before_snap[0] || box_hi[0] != hi_before_snap[0] ||
                box_lo[1] != lo_before_snap[1] || box_hi[1] != hi_before_snap[1] ||
                box_lo[2] != lo_before_snap[2] || box_hi[2] != hi_before_snap[2]) {
                amrex::Print() << "Refinement box indices binarize to ref_ratio alignment:\n"
                               << "  ilo: " << lo_before_snap[0] << " -> " << box_lo[0]
                               << "  ihi: " << hi_before_snap[0] << " -> " << box_hi[0]
                               << "  jlo: " << lo_before_snap[1] << " -> " << box_lo[1]
                               << "  jhi: " << hi_before_snap[1] << " -> " << box_hi[1]
                               << "  klo: " << lo_before_snap[2] << " -> " << box_lo[2]
                               << "  khi: " << hi_before_snap[2] << " -> " << box_hi[2] << "\n";
            }
            bx = Box(IntVect(box_lo[0],box_lo[1],box_lo[2]),
                     IntVect(box_hi[0],box_hi[1],box_hi[2]));
        }

        bool pbl_active = (solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::MYJ      ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::TWOHALF   ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::TWOHALF_EDMF ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::YSU      ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::MRF);

        if ( pbl_active && ( (box_lo[2] > 0) || (box_hi[2] < domain.bigEnd(2)) ) ) {
            amrex::Print() << "PBL models need refinement boxes that go from the bottom to the top of the domain for calculation of BL_HEIGHT" << std::endl;
            amrex::Print() << "Please set in_box_lo_indices to 0 in z and in_box_hi_indices to amr.n_cell-1 in z and try again" << std::endl;
            amrex::Abort();
        }

        saved_boxes_by_level[refine_box_index].push_back(bx);
        Print() << "Saving in 'boxes at level' as " << bx << std::endl;

    } else if (lo_index_count_coarse > 0) {

        std::vector<int> box_lo(3), box_hi(3);
        if (n_error_buf[0] != IntVect::TheZeroVector()) {
            amrex::Abort("Don't use n_error_buf > 0 when setting the box explicitly");
        }

        ppr.getarr("in_box_lo_indices_crse",box_lo,0,lo_index_count_coarse);
        ppr.getarr("in_box_hi_indices_crse",box_hi,0,hi_index_count_coarse);

        if (lo_index_count_coarse < AMREX_SPACEDIM) {
            box_lo[2] = geom[refine_box_index-1].Domain().smallEnd(2);
            box_hi[2] = geom[refine_box_index-1].Domain().bigEnd(2);
        }

        Box bx(IntVect(box_lo[0],box_lo[1],box_lo[2]),IntVect(box_hi[0],box_hi[1],box_hi[2]));

        if (!bx.ok()) {
            amrex::Abort("Refinement indicator " + refine_key_prefix + ": in_box_hi_indices_crse must be at least"
                         " in_box_lo_indices_crse in every direction");
        }

        if (!geom[refine_box_index-1].Domain().contains(bx)) {
            amrex::Print() << "\n";
            amrex::Print() << "(Coarse) Box specified       is " << bx << std::endl;
            amrex::Print() << "But (coarse) domain at level is " << geom[refine_box_index-1].Domain() << std::endl;
            amrex::Error("Specified box doesn't fit in the domain");
        }

        bx.refine(ref_ratio[refine_box_index-1]);

        const auto* dx  = geom[refine_box_index-1].CellSize();

        real_box = RealBox(plo[0]+ box_lo[0]   *dx[0], plo[1]+ box_lo[1]   *dx[1], plo[2]+ box_lo[2]   *dx[2],
                           plo[0]+(box_hi[0]+1)*dx[0], plo[1]+(box_hi[1]+1)*dx[1], plo[2]+(box_hi[2]+1)*dx[2]);

        Print() << "Reading " << bx << " at level " << refine_box_index << std::endl;
        boxes_per_level[refine_box_index] += 1;
        bool pbl_active = (solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::MYJ      ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::TWOHALF   ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::TWOHALF_EDMF ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::YSU      ||
                          solveConfig.turbSettings[refine_box_index].pbl_scheme == LayerScheme::MRF);

        const Box& domain = geom[refine_box_index-1].Domain();
        if ( pbl_active && ( (box_lo[2] > 0) || (box_hi[2] < domain.bigEnd(2)) ) ) {
            amrex::Print() << "PBL models need refinement boxes that go from the bottom to the top of the domain for calculation of BL_HEIGHT" << std::endl;
            amrex::Print() << "Please set in_box_lo_indices_crse to 0 in z and in_box_hi_indices_crse  to amr.n_cell-1 in z and try again" << std::endl;
            amrex::Abort();
        }

        saved_boxes_by_level[refine_box_index].push_back(bx);
        Print() << "Saving in 'boxes at level' as " << bx << std::endl;
    }
}

void
ATMSIM::refine_box_shift (const std::string& refine_key_prefix, const double time, Real& offset_x, Real& offset_y)
{
    ParmParse ppr(refine_key_prefix);

    Vector<double> drift_begin_time, drift_end_time;
    ppr.queryarr("drift_begin_time", drift_begin_time);
    ppr.queryarr("drift_end_time" ,  drift_end_time);
    const int ni = static_cast<int>(drift_begin_time.size());
    const int nj = static_cast<int>(drift_end_time.size());
    if (ni != nj) {
        amrex::Print() << "Must be same number of start times as stop times for moving grids" << std::endl;
        amrex::Abort();
    }
    for (int i = 0; i < ni; i++) {
        if (drift_end_time[i] <= drift_begin_time[i]) {
            amrex::Print() << "start time for interval " << i << " is " << drift_begin_time[i] << std::endl;
            amrex::Print() << "stop  time for interval " << i << " is " << drift_end_time[i]  << std::endl;
            amrex::Abort("moving grid: stop time must be greater than start time");
        }
    }
    for (int i = 1; i < ni; i++) {
        if (drift_begin_time[i] < drift_end_time[i-1]) {
            amrex::Print() << "start time for interval " << i   << " is " << drift_begin_time[i] << std::endl;
            amrex::Print() << "stop  time for interval " << i-1 << " is " << drift_end_time[i-1]  << std::endl;
            amrex::Abort("moving grid: stop time must be less than start time of the next interval");
        }
    }

    Vector<Real> drift_velocity_x, drift_velocity_y;
    ppr.queryarr("drift_velocity_x", drift_velocity_x);
    ppr.queryarr("drift_velocity_y", drift_velocity_y);
    const int ni2 = static_cast<int>(drift_velocity_x.size());
    const int nj2 = static_cast<int>(drift_velocity_y.size());
    if (ni2 != nj2 ) {
        amrex::Print() << "Must be same number of speeds in x- and y-directions" << std::endl;
        amrex::Abort();
    }
    if (ni != ni2 ) {
        amrex::Print() << "Must be same number of speeds as time intervals" << std::endl;
        amrex::Abort();
    }

    offset_x = zero;
    offset_y = zero;

    for (int i = 0; i < ni; i++) {
        if (time > drift_begin_time[i]) {
            offset_x += drift_velocity_x[i] * static_cast<Real>(std::min(time,drift_end_time[i]) - drift_begin_time[i]);
            offset_y += drift_velocity_y[i] * static_cast<Real>(std::min(time,drift_end_time[i]) - drift_begin_time[i]);
        }
    }
}
