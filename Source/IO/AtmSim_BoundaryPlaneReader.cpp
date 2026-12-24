#include "AMReX_Gpu.H"
#include "AtmSim_Constants.H"
#include "AMReX_ParmParse.H"
#include <AMReX_PlotFileUtil.H>
#include "AtmSim_BoundaryPlaneReader.H"
#include "AtmSim_IndexMap.H"
#include "AMReX_MultiFabUtil.H"
#include "ATMSIM_STATE_LAW.H"

using namespace amrex;

AMREX_FORCE_INLINE
int nearest_sample_index (const Vector<double>& vec, const double value)
{
    auto const it = std::upper_bound(vec.begin(), vec.end(), value);
    if (it == vec.end()) {
        AMREX_ALWAYS_ASSERT(!vec.empty() && value <= vec.back());
        return std::max(static_cast<int>(vec.size()) - 2, 0);
    }

    const int idx = static_cast<int>(std::distance(vec.begin(), it));
    return std::max(idx - 1, 0);
}

AMREX_FORCE_INLINE
IntVect offset (const int face_dir, const int normal)
{
    IntVect offset(IntVect::TheDimensionVector(normal));
    if (face_dir == 1) {
        for (auto& o : offset) {
            o *= -1;
        }
    }
    return offset;
}

void BoundaryPlaneReader::allocate_level_storage (int  )
{
    Print() << "BoundaryPlaneReader::allocate_level_storage" << std::endl;
    int ncomp = BoundaryFieldIds::NumTypes;
    const Box& domain = m_geom.Domain();
    for (OrientationIter oit; oit != nullptr; ++oit) {
        auto ori = oit();
        if (ori.coordDir() < 2) {

            m_plane_n[ori]        = std::make_unique<PlaneList>();
            m_plane_np1[ori]      = std::make_unique<PlaneList>();
            m_plane_np2[ori]      = std::make_unique<PlaneList>();
            m_plane_interp[ori]   = std::make_unique<PlaneList>();
            m_plane_tendency[ori] = std::make_unique<PlaneList>();

            const auto& lo = domain.loVect();
            const auto& hi = domain.hiVect();

            IntVect plo(lo);
            IntVect phi(hi);
            const int normal = ori.coordDir();
            plo[normal] = ori.isHigh() ? hi[normal] - (m_inner_width - 1) : lo[normal] - m_outer_width;
            phi[normal] = ori.isHigh() ? hi[normal] + (m_outer_width   ) : lo[normal] + (m_inner_width - 1);
            const Box pbx(plo, phi);
            m_plane_n[ori]->push_back(FArrayBox(pbx, ncomp));
            m_plane_np1[ori]->push_back(FArrayBox(pbx, ncomp));
            m_plane_np2[ori]->push_back(FArrayBox(pbx, ncomp));
            m_plane_interp[ori]->push_back(FArrayBox(pbx, ncomp));
            m_plane_tendency[ori]->push_back(FArrayBox(pbx, ncomp));
        }
    }
}

Vector<std::unique_ptr<PlaneList>>&
BoundaryPlaneReader::interp_in_time (const double& req_time_in)
{
    const double eps  = 1.0e-8 * (m_time_next2 - m_time_prev);
    AMREX_ALWAYS_ASSERT(m_time_prev - eps <= req_time_in && req_time_in <= m_time_next2 + eps);
    const double time = std::min(std::max(req_time_in, m_time_prev), m_time_next2);


    if (time == m_interp_time) {
        return m_plane_interp;

    } else {

        m_interp_time = time;

        if (time < m_time_next) {
            for (OrientationIter oit; oit != nullptr; ++oit) {
                auto ori = oit();
                if (ori.coordDir() < 2) {
                    const int nlevels = static_cast<int>(m_plane_n[ori]->size());
                    for (int lev = 0; lev < nlevels; ++lev) {
                        const auto& slice_n   = (*m_plane_n[ori])[lev];
                        const auto& slice_np1 = (*m_plane_np1[ori])[lev];
                        auto& slice_interp = (*m_plane_interp[ori])[lev];
                        slice_interp.linInterp<RunOn::Device>(slice_n, 0, slice_np1, 0,
                                                      static_cast<Real>(m_time_prev), static_cast<Real>(m_time_next),
                                                      static_cast<Real>(m_interp_time),
                                                      slice_n.box(), 0, slice_interp.nComp());
                    }
                }
            }
        } else {
            for (OrientationIter oit; oit != nullptr; ++oit) {
                auto ori = oit();
                if (ori.coordDir() < 2) {
                    const int nlevels = static_cast<int>(m_plane_n[ori]->size());
                    for (int lev = 0; lev < nlevels; ++lev) {
                        const auto& slice_np1 = (*m_plane_np1[ori])[lev];
                        const auto& slice_np2 = (*m_plane_np2[ori])[lev];
                        auto& slice_interp = (*m_plane_interp[ori])[lev];
                        slice_interp.linInterp<RunOn::Device>(slice_np1, 0, slice_np2, 0,
                                                      static_cast<Real>(m_time_next), static_cast<Real>(m_time_next2),
                                                      static_cast<Real>(m_interp_time),
                                                      slice_np1.box(), 0, slice_interp.nComp());
                    }
                }
            }
        }
    }
    return m_plane_interp;
}

Vector<std::unique_ptr<PlaneList>>&
BoundaryPlaneReader::tendency_for_time (const double& req_time_in)
{
    const double eps  = 1.0e-8 * (m_time_next2 - m_time_prev);
    AMREX_ALWAYS_ASSERT(m_time_prev - eps <= req_time_in && req_time_in <= m_time_next2 + eps);
    const double time = std::min(std::max(req_time_in, m_time_prev), m_time_next2);

    if (time < m_time_next) {
        Real idt = static_cast<Real>(1.0 / (m_time_next - m_time_prev));
        for (OrientationIter oit; oit != nullptr; ++oit) {
            auto ori = oit();
            if (ori.coordDir() < 2) {
                const int nlevels = static_cast<int>(m_plane_n[ori]->size());
                for (int lev = 0; lev < nlevels; ++lev) {
                    auto& tendency_fab = (*m_plane_tendency[ori])[lev];
                    Box bx     = tendency_fab.box();
                    int ncomp  = tendency_fab.nComp();

                    const auto& slice_tendency   = tendency_fab.array();
                    const auto& slice_n   = (*m_plane_n[ori])[lev].array();
                    const auto& slice_np1 = (*m_plane_np1[ori])[lev].array();
                    ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                    {
                        slice_tendency(i,j,k,n) = (slice_np1(i,j,k,n) - slice_n(i,j,k,n)) * idt;
                    });
                }
            }
        }
    } else {
        Real idt = static_cast<Real>(1.0 / (m_time_next2 - m_time_next));
        for (OrientationIter oit; oit != nullptr; ++oit) {
            auto ori = oit();
            if (ori.coordDir() < 2) {
                const int nlevels = static_cast<int>(m_plane_n[ori]->size());
                for (int lev = 0; lev < nlevels; ++lev) {
                    auto& tendency_fab = (*m_plane_tendency[ori])[lev];
                    Box bx     = tendency_fab.box();
                    int ncomp  = tendency_fab.nComp();

                    const auto& slice_tendency   = tendency_fab.array();
                    const auto& slice_np1 = (*m_plane_np1[ori])[lev].array();
                    const auto& slice_np2 = (*m_plane_np2[ori])[lev].array();
                    ParallelFor(bx, ncomp, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
                    {
                        slice_tendency(i,j,k,n) = (slice_np2(i,j,k,n) - slice_np1(i,j,k,n)) * idt;
                    });
                }
            }
        }
    }

    return m_plane_tendency;
}

BoundaryPlaneReader::BoundaryPlaneReader (const Geometry& geom, const Real& rdOverCp_in)
:
    m_geom(geom),
    m_rdOverCp(rdOverCp_in)
{
    ParmParse pp("sim");

    pp.queryAdd("in_rad",m_inner_width);

    pp.queryAdd("use_file_driven_bcs", m_use_file_driven_bcs);

    last_file_index = -1;

    m_interp_time = -1.0;

    pp.get("bndry_file", m_source_path);

    velocity_in_file     = 0;
    density_in_file      = 0;
    temperature_in_file  = 0;
    theta_in_file        = 0;
    scalar_in_file       = 0;
    q1_in_file           = 0;
    q2_in_file           = 0;
    KE_in_file           = 0;

    if (pp.contains("bndry_input_var_names"))
    {
        int num_var_names = pp.countval("bndry_input_var_names");
        m_var_names.resize(num_var_names);
        pp.queryarr("bndry_input_var_names",m_var_names,0,num_var_names);
        for (int i = 0; i < m_var_names.size(); i++) {
            if (m_var_names[i] == "velocity")     velocity_in_file = 1;
            if (m_var_names[i] == "density")      density_in_file = 1;
            if (m_var_names[i] == "temperature")  temperature_in_file = 1;
            if (m_var_names[i] == "pottemp")        theta_in_file = 1;
            if (m_var_names[i] == "scalar")       scalar_in_file = 1;
            if (m_var_names[i] == "qv")           q1_in_file = 1;
            if (m_var_names[i] == "qc")           q2_in_file = 1;
            if (m_var_names[i] == "ke")           KE_in_file = 1;
            if (plane_component_index(m_var_names[i]) < 0) {
                Abort("sim.bndry_input_var_names: unknown variable \"" + m_var_names[i] +
                      "\"; the names read are velocity, density, temperature, pottemp, scalar, qv, qc and ke");
            }
        }
        if constexpr (NTRACERS > 1) {
            if (scalar_in_file) {
                Print() << "WARNING: sim.bndry_input_var_names reads \"scalar\": the plane of the first "
                        << "passive scalar (rhoadv_0) fills all " << NTRACERS << " passive scalars at the "
                        << "ingested faces, the extra ones (such as dust or smoke) included" << std::endl;
            }
        }
        if (temperature_in_file && !density_in_file && !m_use_file_driven_bcs) {
            Abort("sim.bndry_input_var_names reads temperature but not density: pottemp cannot be "
                  "recovered from temperature without the density planes.  Add density to "
                  "sim.bndry_input_var_names (and to the writer's sim.bndry_output_var_names), "
                  "or write and read pottemp instead of temperature");
        }
    }

    m_time_table_path = m_source_path + "/time.dat";

    int size = 2*AMREX_SPACEDIM;
    m_plane_n.resize(size);
    m_plane_np1.resize(size);
    m_plane_np2.resize(size);
    m_plane_interp.resize(size);
    m_plane_tendency.resize(size);
}

void BoundaryPlaneReader::load_time_table ()
{
    BL_PROFILE("ATMSIM::BoundaryPlaneReader::load_time_table");

    int time_list_length = 0;

    if (ParallelDescriptor::IOProcessor()) {

        std::string line;
        std::ifstream time_list_stream(m_time_table_path);
        if (!time_list_stream.good()) {
            Abort("Cannot find time file: " + m_time_table_path);
        }
        while (std::getline(time_list_stream, line)) {
            ++time_list_length;
        }

        time_list_stream.close();
    }

    ParallelDescriptor::Bcast(
        &time_list_length, 1,
        ParallelDescriptor::IOProcessorNumber(),
        ParallelDescriptor::Communicator());

    m_input_times.resize(time_list_length);
    m_input_steps.resize(time_list_length);

    if (ParallelDescriptor::IOProcessor()) {
        std::ifstream time_list_stream(m_time_table_path);
        for (int i = 0; i < time_list_length; ++i) {
            time_list_stream >> m_input_steps[i] >> m_input_times[i];
        }
        for (int i = 1; i < time_list_length; ++i) {
            if (m_input_steps[i] <= m_input_steps[i-1])
                Error("Bad timestep in time.dat file");
            if (m_input_times[i] <= m_input_times[i-1])
                Error("Bad time in time.dat file");
        }
        time_list_stream.close();
    }

    ParallelDescriptor::Bcast(
        m_input_steps.data(), time_list_length,
        ParallelDescriptor::IOProcessorNumber(),
        ParallelDescriptor::Communicator());

    ParallelDescriptor::Bcast(
        m_input_times.data(), time_list_length,
        ParallelDescriptor::IOProcessorNumber(),
        ParallelDescriptor::Communicator());

    int lev = 0;
    allocate_level_storage(lev);
    Print() << "Successfully read time file and allocated data" << std::endl;
}

void BoundaryPlaneReader::ingest_input_files (double time,
                                        double dt,
                                        Array<Array<Real, AMREX_SPACEDIM*2>,AMREX_SPACEDIM+NBOUNDARY_max> m_bc_fixed_vals)
{
    BL_PROFILE("ATMSIM::BoundaryPlaneReader::ingest_input_files");

    const int num_time_intervals = std::max(static_cast<int>(m_input_times.size()) - 1, 1);
    const double eps = 1.0e-8 * (m_input_times.back() - m_input_times[0]) / num_time_intervals;
    AMREX_ALWAYS_ASSERT((m_input_times[0] - eps <= time) && (time <= m_input_times.back() + eps));
    AMREX_ALWAYS_ASSERT((m_input_times[0] - eps <= time+dt) && (time+dt <= m_input_times.back() + eps));

    int ncomp = 1;

    const Box& domain = m_geom.Domain();
    BoxArray ba(domain);
    DistributionMapping dm{ba};
    BndryRegister lateral_init_reg(ba, dm, m_inner_width, m_outer_width, m_pad_width, ncomp);
    lateral_init_reg.setVal(sentinel_large_value);

    if (last_file_index == -1)
    {
        int init_file_index = 0;
        read_file(init_file_index,m_plane_n     ,m_bc_fixed_vals);
        read_file(init_file_index,m_plane_interp,m_bc_fixed_vals);
        m_time_prev = m_input_times[init_file_index];

        init_file_index = 1;
        read_file(init_file_index,m_plane_np1,m_bc_fixed_vals);
        m_time_next = m_input_times[init_file_index];

        init_file_index = 2;
        read_file(init_file_index,m_plane_np2,m_bc_fixed_vals);
        m_time_next2 = m_input_times[init_file_index];

        last_file_index = init_file_index;
    }

    const int idx = nearest_sample_index(m_input_times, time);

    while (idx >= last_file_index-1 && last_file_index != m_input_times.size()-1) {
        int next_file_index = last_file_index+1;

        for (OrientationIter oit; oit != nullptr; ++oit) {
            auto ori = oit();
            std::swap(m_plane_n[ori]  ,m_plane_np1[ori]);
            std::swap(m_plane_np1[ori],m_plane_np2[ori]);
        }

        m_time_prev   = m_time_next;
        m_time_next = m_time_next2;
        m_time_next2 = m_input_times[next_file_index];

        read_file(next_file_index,m_plane_np2,m_bc_fixed_vals);
        last_file_index = next_file_index;
    }

    AMREX_ASSERT(time    >= m_time_prev - eps && time    <= m_time_next2 + eps);
    AMREX_ASSERT(time+dt >= m_time_prev - eps && time+dt <= m_time_next2 + eps);
}

void BoundaryPlaneReader::read_file (const int idx,
                                 Vector<std::unique_ptr<PlaneList>>& plane_fill_target,
                                 Array<Array<Real, AMREX_SPACEDIM*2>,AMREX_SPACEDIM+NBOUNDARY_max> m_bc_fixed_vals)
{
    if (idx >= m_input_steps.size()) {
        Print() << "Asking for index " << idx << " but m_input_steps only has size " << m_input_steps.size() << std::endl;
        Abort();
    }
    const int t_steps_now = m_input_steps[idx];
    const std::string snapshot_dir_name = m_source_path + Concatenate("/bndry_output", t_steps_now);

    const std::string level_prefix = "Level_";
    const int lev = 0;

    const Box& domain = m_geom.Domain();
    BoxArray ba(domain);
    DistributionMapping dm{ba};

    GpuArray<GpuArray<Real, AMREX_SPACEDIM*2>, AMREX_SPACEDIM+NBOUNDARY_max> dirichlet_vals_d;

    for (int i = 0; i < BoundaryFieldIds::NumTypes; i++)
    {
        for (OrientationIter oit; oit != nullptr; ++oit) {
            auto ori = oit();
            dirichlet_vals_d[i][ori] = m_bc_fixed_vals[i][ori];
        }
    }

    int density_var_index = -1;
    for (int i = 0; i < m_var_names.size(); i++)
    {
       if (m_var_names[i] == "density") density_var_index = i;
    }

    int bc_comp_count = BoundaryFieldIds::NumTypes;
    for (OrientationIter oit; oit != nullptr; ++oit) {
        auto ori = oit();
        if (ori.coordDir() < 2) {
            FArrayBox& d = (*plane_fill_target[ori])[lev];
            const auto& bx = d.box();
            Array4<Real> field_arr = d.array();
            ParallelFor(
                bx, bc_comp_count, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                field_arr(i,j,k,n) = zero;
            });
        }
    }

    BndryRegister lateral_density_reg(ba, dm, m_inner_width, m_outer_width, m_pad_width, 1);
    lateral_density_reg.setVal(sentinel_large_value);
    if (density_var_index >= 0) {
        std::string density_file_prefix = MultiFabFileFullPrefix(lev, snapshot_dir_name, level_prefix, "density");
        for (OrientationIter oit; oit != nullptr; ++oit) {
              auto ori = oit();
              if (ori.coordDir() < 2) {
                  std::string density_face_file = Concatenate(density_file_prefix + '_', ori, 1);
                  lateral_density_reg[ori].read(density_face_file);
              }
        }
    }

    BndryRegister lateral_qv_reg(ba, dm, m_inner_width, m_outer_width, m_pad_width, 1);
    lateral_qv_reg.setVal(zero);
    if (temperature_in_file && q1_in_file && !m_use_file_driven_bcs) {
        std::string qv_file_prefix = MultiFabFileFullPrefix(lev, snapshot_dir_name, level_prefix, "qv");
        for (OrientationIter oit; oit != nullptr; ++oit) {
              auto ori = oit();
              if (ori.coordDir() < 2) {
                  std::string qv_face_file = Concatenate(qv_file_prefix + '_', ori, 1);
                  lateral_qv_reg[ori].read(qv_face_file);
              }
        }
    }

    if (temperature_in_file && !q1_in_file && !m_use_file_driven_bcs) {
        const std::string qv_header_file = Concatenate(MultiFabFileFullPrefix(lev, snapshot_dir_name, level_prefix, "qv") + '_',
                                                  Orientation(0, Orientation::low), 1) + "_H";
        if (FileExists(qv_header_file)) {
            Abort("sim.bndry_input_var_names reads temperature but not qv, and " + m_source_path +
                  " holds qv planes: the writer was moisture_flag, so its temperature includes qv.  Add qv to"
                  " sim.bndry_input_var_names, or write and read pottemp instead of temperature");
        }
    }

    bool direct_bcs = m_use_file_driven_bcs;

    for (int ivar = 0; ivar < m_var_names.size(); ivar++)
    {
        std::string var_name = m_var_names[ivar];

        std::string var_file_prefix = MultiFabFileFullPrefix(lev, snapshot_dir_name, level_prefix, var_name);

        int ncomp;
        if (var_name == "velocity") {
            ncomp = AMREX_SPACEDIM;
        } else {
            ncomp = 1;
        }

        const int dst_comp_offset = plane_component_index(var_name);


        BndryRegister bndry(ba, dm, m_inner_width, m_outer_width, m_pad_width, ncomp);
        bndry.setVal(sentinel_large_value);

        for (OrientationIter oit; oit != nullptr; ++oit) {
          auto ori = oit();
          if (ori.coordDir() < 2) {

            std::string var_face_file = Concatenate(var_file_prefix + '_', ori, 1);
            bndry[ori].read(var_face_file);

            int normal = ori.coordDir();
            IntVect plane_index_shift = offset(ori.faceDir(), normal);
            if (direct_bcs) { plane_index_shift = IntVect(0); }

            const auto& bbx = (*plane_fill_target[ori])[lev].box();

            MultiFab lateral_fill_mf(
                bndry[ori].boxArray(), bndry[ori].DistributionMap(),
                ncomp, 0, MFInfo());

            for (MFIter mfi(lateral_fill_mf); mfi.isValid(); ++mfi) {

                const auto& vbx = mfi.validbox();
                const auto& lateral_read_arr   = bndry[ori].array(mfi);
                const auto& lateral_read_density_arr = lateral_density_reg[ori].array(mfi);
                const auto& lateral_read_qv_arr = lateral_qv_reg[ori].array(mfi);
                const auto& lateral_fill_arr     = lateral_fill_mf.array(mfi);

                const auto& bx = bbx & vbx;
                if (bx.isEmpty()) {
                    continue;
                }

                Box bx_halo = bx;
                Box bx_int   = bx;
                if (ori.isLow()) {
                    bx_halo.setBig  (normal, domain.smallEnd(normal) - 1);
                    bx_int  .setSmall(normal, domain.smallEnd(normal));
                } else {
                    bx_halo.setSmall(normal, domain.bigEnd(normal) + 1);
                    bx_int  .setBig  (normal, domain.bigEnd(normal));
                }
                const IntVect v_offset_int = -plane_index_shift;


                Real rdOverCp = m_rdOverCp;
                if (density_var_index >= 0) {
                  if (var_name == "temperature") {
                    ParallelFor(
                        bx_halo, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                             Real R1 =  lateral_read_density_arr(i, j, k, 0);
                             Real R2 =  lateral_read_density_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2],0);
                             Real T1 =  lateral_read_arr(i, j, k, 0);
                             Real T2 =  lateral_read_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2],0);
                             Real Q1  = lateral_read_qv_arr(i, j, k, 0);
                             Real Q2  = lateral_read_qv_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2],0);
                             Real Th1 = getThetaFromRhoTemp(R1,T1,rdOverCp,Q1);
                             Real Th2 = getThetaFromRhoTemp(R2,T2,rdOverCp,Q2);
                             lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                                                     half_value * (R1*Th1 + R2*Th2);
                        });
                  } else if (var_name == "pottemp" || var_name == "ke" || var_name == "scalar" ||
                             var_name == "qv"    || var_name == "qc") {
                    ParallelFor(
                        bx_halo, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                             Real R1 =  lateral_read_density_arr(i, j, k, 0);
                             Real R2 =  lateral_read_density_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2],0);
                             lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                 half_value * ( R1 * lateral_read_arr(i, j, k, 0) +
                                         R2 * lateral_read_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2], 0));
                        });
                   } else if (var_name == "density") {
                    ParallelFor(
                        bx_halo, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                    half_value * ( lateral_read_arr(i, j, k, 0) +
                                            lateral_read_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2], 0));
                        });
                   }
                } else {
                  if (var_name == "temperature") {
                    ParallelFor(
                        bx_halo, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                             Real R1  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                             Real R2  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                             Real T1  = lateral_read_arr(i, j, k, 0);
                             Real T2  = lateral_read_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2], 0);
                             Real Q1  = lateral_read_qv_arr(i, j, k, 0);
                             Real Q2  = lateral_read_qv_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2],0);
                             Real Th1 = getThetaFromRhoTemp(R1,T1,rdOverCp,Q1);
                             Real Th2 = getThetaFromRhoTemp(R2,T2,rdOverCp,Q2);
                             lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                                                     half_value * (R1*Th1 + R2*Th2);
                        });
                  } else if (var_name == "pottemp" || var_name == "ke" || var_name == "scalar" ||
                             var_name == "qv"    || var_name == "qc") {
                      ParallelFor(
                        bx_halo, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                             Real R1  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                             Real R2  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                             lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                half_value * (R1 * lateral_read_arr(i, j, k, 0) +
                                       R2 * lateral_read_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2], 0));
                        });
                  }
                }

                if (var_name == "velocity") {
                    ParallelFor(
                        bx_halo, ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                                lateral_fill_arr(i, j, k, n) = (direct_bcs) ? lateral_read_arr(i, j, k, n) :
                                  half_value * (lateral_read_arr(i, j, k, n) +
                                         lateral_read_arr(i+plane_index_shift[0],j+plane_index_shift[1],k+plane_index_shift[2], n));
                        });
                }

                if (density_var_index >= 0) {
                    if (var_name == "temperature") {
                        ParallelFor(
                            bx_int, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                 Real R1 =  lateral_read_density_arr(i, j, k, 0);
                                 Real R2 =  lateral_read_density_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2],0);
                                 Real T1 =  lateral_read_arr(i, j, k, 0);
                                 Real T2 =  lateral_read_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2],0);
                                 Real Q1  = lateral_read_qv_arr(i, j, k, 0);
                                 Real Q2  = lateral_read_qv_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2],0);
                                 Real Th1 = getThetaFromRhoTemp(R1,T1,rdOverCp,Q1);
                                 Real Th2 = getThetaFromRhoTemp(R2,T2,rdOverCp,Q2);
                                 lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                                                         half_value * (R1*Th1 + R2*Th2);
                            });
                    } else if (var_name == "pottemp" || var_name == "ke" || var_name == "scalar" ||
                               var_name == "qv"    || var_name == "qc") {
                        ParallelFor(
                            bx_int, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                 Real R1 =  lateral_read_density_arr(i, j, k, 0);
                                 Real R2 =  lateral_read_density_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2],0);
                                 lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                     half_value * ( R1 * lateral_read_arr(i, j, k, 0) +
                                             R2 * lateral_read_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2], 0));
                            });
                    } else if (var_name == "density") {
                        ParallelFor(
                            bx_int, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                    lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                        half_value * ( lateral_read_arr(i, j, k, 0) +
                                                lateral_read_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2], 0));
                            });
                    }
                } else {
                    if (var_name == "temperature") {
                        ParallelFor(
                            bx_int, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                 Real R1  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                                 Real R2  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                                 Real T1  = lateral_read_arr(i, j, k, 0);
                                 Real T2  = lateral_read_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2], 0);
                                 Real Q1  = lateral_read_qv_arr(i, j, k, 0);
                                 Real Q2  = lateral_read_qv_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2],0);
                                 Real Th1 = getThetaFromRhoTemp(R1,T1,rdOverCp,Q1);
                                 Real Th2 = getThetaFromRhoTemp(R2,T2,rdOverCp,Q2);
                                 lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                                                         half_value * (R1*Th1 + R2*Th2);
                            });
                    } else if (var_name == "pottemp" || var_name == "ke" || var_name == "scalar" ||
                               var_name == "qv"    || var_name == "qc") {
                          ParallelFor(
                            bx_int, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                                 Real R1  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                                 Real R2  = dirichlet_vals_d[BoundaryFieldIds::ConsDensity_bc_comp][ori];
                                 lateral_fill_arr(i, j, k, 0) = (direct_bcs) ? lateral_read_arr(i, j, k, 0) :
                                    half_value * (R1 * lateral_read_arr(i, j, k, 0) +
                                           R2 * lateral_read_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2], 0));
                            });
                    }
                }

                if (var_name == "velocity") {
                    ParallelFor(
                        bx_int, ncomp, [=] AMREX_GPU_DEVICE(int i, int j, int k, int n) noexcept {
                                lateral_fill_arr(i, j, k, n) = (direct_bcs) ? lateral_read_arr(i, j, k, n) :
                                  half_value * (lateral_read_arr(i, j, k, n) +
                                         lateral_read_arr(i+v_offset_int[0],j+v_offset_int[1],k+v_offset_int[2], n));
                        });
                }

            }
            lateral_fill_mf.copyTo((*plane_fill_target[ori])[lev], 0, dst_comp_offset, ncomp);
          }
        }
    }
}
