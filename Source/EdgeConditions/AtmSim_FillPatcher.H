#ifndef ATMSIM_GHOSTFILLER_H_
#define ATMSIM_GHOSTFILLER_H_

#include <AMReX_FillPatchUtil.H>
#include <AMReX_Interp_C.H>
#include <AMReX_MFInterp_C.H>

class AtmSimGhostFiller
{
public:

    AtmSimGhostFiller (amrex::BoxArray const& fba, amrex::DistributionMapping const& fdm,
                    amrex::Geometry const& fgeom,
                    amrex::BoxArray const& cba, amrex::DistributionMapping const& cdm,
                    amrex::Geometry const& cgeom,
                    int nghost, int ghost_set_width, int ncomp, amrex::InterpBase* interp);

    void Define (amrex::BoxArray const& fba, amrex::DistributionMapping const& fdm,
                 amrex::Geometry const& fgeom,
                 amrex::BoxArray const& cba, amrex::DistributionMapping const& cdm,
                 amrex::Geometry const& cgeom,
                 int nghost, int ghost_set_width, int ncomp,
                 amrex::InterpBase* interp);

    void BuildMask (amrex::BoxArray const& fba, int nghost, int ghost_set_width);

    void RecordCoarseSnapshots (amrex::Vector<amrex::MultiFab const*> const& crse_data,
                             amrex::Vector<double> const& coarse_time_stamps);

    void InterpFace (amrex::MultiFab& fine,
                     amrex::MultiFab const& crse,
                     int fill_mask_value);

    void CellCenteredInterp (amrex::MultiFab& fine,
                     amrex::MultiFab const& crse,
                     amrex::Vector<amrex::BCRec> const& bcr,
                     int fill_mask_value);

    int SetRegionValue () { return m_set_region_value; }

    void ConfigureWallModel (bool on, amrex::Real z0, amrex::MultiFab const* wall_blanking)
    {
        m_wall.on = on; m_wall.z0 = z0; m_wall.solid_mask = wall_blanking;
    }

    int RelaxRegionValue () { return m_relax_region_value; }

    amrex::iMultiFab* CfMaskPtr () { return m_seam_mask.get(); }

    void SetIgnoreCoveredSlopes (bool skip) { m_ignore_covered_slopes = skip; }

    template <typename BC>
    void ApplySetRegion (amrex::MultiFab& mf, double time,
                  BC& cbc, amrex::Vector<amrex::BCRec> const& bcs);

    template <typename BC>
    void RelaxGhostCells (amrex::MultiFab& mf, double time,
                    BC& cbc, amrex::Vector<amrex::BCRec> const& bcs);

    template <typename BC>
    void Fill (amrex::MultiFab& mf, double time,
               BC& cbc, amrex::Vector<amrex::BCRec> const& bcs, int fill_mask_value);

    [[nodiscard]] amrex::Vector<double> const& coarse_times () const { return m_coarse_times; }

private:

    amrex::BoxArray m_fba;
    amrex::BoxArray m_cba;
    amrex::DistributionMapping m_fdm;
    amrex::DistributionMapping m_cdm;
    amrex::Geometry m_fgeom;
    amrex::Geometry m_cgeom;
    int m_nghost;
    int m_ghost_set_width;
    int m_ncomp;
    amrex::InterpBase* m_interp;
    amrex::IntVect m_ratio;
    std::unique_ptr<amrex::MultiFab> m_coarse_data_old;
    std::unique_ptr<amrex::MultiFab> m_coarse_data_new;
    std::unique_ptr<amrex::iMultiFab> m_seam_mask;
    std::unique_ptr<amrex::iMultiFab> m_coarse_covered;
    bool m_ignore_covered_slopes = false;
    struct WallClosure {
        bool on = false;
        amrex::Real z0 = amrex::Real(0.1);
        amrex::MultiFab const* solid_mask = nullptr;
    };
    WallClosure m_wall;
    amrex::Vector<double> m_coarse_times;
    double m_parent_timestep;
    int m_set_region_value{2};
    int m_relax_region_value{1};
};

template <typename BC>
void
AtmSimGhostFiller::ApplySetRegion (amrex::MultiFab& mf, double time,
                         BC& cbc, amrex::Vector<amrex::BCRec> const& bcs)
{
    Fill(mf,time,cbc,bcs,m_set_region_value);
}

template <typename BC>
void
AtmSimGhostFiller::RelaxGhostCells (amrex::MultiFab& mf, double time,
                           BC& cbc, amrex::Vector<amrex::BCRec> const& bcs)
{
    Fill(mf,time,cbc,bcs,m_relax_region_value);
}

template <typename BC>
void
AtmSimGhostFiller::Fill (amrex::MultiFab& mf, double t_fill_now,
                      BC& cbc, amrex::Vector<amrex::BCRec> const& bcs, int fill_mask_value)
{
    constexpr double eps = std::numeric_limits<float>::epsilon();

    AMREX_ALWAYS_ASSERT((t_fill_now >= m_coarse_times[0]-eps) && (t_fill_now <= m_coarse_times[1]+eps));

    amrex::Real time = static_cast<amrex::Real>(t_fill_now);

    amrex::Real time_weight_new = amrex::Real(0);
    amrex::Real time_weight_old = amrex::Real(1);
    if (amrex::Math::abs(m_parent_timestep) > eps) {
        time_weight_new = static_cast<amrex::Real>((t_fill_now - m_coarse_times[0]) / m_parent_timestep);
        time_weight_old = amrex::Real(1) - time_weight_new;
    }

    amrex::MultiFab coarse_time_blend(m_coarse_data_old->boxArray(),
                                          m_coarse_data_old->DistributionMap(),
                                          m_ncomp, amrex::IntVect{0});

    amrex::MultiFab::LinComb(coarse_time_blend,
                             time_weight_old, *(m_coarse_data_old), 0,
                             time_weight_new, *(m_coarse_data_new), 0,
                             0, m_ncomp, amrex::IntVect{0});

    cbc(coarse_time_blend, 0, m_ncomp, amrex::IntVect(0), time, 0);

    amrex::IndexType m_staggering = mf.boxArray().ixType();
    int stagger_sum = m_staggering[0]+m_staggering[1]+m_staggering[2];
    if (stagger_sum == 0) {
        CellCenteredInterp(mf,coarse_time_blend,bcs,fill_mask_value);
    } else if (stagger_sum == 1) {
        InterpFace(mf,coarse_time_blend,fill_mask_value);
    } else {
        amrex::Abort("AtmSim_FillPatcher only supports face linear and cell cons linear interp!");
    }
}
#endif
