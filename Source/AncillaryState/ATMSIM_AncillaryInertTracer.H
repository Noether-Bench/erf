#ifndef ATMSIM_ANCILLARY_INERT_TRACER_H_
#define ATMSIM_ANCILLARY_INERT_TRACER_H_

#include "ATMSIM_AuxiliaryStage.H"
#include "AtmSim_AncillaryStateLayout.H"

#include <AtmSim_AdvStruct.H>
#include <AMReX_Geometry.H>

#include <memory>
#include <string>
#include <vector>

namespace atmsim_ancillary {

class AncillaryInertTracer {
public:
    explicit AncillaryInertTracer (int level_total);
    ~AncillaryInertTracer ();
    AncillaryInertTracer (const AncillaryInertTracer&) = delete;
    AncillaryInertTracer& operator= (const AncillaryInertTracer&) = delete;

    [[nodiscard]] static const AncillaryStateLayout& layout ();

    void define (int level,
                 const amrex::BoxArray& cell_grids,
                 const amrex::DistributionMapping& dm);

    bool recompute_level_measure (int level,
                                 const amrex::MultiFab& detJ,
                                 const amrex::MultiFab& mx,
                                 const amrex::MultiFab& my,
                                 std::string& diagnostic);

    void initialize (int level,
                     const amrex::MultiFab& conserved,
                     const amrex::Geometry& geometry);

    void run_stage_update (int level,
                        HostTimeScheme method,
                        int stage,
                        double step_t_before,
                        double stage_in_time,
                        double stage_out_time,
                        double host_stage_dt,
                        const amrex::MultiFab& conserved_base,
                        const amrex::MultiFab& conserved_stage_in,
                        const amrex::MultiFab& conserved_stage_out,
                        const amrex::MultiFab& mean_xmom,
                        const amrex::MultiFab& mean_ymom,
                        const amrex::MultiFab& mean_zmom,
                        const AdvectionOptions& advection,
                        const amrex::Geometry& geometry);

    void destroy (int level);
    [[nodiscard]] bool is_defined (int level) const;
    [[nodiscard]] bool is_measure_built (int level) const;
    [[nodiscard]] const amrex::MultiFab& level_cell_measure (int level) const;
    [[nodiscard]] const amrex::MultiFab& state (int level) const;

private:
    struct LevelBuffers;
    std::vector<std::unique_ptr<LevelBuffers>> m_levels;
};

}

#endif
