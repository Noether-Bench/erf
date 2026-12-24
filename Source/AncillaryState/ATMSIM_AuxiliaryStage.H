#ifndef ATMSIM_AUXILIARY_STAGE_H_
#define ATMSIM_AUXILIARY_STAGE_H_

#include "ATMSIM_AuxiliaryMappedTransport.H"

#include <string>
#include <vector>

namespace atmsim_ancillary {

enum class HostTimeScheme {
    CompressibleThreeStage,
    AnelasticTwoStage,
    AnelasticHalfStep
};

enum class LimiterBaseState {
    StepStart,
    Input
};

struct TimedReadView {
    const amrex::MultiFab* field{nullptr};
    int component{-1};
    double time{0.0};
};

struct TimedWriteView {
    amrex::MultiFab* field{nullptr};
    int component{-1};
    double time{0.0};
};

struct HostFaceFluxView {
    const amrex::MultiFab* x{nullptr};
    const amrex::MultiFab* y{nullptr};
    const amrex::MultiFab* z{nullptr};
};

struct StageRecurrence {
    LimiterBaseState limiter_base_state{LimiterBaseState::StepStart};
    double anchor_coef{0.0};
    double input_coef{0.0};
    double limiter_dt{0.0};
    double face_rate_time_factor{0.0};
    double ledger_time_weight{0.0};
};

enum class FieldCheckPolicy {
    Global,
    SkipValidation
};

struct StageParams {
    HostTimeScheme method{HostTimeScheme::CompressibleThreeStage};
    int level{-1};
    int stage{-1};

    double step_t_before{0.0};
    double stage_in_time{0.0};
    double stage_out_time{0.0};

    StageRecurrence recurrence;

    TimedReadView anchor_state_view;
    TimedReadView input_state_view;
    TimedWriteView target_state_view;

    TimedReadView anchor_density_view;
    TimedReadView input_density_view;
    TimedReadView target_density_view;

    TimedReadView anchor_measure_view;
    TimedReadView input_measure_view;
    TimedReadView target_measure_view;

    HostFaceFluxView carrier_fields;
};

bool MakeAncillaryStageRecipe (HostTimeScheme method,
                               int stage,
                               double host_stage_dt,
                               StageRecurrence& recipe,
                               std::string& diagnostic);

bool DeriveIntensiveFields (const TimedReadView& input_state_view,
                                   const TimedReadView& input_density_view,
                                   double stage_in_time,
                                   amrex::MultiFab& intensive,
                                   FieldCheckPolicy validation,
                                   std::string& diagnostic);

const char* HostSchemeName (HostTimeScheme method) noexcept;

int HostSchemeStageCount (HostTimeScheme method) noexcept;

void ApplyFaceRateBlend (const StageParams& context,
                                const FaceFluxRate& rate,
                                const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
                                int rate_slot = 0);

bool TargetStorageIsSeparate (const StageParams& context);

class StepFluxAccumulator {
public:
    StepFluxAccumulator () = default;
    StepFluxAccumulator (const StepFluxAccumulator&) = delete;
    StepFluxAccumulator& operator= (const StepFluxAccumulator&) = delete;

    void define (const amrex::BoxArray& cell_grids,
                 const amrex::DistributionMapping& dm,
                 int ncomp = 1);

    bool admit_stage_rate (HostTimeScheme method,
                       int stage,
                       double step_t_before,
                       const StageRecurrence& recipe,
                       const FaceFluxRate& rate,
                       std::string& diagnostic);

    bool enter_stage (HostTimeScheme method,
                      int stage,
                      double step_t_before,
                      const StageRecurrence& recipe,
                      std::string& diagnostic);

    bool add_weighted_component (const FaceFluxRate& rate,
                                     int source_slot,
                                     int ledger_slot,
                                     std::string& diagnostic);

    bool close_stage (std::string& diagnostic);

    [[nodiscard]] bool is_defined () const noexcept { return m_integral.is_defined(); }
    [[nodiscard]] bool step_in_progress () const noexcept { return m_step_running; }
    [[nodiscard]] bool step_finished () const noexcept { return m_step_finished; }
    [[nodiscard]] int pending_stage () const noexcept { return m_upcoming_stage; }
    [[nodiscard]] const AccumulatedFaceFlux& accumulated_face_flux () const noexcept {
        return m_integral;
    }

private:
    void keep_first_failure (const std::string& diagnostic);
    void reset_step_ledger ();

    AccumulatedFaceFlux m_integral;
    bool m_step_running{false};
    bool m_step_finished{false};
    bool m_stage_in_progress{false};
    HostTimeScheme m_time_scheme{HostTimeScheme::CompressibleThreeStage};
    int m_upcoming_stage{0};
    int m_active_stage{-1};
    amrex::Real m_active_stage_coef{0.0};
    double m_step_start_time{0.0};
    std::vector<unsigned char> m_slot_written;
    std::string m_stage_error_text;
};

}

#endif
