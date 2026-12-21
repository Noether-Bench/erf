#ifndef ATMSIM_SOIL_RELAX_HYDROLOGY_STATE_H_
#define ATMSIM_SOIL_RELAX_HYDROLOGY_STATE_H_

#include <memory>
#include <string>

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <AtmSim_ForceRestoreHydrology.H>
#include <AtmSim_ForceRestorePrecipRate.H>

struct RadiationChoice;

struct SoilRelaxColumn
{
    const amrex::MultiFab* q_topsoil     = nullptr;
    const amrex::MultiFab* q_subsoil    = nullptr;
    const amrex::MultiFab* t_sfc_mf     = nullptr;
    const amrex::MultiFab* rain_flux_rate = nullptr;
    amrex::Real d_s      = 0.0;
    amrex::Real d_2      = 0.0;
    amrex::Real pore_capped = -1.0;
    amrex::Real fc       = 0.0;
    amrex::Real wilt_mois_ref     = 0.0;
    bool deep = false;
};

class SoilRelaxHydrology
{
public:
    enum Total : int { Hydrometeor = 0, OverlandFlow, Percolation, WaterShortfall, NumBudgetTerms };

    struct StepBudget {
        amrex::Real rainfall_src = 0.0;
        amrex::Real evap_total = 0.0;
        amrex::Real overland_flow = 0.0;
        amrex::Real percolation = 0.0;
        amrex::Real water_shortfall = 0.0;
        amrex::Real budget_residual_max = 0.0;
        amrex::Long columns = 0;
    };

    [[nodiscard]] static SoilRelaxHydrologyParams params (const RadiationChoice& rc);

    void resize (int nlevs_max);

    void allocate_level_flags (int lev, const RadiationChoice& rc, const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm, const amrex::IntVect& ng);

    [[nodiscard]] bool defined (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_budget_totals.size()) && m_budget_totals[lev] != nullptr;
    }

    StepBudget step (int lev, const amrex::MultiFab& t_s, amrex::MultiFab& q_s,
                   amrex::MultiFab& q_subsoil, amrex::MultiFab& t_subsoil,
                   const amrex::MultiFab& lh, const amrex::MultiFab* footprint,
                   amrex::Real dt, const SoilRelaxHydrologyParams& prm,
                   const SurfaceRelaxPrecipInput& rainfall_src,
                   const amrex::MultiFab* snow_water_col = nullptr,
                   const amrex::iMultiFab* land_flag_map = nullptr,
                   const amrex::MultiFab* soil_frozen_field = nullptr,
                   const amrex::MultiFab* c1 = nullptr);

    [[nodiscard]] amrex::MultiFab* totals (int lev) noexcept {
        return defined(lev) ? m_budget_totals[lev].get() : nullptr;
    }

    void dump_checkpoint (int lev, const std::string& checkpointname) const;
    void restore_surface_fields (int lev, const std::string& restart_chkfile,
                          const amrex::Periodicity& period);

private:
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_budget_totals;
};

#endif
