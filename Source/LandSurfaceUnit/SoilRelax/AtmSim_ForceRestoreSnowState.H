#ifndef ATMSIM_RELAX_SNOW_STATE_H_
#define ATMSIM_RELAX_SNOW_STATE_H_

#include <memory>
#include <string>

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <AtmSim_ForceRestorePrecipRate.H>
#include <AtmSim_ForceRestoreSnow.H>

struct RadiationChoice;

class RelaxSnow
{
public:
    enum Total : int { SnowInput = 0, SnowToVapor, MeltWater, NumBudgetTerms };

    enum Age : int { Density = 0, Shortwave_refl, FreshSwe, AgeCount };

    struct StepBudget {
        amrex::Real snow_input = 0.0;
        amrex::Real vapor_loss = 0.0;
        amrex::Real thaw_mass = 0.0;
        amrex::Real swe = 0.0;
        amrex::Real budget_residual_max = 0.0;
        amrex::Long columns = 0;
        amrex::Long invalid_columns = 0;
    };

    [[nodiscard]] static RelaxSnowParams params (const RadiationChoice& rc);

    void resize (int nlevs_max);

    void allocate_level_flags (int lev, const RadiationChoice& rc, const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm, const amrex::IntVect& ng);

    [[nodiscard]] bool defined (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_snow_water.size()) && m_snow_water[lev] != nullptr;
    }

    StepBudget step (int lev, amrex::MultiFab& t_s, const amrex::MultiFab& lh,
                   const amrex::MultiFab* footprint, amrex::Real dt,
                   const RelaxSnowParams& prm, const SurfaceRelaxPrecipInput& snow_input,
                   amrex::Real& t_s_total_local, amrex::Real& t_s_peak_local,
                   const amrex::iMultiFab* land_flag_map = nullptr,
                   const amrex::MultiFab* veg = nullptr, int veg_index = 0,
                   int z0_index = -1, const amrex::MultiFab* t_subsoil = nullptr);

    void fill_albedo (int lev, amrex::MultiFab& shortwave_albedo, const RelaxSnowParams& prm,
                       const amrex::MultiFab* footprint = nullptr,
                       const amrex::iMultiFab* land_flag_map = nullptr,
                       const amrex::MultiFab* veg = nullptr, int veg_index = 0,
                       int z0_index = -1) const;

    void adjust_z0_for_snow (int lev, amrex::MultiFab& z0, const RelaxSnowParams& prm) const;

    [[nodiscard]] amrex::MultiFab* swe (int lev) noexcept {
        return defined(lev) ? m_snow_water[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* age (int lev) noexcept {
        return (defined(lev) && m_aging_state[lev]) ? m_aging_state[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* age (int lev) const noexcept {
        return (defined(lev) && m_aging_state[lev]) ? m_aging_state[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* totals (int lev) noexcept {
        return defined(lev) ? m_budget_totals[lev].get() : nullptr;
    }

    [[nodiscard]] const amrex::MultiFab* update_soil_water (int lev) const noexcept {
        return defined(lev) ? m_soil_moisture[lev].get() : nullptr;
    }

    void dump_checkpoint (int lev, const std::string& checkpointname) const;
    void restore_surface_fields (int lev, const std::string& restart_chkfile,
                          const amrex::Periodicity& period);

private:
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_snow_water;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_budget_totals;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_soil_moisture;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_aging_state;
    amrex::Real m_default_density = amrex::Real(100.0);
    amrex::Real m_default_albedo = amrex::Real(0.70);
};

#endif
