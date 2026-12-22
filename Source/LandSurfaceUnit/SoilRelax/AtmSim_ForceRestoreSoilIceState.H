#ifndef ATMSIM_SOIL_ICE_STATE_H_
#define ATMSIM_SOIL_ICE_STATE_H_

#include <memory>
#include <string>

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <AtmSim_ForceRestoreSoilIce.H>

struct RadiationChoice;

class SoilIceState
{
public:
    enum Layer : int { Surface = 0, Deep, LayerCount };

    enum Total : int { GroundFreeze = 0, GroundMelt, SubsoilFreeze, SubsoilMelt, NumBudgetTerms };

    struct StepBudget {
        amrex::Real surface_ice_gain = 0.0;
        amrex::Real surface_ice_loss = 0.0;
        amrex::Real deep_ice_gain = 0.0;
        amrex::Real deep_ice_loss = 0.0;
        amrex::Real surf_frozen_sum = 0.0;
        amrex::Real deep_frozen_sum = 0.0;
        amrex::Real peak_water_imbalance = 0.0;
        amrex::Real peak_heat_imbalance = 0.0;
        amrex::Long columns = 0;
        amrex::Long invalid_columns = 0;
    };

    [[nodiscard]] static RelaxSoilIceParams params (const RadiationChoice& rc);

    void resize (int nlevs_max);

    void allocate_level_flags (int lev, const RadiationChoice& rc, const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm, const amrex::IntVect& ng);

    [[nodiscard]] bool defined (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_layer_ice.size()) && m_layer_ice[lev] != nullptr;
    }

    StepBudget step (int lev, amrex::MultiFab& t_s, amrex::MultiFab& t_subsoil,
                   amrex::MultiFab& q_s, amrex::MultiFab& q_subsoil,
                   const amrex::MultiFab* swe, const amrex::MultiFab* veg, int veg_index,
                   const amrex::MultiFab* footprint, const amrex::MultiFab* surf_heat_field,
                   amrex::Real dt,
                   const RelaxSoilIceParams& prm,
                   amrex::Real& t_s_total_local, amrex::Real& t_s_peak_local,
                   amrex::Real& surf_moisture_sum_local, amrex::Real& surf_moisture_max_local,
                   const amrex::iMultiFab* land_flag_map = nullptr);

    [[nodiscard]] amrex::MultiFab* ice (int lev) noexcept {
        return defined(lev) ? m_layer_ice[lev].get() : nullptr;
    }
    [[nodiscard]] const amrex::MultiFab* ice (int lev) const noexcept {
        return defined(lev) ? m_layer_ice[lev].get() : nullptr;
    }

    [[nodiscard]] amrex::MultiFab* totals (int lev) noexcept {
        return defined(lev) ? m_budget_totals[lev].get() : nullptr;
    }

    void dump_checkpoint (int lev, const std::string& checkpointname) const;
    void restore_surface_fields (int lev, const std::string& restart_chkfile,
                          const amrex::Periodicity& period);

private:
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_layer_ice;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_budget_totals;
};

#endif
