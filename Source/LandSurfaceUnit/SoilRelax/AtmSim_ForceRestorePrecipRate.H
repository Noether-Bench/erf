#ifndef ATMSIM_SURFACE_RELAX_PRECIP_RATE_H_
#define ATMSIM_SURFACE_RELAX_PRECIP_RATE_H_

#include <memory>

#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <ATMSIM_SurfaceRainfall.H>

struct RadiationChoice;

struct SurfaceRelaxPrecipInput
{
    const amrex::MultiFab* rate = nullptr;
    int comp = 0;
    amrex::Real scale = amrex::Real(0.0);
};

class SurfaceRelaxPrecipRate
{
public:
    enum Comp : int { Hydrometeor = 0, IcePrecip = 1 };

    void resize (int nlevs_max);

    void allocate_level_flags (int lev, const RadiationChoice& rc, const amrex::BoxArray& ba2d,
                       const amrex::DistributionMapping& dm);

    [[nodiscard]] bool defined (int lev) const noexcept {
        return lev >= 0 && lev < static_cast<int>(m_precip_rate.size()) && m_precip_rate[lev] != nullptr;
    }

    [[nodiscard]] bool split () const noexcept { return m_split; }

    void open_step (int lev, const SfcPrecipAccumFields& sources, int klo);

    void finish_step (int lev, const SfcPrecipAccumFields& sources, int klo,
                   amrex::Real dt);

    [[nodiscard]] SurfaceRelaxPrecipInput rainfall_src (int lev, amrex::Real dt) const noexcept {
        return input(lev, Hydrometeor, dt);
    }

    [[nodiscard]] SurfaceRelaxPrecipInput solid_precip (int lev, amrex::Real dt) const noexcept {
        return m_split ? input(lev, IcePrecip, dt) : SurfaceRelaxPrecipInput{};
    }

    void note_level_used (int lev) noexcept;

    [[nodiscard]] const amrex::MultiFab* rate (int lev) const noexcept {
        return defined(lev) ? m_precip_rate[lev].get() : nullptr;
    }

private:
    [[nodiscard]] SurfaceRelaxPrecipInput input (int lev, int comp, amrex::Real dt) const noexcept;
    void build_accumulation (amrex::MultiFab& accum, const SfcPrecipAccumFields& sources,
                            int klo) const;

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_accum_begin;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_accum_latest;
    amrex::Vector<std::unique_ptr<amrex::MultiFab>> m_precip_rate;
    amrex::Vector<int> m_step_open;
    amrex::Vector<int> m_used_flag;
    amrex::Vector<amrex::Real> m_time_accrued;
    bool m_split = false;
    bool m_logged_no_ice = false;
};

#endif
