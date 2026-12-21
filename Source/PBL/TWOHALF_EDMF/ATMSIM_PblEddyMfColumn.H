#ifndef ATMSIM_PBLEDDYMF_COLUMN_H_
#define ATMSIM_PBLEDDYMF_COLUMN_H_


#include <AMReX_REAL.H>
#include <AMReX_INT.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Extension.H>
#include <AMReX_Algorithm.H>
#include <AMReX_BLassert.H>

#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_MOSTUtils.H"

#include <cmath>
#include <limits>

namespace twohalf_edmf {

using amrex::Real;

struct PblEddyMfColumn
{
    Real* p = nullptr;
    amrex::Long s = 1;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real& operator() (int k) const noexcept { return p[k*s]; }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool valid () const noexcept { return p != nullptr; }
};

struct PblEddyMfWorkspace
{
    Real* base = nullptr;
    amrex::Long kstride = 1;
    amrex::Long column_stride = 0;
    int nz   = 0;
    int col_total = 0;
    int next = 0;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PblEddyMfColumn get () noexcept
    {
        AMREX_ASSERT(next < col_total);
        PblEddyMfColumn c{base + next*column_stride, kstride};
        ++next;
#ifdef PBLEDDYMF_WORKSPACE_POISON
        for (int k = 0; k <= nz; ++k) { c(k) = std::numeric_limits<Real>::quiet_NaN(); }
#endif
        return c;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PblEddyMfColumn take_zeroed () noexcept
    {
        PblEddyMfColumn c = get();
        for (int k = 0; k <= nz; ++k) { c(k) = Real(0.0); }
        return c;
    }
};

struct PblEddyMfBlock
{
    Real* p = nullptr;
    amrex::Long s  = 1;
    amrex::Long cs = 0;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real& operator() (int k, int m) const noexcept { return p[k*s + m*cs]; }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    PblEddyMfColumn column (int m) const noexcept { return PblEddyMfColumn{p + m*cs, s}; }
};

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
PblEddyMfBlock take_block (PblEddyMfWorkspace& ws, int n) noexcept
{
    PblEddyMfBlock b{ws.base + ws.next*ws.column_stride, ws.kstride, ws.column_stride};
    for (int m = 0; m < n; ++m) { (void) ws.get(); }
    return b;
}

struct PblEddyMfWorkspaceScope
{
    PblEddyMfWorkspace& ws;
    int saved;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    explicit PblEddyMfWorkspaceScope (PblEddyMfWorkspace& w) noexcept : ws(w), saved(w.next) {}

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    ~PblEddyMfWorkspaceScope () noexcept { ws.next = saved; }

    PblEddyMfWorkspaceScope (const PblEddyMfWorkspaceScope&) = delete;
    PblEddyMfWorkspaceScope& operator= (const PblEddyMfWorkspaceScope&) = delete;
};

enum struct PblEddyMfThermo { MESO, ATMSIM };

struct PblEddyMfConstants
{
    PblEddyMfThermo air_state = PblEddyMfThermo::MESO;
    SaturationFormula saturation_formula = SaturationFormula::PolyFitVapor;
    stability_funcs stab_fns{};

    bool meso_tropopause_fallback = true;

    Real gravitational_accel    = Real(9.81);
    Real kappa_const  = Real(0.4);
    Real r_d     = Real(287.0);
    Real r_v     = Real(461.6);
    Real cp      = Real(7.0)*Real(287.0)/Real(2.0);
    Real cpv     = Real(4.0)*Real(461.6);
    Real heat_cap_liquid    = Real(4190.0);
    Real heat_cap_ice    = Real(2106.0);
    Real xlv     = Real(2.5e6);
    Real xlf     = Real(3.50e5);
    Real xls     = Real(2.85e6);
    Real reference_pressure = Real(100000.0);
    Real esat_coef1    = Real(0.6112);
    Real esat_coef2    = Real(17.67);
    Real esat_coef3    = Real(29.65);
    Real esat_tref   = Real(273.15);
    Real tref    = Real(300.0);
    Real min_temp_limit   = Real(253.0);
    Real all_ice_temp    = Real(240.0);

    void use_atmsim_values () noexcept
    {
        kappa_const = VON_KARMAN;
        r_v    = R_v;
        cpv    = vapor_spheat;
        heat_cap_liquid   = liquid_spheat;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real rcp    () const noexcept { return r_d/cp; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real vapor_over_dry () const noexcept { return r_v/r_d; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real virt_temp_coef   () const noexcept { return r_v/r_d - Real(1.0); }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real dry_vap_ratio   () const noexcept { return r_d/r_v; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real one_minus_ratio   () const noexcept { return Real(1.0) - r_d/r_v; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real gtr    () const noexcept { return gravitational_accel/tref; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real tv0    () const noexcept { return virt_temp_coef()*tref; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real tv1    () const noexcept { return (Real(1.0) + virt_temp_coef())*tref; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real lv_over_cp_v  () const noexcept { return xlv/cp; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real sub_over_cp  () const noexcept { return (xlv + xlf)/cp; }
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real t0c    () const noexcept { return esat_tref; }
};

struct PblEddyMfOptions
{
    Real closure      = Real(2.6);
    int length_scale_mode     = 1;
    int cloud_pdf_mode      = 2;
    int mass_flux_enable          = 1;
    int mass_flux_momentum      = 1;
    int mass_flux_tke      = 0;
    int scalar_mixing_mode    = 0;
    int cloud_mix_mode      = 1;
    int total_water_mixing         = 0;
    int energy_budget_diag    = 0;
    int keep_bl_clouds     = 1;
    int top_down_mix_mode       = 0;
    int stochastic_pert_mode       = 0;
    bool resolution_adaptive   = true;
};

namespace closure {
    constexpr Real pr  = Real(0.74);
    constexpr Real g1  = Real(0.235);
    constexpr Real b1  = Real(24.0);
    constexpr Real b2  = Real(15.0);
    constexpr Real c2  = Real(0.729);
    constexpr Real c3  = Real(0.340);
    constexpr Real c4  = Real(0.0);
    constexpr Real c5  = Real(0.2);
    constexpr Real a1  = b1*(Real(1.0) - Real(3.0)*g1)/Real(6.0);
    constexpr Real c1  = g1 - Real(1.0)/(Real(3.0)*a1*Real(2.88449914061481660));
    constexpr Real a2  = a1*(g1 - c1)/(g1*pr);
    constexpr Real g2  = b2/b1*(Real(1.0) - c3) + Real(2.0)*a1/b1*(Real(3.0) - Real(2.0)*c2);

    constexpr Real cc2 = Real(1.0) - c2;
    constexpr Real cc3 = Real(1.0) - c3;
    constexpr Real e1c = Real(3.0)*a2*b2*cc3;
    constexpr Real e2c = Real(9.0)*a1*a2*cc2;
    constexpr Real e3c = Real(9.0)*a2*a2*cc2*(Real(1.0) - c5);
    constexpr Real e4c = Real(12.0)*a1*a2*cc2;
    constexpr Real e5c = Real(6.0)*a1*a1;

    constexpr Real wdm_qfloor   = Real(0.0);
    constexpr Real zmax   = Real(1.0);
    constexpr Real ke_diff_factor  = Real(3.0);
    constexpr Real turb_energy_floor = Real(1.e-3);
    constexpr Real all_liquid_temp   = Real(269.0);
    constexpr Real rr2    = Real(0.7071068);
    constexpr Real rrp    = Real(0.3989423);
    constexpr Real a2_ri_switch  = Real(1.0);

    constexpr Real mom_stable_coef   = Real(5.0);
    constexpr Real mom_unstable_coef = Real(16.0);
    constexpr Real heat_stable_coef   = Real(5.0);
    constexpr Real heat_unstable_coef = Real(16.0);

    constexpr int  pbl_topdown_mode = 0;
    constexpr int  pbl_downdraft_mode = 0;
    constexpr int  heat_diffusion_mode       = 1;
    constexpr bool env_subsidence_enabled        = false;
    constexpr int  pbl_stability_func_id  = 1;
}

}

#endif
