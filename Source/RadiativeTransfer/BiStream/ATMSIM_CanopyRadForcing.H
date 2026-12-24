#ifndef ATMSIM_DUAL_STREAM_CANOPY_FORCING_H_
#define ATMSIM_DUAL_STREAM_CANOPY_FORCING_H_

#include <AMReX_Array4.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <limits>


struct DualStreamCanopyView
{
    const amrex::MultiFab* beam = nullptr;
    const amrex::MultiFab* sun_incidence_cos = nullptr;
    const amrex::MultiFab* fluxes = nullptr;
    const amrex::MultiFab* ground_beam_albedo = nullptr;
    [[nodiscard]] bool valid () const noexcept { return beam != nullptr && sun_incidence_cos != nullptr && fluxes != nullptr; }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int dual_stream_column_base (int i, int j, const amrex::Array4<const amrex::Real>& direct_albedo) noexcept
{
    return static_cast<int>(direct_albedo(i, j, 0, 1) + amrex::Real(0.5));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void dual_stream_canopy_beam (int i, int j, int kmin, int m_top,
                             const amrex::Array4<const amrex::Real>& scratch, int direct_comp,
                             bool shortwave_on, amrex::Real sun_incidence_cos, amrex::Real cloud_coverage, bool blend,
                             const amrex::Array4<amrex::Real>& beam)
{
    const bool lit = shortwave_on && (sun_incidence_cos > amrex::Real(0.0));
    for (int m = 0; m <= m_top; ++m) {
        const amrex::Real b = lit ? scratch(i, j, kmin + m, direct_comp) : amrex::Real(0.0);
        beam(i, j, m) = blend ? (1.0 - cloud_coverage) * beam(i, j, m) + cloud_coverage * b : b;
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int dual_stream_canopy_sample (int k, int k0, int dir, int side, amrex::Real& up_wgt_val)
{
    up_wgt_val = (dir == 2) ? amrex::Real(0.0) : amrex::Real(0.5);
    return k - k0 + ((dir == 2 && side > 0) ? 1 : 0);
}

struct DualStreamFaceSky
{
    amrex::Real dni = 0.0;
    amrex::Real face_diffuse_flux = 0.0;
    amrex::Real lw_fixed = 0.0;
    amrex::Real shortwave_up = 0.0;
    amrex::Real longwave_up = 0.0;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
DualStreamFaceSky dual_stream_face_sky (int i, int j, int k, int k0, int dir, int side,
                                      const amrex::Array4<const amrex::Real>& beam,
                                      const amrex::Array4<const amrex::Real>& cosz,
                                      const amrex::Array4<const amrex::Real>& fluxes)
{
    amrex::Real up_wgt_val = 0.0;
    const int ms = dual_stream_canopy_sample(k, k0, dir, side, up_wgt_val);
    const int mu = ms + ((up_wgt_val > amrex::Real(0.0)) ? 1 : 0);
    const amrex::Real w_lo = amrex::Real(1.0) - up_wgt_val;
    const amrex::Real beam_interp = w_lo * beam(i, j, ms) + up_wgt_val * beam(i, j, mu);
    const amrex::Real shortwave_down  = w_lo * fluxes(i, j, k0 + ms, 1) + up_wgt_val * fluxes(i, j, k0 + mu, 1);
    DualStreamFaceSky s;
    const amrex::Real cz = cosz(i, j, 0);
    s.dni     = (cz > amrex::Real(0.0)) ? beam_interp / (cz + std::numeric_limits<amrex::Real>::min()) : amrex::Real(0.0);
    s.face_diffuse_flux = (shortwave_down - beam_interp > amrex::Real(0.0)) ? shortwave_down - beam_interp : amrex::Real(0.0);
    s.lw_fixed = w_lo * fluxes(i, j, k0 + ms, 3) + up_wgt_val * fluxes(i, j, k0 + mu, 3);
    s.shortwave_up = w_lo * fluxes(i, j, k0 + ms, 0) + up_wgt_val * fluxes(i, j, k0 + mu, 0);
    s.longwave_up = w_lo * fluxes(i, j, k0 + ms, 2) + up_wgt_val * fluxes(i, j, k0 + mu, 2);
    return s;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real dual_stream_ground_beam_share (int i, int j, int k0,
                                          const amrex::Array4<const amrex::Real>& beam,
                                          const amrex::Array4<const amrex::Real>& fluxes,
                                          const amrex::Array4<const amrex::Real>& direct_albedo)
{
    const int base_index = dual_stream_column_base(i, j, direct_albedo);
    const amrex::Real up0  = fluxes(i, j, k0 + base_index, 0);
    const amrex::Real reflect_beam = direct_albedo(i, j, 0) * beam(i, j, base_index);
    const amrex::Real share = (up0 > amrex::Real(0.0) && reflect_beam > amrex::Real(0.0))
                            ? reflect_beam / (up0 + std::numeric_limits<amrex::Real>::min()) : amrex::Real(0.0);
    return (share < amrex::Real(1.0)) ? share : amrex::Real(1.0);
}

struct GroundWallIncrement
{
    amrex::Real wall_shortwave = 0.0;
    amrex::Real wall_longwave = 0.0;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
GroundWallIncrement dual_stream_ground_wall_increment (amrex::Real solar_net, amrex::Real shortwave_beam, amrex::Real wall_view_factor,
                                              amrex::Real shortwave_walls, amrex::Real longwave_walls, amrex::Real lw_fixed,
                                              amrex::Real absorb_diffuse, amrex::Real emit_coef) noexcept
{
    const amrex::Real whole = (wall_view_factor > amrex::Real(1.0)) ? wall_view_factor : amrex::Real(1.0);
    const amrex::Real c = amrex::Real(1.0) / whole;
    GroundWallIncrement t;
    t.wall_shortwave = c * (absorb_diffuse * shortwave_walls - wall_view_factor * (solar_net - shortwave_beam));
    t.wall_longwave = c * emit_coef * (longwave_walls - wall_view_factor * lw_fixed);
    return t;
}

#endif
