#include "AtmSim_DeriveFields.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_StateData.H"
#include "ATMSIM_RadarReflectivity.H"
#include "AtmSim_IndexMap.H"

using namespace amrex;

namespace {

AMREX_FORCE_INLINE
bool
covers_full_column (const Box& bx, const Geometry& geomdata)
{
    const Box& domain = geomdata.Domain();
    return ( (bx.smallEnd(2) == domain.smallEnd(2)) && (bx.bigEnd(2) == domain.bigEnd(2)) );
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
d_xi_at_z (int i, int j, int k, int n,
          Array4<Real const> const& dat, Array4<Real const> const& z,
          Array4<Real const> const& s, Real span_x)
{
    auto q = [&] (int ii, int jj, int kk) {
        return (s) ? dat(ii,jj,kk,n) / s(ii,jj,0) : dat(ii,jj,kk,n);
    };
    Real d = (q(i+1,j,k) - q(i-1,j,k)) / span_x;
    Real slope = (z(i+1,j,k) - z(i-1,j,k)) / span_x;
    if (slope != Real(0.0)) {
        d -= slope * (q(i,j,k+1) - q(i,j,k-1)) / (z(i,j,k+1) - z(i,j,k-1));
    }
    return d;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
d_eta_at_z (int i, int j, int k, int n,
           Array4<Real const> const& dat, Array4<Real const> const& z,
           Array4<Real const> const& s, Real span_y)
{
    auto q = [&] (int ii, int jj, int kk) {
        return (s) ? dat(ii,jj,kk,n) / s(ii,jj,0) : dat(ii,jj,kk,n);
    };
    Real d = (q(i,j+1,k) - q(i,j-1,k)) / span_y;
    Real slope = (z(i,j+1,k) - z(i,j-1,k)) / span_y;
    if (slope != Real(0.0)) {
        d -= slope * (q(i,j,k+1) - q(i,j,k-1)) / (z(i,j,k+1) - z(i,j,k-1));
    }
    return d;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
centered_vorticity_x (int i, int j, int k, Array4<Real const> const& dat, Array4<Real const> const& z,
           Array4<Real const> const& mfy, Real span_y)
{
    Real dwdy = d_eta_at_z(i,j,k,2,dat,z,Array4<Real const>{},span_y);
    if (mfy) { dwdy *= mfy(i,j,0); }
    return dwdy - (dat(i,j,k+1,1) - dat(i,j,k-1,1)) / (z(i,j,k+1) - z(i,j,k-1));
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
centered_vorticity_y (int i, int j, int k, Array4<Real const> const& dat, Array4<Real const> const& z,
           Array4<Real const> const& mfx, Real span_x)
{
    Real dwdx = d_xi_at_z(i,j,k,2,dat,z,Array4<Real const>{},span_x);
    if (mfx) { dwdx *= mfx(i,j,0); }
    return (dat(i,j,k+1,0) - dat(i,j,k-1,0)) / (z(i,j,k+1) - z(i,j,k-1)) - dwdx;
}

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
Real
centered_vorticity_z (int i, int j, int k, Array4<Real const> const& dat, Array4<Real const> const& z,
           Array4<Real const> const& mfx, Array4<Real const> const& mfy,
           Real span_x, Real span_y)
{
    Real vz = d_xi_at_z (i,j,k,1,dat,z,mfy,span_x)
            - d_eta_at_z(i,j,k,0,dat,z,mfx,span_y);
    if (mfx) { vz *= mfx(i,j,0); }
    if (mfy) { vz *= mfy(i,j,0); }
    return vz;
}

AMREX_FORCE_INLINE
Array4<Real const>
mf_array (const FArrayBox* map_factor_fab)
{
    return (map_factor_fab) ? map_factor_fab->const_array() : Array4<Real const>{};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr Real
unstable_cape_search_depth_pa ()
{
    return Real(30000.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr Real
unstable_cape_min_pressure_pa ()
{
    return Real(100.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr Real
unstable_cape_min_temperature ()
{
    return Real(180.0);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr Real
unstable_cape_min_vapor_mix ()
{
    return Real(1.0e-12);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
constexpr int
unstable_cape_max_substeps ()
{
    return 64;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_virtual_temperature (Real T, Real qv)
{
    return T * (one + virtual_temp_coef * amrex::max(qv, Real(0)));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_vapor_pressure_pa (Real p, Real qv)
{
    Real clamped_vapor_mix = amrex::max(qv, Real(0));
    return p * clamped_vapor_mix / amrex::max(dry_over_vapor_r + clamped_vapor_mix, unstable_cape_min_vapor_mix());
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_dewpoint_temperature (Real p, Real qv, Real T)
{
    Real vapor_mb = amrex::max(unstable_cape_vapor_pressure_pa(p, qv) * Real(0.01), Real(1.0e-6));
    Real log_vapor_ratio = std::log(vapor_mb / Real(6.112));
    Real Td = Real(243.5) * log_vapor_ratio / (Real(17.67) - log_vapor_ratio) + Real(273.15);
    return amrex::max(unstable_cape_min_temperature(), amrex::min(T, Td));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_lcl_temperature (Real T, Real Td)
{
    Real clamped_dewpoint = amrex::max(unstable_cape_min_temperature(), amrex::min(T, Td));
    Real inv_lcl_temp = Real(1) / (clamped_dewpoint - Real(56.0)) + std::log(T / clamped_dewpoint) / Real(800.0);
    Real lcl_temp = Real(1) / inv_lcl_temp + Real(56.0);
    return amrex::max(unstable_cape_min_temperature(), amrex::min(T, lcl_temp));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_saturation_mix (Real T, Real air_pressure_pa, SaturationFormula saturation_formula)
{
    Real saturation_mix = Real(0);
    atmsim_satq_water(T, amrex::max(air_pressure_pa, unstable_cape_min_pressure_pa()) * Real(0.01), saturation_mix, saturation_formula);
    return amrex::max(saturation_mix, Real(0));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_saturated_temp_slope (Real T, Real air_pressure_pa, SaturationFormula saturation_formula)
{
    Real clamped_pressure = amrex::max(air_pressure_pa, unstable_cape_min_pressure_pa());
    Real clamped_temp = amrex::max(T, unstable_cape_min_temperature());
    Real saturation_mix = unstable_cape_saturation_mix(clamped_temp, clamped_pressure, saturation_formula);
    Real num = R_d * clamped_temp * (one + virtual_temp_coef * saturation_mix) *
               (Real(1) + L_v * saturation_mix / (R_d * clamped_temp));
    Real denom = clamped_pressure * (dry_spheat + (L_v * L_v * saturation_mix * dry_over_vapor_r) / (R_d * clamped_temp * clamped_temp));
    return num / amrex::max(denom, Real(1.0e-12));
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_integrate_saturated_temperature (Real start_temp, Real start_pressure, Real target_pressure,
                                        SaturationFormula saturation_formula)
{
    if (target_pressure >= start_pressure) {
        return start_temp;
    }

    Real T = start_temp;
    Real p = start_pressure;
    int nsub = amrex::min(unstable_cape_max_substeps(),
                          amrex::max(1, static_cast<int>(std::abs(start_pressure - target_pressure) / Real(500.0)) + 1));
    Real dp = (target_pressure - start_pressure) / nsub;

    for (int n = 0; n < nsub; ++n) {
        Real temp_slope_1 = unstable_cape_saturated_temp_slope(T, p, saturation_formula);
        Real next_pressure = p + dp;
        Real predicted_temp = amrex::max(unstable_cape_min_temperature(), T + temp_slope_1 * dp);
        Real temp_slope_2 = unstable_cape_saturated_temp_slope(predicted_temp, next_pressure, saturation_formula);
        T = amrex::max(unstable_cape_min_temperature(), T + half_value * (temp_slope_1 + temp_slope_2) * dp);
        p = next_pressure;
    }

    return T;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real
unstable_cape_positive_area (Real b_lo, Real b_hi, Real dz)
{
    if (dz <= Real(0)) {
        return Real(0);
    }

    if (b_lo > Real(0) && b_hi > Real(0)) {
        return half_value * (b_lo + b_hi) * dz;
    }

    if (b_lo <= Real(0) && b_hi <= Real(0)) {
        return Real(0);
    }

    Real frac = b_lo / (b_lo - b_hi);
    frac = amrex::max(Real(0), amrex::min(Real(1), frac));

    if (b_lo > Real(0)) {
        return half_value * b_lo * frac * dz;
    } else {
        return half_value * b_hi * (Real(1) - frac) * dz;
    }
}

}

namespace derived {

void derive_rhodivide (const Box& bx,
                       FArrayBox& derfab,
                       const FArrayBox& datfab,
                       const int scalar_slot)
{
    auto const dat = datfab.array();
    auto primitive_values_arr  = derfab.array();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real rho       = dat(i, j, k, ConsDensity_comp);
        const Real conserved = dat(i, j, k, scalar_slot);
        primitive_values_arr(i,j,k) = conserved / rho;
    });
}

void
derive_null (const Box&  ,
             FArrayBox&  ,
             int  ,
             int  ,
             const FArrayBox&  ,
             const FArrayBox&  ,
             const Geometry&  ,
             Real  ,
             const int*  ,
             const int  )
{ }

void
derive_sound_speed (const Box& bx,
                   FArrayBox& derfab,
                   int  ,
                   int  ,
                   const FArrayBox& datfab,
                   const FArrayBox&  ,
                   const Geometry&  ,
                   Real  ,
                   const int*  ,
                   const int  )
{
    auto const dat = datfab.array();
    auto cfab      = derfab.array();

    Real qv = Real(0.0);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real masstheta = dat(i, j, k, RhoPotTemp_comp);
        const Real rho      = dat(i, j, k, ConsDensity_comp);
        AMREX_ALWAYS_ASSERT(masstheta > 0);
        cfab(i,j,k) = std::sqrt(Gamma * getPressureFromRhoTheta(masstheta,qv) / rho);
    });
}

void
derive_temp (const Box& bx,
             FArrayBox& derfab,
             int  ,
             int  ,
             const FArrayBox& datfab,
             const FArrayBox&  ,
             const Geometry&  ,
             Real  ,
             const int*  ,
             const int  )
{
    auto const dat = datfab.array();
    auto tfab      = derfab.array();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real rho = dat(i, j, k, ConsDensity_comp);
        const Real masstheta = dat(i, j, k, RhoPotTemp_comp);
        AMREX_ALWAYS_ASSERT(masstheta > Real(0.0));
        tfab(i,j,k) = getTempFromRhoRhoTheta(rho,masstheta);
    });
}
void
derive_moist_temp (const Box& bx,
             FArrayBox& derfab,
             int  ,
             int  ,
             const FArrayBox& datfab,
             const FArrayBox&  ,
             const Geometry&  ,
             Real  ,
             const int*  ,
             const int  )
{
    auto const dat = datfab.array();
    auto tfab      = derfab.array();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real rho = dat(i, j, k, ConsDensity_comp);
        const Real masstheta = dat(i, j, k, RhoPotTemp_comp);
        AMREX_ALWAYS_ASSERT(masstheta > Real(0.0));
        const Real qv = dat(i, j, k, RhoMoist1_comp) / rho;
        tfab(i,j,k) = getTempFromRhoRhoTheta(rho,masstheta,qv);
    });
}

void
derive_pot_temp (const Box& bx,
              FArrayBox& derfab,
              int  ,
              int  ,
              const FArrayBox& datfab,
              const FArrayBox&  ,
              const Geometry&  ,
              Real  ,
              const int*  ,
              const int  )
{
    derive_rhodivide(bx, derfab, datfab, RhoPotTemp_comp);
}

void
derive_scalar (const Box& bx,
               FArrayBox& derfab,
               int  ,
               int  ,
               const FArrayBox& datfab,
               const FArrayBox&  ,
               const Geometry&  ,
               Real  ,
               const int*  ,
               const int  )
{
    derive_rhodivide(bx, derfab, datfab, RhoTracer_comp);
}

void
derive_KE (const Box& bx,
           FArrayBox& derfab,
           int  ,
           int  ,
           const FArrayBox& datfab,
           const FArrayBox&  ,
           const Geometry&  ,
           Real  ,
           const int*  ,
           const int  )
{
    derive_rhodivide(bx, derfab, datfab, RhoTurbEnergy_comp);
}

void
derive_vorticity_x ( const Box& bx,
               FArrayBox& derfab,
               int dcomp,
               int ncomp,
               const FArrayBox& datfab,
               const FArrayBox& centered_height_fab,
               const Geometry& geomdata,
               Real  ,
               const int*  ,
               const int  ,
               const FArrayBox*  ,
               const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    auto const dat = datfab.array();
    auto tfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_y = two * geomdata.CellSize(1);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        tfab(i,j,k,dcomp) = centered_vorticity_x(i,j,k,dat,z_field_view,mfy,span_y);
    });
}

void
derive_vorticity_y ( const Box& bx,
               FArrayBox& derfab,
               int dcomp,
               int ncomp,
               const FArrayBox& datfab,
               const FArrayBox& centered_height_fab,
               const Geometry& geomdata,
               Real  ,
               const int*  ,
               const int  ,
               const FArrayBox* map_factor_x_fab,
               const FArrayBox*  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    auto const dat = datfab.array();
    auto tfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);

    const Real span_x = two * geomdata.CellSize(0);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        tfab(i,j,k,dcomp) = centered_vorticity_y(i,j,k,dat,z_field_view,mfx,span_x);
    });
}

void
derive_vorticity_z ( const Box& bx,
               FArrayBox& derfab,
               int dcomp,
               int ncomp,
               const FArrayBox& datfab,
               const FArrayBox& centered_height_fab,
               const Geometry& geomdata,
               Real  ,
               const int*  ,
               const int  ,
               const FArrayBox* map_factor_x_fab,
               const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    auto const dat = datfab.array();
    auto tfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_x = two * geomdata.CellSize(0);
    const Real span_y = two * geomdata.CellSize(1);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        tfab(i,j,k,dcomp) = centered_vorticity_z(i,j,k,dat,z_field_view,mfx,mfy,span_x,span_y);
    });
}

void
derive_enstrophy_sq ( const Box& bx,
                     FArrayBox& derfab,
                     int dcomp,
                     int ncomp,
                     const FArrayBox& datfab,
                     const FArrayBox& centered_height_fab,
                     const Geometry& geomdata,
                     Real  ,
                     const int*  ,
                     const int  ,
                     const FArrayBox* map_factor_x_fab,
                     const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    auto const dat = datfab.array();
    auto tfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_x = two * geomdata.CellSize(0);
    const Real span_y = two * geomdata.CellSize(1);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real curl_x = centered_vorticity_x(i,j,k,dat,z_field_view,mfy,span_y);
        Real curl_y = centered_vorticity_y(i,j,k,dat,z_field_view,mfx,span_x);
        Real curl_z = centered_vorticity_z(i,j,k,dat,z_field_view,mfx,mfy,span_x,span_y);

        tfab(i,j,k,dcomp) = curl_x*curl_x + curl_y*curl_y + curl_z*curl_z;
    });
}

void
derive_magvel ( const Box& bx,
                FArrayBox& derfab,
                int dcomp,
                int ncomp,
                const FArrayBox& datfab,
                const FArrayBox&  ,
                const Geometry&  ,
                Real  ,
                const int*  ,
                const int  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    auto const dat = datfab.array();
    auto tfab      = derfab.array();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real u = dat(i,j,k,0);
        Real v = dat(i,j,k,1);
        Real w = dat(i,j,k,2);
        tfab(i,j,k,dcomp) = std::sqrt(u*u + v*v + w*w);
    });
}

void
derive_magvel_sq ( const Box& bx,
                  FArrayBox& derfab,
                  int dcomp,
                  int ncomp,
                  const FArrayBox& datfab,
                  const FArrayBox&  ,
                  const Geometry&  ,
                  Real  ,
                  const int*  ,
                  const int  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    auto const dat = datfab.array();
    auto tfab      = derfab.array();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real u = dat(i,j,k,0);
        Real v = dat(i,j,k,1);
        Real w = dat(i,j,k,2);
        tfab(i,j,k,dcomp) = u*u + v*v + w*w;
    });
}

void
derive_reflectivity ( const Box& bx,
                      FArrayBox& derfab,
                      int dcomp,
                      int  ,
                      const FArrayBox& datfab,
                      const FArrayBox&  ,
                      const Geometry&  ,
                      Real  ,
                      const int*  ,
                      const int  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    auto const dat = datfab.array();
    auto rfab      = derfab.array();

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real rho = dat(i,j,k,ConsDensity_comp);
        Real qv  = std::max(Real(0.0),dat(i,j,k,RhoMoist1_comp)/rho);
        Real qpr = std::max(Real(0.0),dat(i,j,k,RhoMoist4_comp)/rho);
        Real qps = std::max(Real(0.0),dat(i,j,k,RhoMoist5_comp)/rho);
        Real qpg = std::max(Real(0.0),dat(i,j,k,RhoMoist6_comp)/rho);

        Real temp  = getTempFromRhoRhoTheta(rho, dat(i,j,k,RhoPotTemp_comp), qv);

        rfab(i, j, k, dcomp) = peak_radar_dbz(rho, temp, qpr, qps, qpg,
                                                            1, 1, 1, 1);
    });
}

void
derive_max_reflectivity ( const Box& bx,
                         FArrayBox& derfab,
                         int dcomp,
                         int  ,
                         const FArrayBox& datfab,
                         const FArrayBox&  ,
                         const Geometry& geomdata,
                         Real  ,
                         const int*  ,
                         const int  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(covers_full_column(bx,geomdata),
        "max_reflectivity requires boxes spanning the full column: use TileXYOnly() at the call site and do not decompose the grid in z");

    auto const dat = datfab.array();
    auto rfab      = derfab.array();

    Box b2d = makeSlab(bx,2,0);

    Real negative_sentinel = sentinel_large_value;

    ParallelFor(b2d, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
    {
        Real max_reflect = -negative_sentinel;

        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {

            Real rho = dat(i,j,k,ConsDensity_comp);
            Real qv  = std::max(Real(0.0),dat(i,j,k,RhoMoist1_comp)/rho);
            Real qpr = std::max(Real(0.0),dat(i,j,k,RhoMoist4_comp)/rho);
            Real qps = std::max(Real(0.0),dat(i,j,k,RhoMoist5_comp)/rho);
            Real qpg = std::max(Real(0.0),dat(i,j,k,RhoMoist6_comp)/rho);

            Real temp = getTempFromRhoRhoTheta(rho, dat(i,j,k,RhoPotTemp_comp), qv);

            Real dbz = peak_radar_dbz(rho, temp, qpr, qps, qpg,
                                                    1, 1, 1, 1);
            max_reflect = amrex::max(max_reflect, dbz);
        }

        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
            rfab(i, j, k, dcomp) = max_reflect;
        }
    });
}

void
derive_local_helicity ( const Box& bx,
                       FArrayBox& derfab,
                       int dcomp,
                       int  ,
                       const FArrayBox& datfab,
                       const FArrayBox& centered_height_fab,
                       const Geometry& geomdata,
                       Real  ,
                       const int*  ,
                       const int  ,
                       const FArrayBox* map_factor_x_fab,
                       const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    auto const dat = datfab.array();
    auto dfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_x = Real(2.0)*geomdata.CellSize(0);
    const Real span_y = Real(2.0)*geomdata.CellSize(1);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real curl_z = centered_vorticity_z(i,j,k,dat,z_field_view,mfx,mfy,span_x,span_y);
        Real w     = dat(i,j,k,2);

        dfab(i,j,k,dcomp) = curl_z * w;
    });
}

void
derive_vorticity_stretching ( const Box& bx,
                        FArrayBox& derfab,
                        int dcomp,
                        int  ,
                        const FArrayBox& datfab,
                        const FArrayBox& centered_height_fab,
                        const Geometry& geomdata,
                        Real  ,
                        const int*  ,
                        const int  ,
                        const FArrayBox* map_factor_x_fab,
                        const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    auto const dat = datfab.array();
    auto dfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_x = two * geomdata.CellSize(0);
    const Real span_y = two * geomdata.CellSize(1);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real curl_z = centered_vorticity_z(i,j,k,dat,z_field_view,mfx,mfy,span_x,span_y);

        Real span_z = z_field_view(i,j,k+1) - z_field_view(i,j,k-1);
        Real dwdz   = (dat(i,j,k+1,2) - dat(i,j,k-1,2)) / span_z;

        dfab(i,j,k,dcomp) = curl_z * dwdz;
    });
}

void
derive_lat_conv ( const Box& bx,
                 FArrayBox& derfab,
                 int dcomp,
                 int  ,
                 const FArrayBox& datfab,
                 const FArrayBox& centered_height_fab,
                 const Geometry& geomdata,
                 Real  ,
                 const int*  ,
                 const int  ,
                 const FArrayBox* map_factor_x_fab,
                 const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    auto const dat = datfab.array();
    auto dfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_x = two * geomdata.CellSize(0);
    const Real span_y = two * geomdata.CellSize(1);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        Real divergence_2d = d_xi_at_z (i,j,k,0,dat,z_field_view,mfy,span_x)
                   + d_eta_at_z(i,j,k,1,dat,z_field_view,mfx,span_y);
        if (mfx) { divergence_2d *= mfx(i,j,0); }
        if (mfy) { divergence_2d *= mfy(i,j,0); }

        dfab(i,j,k,dcomp) = -divergence_2d;
    });
}

void
derive_helicity ( const Box& bx,
                  FArrayBox& derfab,
                  int dcomp,
                  int  ,
                  const FArrayBox& datfab,
                  const FArrayBox& centered_height_fab,
                  const Geometry& geomdata,
                  Real  ,
                  const int*  ,
                  const int  ,
                  const FArrayBox* map_factor_x_fab,
                  const FArrayBox* map_factor_y_fab)
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(covers_full_column(bx,geomdata),
        "helicity requires boxes spanning the full column: use TileXYOnly() at the call site and do not decompose the grid in z");

    auto const dat = datfab.array();
    auto dfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    auto mfx       = mf_array(map_factor_x_fab);
    auto mfy       = mf_array(map_factor_y_fab);

    const Real span_x = two * geomdata.CellSize(0);
    const Real span_y = two * geomdata.CellSize(1);

    Box b2d = makeSlab(bx,2,0);

    ParallelFor(b2d, [=] AMREX_GPU_DEVICE(int i, int j, int ) noexcept
    {
        const int  klo   = bx.smallEnd(2);
        const Real z_sfc_val = half_value * (z_field_view(i,j,klo) + z_field_view(i,j,klo-1));

        Real helicity_sum = Real(0.0);
        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k)
        {
            Real z = z_field_view(i,j,k) - z_sfc_val;

            if (z > Real(2000.0) && z < Real(5000.0)) {

                Real upper_height = half_value * (z_field_view(i,j,k) + z_field_view(i,j,k+1));
                Real lower_height = half_value * (z_field_view(i,j,k) + z_field_view(i,j,k-1));
                Real dz = upper_height - lower_height;

                Real curl_z = centered_vorticity_z(i,j,k,dat,z_field_view,mfx,mfy,span_x,span_y);
                Real w     = dat(i,j,k,2);

                helicity_sum += curl_z * w * dz;
            }
        }

        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
            dfab(i, j, k, dcomp) = helicity_sum;
        }
    });
}

void
derive_precipitable ( const Box& bx,
                      FArrayBox& derfab,
                      int dcomp,
                      int  ,
                      const FArrayBox& datfab,
                      const FArrayBox& centered_height_fab,
                      const Geometry& geomdata,
                      Real  ,
                      const int*  ,
                      const int  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(covers_full_column(bx,geomdata),
        "precipitable requires boxes spanning the full column: use TileXYOnly() at the call site and do not decompose the grid in z");

    auto const dat = datfab.array();
    auto dfab      = derfab.array();

    Box b2d = makeSlab(bx,2,0);

    auto z_field_view     = centered_height_fab.array();

    ParallelFor(b2d, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
    {
        Real vapor_mix_integral = Real(0.0);

        for (int k = 0; k <= bx.bigEnd(2); ++k)
        {
            Real upper_height = half_value * (z_field_view(i,j,k+1) + z_field_view(i,j,k));
            Real lower_height = half_value * (z_field_view(i,j,k-1) + z_field_view(i,j,k));
            Real dz = upper_height - lower_height;

            Real rhoQ1 = dat(i, j, k, RhoMoist1_comp);

            vapor_mix_integral += rhoQ1 * dz;
        }

        for (int k = bx.smallEnd(2); k <= bx.bigEnd(2); ++k) {
            dfab(i, j, k, dcomp) = vapor_mix_integral;
        }
    });
}

void
derive_most_unstable_cape ( const Box& bx,
                FArrayBox& derfab,
                int dcomp,
                int ncomp,
                const FArrayBox& datfab,
                const FArrayBox& centered_height_fab,
                const Geometry& geomdata,
                Real  ,
                const int*  ,
                const int  )
{
    AMREX_ALWAYS_ASSERT(dcomp == 0);
    AMREX_ALWAYS_ASSERT(ncomp == 1);

    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(covers_full_column(bx,geomdata),
        "unstable_cape requires boxes spanning the full column: use TileXYOnly() at the call site and do not decompose the grid in z");

    const int col_lo_index = geomdata.Domain().smallEnd(2);
    const int col_hi_index = geomdata.Domain().bigEnd(2);

    auto const dat = datfab.array();
    auto dfab      = derfab.array();
    auto z_field_view     = centered_height_fab.array();
    const int ncons = datfab.nComp();

    Box b2d = bx;
    b2d.setSmall(2,0);
    b2d.setBig(2,0);

    const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
    ParallelFor(b2d, [=]
                AMREX_GPU_DEVICE(int i, int j, int) noexcept
    {
        Real unstable_cape = Real(0);
        int klo = col_lo_index;
        int khi = col_hi_index;

        if (ncons > RhoMoist1_comp) {
            Real surface_pres = Real(0);
            for (int k = klo; k <= khi; ++k) {
                Real rho = dat(i,j,k,ConsDensity_comp);
                if (rho <= Real(0)) { continue; }
                Real qv = amrex::max(Real(0), dat(i,j,k,RhoMoist1_comp) / rho);
                surface_pres = amrex::max(surface_pres, getPressureFromRhoTheta(dat(i,j,k,RhoPotTemp_comp), qv));
            }

            if (surface_pres > unstable_cape_search_depth_pa()) {
                Real search_floor_pressure = surface_pres - unstable_cape_search_depth_pa();

                for (int ks = klo; ks < khi; ++ks) {
                    Real source_density = dat(i,j,ks,ConsDensity_comp);
                    if (source_density <= Real(0)) { continue; }

                    Real source_vapor_mix = amrex::max(Real(0), dat(i,j,ks,RhoMoist1_comp) / source_density);
                    Real source_rho_theta = dat(i,j,ks,RhoPotTemp_comp);
                    Real source_pressure  = getPressureFromRhoTheta(source_rho_theta, source_vapor_mix);

                    if (source_pressure < search_floor_pressure) { continue; }

                    Real source_temp = getTempFromRhoRhoTheta(source_density, source_rho_theta, source_vapor_mix);
                    if (source_temp <= Real(0)) { continue; }

                    Real source_dewpoint = unstable_cape_dewpoint_temperature(source_pressure, source_vapor_mix, source_temp);
                    Real lcl_temp   = unstable_cape_lcl_temperature(source_temp, source_dewpoint);
                    Real lcl_pressure   = source_pressure * std::pow(lcl_temp / source_temp, dry_spheat_over_r);
                    lcl_pressure = amrex::min(source_pressure, amrex::max(lcl_pressure, unstable_cape_min_pressure_pa()));

                    Real source_theta = getThetaFromTempPressure(source_temp, source_pressure, dry_r_over_spheat);

                    Real source_cape_sum = Real(0);
                    Real prev_height = z_field_view(i,j,ks);
                    Real prev_buoyancy = Real(0);

                    bool reached_saturation = false;
                    Real prev_moist_temp = lcl_temp;
                    Real prev_moist_pressure = lcl_pressure;

                    for (int k = ks + 1; k <= khi; ++k) {
                        Real env_density = dat(i,j,k,ConsDensity_comp);
                        if (env_density <= Real(0)) { continue; }

                        Real env_vapor_mix = amrex::max(Real(0), dat(i,j,k,RhoMoist1_comp) / env_density);
                        Real env_rho_theta = dat(i,j,k,RhoPotTemp_comp);
                        Real env_pressure  = getPressureFromRhoTheta(env_rho_theta, env_vapor_mix);
                        Real env_temp  = getTempFromRhoRhoTheta(env_density, env_rho_theta, env_vapor_mix);
                        Real env_virtual_temp = unstable_cape_virtual_temperature(env_temp, env_vapor_mix);
                        Real env_height  = z_field_view(i,j,k);

                        Real parcel_temp;
                        Real parcel_vapor_mix;

                        if (env_pressure >= lcl_pressure) {
                            parcel_temp  = getTempFromPressureTheta(env_pressure, source_theta, dry_r_over_spheat);
                            parcel_vapor_mix = source_vapor_mix;
                        } else {
                            if (!reached_saturation) {
                                reached_saturation = true;
                                prev_moist_temp = lcl_temp;
                                prev_moist_pressure = lcl_pressure;
                            }

                            if (env_pressure < prev_moist_pressure) {
                                prev_moist_temp = unstable_cape_integrate_saturated_temperature(prev_moist_temp, prev_moist_pressure, env_pressure, saturation_formula);
                                prev_moist_pressure = env_pressure;
                            }

                            parcel_temp  = prev_moist_temp;
                            parcel_vapor_mix = unstable_cape_saturation_mix(parcel_temp, env_pressure, saturation_formula);
                        }

                        Real parcel_virtual_temp = unstable_cape_virtual_temperature(parcel_temp, parcel_vapor_mix);
                        Real buoy_force = GRAVITY_ACCEL * (parcel_virtual_temp - env_virtual_temp) /
                                        amrex::max(env_virtual_temp, unstable_cape_min_temperature());

                        source_cape_sum += unstable_cape_positive_area(prev_buoyancy, buoy_force, env_height - prev_height);
                        prev_buoyancy = buoy_force;
                        prev_height = env_height;
                    }

                    unstable_cape = amrex::max(unstable_cape, source_cape_sum);
                }
            }
        }

        for (int k = klo; k <= khi; ++k) {
            dfab(i,j,k,dcomp) = unstable_cape;
        }
    });
}

}
