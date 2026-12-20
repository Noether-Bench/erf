#include "AtmSim_ImmersedForcing.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_Integrator_slow_headers.H"
#include "ATMSIM_SourceTermHeaders.H"
#include "ATMSIM_WallStability.H"
#include "ATMSIM_ImmersedWallCell.H"
#include "ATMSIM_ImmersedBuildingMasks.H"
#include "AtmSim_LengthScaleCellSize.H"

using namespace amrex;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
similarity_target_vel (
    const amrex::Real u1_kp1,
    const amrex::Real u2_kp1,
    const amrex::Real delta,
    const amrex::Real z0,
    const amrex::Real blank_value,
    const amrex::Real pot_temp_face,
    const amrex::Real pot_temp_surf,
    const amrex::Real theta_flux_in,
    const amrex::Real Mo_len_in,
    const bool        stab_corr_on,
    const amrex::Real speed_floor,
    const amrex::Real psi_limit_factor,
    const stability_funcs& stab_fns
)
{
    const Real tiny             = std::numeric_limits<amrex::Real>::epsilon();
    Real mom_psi                  = zero;
    Real heat_psi                  = zero;
    Real tang_windspeed_kp1       = std::sqrt(u1_kp1 * u1_kp1 + u2_kp1 * u2_kp1);

    Real ustar = wall_stability::floor_speed(tang_windspeed_kp1, speed_floor) * VON_KARMAN / (std::log(1.5 * delta / z0) - mom_psi);
    Real temp_flux_sum = (theta_flux_in != Real(1.e-8)) ? theta_flux_in : -(pot_temp_face - pot_temp_surf) * ustar * VON_KARMAN / (std::log(1.5 * delta / z0) - heat_psi);
    Real MoLen  = (Mo_len_in != Real(1.e-8)) ? Mo_len_in
               : wall_stability::limit_mo_len(-ustar * ustar * ustar * pot_temp_face / (VON_KARMAN * GRAVITY_ACCEL * temp_flux_sum + tiny), Real(1.5) * delta);
    Real zeta  = wall_stability::limit_zeta(Real(1.5) * delta, MoLen);

    if (stab_corr_on){
        mom_psi          = stab_fns.calc_mom_psi(zeta);
        heat_psi          = stab_fns.calc_heat_psi(zeta);
    }
    ustar = tang_windspeed_kp1 * VON_KARMAN / (std::log(1.5 * delta / z0) - wall_stability::psi_m_limited(mom_psi, Real(1.5) * delta, z0, psi_limit_factor));

    ustar = wall_stability::clip_ustar(ustar);
    mom_psi = wall_stability::clip_psi(mom_psi, half_value * delta, z0, psi_limit_factor);

    Real uGoal      = (1 - blank_value) * ustar / VON_KARMAN * (std::log(half_value * delta / z0) - mom_psi);
    Real u1Goal     = uGoal * u1_kp1 / (tiny + tang_windspeed_kp1);

    return u1Goal;
}

void GroundDrag_Xmom (const Box& tbx,
                                  const Array4<const Real>& u,
                                  const Array4<const Real>& v,
                                  const Array4<const Real>& w,
                                  const Array4<const Real>& cell_values,
                                  const Array4<const Real>& blank_cell_arr,
                                  const Array4<const Real>& blank_xface_arr,
                                  const Array4<const Real>& center_height_arr,
                                  const Array4<      Real>& xmom_forcing_arr,
                                  const Geometry& geom,
                                  const SolverSettings& solveConfig,
                                  const Real fac,
                                  const bool l_drag_in_solve)
{
    const auto dx_arr = geom.CellSizeArray();
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dt = fac;

    const Real momentum_drag_coef = solveConfig.immersed_cd_momentum;
    const Real tiny = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s = one;
    const bool l_implicit_forcing = solveConfig.immersed_implicit_drag;
    const bool l_apply_drag = !l_drag_in_solve;

    const stability_funcs stab_fns = solveConfig.similarity_funcs;
    const Real ggg        = GRAVITY_ACCEL;
    const Real kappa      = VON_KARMAN;
    const Real z0                 = solveConfig.immersed_z0;
    const Real theta_flux_in           = solveConfig.immersed_surf_temp_flux;
    const Real Mo_len_in            = solveConfig.immersed_mo_len_in;
    const Real stab_speed_floor    = solveConfig.immersed_stability_wind_floor;
    const Real psi_limit_factor     = solveConfig.immersed_psi_cap_factor;
    const bool l_use_similarity         = solveConfig.immersed_use_most;
    const bool l_apply_stab_psi = solveConfig.immersed_stability_correction;

    const Real small_volfrac = solveConfig.immersed_small_volfrac;

    ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real ux = u(i, j, k);
        const Real uy = fourth * ( v(i, j  , k  ) + v(i-1, j  , k  )
                                 + v(i, j+1, k  ) + v(i-1, j+1, k  ) );
        const Real uz = fourth * ( w(i, j  , k  ) + w(i-1, j  , k  )
                                 + w(i, j  , k+1) + w(i-1, j  , k+1) );
        const Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);
        Real solid_frac_raw = (blank_xface_arr) ? blank_xface_arr(i, j, k) :
                           half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i-1, j, k));
        const Real blank_value = (solid_frac_raw < small_volfrac) ? zero : solid_frac_raw;

        Real solid_frac_above_raw = (blank_xface_arr) ? blank_xface_arr(i, j, k+1) :
                                 half_value * (blank_cell_arr(i, j, k+1) + blank_cell_arr(i-1, j, k+1));
        const Real solid_frac_above = (solid_frac_above_raw < small_volfrac) ? zero : solid_frac_above_raw;

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);
        const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);

        const Real density_xface = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );

        if ((blank_value > 0 && (solid_frac_above == zero)) && l_use_similarity && (l_apply_drag || blank_value < one)) {
            const Real ux_kp1 = u(i, j, k+1) ;
            const Real uy_kp1 = fourth * ( v(i, j  , k+1) + v(i-1, j  , k+1)
                               + v(i, j+1, k+1) + v(i-1, j+1, k+1) ) ;
            const Real h_windspeed_kp1 = std::sqrt(ux_kp1 * ux_kp1 + uy_kp1 * uy_kp1);

            const Real pot_temp_xface = (half_value * (cell_values(i,j,k  ,RhoPotTemp_comp) + cell_values(i-1,j,k, RhoPotTemp_comp))) / density_xface;
            const Real density_xface_below    = half_value * ( cell_values(i,j,k-1,ConsDensity_comp) + cell_values(i-1,j,k-1,ConsDensity_comp) );
            const Real pot_temp_xface_below  = (half_value * (cell_values(i,j,k-1,RhoPotTemp_comp) + cell_values(i-1,j,k-1, RhoPotTemp_comp))) / density_xface_below;
            const Real pot_temp_surf         = pot_temp_xface_below;

            Real mom_psi = zero;
            Real heat_psi = zero;
            Real ustar = wall_stability::floor_speed(h_windspeed_kp1, stab_speed_floor) * kappa / (std::log(Real(1.5) * cell_size_z / z0) - mom_psi);
            Real temp_flux_sum = (theta_flux_in != Real(1e-8)) ? theta_flux_in : -(pot_temp_xface - pot_temp_surf) * ustar * kappa / (std::log(Real(1.5) * cell_size_z / z0) - heat_psi);
            Real MoLen  = (Mo_len_in  != Real(1e-8)) ? Mo_len_in
                       : wall_stability::limit_mo_len(-ustar * ustar * ustar * pot_temp_xface / (kappa * ggg * temp_flux_sum + tiny), Real(1.5) * cell_size_z);
            Real zeta  = wall_stability::limit_zeta(Real(1.5) * cell_size_z, MoLen);

            if (l_apply_stab_psi) {
                mom_psi          = stab_fns.calc_mom_psi(zeta);
                heat_psi          = stab_fns.calc_heat_psi(zeta);
            }
            ustar = h_windspeed_kp1 * kappa / (std::log(Real(1.5) * cell_size_z / z0) - wall_stability::psi_m_limited(mom_psi, Real(1.5) * cell_size_z, z0, psi_limit_factor));

            ustar = wall_stability::clip_ustar(ustar);
            mom_psi = wall_stability::clip_psi(mom_psi, half_value * cell_size_z, z0, psi_limit_factor);

            const Real uGoal  = ustar / kappa * (std::log(half_value * cell_size_z / z0) - mom_psi);
            Real uxGoal = uGoal * ux_kp1 / (tiny + h_windspeed_kp1);
            const Real target_gap_x = -(uxGoal - ux);
            const Real lambda = (1-blank_value) * CdM * U_s;
            const Real eff_drag_rate    = l_implicit_forcing ? lambda / (one + lambda*dt) : lambda;
            xmom_forcing_arr(i, j, k) -= eff_drag_rate * density_xface * target_gap_x;
        } else if (l_apply_drag) {
            const Real lambda = blank_value * CdM * vel_mag_drag;
            const Real eff_drag_rate    = l_implicit_forcing ? lambda / (one + lambda*dt) : lambda;
            xmom_forcing_arr(i, j, k) -= eff_drag_rate * density_xface * ux;
        }
    });
}

void GroundDrag_Ymom (const Box& tby,
                                  const Array4<const Real>& u,
                                  const Array4<const Real>& v,
                                  const Array4<const Real>& w,
                                  const Array4<const Real>& cell_values,
                                  const Array4<const Real>& blank_cell_arr,
                                  const Array4<const Real>& blank_yface_arr,
                                  const Array4<const Real>& center_height_arr,
                                  const Array4<      Real>& ymom_forcing_arr,
                                  const Geometry& geom,
                                  const SolverSettings& solveConfig,
                                  const Real fac,
                                  const bool l_drag_in_solve)
{
    const auto dx_arr = geom.CellSizeArray();
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dt = fac;

    const Real momentum_drag_coef = solveConfig.immersed_cd_momentum;
    const Real tiny = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s = one;
    const bool l_implicit_forcing = solveConfig.immersed_implicit_drag;
    const bool l_apply_drag = !l_drag_in_solve;

    const stability_funcs stab_fns = solveConfig.similarity_funcs;
    const Real ggg        = GRAVITY_ACCEL;
    const Real kappa      = VON_KARMAN;
    const Real z0                 = solveConfig.immersed_z0;
    const Real theta_flux_in           = solveConfig.immersed_surf_temp_flux;
    const Real Mo_len_in            = solveConfig.immersed_mo_len_in;
    const Real stab_speed_floor    = solveConfig.immersed_stability_wind_floor;
    const Real psi_limit_factor     = solveConfig.immersed_psi_cap_factor;
    const bool l_use_similarity         = solveConfig.immersed_use_most;
    const bool l_apply_stab_psi = solveConfig.immersed_stability_correction;

    const Real small_volfrac = solveConfig.immersed_small_volfrac;

    ParallelFor(tby, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real ux = fourth * ( u(i  , j  , k  ) + u(i  , j-1, k  )
                               + u(i+1, j  , k  ) + u(i+1, j-1, k  ) );
        const Real uy = v(i, j, k);
        const Real uz = fourth * ( w(i  , j  , k  ) + w(i  , j-1, k  )
                               + w(i  , j  , k+1) + w(i  , j-1, k+1) );
        const Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);
        Real solid_frac_raw = (blank_yface_arr) ? blank_yface_arr(i, j, k) :
                           half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i, j-1, k));
        const Real blank_value = (solid_frac_raw < small_volfrac) ? zero : solid_frac_raw;

        Real solid_frac_above_raw = (blank_yface_arr) ? blank_yface_arr(i, j, k+1) :
                                 half_value * (blank_cell_arr(i, j, k+1) + blank_cell_arr(i, j-1, k+1));
        const Real solid_frac_above = (solid_frac_above_raw < small_volfrac) ? zero : solid_frac_above_raw;

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);
        const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);

        const Real density_yface =  half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );

        if ((blank_value > 0 && (solid_frac_above == zero)) && l_use_similarity && (l_apply_drag || blank_value < one)) {
            const Real ux_kp1 = fourth * ( u(i  , j  , k+1) + u(i  , j-1, k+1)
                               + u(i+1, j  , k+1) + u(i+1, j-1, k+1) );
            const Real uy_kp1 = v(i, j, k+1) ;
            const Real h_windspeed_kp1 = std::sqrt(ux_kp1 * ux_kp1 + uy_kp1 * uy_kp1);

            const Real pot_temp_yface = (half_value * (cell_values(i,j,k  ,RhoPotTemp_comp) + cell_values(i,j-1,k, RhoPotTemp_comp))) / density_yface;
            const Real density_yface_below    =  half_value * ( cell_values(i,j,k-1,ConsDensity_comp) + cell_values(i,j-1,k-1,ConsDensity_comp) );
            const Real pot_temp_yface_below  = (half_value * (cell_values(i,j,k-1,RhoPotTemp_comp) + cell_values(i,j-1,k-1, RhoPotTemp_comp))) / density_yface_below;
            const Real pot_temp_surf         = pot_temp_yface_below;

            Real mom_psi = zero;
            Real heat_psi = zero;
            Real ustar = wall_stability::floor_speed(h_windspeed_kp1, stab_speed_floor) * kappa / (std::log(Real(1.5) * cell_size_z / z0) - mom_psi);
            Real temp_flux_sum = (theta_flux_in != Real(1e-8)) ? theta_flux_in : -(pot_temp_yface - pot_temp_surf) * ustar * kappa / (std::log(Real(1.5) * cell_size_z / z0) - heat_psi);
            Real MoLen  = (Mo_len_in  != Real(1e-8)) ? Mo_len_in
                       : wall_stability::limit_mo_len(-ustar * ustar * ustar * pot_temp_yface / (kappa * ggg * temp_flux_sum + tiny), Real(1.5) * cell_size_z);
            Real zeta  = wall_stability::limit_zeta(Real(1.5) * cell_size_z, MoLen);

            if (l_apply_stab_psi) {
                mom_psi          = stab_fns.calc_mom_psi(zeta);
                heat_psi          = stab_fns.calc_heat_psi(zeta);
            }
            ustar = h_windspeed_kp1 * kappa / (std::log(Real(1.5) * cell_size_z / z0) - wall_stability::psi_m_limited(mom_psi, Real(1.5) * cell_size_z, z0, psi_limit_factor));

            ustar = wall_stability::clip_ustar(ustar);
            mom_psi = wall_stability::clip_psi(mom_psi, half_value * cell_size_z, z0, psi_limit_factor);

            const Real uGoal  = ustar / kappa * (std::log(half_value * cell_size_z / z0) - mom_psi);
            Real uyGoal = uGoal * uy_kp1 / (tiny + h_windspeed_kp1);
            const Real target_gap_y = -(uyGoal - uy);
            const Real lambda = (1 - blank_value) * CdM * U_s;
            const Real eff_drag_rate    = l_implicit_forcing ? lambda / (one + lambda*dt) : lambda;
            ymom_forcing_arr(i, j, k) -= eff_drag_rate * density_yface * target_gap_y;
        } else if (l_apply_drag) {
            const Real lambda = blank_value * CdM * vel_mag_drag;
            const Real eff_drag_rate    = l_implicit_forcing ? lambda / (one + lambda*dt) : lambda;
            ymom_forcing_arr(i, j, k) -= eff_drag_rate * density_yface * uy;
        }
    });
}

static immersed_wall::WallBoundary
build_wall_cond (const SolverSettings& sc, const Real time)
{
    immersed_wall::WallBoundary c;
    c.stab_fns = sc.similarity_funcs;
    c.moisture_flag = (sc.humid_indices.qv != MoistureSlots::absent);
    if (sc.immersed_surf_moist_flux != zero) {
        c.moist_method = immersed_wall::WallBoundary::surf_moisture_on;
        c.vapor_flux_mo = sc.immersed_surf_moist_flux;
    } else if (sc.immersed_surf_moist >= zero) {
        c.moist_method = immersed_wall::WallBoundary::surface_humidity;
        c.q_s = sc.immersed_surf_moist;
    }
    if (sc.immersed_mo_len_in != Real(1e-8)) {
        c.type = immersed_wall::WallBoundary::length_given;
        c.inv_obukhov = one / sc.immersed_mo_len_in;
    } else if (sc.immersed_surf_temp_flux != Real(1e-8)) {
        c.type = immersed_wall::WallBoundary::sensible_flux;
        c.q = sc.immersed_surf_temp_flux;
    } else if (sc.immersed_init_surf_temp > zero) {
        c.type = immersed_wall::WallBoundary::fixed_rough_temp;
        c.surface_theta = sc.immersed_init_surf_temp + sc.immersed_surf_heating_rate * time;
    }
    return c;
}

namespace {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_solid_frac (const Array4<const Real>& tb, const Array4<const Real>& terrain_blank_face,
                   int i, int j, int kk, int io, int jo, int klo, int khi, Real small) noexcept
{
    const int kc = amrex::min(amrex::max(kk, klo), khi);
    const Real b = (terrain_blank_face) ? terrain_blank_face(i, j, kc) : half_value * (tb(i, j, kc) + tb(i-io, j-jo, kc));
    return (b < small) ? zero : b;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real cell_solid_frac (const Array4<const Real>& tb, int i, int j, int kk, int klo, int khi, Real small) noexcept
{
    const Real b = tb(i, j, amrex::min(amrex::max(kk, klo), khi));
    return (b < small) ? zero : b;
}

template <int dir>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_tang_speed (const Array4<const Real>& u, const Array4<const Real>& v, int i, int j, int kk) noexcept
{
    const Real un = (dir == 0) ? u(i, j, kk) : v(i, j, kk);
    const Real uc = (dir == 0) ? fourth * ( v(i, j, kk) + v(i-1, j, kk) + v(i, j+1, kk) + v(i-1, j+1, kk) )
                               : fourth * ( u(i, j, kk) + u(i+1, j, kk) + u(i, j-1, kk) + u(i+1, j-1, kk) );
    return std::sqrt(un * un + uc * uc);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_pot_temp (const Array4<const Real>& cell_values, int i, int j, int kk, int io, int jo) noexcept
{
    return half_value * ( cell_values(i,j,kk,RhoPotTemp_comp) / cell_values(i,j,kk,ConsDensity_comp)
                    + cell_values(i-io,j-jo,kk,RhoPotTemp_comp) / cell_values(i-io,j-jo,kk,ConsDensity_comp) );
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real face_humidity (const Array4<const Real>& cell_values, int comp, int i, int j, int kk, int io, int jo) noexcept
{
    return (comp < 0) ? zero
         : half_value * ( cell_values(i,j,kk,comp) / cell_values(i,j,kk,ConsDensity_comp)
                    + cell_values(i-io,j-jo,kk,comp) / cell_values(i-io,j-jo,kk,ConsDensity_comp) );
}

}

template <int dir>
void GroundDrag_HorizMom_FractionStress (const Box& tb,
                                                    const Array4<const Real>& u,
                                                    const Array4<const Real>& v,
                                                    const Array4<const Real>& w,
                                                    const Array4<const Real>& cell_values,
                                                    const Array4<const Real>& blank_cell_arr,
                                                    const Array4<const Real>& solid_frac_face_arr,
                                                    const Array4<      Real>& mom_tendency_arr,
                                                    const Geometry& geom,
                                                    const SolverSettings& solveConfig,
                                                    const Real dt,
                                                    const Real time,
                                                    const bool l_drag_in_solve)
{
    const Real* dx_arr = geom.CellSize();
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dz   = dx_arr[2];
    const Real momentum_drag_coef = solveConfig.immersed_cd_momentum;
    const Real z0      = solveConfig.immersed_z0;
    const bool l_implicit_forcing = solveConfig.immersed_implicit_drag;
    const bool l_apply_drag = !l_drag_in_solve;
    const Real tiny  = std::numeric_limits<Real>::epsilon();
    const Real small = solveConfig.immersed_small_volfrac;
    const immersed_wall::WallBoundary cond = build_wall_cond(solveConfig, time);
    const int vap_comp_index = cond.moisture_flag ? solveConfig.humid_indices.qv : -1;
    constexpr int io = (dir == 0) ? 1 : 0;
    constexpr int jo = (dir == 1) ? 1 : 0;
    const int klo = geom.Domain().smallEnd(2);
    const int khi = geom.Domain().bigEnd(2);

    ParallelFor(tb, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real solid_frac_km1 = face_solid_frac(blank_cell_arr, solid_frac_face_arr, i, j, k-1, io, jo, klo, khi, small);
        const Real b_k   = face_solid_frac(blank_cell_arr, solid_frac_face_arr, i, j, k,   io, jo, klo, khi, small);
        const Real solid_frac_kp1 = face_solid_frac(blank_cell_arr, solid_frac_face_arr, i, j, k+1, io, jo, klo, khi, small);
        const Real rho_stagger_val = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-io,j-jo,k,ConsDensity_comp) );
        const Real un = (dir == 0) ? u(i, j, k) : v(i, j, k);

        if (immersed_wall::is_transition_cell(small, solid_frac_km1, b_k, solid_frac_kp1)) {
            const Real ut     = face_tang_speed<dir>(u, v, i, j, k);
            const Real ut_above = face_tang_speed<dir>(u, v, i, j, k+1);
            const immersed_wall::WallScales ws = immersed_wall::estimate_wall_scales(ut, ut_above,
                                                              face_pot_temp(cell_values, i, j, k,   io, jo),
                                                              face_pot_temp(cell_values, i, j, k+1, io, jo),
                                                              face_humidity(cell_values, vap_comp_index, i, j, k,   io, jo),
                                                              face_humidity(cell_values, vap_comp_index, i, j, k+1, io, jo),
                                                              immersed_wall::solid_fraction(small, b_k), dz, z0, cond);
            mom_tendency_arr(i, j, k) -= immersed_wall::momentum_loss_rate(ws.ustar, ut, dz, dt) * rho_stagger_val * un;
        } else if (l_apply_drag) {
            const Real wz = (dir == 0) ? fourth * ( w(i, j, k) + w(i-1, j, k) + w(i, j, k+1) + w(i-1, j, k+1) )
                                       : fourth * ( w(i, j, k) + w(i, j-1, k) + w(i, j, k+1) + w(i, j-1, k+1) );
            const Real uh = face_tang_speed<dir>(u, v, i, j, k);
            const Real vel_mag_drag = std::sqrt(uh * uh + wz * wz);
            const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*dz, one/three);
            const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);
            const Real lambda = b_k * CdM * vel_mag_drag;
            const Real eff_drag_rate = l_implicit_forcing ? lambda / (one + lambda*dt) : lambda;
            mom_tendency_arr(i, j, k) -= eff_drag_rate * rho_stagger_val * un;
        }
    });
}

void GroundDrag_Xmom_FractionStress (const Box& tbx,
                                                 const Array4<const Real>& u,
                                                 const Array4<const Real>& v,
                                                 const Array4<const Real>& w,
                                                 const Array4<const Real>& cell_values,
                                                 const Array4<const Real>& blank_cell_arr,
                                                 const Array4<const Real>& blank_xface_arr,
                                                 const Array4<      Real>& xmom_forcing_arr,
                                                 const Geometry& geom,
                                                 const SolverSettings& solveConfig,
                                                 const Real fac,
                                                 const Real time,
                                                 const bool l_drag_in_solve)
{
    GroundDrag_HorizMom_FractionStress<0>(tbx, u, v, w, cell_values, blank_cell_arr, blank_xface_arr,
                                                      xmom_forcing_arr, geom, solveConfig, fac, time, l_drag_in_solve);
}

void GroundDrag_Ymom_FractionStress (const Box& tby,
                                                 const Array4<const Real>& u,
                                                 const Array4<const Real>& v,
                                                 const Array4<const Real>& w,
                                                 const Array4<const Real>& cell_values,
                                                 const Array4<const Real>& blank_cell_arr,
                                                 const Array4<const Real>& blank_yface_arr,
                                                 const Array4<      Real>& ymom_forcing_arr,
                                                 const Geometry& geom,
                                                 const SolverSettings& solveConfig,
                                                 const Real fac,
                                                 const Real time,
                                                 const bool l_drag_in_solve)
{
    GroundDrag_HorizMom_FractionStress<1>(tby, u, v, w, cell_values, blank_cell_arr, blank_yface_arr,
                                                      ymom_forcing_arr, geom, solveConfig, fac, time, l_drag_in_solve);
}

void GroundDrag_Scalar_FractionStress (const Box& bx,
                                                   const Array4<const Real>& u,
                                                   const Array4<const Real>& v,
                                                   const Array4<const Real>& cell_values,
                                                   const Array4<const Real>& blank_cell_arr,
                                                   const Array4<      Real>& cell_increment,
                                                   const Array4<      Real>& wall_hflux_ext,
                                                   const Array4<      Real>& wall_k_goal,
                                                   const Geometry& geom,
                                                   const SolverSettings& solveConfig,
                                                   const Table1D<Real>& mean_radius,
                                                   const Table1D<Real>& t_avg_table,
                                                   const Real dt,
                                                   const Real time,
                                                   const bool wall_turb_energy,
                                                   const Real turb_visc_coeff_base,
                                                   const Array4<      Real>& wall_qflux_ext,
                                                   const bool wall_tke_humid)
{
    const Real* dx_arr = geom.CellSize();
    const Real dz = dx_arr[2];
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real tke_relax_factor = solveConfig.immersed_wall_tke_time_factor;
    const bool tke_set_direct = (tke_relax_factor <= one);
    const Real cell_drag_coef = solveConfig.immersed_cd_scalar / std::pow(cell_scale_arr[0]*cell_scale_arr[1]*dz, one/three);
    const Real z0    = solveConfig.immersed_z0;
    const Real small = solveConfig.immersed_small_volfrac;
    const immersed_wall::WallBoundary cond = build_wall_cond(solveConfig, time);
    const int klo = geom.Domain().smallEnd(2);
    const int khi = geom.Domain().bigEnd(2);
    const bool has_avg_profiles = (mean_radius && t_avg_table);
    const int vap_comp_index = cond.moisture_flag ? solveConfig.humid_indices.qv : -1;
    const bool has_moisture_bc = (vap_comp_index >= 0) && (cond.moist_method != immersed_wall::WallBoundary::no_moisture);

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real b_k = cell_solid_frac(blank_cell_arr, i, j, k, klo, khi, small);
        if (wall_hflux_ext) { wall_hflux_ext(i, j, k) = zero; }
        if (wall_qflux_ext) { wall_qflux_ext(i, j, k) = zero; }
        if (wall_k_goal) { wall_k_goal(i, j, k) = -one; }

        if (immersed_wall::is_transition_cell(small, cell_solid_frac(blank_cell_arr, i, j, k-1, klo, khi, small), b_k,
                                  cell_solid_frac(blank_cell_arr, i, j, k+1, klo, khi, small))) {
            const Real uc0 = half_value * (u(i, j, k)   + u(i+1, j, k));
            const Real vc0 = half_value * (v(i, j, k)   + v(i, j+1, k));
            const Real uc1 = half_value * (u(i, j, k+1) + u(i+1, j, k+1));
            const Real vc1 = half_value * (v(i, j, k+1) + v(i, j+1, k+1));
            const Real rho       = cell_values(i, j, k,   ConsDensity_comp);
            const Real pottemp     = cell_values(i, j, k,   RhoPotTemp_comp) / rho;
            const Real theta_ref_scale = cell_values(i, j, k+1, RhoPotTemp_comp) / cell_values(i, j, k+1, ConsDensity_comp);
            const Real q     = (vap_comp_index >= 0) ? cell_values(i, j, k,   vap_comp_index) / rho : zero;
            const Real q_above = (vap_comp_index >= 0) ? cell_values(i, j, k+1, vap_comp_index) / cell_values(i, j, k+1, ConsDensity_comp) : zero;
            const immersed_wall::WallScales ws = immersed_wall::estimate_wall_scales(std::sqrt(uc0*uc0 + vc0*vc0), std::sqrt(uc1*uc1 + vc1*vc1),
                                                              pottemp, theta_ref_scale, q, q_above,
                                                              immersed_wall::solid_fraction(small, b_k), dz, z0, cond);
            cell_increment(i, j, k, RhoPotTemp_comp) += rho * immersed_wall::theta_source(ws, pottemp, cond, dz, dt);
            if (wall_hflux_ext) { wall_hflux_ext(i, j, k) = -ws.ustar * ws.pot_temp_scale; }
            if (has_moisture_bc) {
                cell_increment(i, j, k, vap_comp_index) += rho * immersed_wall::wall_vapor_source(ws, q, cond, dz, dt);
            }
            if (wall_qflux_ext) { wall_qflux_ext(i, j, k) = -ws.ustar * ws.moist_star; }
            if (wall_turb_energy) {
                const Real tke_wall_target = (wall_tke_humid && cond.moisture_flag)
                    ? immersed_wall::wall_turb_energy(ws, immersed_wall::solid_fraction(small, b_k), dz, z0, turb_visc_coeff_base,
                                        immersed_wall::virtual_pot_scale(ws, pottemp, q), immersed_wall::virtual_pot_temp(pottemp, q))
                    : immersed_wall::wall_turb_energy(ws, immersed_wall::solid_fraction(small, b_k), dz, z0, pottemp, turb_visc_coeff_base);
                if (wall_k_goal) { wall_k_goal(i, j, k) = tke_wall_target; }
                if (!tke_set_direct) {
                    const Real tke_specific_now  = cell_values(i, j, k, RhoTurbEnergy_comp) / rho;
                    cell_increment(i, j, k, RhoTurbEnergy_comp) += rho * (tke_wall_target - tke_specific_now) / (tke_relax_factor * dt);
                }
            }
        } else if (b_k == one && has_avg_profiles) {
            const Real density_avg   = mean_radius(k);
            const Real theta_vol_avg = t_avg_table(k) / density_avg;
            cell_increment(i, j, k, ConsDensity_comp)      -= cell_drag_coef * (cell_values(i,j,k,ConsDensity_comp) - density_avg);
            cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * (cell_values(i,j,k,RhoPotTemp_comp) - density_avg * theta_vol_avg);
        }
    });
}


void GroundDrag_Zmom (const Box& tbz,
                                  const Array4<const Real>& u,
                                  const Array4<const Real>& v,
                                  const Array4<const Real>& w,
                                  const Array4<const Real>& cell_values,
                                  const Array4<const Real>& blank_cell_arr,
                                  const Array4<const Real>& blank_zface_arr,
                                  const Array4<const Real>& center_height_arr,
                                  const Array4<      Real>& zmom_forcing_arr,
                                  const Geometry& geom,
                                  const SolverSettings& solveConfig,
                                  const Real fac,
                                  const bool l_drag_in_solve)
{
    const auto dx_arr = geom.CellSizeArray();
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dt = fac;

    const Real momentum_drag_coef = solveConfig.immersed_cd_momentum;
    const Real tiny = std::numeric_limits<amrex::Real>::epsilon();
    const bool l_implicit_forcing = solveConfig.immersed_implicit_drag;
    const bool l_apply_drag = !l_drag_in_solve;

    const Real small_volfrac = solveConfig.immersed_small_volfrac;

    ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real ux = fourth * ( u(i  , j  , k  ) + u(i+1, j  , k  )
                                 + u(i  , j  , k-1) + u(i+1, j  , k-1) );
        const Real uy = fourth * ( v(i  , j  , k  ) + v(i  , j+1, k  )
                                 + v(i  , j  , k-1) + v(i  , j+1, k-1) );
        const Real uz = w(i, j, k);
        const Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);
        Real solid_frac_raw = (blank_zface_arr) ? blank_zface_arr(i, j, k) :
                           half_value * (blank_cell_arr(i, j, k) + blank_cell_arr(i, j, k-1));
        const Real blank_value = (solid_frac_raw < small_volfrac) ? zero : solid_frac_raw;

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);
        const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);

        const Real density_zface =  half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
        const Real lambda = blank_value * CdM * vel_mag_drag;
        const Real eff_drag_rate    = l_implicit_forcing ? lambda / (one + lambda*dt) : lambda;
        if (l_apply_drag) { zmom_forcing_arr(i, j, k) -= eff_drag_rate * density_zface * uz; }
    });
}

void BuildingDrag_Xmom (const Box& tbx,
                                    const Array4<const Real>& u,
                                    const Array4<const Real>& v,
                                    const Array4<const Real>& w,
                                    const Array4<const Real>& cell_values,
                                    const Array4<const Real>& blank_cell_arr,
                                    const Array4<const Real>& blank_xface_arr,
                                    const Array4<const Real>& center_height_arr,
                                    const Array4<      Real>& xmom_forcing_arr,
                                    const Geometry& geom,
                                    const SolverSettings& solveConfig,
                                    const Real fac,
                                    bool is_slow_stage,
                                    const bool l_drag_in_solve,
                                    const Real effective_coef)
{
    const auto dx_arr = geom.CellSizeArray();
    const Real cell_size_y = dx_arr[1];
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dt = fac;

    const Real momentum_drag_coef          = effective_coef >= zero ? effective_coef : solveConfig.immersed_cd_momentum;
    const Real tiny             = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s              = one;

    const Real z0                      = solveConfig.immersed_z0;
    const Real theta_flux_in                = solveConfig.immersed_surf_temp_flux;
    const Real Mo_len_in                 = solveConfig.immersed_mo_len_in;
    const Real stab_speed_floor         = solveConfig.immersed_stability_wind_floor;
    const Real psi_limit_factor          = solveConfig.immersed_psi_cap_factor;
    const bool l_use_similarity              = solveConfig.immersed_use_most;
    const bool l_apply_stab_psi  = solveConfig.immersed_stability_correction;
    const stability_funcs stab_fns = solveConfig.similarity_funcs;

    const Real damp_speed_floor           = solveConfig.immersed_ws_floor;
    const Real damping_coef         = solveConfig.immersed_damp_alpha;
    const bool l_implicit_forcing    = solveConfig.immersed_implicit_drag;
    const bool l_in_projection               = l_drag_in_solve;

    const Real small_volfrac = solveConfig.immersed_small_volfrac;
    const bool l_binarize_blank = solveConfig.immersed_snap_partial_cells;
    const int domain_vert_lo = geom.Domain().smallEnd(2);


    ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real ux   = u(i, j, k  );
        const Real uy   = fourth * ( v(i, j  , k  ) + v(i-1, j  , k  )
                                   + v(i, j+1, k  ) + v(i-1, j+1, k  ) );
        const Real uz   = fourth * ( w(i, j  , k  ) + w(i-1, j  , k  )
                                   + w(i, j  , k+1) + w(i-1, j  , k+1) );
        const amrex::Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);

        const Real density_xface   = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i-1,j,k,ConsDensity_comp) );
        const Real pot_temp_xface = (half_value * (cell_values(i,j,k,RhoPotTemp_comp) + cell_values(i-1,j,k, RhoPotTemp_comp))) / density_xface;

        const bld_masks::HorizFaceBlank fc = bld_masks::sample_horiz_plane<0>(blank_cell_arr, blank_xface_arr, i, j, k, domain_vert_lo, l_binarize_blank, small_volfrac);
        const Real blank_value       = fc.t;
        const Real solid_frac_law = l_binarize_blank ? zero : blank_value;
        const Real solid_frac_below = fc.below;
        const Real solid_frac_above = fc.above;
        const Real solid_frac_minus_y = fc.lo;
        const Real solid_frac_plus_y = fc.hi;

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);
        const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);
        const bool is_perp_face = fc.normal;

        bld_masks::HorizWeightSet mk = bld_masks::compute_horiz_weights(blank_value, solid_frac_below, solid_frac_above, solid_frac_minus_y, solid_frac_plus_y,
                                                    is_perp_face, l_use_similarity, l_binarize_blank);
        if (l_in_projection) {
            mk.wall = zero; mk.side = zero; mk.interior = zero;
            if (fc.raw == one) { mk.roof = zero; mk.lo = zero; mk.hi = zero; }
        }
        const Real top_mask      = mk.roof;
        const Real minus_y_mask     = mk.lo;
        const Real plus_y_mask     = mk.hi;
        const Real vertical_mask      = mk.wall;
        const Real x_side_mask = mk.side;
        const Real body_core_mask  = mk.interior;

        Real drag             = zero;
        Real u1_neighbor      = zero;
        Real u2_neighbor      = zero;
        Real density_xface_inside = density_xface;
        Real pot_temp_surf       = pot_temp_xface;
        Real target_gap_x     = zero;
        Real u_setpoint         = zero;

        if (top_mask == one) {
            u1_neighbor         = u(i, j, k+1) ;
            u2_neighbor         = fourth * ( v(i, j  , k+1) + v(i-1, j  , k+1)
                                           + v(i, j+1, k+1) + v(i-1, j+1, k+1) ) ;
            density_xface_inside    =  half_value * (cell_values(i,j,k-1,ConsDensity_comp) + cell_values(i-1,j,k-1,ConsDensity_comp));
            pot_temp_surf          = (half_value * (cell_values(i,j,k-1,RhoPotTemp_comp) + cell_values(i-1,j,k-1, RhoPotTemp_comp))) / density_xface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_z, z0, solid_frac_law, pot_temp_xface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_x        = -(u_setpoint - ux);
            drag               += target_gap_x * top_mask * density_xface * CdM * U_s;
        }

        if (minus_y_mask == one) {
            u1_neighbor         = u(i, j-1, k  );
            u2_neighbor         = fourth * ( w(i, j-1, k  ) + w(i-1, j-1, k  )
                                           + w(i, j-1, k+1) + w(i-1, j-1, k+1) ) ;
            density_xface_inside    = half_value * ( cell_values(i,j+1,k,ConsDensity_comp) + cell_values(i-1,j+1,k,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i,j+1,k,RhoPotTemp_comp) + cell_values(i-1,j+1,k, RhoPotTemp_comp))) / density_xface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_y, z0, solid_frac_law, pot_temp_xface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_x        = -(u_setpoint - ux);
            drag               += target_gap_x * minus_y_mask * density_xface * CdM * U_s;
        }

        if (plus_y_mask == one) {
            u1_neighbor         = u(i, j+1, k  ) ;
            u2_neighbor         = fourth * ( w(i, j+1, k  ) + w(i-1, j+1, k  )
                                           + w(i, j+1, k+1) + w(i-1, j+1, k+1) ) ;
            density_xface_inside    = half_value * ( cell_values(i,j-1,k,ConsDensity_comp) + cell_values(i-1,j-1,k,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i,j-1,k,RhoPotTemp_comp) + cell_values(i-1,j-1,k, RhoPotTemp_comp))) / density_xface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_y, z0, solid_frac_law, pot_temp_xface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_x        = -(u_setpoint - ux);
            drag               += target_gap_x * plus_y_mask * density_xface * CdM * U_s;
        }

        if (vertical_mask == one || x_side_mask == one) {
            drag               += (vertical_mask + x_side_mask) * blank_value * density_xface * CdM * ux * vel_mag_drag;
        }

        if (body_core_mask == one) {
            drag               += body_core_mask * density_xface * CdM * ux * vel_mag_drag;
        }

        if (l_implicit_forcing) {
            const Real lambda = CdM * ( (top_mask + minus_y_mask + plus_y_mask) * U_s
                                       + (vertical_mask + x_side_mask) * blank_value * vel_mag_drag
                                       + body_core_mask * vel_mag_drag );
            xmom_forcing_arr(i,j,k) -= drag / (one + lambda*dt);
        } else if (is_slow_stage) {
            Real drag_increment = dt * -drag;
            Real damp_limit = damping_coef * amrex::max(amrex::Math::abs(ux), damp_speed_floor);
            if (amrex::Math::abs(ux) < 0.1){
                damp_limit =one * amrex::max(amrex::Math::abs(ux), damp_speed_floor);
            }
            drag_increment = amrex::min(amrex::max(drag_increment, -damp_limit), damp_limit);
            xmom_forcing_arr(i,j,k) += drag_increment / dt;
        } else {
            xmom_forcing_arr(i, j, k) -= drag;
        }
    });
}

void BuildingDrag_Ymom (const Box& tby,
                                    const Array4<const Real>& u,
                                    const Array4<const Real>& v,
                                    const Array4<const Real>& w,
                                    const Array4<const Real>& cell_values,
                                    const Array4<const Real>& blank_cell_arr,
                                    const Array4<const Real>& blank_yface_arr,
                                    const Array4<const Real>& center_height_arr,
                                    const Array4<      Real>& ymom_forcing_arr,
                                    const Geometry& geom,
                                    const SolverSettings& solveConfig,
                                    const Real fac,
                                    bool is_slow_stage,
                                    const bool l_drag_in_solve,
                                    const Real effective_coef)
{
    const auto dx_arr = geom.CellSizeArray();
    const Real cell_size_x = dx_arr[0];
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dt = fac;

    const Real momentum_drag_coef          = effective_coef >= zero ? effective_coef : solveConfig.immersed_cd_momentum;
    const Real tiny             = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s              = one;

    const Real z0                      = solveConfig.immersed_z0;
    const Real theta_flux_in                = solveConfig.immersed_surf_temp_flux;
    const Real Mo_len_in                 = solveConfig.immersed_mo_len_in;
    const Real stab_speed_floor         = solveConfig.immersed_stability_wind_floor;
    const Real psi_limit_factor          = solveConfig.immersed_psi_cap_factor;
    const bool l_use_similarity              = solveConfig.immersed_use_most;
    const bool l_apply_stab_psi  = solveConfig.immersed_stability_correction;
    const stability_funcs stab_fns = solveConfig.similarity_funcs;

    const Real damp_speed_floor           = solveConfig.immersed_ws_floor;
    const Real damping_coef         = solveConfig.immersed_damp_alpha;
    const bool l_implicit_forcing    = solveConfig.immersed_implicit_drag;
    const bool l_in_projection               = l_drag_in_solve;

    const Real small_volfrac = solveConfig.immersed_small_volfrac;
    const bool l_binarize_blank = solveConfig.immersed_snap_partial_cells;
    const int domain_vert_lo = geom.Domain().smallEnd(2);


    ParallelFor(tby, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real ux   = fourth * ( u(i  , j  , k  ) + u(i  , j-1, k  )
                                   + u(i+1, j  , k  ) + u(i+1, j-1, k  ) );
        const Real uy   = v(i, j, k);
        const Real uz   = fourth * ( w(i  , j  , k  ) + w(i  , j-1, k  )
                                   + w(i  , j  , k+1) + w(i  , j-1, k+1) );
        const amrex::Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);

        const Real density_yface   = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j-1,k,ConsDensity_comp) );
        const Real pot_temp_yface = (half_value * (cell_values(i,j,k  ,RhoPotTemp_comp) + cell_values(i,j-1,k,RhoPotTemp_comp))) / density_yface;

        const bld_masks::HorizFaceBlank fc = bld_masks::sample_horiz_plane<1>(blank_cell_arr, blank_yface_arr, i, j, k, domain_vert_lo, l_binarize_blank, small_volfrac);
        const Real blank_value       = fc.t;
        const Real solid_frac_law = l_binarize_blank ? zero : blank_value;
        const Real solid_frac_below = fc.below;
        const Real solid_frac_above = fc.above;
        const Real solid_frac_minus_x  = fc.lo;
        const Real solid_frac_plus_x  = fc.hi;

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);
        const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);
        const bool is_perp_face = fc.normal;

        bld_masks::HorizWeightSet mk = bld_masks::compute_horiz_weights(blank_value, solid_frac_below, solid_frac_above, solid_frac_minus_x, solid_frac_plus_x,
                                                    is_perp_face, l_use_similarity, l_binarize_blank);
        if (l_in_projection) {
            mk.wall = zero; mk.side = zero; mk.interior = zero;
            if (fc.raw == one) { mk.roof = zero; mk.lo = zero; mk.hi = zero; }
        }
        const Real top_mask        = mk.roof;
        const Real minus_x_mask        = mk.lo;
        const Real plus_x_mask        = mk.hi;
        const Real vertical_mask        = mk.wall;
        const Real y_side_mask = mk.side;
        const Real body_core_mask    = mk.interior;

        Real drag             = zero;
        Real u1_neighbor      = zero;
        Real u2_neighbor      = zero;
        Real density_yface_inside = density_yface;
        Real pot_temp_surf       = pot_temp_yface;
        Real target_gap_y     = zero;
        Real u_setpoint         = zero;

        if (top_mask == one) {
            u1_neighbor         = fourth * ( u(i  , j  , k+1) + u(i  , j-1, k+1)
                                           + u(i+1, j  , k+1) + u(i+1, j-1, k+1) );
            u2_neighbor         = v(i, j, k+1);
            density_yface_inside    = half_value * ( cell_values(i,j,k-1,ConsDensity_comp) + cell_values(i,j-1,k-1,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i,j,k-1,RhoPotTemp_comp) + cell_values(i,j-1,k-1,RhoPotTemp_comp))) / density_yface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_z, z0, solid_frac_law, pot_temp_yface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_y        = -(u_setpoint - uy);
            drag               += target_gap_y * top_mask * density_yface * CdM * U_s;
        }

        if (minus_x_mask == one) {
            u1_neighbor         = v(i-1, j , k  );
            u2_neighbor         = fourth * ( w(i-1, j  , k  ) + w(i-1, j-1, k  )
                                           + w(i-1, j  , k+1) + w(i-1, j-1, k+1) );
            density_yface_inside    = half_value * ( cell_values(i+1,j,k,ConsDensity_comp) + cell_values(i+1,j-1,k,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i+1,j,k,RhoPotTemp_comp) + cell_values(i+1,j-1,k,RhoPotTemp_comp))) / density_yface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_x, z0, solid_frac_law, pot_temp_yface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_y        = -(u_setpoint - uy);
            drag               += target_gap_y * minus_x_mask * density_yface * CdM * U_s;
        }

        if (plus_x_mask == one) {
            u1_neighbor         = v(i+1, j , k  );
            u2_neighbor         = fourth * ( w(i+1, j  , k  ) + w(i+1, j-1, k  )
                                           + w(i+1, j  , k+1) + w(i+1, j-1, k+1) );
            density_yface_inside    = half_value * ( cell_values(i-1,j,k,ConsDensity_comp) + cell_values(i-1,j-1,k,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i-1,j,k,RhoPotTemp_comp) + cell_values(i-1,j-1,k,RhoPotTemp_comp))) / density_yface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_x, z0, solid_frac_law, pot_temp_yface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_y        = -(u_setpoint - uy);
            drag               += target_gap_y * plus_x_mask * density_yface * CdM * U_s;
        }

        if (vertical_mask == one || y_side_mask == one) {
            drag               += (vertical_mask + y_side_mask) * blank_value * density_yface * CdM * uy * vel_mag_drag;
        }

        if (body_core_mask == one) {
            drag               += body_core_mask * density_yface * CdM * uy * vel_mag_drag;
        }

        if (l_implicit_forcing) {
            const Real lambda = CdM * ( (top_mask + minus_x_mask + plus_x_mask) * U_s
                                       + (vertical_mask + y_side_mask) * blank_value * vel_mag_drag
                                       + body_core_mask * vel_mag_drag );
            ymom_forcing_arr(i,j,k) -= drag / (one + lambda*dt);
        } else if (is_slow_stage) {
            Real drag_increment = dt * -drag;
            Real damp_limit = damping_coef * amrex::max(amrex::Math::abs(uy), damp_speed_floor);
            if (amrex::Math::abs(uy) < 0.1){
                damp_limit =one * amrex::max(amrex::Math::abs(uy), damp_speed_floor);
            }
            drag_increment = amrex::min(amrex::max(drag_increment, -damp_limit), damp_limit);
            ymom_forcing_arr(i,j,k) += drag_increment / dt;
        } else {
            ymom_forcing_arr(i, j, k) -= drag;
        }
    });
}

void BuildingDrag_Zmom (const Box& tbz,
                                    const Array4<const Real>& u,
                                    const Array4<const Real>& v,
                                    const Array4<const Real>& w,
                                    const Array4<const Real>& cell_values,
                                    const Array4<const Real>& blank_cell_arr,
                                    const Array4<const Real>& blank_zface_arr,
                                    const Array4<const Real>& center_height_arr,
                                    const Array4<      Real>& zmom_forcing_arr,
                                    const Geometry& geom,
                                    const SolverSettings& solveConfig,
                                    const Real fac,
                                    bool is_slow_stage,
                                    const bool l_drag_in_solve,
                                    const Real effective_coef)
{
    const auto dx_arr = geom.CellSizeArray();
    const Real cell_size_x = dx_arr[0];
    const Real cell_size_y = dx_arr[1];
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];
    const Real dt = fac;

    const Real momentum_drag_coef          = effective_coef >= zero ? effective_coef : solveConfig.immersed_cd_momentum;
    const Real tiny             = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s              = one;

    const Real z0                      = solveConfig.immersed_z0;
    const Real theta_flux_in                = solveConfig.immersed_surf_temp_flux;
    const Real Mo_len_in                 = solveConfig.immersed_mo_len_in;
    const Real stab_speed_floor         = solveConfig.immersed_stability_wind_floor;
    const Real psi_limit_factor          = solveConfig.immersed_psi_cap_factor;
    const bool l_use_similarity              = solveConfig.immersed_use_most;
    const bool l_apply_stab_psi  = solveConfig.immersed_stability_correction;
    const stability_funcs stab_fns = solveConfig.similarity_funcs;

    const Real damp_speed_floor           = solveConfig.immersed_ws_floor;
    const Real damping_coef         = solveConfig.immersed_damp_alpha;
    const bool l_implicit_forcing    = solveConfig.immersed_implicit_drag;
    const bool l_in_projection               = l_drag_in_solve;

    const Real small_volfrac = solveConfig.immersed_small_volfrac;
    const bool l_binarize_blank = solveConfig.immersed_snap_partial_cells;


    ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real ux   = fourth * ( u(i  , j  , k  ) + u(i+1, j  , k  )
                                   + u(i  , j  , k-1) + u(i+1, j  , k-1) );
        const Real uy   = fourth * ( v(i, j  , k  ) + v(i, j+1, k  )
                                   + v(i, j  , k-1) + v(i, j+1, k-1) );
        const Real uz   = w(i, j, k);
        const amrex::Real vel_mag_drag = std::sqrt(ux * ux + uy * uy + uz * uz);

        const Real density_zface   = half_value * ( cell_values(i,j,k,ConsDensity_comp) + cell_values(i,j,k-1,ConsDensity_comp) );
        const Real pot_temp_zface = (half_value * (cell_values(i,j,k,RhoPotTemp_comp) + cell_values(i,j,k-1,RhoPotTemp_comp))) / density_zface;

        const bld_masks::VertFaceBlank fc = bld_masks::sample_vert_plane(blank_cell_arr, blank_zface_arr, i, j, k, l_binarize_blank, small_volfrac);
        const Real blank_value       = fc.t;
        const Real solid_frac_law = l_binarize_blank ? zero : blank_value;
        const Real solid_frac_above = fc.above;
        const Real solid_frac_minus_y = fc.y_low;
        const Real solid_frac_plus_y = fc.v_drift;
        const Real solid_frac_minus_x  = fc.x_low;
        const Real solid_frac_plus_x  = fc.u_drift;

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = momentum_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);
        const Real CdM = std::min(cell_drag_coef / (vel_mag_drag + tiny), cell_drag_coef);
        const bool is_perp_face = fc.normal;

        bld_masks::VertWeightSet mk = bld_masks::compute_vert_weights(blank_value, solid_frac_above, solid_frac_minus_y, solid_frac_plus_y,
                                                  solid_frac_minus_x, solid_frac_plus_x, k >= 1, is_perp_face, l_use_similarity, l_binarize_blank);
        if (l_in_projection) {
            mk.wall = zero; mk.roof = zero; mk.interior = zero;
            if (fc.raw == one) { mk.y_low = zero; mk.v_drift = zero; mk.x_low = zero; mk.u_drift = zero; }
        }
        const Real minus_y_mask    = mk.y_low;
        const Real plus_y_mask    = mk.v_drift;
        const Real minus_x_mask     = mk.x_low;
        const Real plus_x_mask     = mk.u_drift;
        const Real vertical_mask     = mk.wall;
        const Real top_mask     = mk.roof;
        const Real body_core_mask = mk.interior;

        Real drag             = zero;
        Real u1_neighbor      = zero;
        Real u2_neighbor      = zero;
        Real density_zface_inside = density_zface;
        Real pot_temp_surf       = pot_temp_zface;
        Real target_gap_z     = zero;
        Real u_setpoint         = zero;

        if (minus_y_mask == one) {
            u1_neighbor         = fourth * ( u(i  , j-1, k  ) + u(i+1, j-1, k  )
                                           + u(i  , j-1, k-1) + u(i+1, j-1, k-1) );
            u2_neighbor         = w(i, j-1, k);
            density_zface_inside    = half_value * ( cell_values(i,j+1,k,ConsDensity_comp) + cell_values(i,j+1,k-1,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i,j+1,k,RhoPotTemp_comp) + cell_values(i,j+1,k-1,RhoPotTemp_comp))) / density_zface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_y, z0, solid_frac_law, pot_temp_zface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_z        = -(u_setpoint - uz);
            drag               += target_gap_z * minus_y_mask * density_zface * CdM * U_s;
        }

        if (plus_y_mask == one) {
            u1_neighbor         = fourth * ( u(i  , j+1, k  ) + u(i+1, j+1, k  )
                                           + u(i  , j+1, k-1) + u(i+1, j+1, k-1) );
            u2_neighbor         = w(i, j+1, k);
            density_zface_inside    = half_value * ( cell_values(i,j-1,k,ConsDensity_comp) + cell_values(i,j-1,k-1,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i,j-1,k,RhoPotTemp_comp) + cell_values(i,j-1,k-1,RhoPotTemp_comp))) / density_zface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_y, z0, solid_frac_law, pot_temp_zface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_z        = -(u_setpoint - uz);
            drag               += target_gap_z * plus_y_mask * density_zface * CdM * U_s;
        }

        if (minus_x_mask == one) {
            u1_neighbor         = fourth * ( v(i-1, j  , k  ) + v(i-1, j+1, k  )
                                           + v(i-1, j  , k-1) + v(i-1, j+1, k-1) );
            u2_neighbor         = w(i-1, j, k);
            density_zface_inside    = half_value * ( cell_values(i+1,j,k,ConsDensity_comp) + cell_values(i+1,j,k-1,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i+1,j,k,RhoPotTemp_comp) + cell_values(i+1,j,k-1,RhoPotTemp_comp))) / density_zface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_x, z0, solid_frac_law, pot_temp_zface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_z        = -(u_setpoint - uz);
            drag               += target_gap_z * minus_x_mask * density_zface * CdM * U_s;
        }

        if (plus_x_mask == one) {
            u1_neighbor         = fourth * ( v(i+1, j  , k  ) + v(i+1, j+1, k  )
                                           + v(i+1, j  , k-1) + v(i+1, j+1, k-1) );
            u2_neighbor         = w(i+1, j, k);
            density_zface_inside    = half_value * ( cell_values(i-1,j,k,ConsDensity_comp) + cell_values(i-1,j,k-1,ConsDensity_comp) );
            pot_temp_surf          = (half_value * (cell_values(i-1,j,k,RhoPotTemp_comp) + cell_values(i-1,j,k-1,RhoPotTemp_comp))) / density_zface_inside;
            u_setpoint            = similarity_target_vel(u1_neighbor, u2_neighbor, cell_size_x, z0, solid_frac_law, pot_temp_zface, pot_temp_surf, theta_flux_in, Mo_len_in, l_apply_stab_psi, stab_speed_floor, psi_limit_factor, stab_fns);
            target_gap_z        = -(u_setpoint - uz);
            drag               += target_gap_z * plus_x_mask * density_zface * CdM * U_s;
        }

        if (vertical_mask == one || top_mask == one) {
            drag               += (vertical_mask + top_mask) * blank_value * density_zface * CdM * uz * vel_mag_drag;
        }

        if (body_core_mask == one) {
            drag               += body_core_mask * density_zface * CdM * uz * vel_mag_drag;
        }

        if (l_implicit_forcing) {
            const Real lambda = CdM * ( (minus_y_mask + plus_y_mask + minus_x_mask + plus_x_mask) * U_s
                                       + (vertical_mask + top_mask) * blank_value * vel_mag_drag
                                       + body_core_mask * vel_mag_drag );
            zmom_forcing_arr(i,j,k) -= drag / (one + lambda*dt);
        } else if (is_slow_stage) {
            Real drag_increment = dt * -drag;
            Real damp_limit = damping_coef * amrex::max(amrex::Math::abs(uz), damp_speed_floor);
            if (amrex::Math::abs(uz) < 0.1){
                damp_limit = one * amrex::max(amrex::Math::abs(uz), damp_speed_floor);
            }
            drag_increment = amrex::min(amrex::max(drag_increment, -damp_limit), damp_limit);
            zmom_forcing_arr(i,j,k) += drag_increment / dt;
        } else {
            zmom_forcing_arr(i, j, k) -= drag;
        }
    });
}

void GroundDrag_Scalar (const Box& bx,
                                    const Array4<const Real>& u,
                                    const Array4<const Real>& v,
                                    const Array4<const Real>& cell_values,
                                    const Array4<const Real>& blank_cell_arr,
                                    const Array4<const Real>& center_height_arr,
                                    const Array4<      Real>& cell_increment,
                                    const Geometry& geom,
                                    const SolverSettings& solveConfig,
                                    const Table1D<Real>& mean_radius,
                                    const Table1D<Real>& t_avg_table,
                                    const Real time)
{
    const auto dx_arr = geom.CellSizeArray();
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];

    const Real scalar_drag_coef          = solveConfig.immersed_cd_scalar;
    const Real tiny             = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s              = one;

    const stability_funcs stab_fns = solveConfig.similarity_funcs;
    const Real ggg                = GRAVITY_ACCEL;
    const Real kappa              = VON_KARMAN;
    const Real z0                 = solveConfig.immersed_z0;
    const Real temp_flux_sum              = solveConfig.immersed_surf_temp_flux;
    const Real base_surf_temp     = solveConfig.immersed_init_surf_temp;

    const Real surf_warm_rate  = solveConfig.immersed_surf_heating_rate;

    const Real Mo_len_in            = solveConfig.immersed_mo_len_in;
    const Real stab_speed_floor    = solveConfig.immersed_stability_wind_floor;
    const bool l_apply_stab_psi = solveConfig.immersed_stability_correction;

    ParallelFor(bx, [=]
                AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        const Real cell_drag_coef = scalar_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);

        const Real blank_value       = blank_cell_arr(i, j, k);
        const Real solid_frac_above = blank_cell_arr(i, j, k+1);
        const Real ux_cc_kp1 = half_value * (u(i  ,j  ,k+1) + u(i+1,j  ,k+1));
        const Real uy_cc_kp1 = half_value * (v(i  ,j  ,k+1) + v(i  ,j+1,k+1));
        const Real h_windspeed_kp1  = wall_stability::floor_speed(std::sqrt(ux_cc_kp1 * ux_cc_kp1 + uy_cc_kp1 * uy_cc_kp1), stab_speed_floor);

        const Real pottemp          = cell_values(i,j,k  ,RhoPotTemp_comp) / cell_values(i,j,k  ,ConsDensity_comp);
        const Real pot_temp_above = cell_values(i,j,k+1,RhoPotTemp_comp) / cell_values(i,j,k+1,ConsDensity_comp);

        if (base_surf_temp > zero) {
            if (blank_value > 0 && (solid_frac_above == zero)) {
                const Real surf_theta_value    = base_surf_temp + surf_warm_rate*time;
                const Real target_gap_rt_srf = -(cell_values(i,j,k-1,ConsDensity_comp) * surf_theta_value - cell_values(i,j,k-1,RhoPotTemp_comp));
                cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt_srf;
            }
        }

        if (temp_flux_sum != Real(1e-8)){
            if (blank_value > 0 && (solid_frac_above == zero)) {
                Real mom_psi           = zero;
                Real heat_psi           = zero;
                Real psi_h_above  = zero;
                Real ustar = h_windspeed_kp1 * kappa / (std::log((Real(1.5)) * cell_size_z / z0) - mom_psi);
                const Real MoLen  = wall_stability::limit_mo_len(-ustar * ustar * ustar * pottemp / (kappa * ggg * temp_flux_sum + tiny),
                                                                        Real(1.5) * cell_size_z);
                const Real zeta          = wall_stability::limit_zeta(half_value * cell_size_z, MoLen);
                const Real zeta_above = wall_stability::limit_zeta(Real(1.5) * cell_size_z, MoLen);

                if (l_apply_stab_psi) {
                    mom_psi          = stab_fns.calc_mom_psi(zeta);
                    heat_psi          = stab_fns.calc_heat_psi(zeta);
                    psi_h_above = stab_fns.calc_heat_psi(zeta_above);
                }
                ustar = h_windspeed_kp1 * kappa / (std::log((Real(1.5)) * cell_size_z / z0) - mom_psi);

                ustar = wall_stability::clip_ustar(ustar);
                if (l_apply_stab_psi) {
                    psi_h_above = wall_stability::clip_psi(psi_h_above, Real(1.5) * cell_size_z, z0, one);
                    heat_psi = wall_stability::clip_psi(heat_psi, half_value * cell_size_z, z0, one);
                }

                const Real pot_temp_scale    = pottemp * ustar * ustar / (kappa * ggg * MoLen);
                const Real surf_theta_value    = pot_temp_above - pot_temp_scale / kappa * (std::log((Real(1.5)) * cell_size_z / z0) - psi_h_above);
                const Real potTempGoal      = surf_theta_value + pot_temp_scale / kappa * (std::log((half_value) * cell_size_z / z0) - heat_psi);

                const Real target_gap_rt = -(cell_values(i,j,k,ConsDensity_comp) * potTempGoal - cell_values(i,j,k,RhoPotTemp_comp));
                cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt;
            }
        }

        if (Mo_len_in != Real(1e-8)){
            if (blank_value > 0 && (solid_frac_above == zero)) {
                const Real MoLen  = Mo_len_in;
                const Real zeta          = wall_stability::limit_zeta(half_value * cell_size_z, MoLen);
                const Real zeta_above = wall_stability::limit_zeta(Real(1.5) * cell_size_z, MoLen);

                const Real mom_psi          = l_apply_stab_psi ? stab_fns.calc_mom_psi(zeta) : zero;
                const Real heat_psi          = l_apply_stab_psi ? wall_stability::clip_psi(stab_fns.calc_heat_psi(zeta), half_value * cell_size_z, z0, one) : zero;
                const Real psi_h_above = l_apply_stab_psi ? wall_stability::clip_psi(stab_fns.calc_heat_psi(zeta_above), Real(1.5) * cell_size_z, z0, one) : zero;
                const Real ustar = wall_stability::clip_ustar(h_windspeed_kp1 * kappa / (std::log((Real(1.5)) * cell_size_z / z0) - mom_psi));

                const Real pot_temp_scale    = pottemp * ustar * ustar / (kappa * ggg * MoLen);
                const Real surf_theta_value    = pot_temp_above - pot_temp_scale / kappa * (std::log((Real(1.5)) * cell_size_z / z0) - psi_h_above);
                const Real potTempGoal      = surf_theta_value + pot_temp_scale / kappa * (std::log((half_value) * cell_size_z / z0) - heat_psi);

                const Real target_gap_rt = -(cell_values(i,j,k,ConsDensity_comp) * potTempGoal - cell_values(i,j,k,RhoPotTemp_comp));
                cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt;
            }
        }

        if (blank_value == one && mean_radius && t_avg_table) {
            const Real density_avg = mean_radius(k);
            const Real theta_vol_avg = t_avg_table(k) / density_avg;
            const Real density_local = cell_values(i,j,k,ConsDensity_comp);
            const Real target_gap_r = -(density_avg - density_local);
            const Real target_gap_rt = -(density_avg * theta_vol_avg - cell_values(i,j,k,RhoPotTemp_comp));

            cell_increment(i, j, k, ConsDensity_comp) -= cell_drag_coef * U_s * target_gap_r;
            cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt;
        }
    });
}

void BuildingDrag_Scalar (const Box& bx,
                                      const Array4<const Real>& u,
                                      const Array4<const Real>& v,
                                      const Array4<const Real>& w,
                                      const Array4<const Real>& cell_values,
                                      const Array4<const Real>& blank_cell_arr,
                                      const Array4<const Real>& center_height_arr,
                                      const Array4<      Real>& cell_increment,
                                      const Geometry& geom,
                                      const SolverSettings& solveConfig,
                                      const Table1D<Real>& mean_radius,
                                      const Table1D<Real>& t_avg_table,
                                      const Real time)
{
    const auto dx_arr = geom.CellSizeArray();
    const Real cell_size_x = dx_arr[0];
    const Real cell_size_y = dx_arr[1];
    const auto cell_scale_arr = CellSpacingArray(geom);
    const Real cell_scale_x = cell_scale_arr[0];
    const Real cell_scale_y = cell_scale_arr[1];

    const Real scalar_drag_coef          = solveConfig.immersed_cd_scalar;
    const bool l_binarize_blank = solveConfig.immersed_snap_partial_cells;
    auto binarize_blank = [=] AMREX_GPU_DEVICE (amrex::Real b) noexcept -> amrex::Real {
        return l_binarize_blank ? ((b >= half_value) ? one : zero) : b;
    };
    const Real tiny             = std::numeric_limits<amrex::Real>::epsilon();
    const Real U_s              = one;

    const stability_funcs stab_fns = solveConfig.similarity_funcs;
    const Real ggg                = GRAVITY_ACCEL;
    const Real kappa              = VON_KARMAN;
    const Real z0                 = solveConfig.immersed_z0;
    const Real temp_flux_sum              = solveConfig.immersed_surf_temp_flux;
    const Real base_surf_temp     = solveConfig.immersed_init_surf_temp;
    const Real surf_warm_rate  = solveConfig.immersed_surf_heating_rate;
    const Real stab_speed_floor    = solveConfig.immersed_stability_wind_floor;
    const bool l_apply_stab_psi = solveConfig.immersed_stability_correction;

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        const Real blank_value       = binarize_blank(blank_cell_arr(i, j, k));
        const Real solid_frac_below = binarize_blank(blank_cell_arr(i, j, k-1));
        const Real solid_frac_above = binarize_blank(blank_cell_arr(i, j, k+1));
        const Real solid_frac_plus_y = binarize_blank(blank_cell_arr(i  , j+1, k));
        const Real solid_frac_minus_y = binarize_blank(blank_cell_arr(i  , j-1, k));
        const Real solid_frac_plus_x  = binarize_blank(blank_cell_arr(i+1, j  , k));
        const Real solid_frac_minus_x  = binarize_blank(blank_cell_arr(i-1, j  , k));

        const Real cell_size_z = (center_height_arr) ? (center_height_arr(i,j,k) - center_height_arr(i,j,k-1)) : dx_arr[2];
        Real cell_drag_coef = scalar_drag_coef / std::pow(cell_scale_x*cell_scale_y*cell_size_z, one/three);

        const bool minus_y_face = l_binarize_blank ? (blank_value == one && solid_frac_plus_y == one && solid_frac_minus_y == zero)
                                       : (blank_value > zero && blank_value < solid_frac_plus_y && solid_frac_minus_y == zero);
        const bool plus_y_face = l_binarize_blank ? (blank_value == one && solid_frac_minus_y == one && solid_frac_plus_y == zero)
                                       : (blank_value > zero && blank_value < solid_frac_minus_y && solid_frac_plus_y == zero);
        const bool minus_x_face  = l_binarize_blank ? (blank_value == one && solid_frac_plus_x  == one && solid_frac_minus_x  == zero)
                                       : (blank_value > zero && blank_value < solid_frac_plus_x  && solid_frac_minus_x  == zero);
        const bool plus_x_face  = l_binarize_blank ? (blank_value == one && solid_frac_minus_x  == one && solid_frac_plus_x  == zero)
                                       : (blank_value > zero && blank_value < solid_frac_minus_x  && solid_frac_plus_x  == zero);

        if (base_surf_temp > zero) {
            const Real surf_theta_value    = base_surf_temp + surf_warm_rate*time;
            if (blank_value > 0 && (solid_frac_above == zero) && (solid_frac_below == one)) {
                const Real target_gap_rt_srf = -(cell_values(i,j,k,ConsDensity_comp) * surf_theta_value - cell_values(i,j,k,RhoPotTemp_comp));
                cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt_srf;

            } else if (plus_x_face || minus_x_face || minus_y_face || plus_y_face) {

                if (l_binarize_blank ? minus_y_face : ((blank_value < solid_frac_plus_y) && (solid_frac_plus_y == one))) {
                    const Real target_gap_rt_srf = -(cell_values(i,j,k,ConsDensity_comp) * surf_theta_value - cell_values(i,j,k,RhoPotTemp_comp));
                    cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt_srf;
                }

                if (l_binarize_blank ? plus_y_face : ((blank_value < solid_frac_minus_y) && (solid_frac_minus_y == one))) {
                    const Real target_gap_rt_srf = -(cell_values(i,j,k,ConsDensity_comp) * surf_theta_value - cell_values(i,j,k,RhoPotTemp_comp));
                    cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt_srf;
                }

                if (l_binarize_blank ? minus_x_face : ((blank_value < solid_frac_plus_x) && (solid_frac_plus_x == one))) {
                    const Real target_gap_rt_srf = -(cell_values(i,j,k,ConsDensity_comp) * surf_theta_value - cell_values(i,j,k,RhoPotTemp_comp));
                    cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt_srf;
                }

                if (l_binarize_blank ? plus_x_face : ((blank_value < solid_frac_minus_x) && (solid_frac_minus_x == one))) {
                    const Real target_gap_rt_srf = -(cell_values(i,j,k,ConsDensity_comp) * surf_theta_value - cell_values(i,j,k,RhoPotTemp_comp));
                    cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt_srf;
                }

            }
        }

        if (temp_flux_sum != Real(1.e-8)){
            const Real ux_cc_kp1 = half_value * (u(i  ,j  ,k+1) + u(i+1,j  ,k+1));
            const Real uy_cc_kp1 = half_value * (v(i  ,j  ,k+1) + v(i  ,j+1,k+1));
            const Real h_windspeed_kp1  = wall_stability::floor_speed(std::sqrt(ux_cc_kp1 * ux_cc_kp1 + uy_cc_kp1 * uy_cc_kp1), stab_speed_floor);

            const Real pottemp          = cell_values(i,j,k  ,RhoPotTemp_comp) / cell_values(i,j,k  ,ConsDensity_comp);
            Real pot_temp_above       = cell_values(i,j,k+1,RhoPotTemp_comp) / cell_values(i,j,k+1,ConsDensity_comp);

            if (blank_value > zero && (solid_frac_above == zero)) {
                Real mom_psi           = zero;
                Real heat_psi           = zero;
                Real psi_h_above  = zero;
                Real ustar           = h_windspeed_kp1 * kappa / (std::log((1.5) * cell_size_z / z0) - mom_psi);
                Real MoLen            = wall_stability::limit_mo_len(-ustar * ustar * ustar * pottemp / (kappa * ggg * temp_flux_sum + tiny), Real(1.5) * cell_size_z);

                for (int iter = 0; iter < 2; ++iter) {
                    if (iter > 0) { MoLen  = wall_stability::limit_mo_len(-ustar * ustar * ustar * pottemp / (kappa * ggg * temp_flux_sum + tiny), Real(1.5) * cell_size_z); }
                    Real zeta          = wall_stability::limit_zeta(half_value * cell_size_z, MoLen);
                    Real zeta_above = wall_stability::limit_zeta(Real(1.5) * cell_size_z, MoLen);

                    if (l_apply_stab_psi) {
                        mom_psi          = stab_fns.calc_mom_psi(zeta);
                        heat_psi          = stab_fns.calc_heat_psi(zeta);
                        psi_h_above = stab_fns.calc_heat_psi(zeta_above);
                    }
                    ustar = h_windspeed_kp1 * kappa / (std::log((1.5) * cell_size_z / z0) - mom_psi);
                }

                ustar = wall_stability::clip_ustar(ustar);
                if (l_apply_stab_psi) {
                    psi_h_above = wall_stability::clip_psi(psi_h_above, Real(1.5) * cell_size_z, z0, one);
                    heat_psi = wall_stability::clip_psi(heat_psi, half_value * cell_size_z, z0, one);
                }

                const Real pot_temp_scale    = pottemp * ustar * ustar / (kappa * ggg * MoLen);
                const Real surf_theta_value    = pot_temp_above - pot_temp_scale / kappa * (std::log((1.5) * cell_size_z / z0) - psi_h_above);
                const Real potTempGoal      = surf_theta_value + pot_temp_scale / kappa * (std::log((half_value) * cell_size_z / z0) - heat_psi);

                const Real target_gap_rt = -(cell_values(i,j,k,ConsDensity_comp) * potTempGoal - cell_values(i,j,k,RhoPotTemp_comp));
                cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt;

            } else if (plus_x_face || minus_x_face || minus_y_face || plus_y_face) {

                Real ux_neighbor = zero;
                Real uy_neighbor = zero;
                Real uz_neighbor = zero;
                Real u1          = zero;
                Real u2          = zero;
                Real delta       = zero;

                if (minus_y_face) {
                    ux_neighbor = half_value * (u(i  ,j-1,k) + u(i+1,j-1,k  ));
                    uz_neighbor = half_value * (w(i  ,j-1,k) + w(i  ,j-1,k+1));
                    u1 = ux_neighbor;
                    u2 = uz_neighbor;
                    delta = cell_size_y;

                    pot_temp_above = cell_values(i,j-1,k,RhoPotTemp_comp) / cell_values(i,j-1,k,ConsDensity_comp);
                }

                if (plus_y_face) {
                    ux_neighbor = half_value * (u(i  ,j+1,k) + u(i+1,j+1,k  ));
                    uz_neighbor = half_value * (w(i  ,j+1,k) + w(i  ,j+1,k+1));
                    u1 = ux_neighbor;
                    u2 = uz_neighbor;
                    delta = cell_size_y;

                    pot_temp_above = cell_values(i,j+1,k,RhoPotTemp_comp) / cell_values(i,j+1,k,ConsDensity_comp);
                }

                if (minus_x_face) {
                    uy_neighbor = half_value * (v(i-1,j  ,k) + v(i-1,j+1,k  ));
                    uz_neighbor = half_value * (w(i-1,j  ,k) + w(i-1,j  ,k+1));
                    u1 = uy_neighbor;
                    u2 = uz_neighbor;
                    delta = cell_size_x;

                    pot_temp_above = cell_values(i-1,j,k,RhoPotTemp_comp) / cell_values(i-1,j,k,ConsDensity_comp);
                }

                if (plus_x_face) {
                    uy_neighbor = half_value * (v(i+1,j  ,k) + v(i+1,j+1,k  ));
                    uz_neighbor = half_value * (w(i+1,j  ,k) + w(i+1,j  ,k+1));
                    u1 = uy_neighbor;
                    u2 = uz_neighbor;
                    delta = cell_size_x;

                    pot_temp_above = cell_values(i+1,j,k,RhoPotTemp_comp) / cell_values(i+1,j,k,ConsDensity_comp);
                }

                Real tang_speed_floored = wall_stability::floor_speed(std::sqrt(u1 * u1 + u2 * u2), stab_speed_floor);

                Real mom_psi           = zero;
                Real heat_psi           = zero;
                Real psi_h_above  = zero;
                Real ustar           = tang_speed_floored * kappa / (std::log(1.5 * delta / z0) - mom_psi);
                Real MoLen            = wall_stability::limit_mo_len(-ustar * ustar * ustar * pottemp / (kappa * ggg * temp_flux_sum + tiny), Real(1.5) * delta);

                for (int iter = 0; iter < 2; ++iter) {
                    if (iter > 0) { MoLen  = wall_stability::limit_mo_len(-ustar * ustar * ustar * pottemp / (kappa * ggg * temp_flux_sum + tiny), Real(1.5) * delta); }
                    Real zeta          = wall_stability::limit_zeta(half_value * delta, MoLen);
                    Real zeta_above = wall_stability::limit_zeta(Real(1.5) * delta, MoLen);

                    if (l_apply_stab_psi) {
                        mom_psi          = stab_fns.calc_mom_psi(zeta);
                        heat_psi          = stab_fns.calc_heat_psi(zeta);
                        psi_h_above = stab_fns.calc_heat_psi(zeta_above);
                    }
                    ustar = tang_speed_floored * kappa / (std::log((1.5) * delta / z0) - mom_psi);
                }

                ustar = wall_stability::clip_ustar(ustar);
                if (l_apply_stab_psi) {
                    psi_h_above = wall_stability::clip_psi(psi_h_above, Real(1.5) * delta, z0, one);
                    heat_psi = wall_stability::clip_psi(heat_psi, half_value * delta, z0, one);
                }

                const Real pot_temp_scale    = pottemp * ustar * ustar / (kappa * ggg * MoLen);
                const Real surf_theta_value    = pot_temp_above - pot_temp_scale / kappa * (std::log((1.5) * delta / z0) - psi_h_above);
                const Real potTempGoal      = surf_theta_value + pot_temp_scale / kappa * (std::log((half_value) * delta / z0) - heat_psi);

                const Real target_gap_rt = -(cell_values(i,j,k,ConsDensity_comp) * potTempGoal - cell_values(i,j,k,RhoPotTemp_comp));
                cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt;
            }
        }

        if (blank_value == 1.0 && mean_radius && t_avg_table) {
            const Real density_avg = mean_radius(k);
            const Real theta_vol_avg = t_avg_table(k) / density_avg;
            const Real density_local = cell_values(i,j,k,ConsDensity_comp);
            const Real target_gap_r = -(density_avg - density_local);
            const Real target_gap_rt = -(density_avg * theta_vol_avg - cell_values(i,j,k,RhoPotTemp_comp));

            cell_increment(i, j, k, ConsDensity_comp) -= cell_drag_coef * U_s * target_gap_r;
            cell_increment(i, j, k, RhoPotTemp_comp) -= cell_drag_coef * U_s * target_gap_rt;
        }
    });
}
