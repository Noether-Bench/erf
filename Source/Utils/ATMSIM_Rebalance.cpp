#include "AtmSim_ColumnBands.H"
#include "AtmSim_Constants.H"
#include "AtmSim_HSEUtils.H"
#include "ATMSIM_Utils.H"

using namespace amrex;

void
adjust_columns_to_heights (MultiFab& rho,
                   MultiFab& pottemp,
                   const MultiFab& qv,
                   const MultiFab& qt,
                   const MultiFab* z_phys_mf,
                   const Geometry& geom,
                   const bool& preserve_theta,
                   bool use_curve_order)
{

    Real gravitational_accel = GRAVITY_ACCEL;

    int domain_k_min = geom.Domain().smallEnd(2);

    const BoxArray& ba = rho.boxArray();

    const Vector<int> band_k_starts = z_band_lower_bounds(ba);
    const bool has_bands = (band_k_starts.size() > 1);

    enum { P_lower = 0, Th_lower, qv_lower, qt_lower, z_lower, done_lower, n_lower };
    MultiFab below;
    if (has_bands) {
        below.define(ba, rho.DistributionMap(), n_lower, IntVect(0,0,1));
        below.setVal(zero);
    }

    for (const int band_k_lo : band_k_starts) {

        if (band_k_lo != band_k_starts[0]) { below.FillBoundary(); }

        for (MFIter mfi(rho,TileXYOnly()); mfi.isValid(); ++mfi) {
            Box bx  = mfi.tilebox();
            int klo = bx.smallEnd(2);
            int khi = bx.bigEnd(2);

            if (klo != band_k_lo) { continue; }

            if (use_curve_order && klo > domain_k_min) {
                Box slab_lower = mfi.validbox();
                slab_lower.setRange(2, klo-1);
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ba.contains(slab_lower),
                                                 "adjust_columns_to_heights with use_curve_order requires every column "
                                                 "to reach the bottom of the domain: the integration is "
                                                 "seeded from p_0 at the surface.");
            }
            bx.makeSlab(2,klo);

            const Array4<      Real>& rho_fab_view = rho.array(mfi);
            const Array4<      Real>&  th_view_arr = pottemp.array(mfi);
            const Array4<const Real>&  vapor_arr =    qv.const_array(mfi);
            const Array4<const Real>&  total_water_arr =    qt.const_array(mfi);

            const Array4<const Real>&   z_field_view = z_phys_mf->const_array(mfi);

            const Array4<Real> lower_arr = (has_bands) ? below.array(mfi) : Array4<Real>{};
            const bool has_lower_cell = has_bands && (klo > domain_k_min);

            ParallelFor(bx, [=,kappa_dev=dry_r_over_spheat] AMREX_GPU_DEVICE (int i, int j, int  ) noexcept
            {
                Real dz, F, C;
                Real moist_density_hi, moist_density_lo;
                Real lower_height, upper_height;
                Real R_bot, R_top;
                Real qv_bot, qv_upper;
                Real total_water_lo, total_water_hi;
                Real Theta_bot, Theta_top;
                Real Temp_hi;
                Real P_bot, P_top;
                int  col_first_k;

                if (has_lower_cell && lower_arr(i,j,klo-1,done_lower) > zero) {
                    P_bot  = lower_arr(i,j,klo-1,P_lower);
                    Theta_bot = lower_arr(i,j,klo-1,Th_lower);
                    qv_bot = lower_arr(i,j,klo-1,qv_lower);
                    total_water_lo = lower_arr(i,j,klo-1,qt_lower);
                    lower_height  = lower_arr(i,j,klo-1,z_lower);
                    P_top  = P_bot;
                    col_first_k = klo;

                } else {
                    if (use_curve_order) {
                        lower_height = zero;
                        upper_height = Real(0.125) * (z_field_view(i,j,klo  ) + z_field_view(i+1,j,klo  ) + z_field_view(i,j+1,klo  ) + z_field_view(i+1,j+1,klo  )
                                             +z_field_view(i,j,klo+1) + z_field_view(i+1,j,klo+1) + z_field_view(i,j+1,klo+1) + z_field_view(i+1,j+1,klo+1));
                        dz = upper_height - lower_height;

                        total_water_lo = total_water_arr(i,j,klo);
                        qv_bot = vapor_arr(i,j,klo);
                        Theta_bot = th_view_arr(i,j,klo);
                        P_bot  = p_0;
                        R_bot  = getRhoFromThetaPressure(Theta_bot, P_bot, kappa_dev, qv_bot);
                        moist_density_lo = R_bot * (one + total_water_lo);
                        C  = -P_bot + half_value*moist_density_lo*gravitational_accel*dz;

                        total_water_hi = total_water_arr(i,j,klo);
                        qv_upper = vapor_arr(i,j,klo);
                        Theta_top = th_view_arr(i,j,klo);
                        P_top  = p_0;
                        Temp_hi  = getTempFromPressureTheta(P_top, Theta_top, kappa_dev);
                        R_top  = getRhoFromThetaPressure(Theta_top, P_top, kappa_dev, qv_upper);
                        moist_density_hi = R_top * (one + total_water_hi);
                        F = P_top + half_value*moist_density_hi*gravitational_accel*dz + C;

                        HydrostaticUtils::Hydrostatic_layer_solve(kappa_dev, dz,
                                                     gravitational_accel, C, Theta_top, Temp_hi,
                                                     total_water_hi, qv_upper,
                                                     P_top, R_top, F, preserve_theta);

                        rho_fab_view(i,j,klo) = R_top;
                        if (!preserve_theta) { th_view_arr(i,j,klo)  = getThetaFromTempPressure(Temp_hi, P_top, kappa_dev); }
                        P_bot = P_top;
                        lower_height = upper_height;

                    } else {
                        lower_height = Real(0.125) * (z_field_view(i,j,klo  ) + z_field_view(i+1,j,klo  ) + z_field_view(i,j+1,klo  ) + z_field_view(i+1,j+1,klo  )
                                             +z_field_view(i,j,klo+1) + z_field_view(i+1,j,klo+1) + z_field_view(i,j+1,klo+1) + z_field_view(i+1,j+1,klo+1));
                        P_bot = getPressureFromRhoTheta(rho_fab_view(i,j,klo)*th_view_arr(i,j,klo),vapor_arr(i,j,klo));
                        P_top = P_bot;
                    }

                    Theta_bot = th_view_arr(i,j,klo);
                    qv_bot = vapor_arr(i,j,klo);
                    total_water_lo = total_water_arr(i,j,klo);
                    col_first_k = klo+1;
                }

                for (int k(klo); k<=khi; ++k)
                {
                  if (k >= col_first_k)
                  {
                    upper_height = Real(0.125) * (z_field_view(i,j,k  ) + z_field_view(i+1,j,k  ) + z_field_view(i,j+1,k  ) + z_field_view(i+1,j+1,k  )
                                         +z_field_view(i,j,k+1) + z_field_view(i+1,j,k+1) + z_field_view(i,j+1,k+1) + z_field_view(i+1,j+1,k+1));
                    dz   = upper_height - lower_height;

                    R_bot  = getRhoFromThetaPressure(Theta_bot, P_bot, kappa_dev, qv_bot);
                    moist_density_lo = R_bot * (one + total_water_lo);
                    C  = -P_bot + half_value*moist_density_lo*gravitational_accel*dz;

                    total_water_hi = total_water_arr(i,j,k);
                    qv_upper = vapor_arr(i,j,k);
                    Theta_top = th_view_arr(i,j,k);
                    Temp_hi  = getTempFromPressureTheta(P_top, Theta_top, kappa_dev);
                    R_top  = getRhoFromThetaPressure(Theta_top, P_top, kappa_dev, qv_upper);
                    moist_density_hi = R_top * (one + total_water_hi);
                    F = P_top + half_value*moist_density_hi*gravitational_accel*dz + C;

                    HydrostaticUtils::Hydrostatic_layer_solve(kappa_dev, dz,
                                                 gravitational_accel, C, Theta_top, Temp_hi,
                                                 total_water_hi, qv_upper,
                                                 P_top, R_top, F, preserve_theta);

                    rho_fab_view(i,j,k) = R_top;
                    if (!preserve_theta) { th_view_arr(i,j,k)  = getThetaFromTempPressure(Temp_hi, P_top, kappa_dev); }
                    P_bot  = P_top;
                    lower_height  = upper_height;
                    Theta_bot = th_view_arr(i,j,k);
                    qv_bot = qv_upper;
                    total_water_lo = total_water_hi;
                  }

                  if (has_bands) {
                      lower_arr(i,j,k,P_lower)    = P_bot;
                      lower_arr(i,j,k,Th_lower)   = Theta_bot;
                      lower_arr(i,j,k,qv_lower)   = qv_bot;
                      lower_arr(i,j,k,qt_lower)   = total_water_lo;
                      lower_arr(i,j,k,z_lower)    = lower_height;
                      lower_arr(i,j,k,done_lower) = one;
                  }
                }
            });
        }
    }
}
