#ifndef ATMSIM_REFERENCE_STATE_PARAMS_H_
#define ATMSIM_REFERENCE_STATE_PARAMS_H_

#include <cmath>

#include <AMReX_REAL.H>
#include <AMReX_Print.H>

#include <AtmSim_Constants.H>

struct ReferenceStateParams
{
    amrex::Real T00       = amrex::Real(290.0);
    amrex::Real P00       = p_0;
    amrex::Real TLP       = amrex::Real(50.0);
    amrex::Real ISO_TEMPERATURE      = amrex::Real(200.0);
    amrex::Real STRAT_LAPSE = amrex::Real(-11.0);
    amrex::Real STRAT_PRESSURE   = zero;

    amrex::Real iso_pressure     = zero;
    amrex::Real iso_height     = zero;
    amrex::Real strat_height   = zero;
    bool        has_strat_layer = false;

    bool        layer_ifaces_set    = false;

    void set_layer_ifaces ()
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(TLP > zero,
                                         "Base state TLP must be positive");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(ISO_TEMPERATURE < T00,
                                         "Base state ISO_TEMPERATURE must be less than T00");

        const amrex::Real iso_exponent = (ISO_TEMPERATURE - T00) / TLP;
        iso_pressure = P00 * std::exp(iso_exponent);
        iso_height = -(R_d/GRAVITY_ACCEL) * (T00*iso_exponent + half_value*TLP*iso_exponent*iso_exponent);

        const bool strat_requested = ((STRAT_PRESSURE > zero) && (STRAT_LAPSE != zero));
        has_strat_layer = (strat_requested && (STRAT_PRESSURE < iso_pressure));
        strat_height   = (has_strat_layer) ? iso_height + (R_d*ISO_TEMPERATURE/GRAVITY_ACCEL)*std::log(iso_pressure/STRAT_PRESSURE)
                                : iso_height;

        if (strat_requested && !has_strat_layer) {
            amrex::Print() << "WARNING: the base stratospheric layer is being ignored: STRAT_PRESSURE = "
                           << STRAT_PRESSURE << " Pa is not below the pressure at the base of the "
                           << "isothermal layer, iso_pressure = " << iso_pressure << " Pa.\n";
            amrex::Print() << "         STRAT_LAPSE = " << STRAT_LAPSE << " will have no effect and "
                           << "the atmosphere above iso_height will be isothermal at ISO_TEMPERATURE = "
                           << ISO_TEMPERATURE << " K.\n";
        }

        amrex::Print() << "Base state layer interfaces: iso_height = " << iso_height << " m";
        if (has_strat_layer) amrex::Print() << ", strat_height = " << strat_height << " m";
        amrex::Print() << "\n";

        layer_ifaces_set = true;
    }

    bool matches_params (const ReferenceStateParams& bsp) const
    {
        return (T00       == bsp.T00 ) && (P00     == bsp.P00 ) &&
               (TLP       == bsp.TLP ) && (ISO_TEMPERATURE    == bsp.ISO_TEMPERATURE) &&
               (STRAT_LAPSE == bsp.STRAT_LAPSE) && (STRAT_PRESSURE == bsp.STRAT_PRESSURE);
    }
};

#endif
