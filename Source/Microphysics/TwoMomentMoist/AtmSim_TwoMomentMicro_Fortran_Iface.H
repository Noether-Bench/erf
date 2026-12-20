
#ifndef TWOMOMENT_FORTRAN_IFACE_H
#define TWOMOMENT_FORTRAN_IFACE_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

void two_moment_init_c (int rimed_ice_mode, int no_ice_mode);

void set_two_moment_droplet_numconc_c (double droplet_numconc_in);

void mp_two_moment_step_c (
    int time_step_index,
    double* th, double* qv, double* qc, double* qr, double* qi, double* qs, double* qg,
    double* ni, double* ns, double* nr, double* ng,
    double* rho, double* pii, double* p, double micro_time_step, double* dz, double* w,
    double* rain_nonconv_accum, double* rain_nonconv_incr, double* sr,
    double* snow_nonconv_accum, double* snow_nonconv_incr, double* graupel_nonconv_accum, double* graupel_nonconv_incr,
    double* rain_only_accum,
    double* radar_reflectivity, bool diagnostics_on, int radar_reflectivity_on,
    double* rain_cumulus_tend, double* snow_cumulus_tend, double* ice_cumulus_tend,
    bool has_droplet_numconc, double* droplet_numconc_data,
    int ids, int ide, int jds, int jde, int kds, int kde,
    int ims, int ime, int jms, int jme, int kms, int kme,
    int its, int ite, int jts, int jte, int kts, int kte,
    bool wet_scavenging_on, double* rain_production, double* evap_production,
    double* cloud_liquid_sink, double* pcoefr, double* ice_precip_rate, double* pcoefs, double* pcoefg
);

#ifdef __cplusplus
}
#endif

#endif
