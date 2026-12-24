#ifndef ATMSIM_TWOMOMENT_FORTRAN_IFACE_H
#define ATMSIM_TWOMOMENT_FORTRAN_IFACE_H

#ifdef __cplusplus
extern "C" {
#endif

void mp_twomoment_init_c(double surface_density, double liq_water_dens, double dens,
                    double cl, double cpv, double ccn_ref, int hail_mode);

void mp_twomoment_run_c(
    double* t,
    double* qv, double* qc, double* qi, double* qr, double* qs, double* qg,
    double* nn, double* nc, double* nr,
    double* den, double* p, double* delz,
    double timestep_sec, double g, double cpd, double cpv, double rd, double rv,
    double t0c, double ep1, double ep2, double wdm_qfloor, double xls,
    double lat_vap_k, double lat_fus_k, double surface_density, double liq_water_dens, double heat_cap_liquid, double heat_cap_ice, double triple_point_pressure,
    double ccn_ref,
    double* land_water_flag,
    double* rainfall_src, double* rain_nonconv_incr, double* sr,
    double* snowfall_src, double* snow_nonconv_incr, double* soft_ice, double* graupel_nonconv_incr,
    double* rain_only_out, double* snow_only_out,
    int ims, int ime, int jms, int jme, int kms, int kme,
    int its, int ite, int jts, int jte, int kts, int kte,
    int microphysics_trace_level, int probe_i_dbg, int probe_j_dbg);

#ifdef __cplusplus
}
#endif

#endif
