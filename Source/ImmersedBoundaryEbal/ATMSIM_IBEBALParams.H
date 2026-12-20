#ifndef ATMSIM_IBEBAL_PARAMS_H
#define ATMSIM_IBEBAL_PARAMS_H

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>
#include <AMReX.H>
#include <string>
#include <vector>

struct IbEbalParams
{
    bool        enable        = false;
    int         slab_layer_count = 4;
    amrex::Real T_surface_init   = 300.0;
    amrex::Real T_room    = 293.0;
    std::string report_path      = "ibseb_buildings.csv";
    int         csv_int       = 100;
    bool        debug         = false;
    std::string face_dump_prefix;
    bool        face_dump_tag_step = false;

    std::string radiativetransfer     = "prescribed";
    std::string solar_mode      = "fixed";
    amrex::Real sun_zen_angle_deg    = 45.0;
    amrex::Real solar_azimuth_deg   = 180.0;
    amrex::Real beam_normal  = 800.0;
    amrex::Real diffuse_horiz        = 100.0;
    amrex::Real site_latitude_deg      = 40.0;
    amrex::Real site_east_deg     = -105.0;
    amrex::Real start_year_day       = 172.0;
    amrex::Real utc_start_s   = 12.0 * 3600.0;
    amrex::Real solar_const_flux    = 1361.0;
    amrex::Real atmos_transmit   = 0.7;
    amrex::Real diffuse_coef  = 0.5;
    amrex::Real solar_min_elev_deg = 2.0;
    amrex::Real shortwave_refl            = 0.3;
    amrex::Real ground_reflectance     = 0.2;
    amrex::Real emit_factor        = 0.9;
    amrex::Real ground_emit_factor = 0.95;
    bool        ground_sees_shadow = false;
    bool        ground_sees_sky = false;
    bool        roof_sweep = false;

    int         view_az_bins         = 16;
    int         view_el_bins         = 8;
    std::string lw_method           = "gray";

    bool        bldg_sweep = true;
    bool        bldg_sweep_given = false;
    amrex::Real lw_fixed           = 300.0;
    amrex::Real sky_emit_factor    = 0.83;
    amrex::Real T_terrain          = 300.0;

    amrex::Real rough_wall           = 0.01;
    amrex::Real rough_wall_heat          = 0.001;
    bool        stab_corr_on = false;
    std::string stab_method  = "iterative";
    bool        heat_coupled       = true;

    std::string material_path;
    int         material_fallback   = 1;
    std::vector<int> material_per_building;
    amrex::Real conduct_coef            = 1.0;
    amrex::Real vol_heat_cap             = 1.6e6;
    amrex::Real slab_depth          = 0.3;

    struct SkinTemperatureSolve {
        bool        evolve      = true;
        amrex::Real T_lower     = 260.0;
        amrex::Real T_upper     = 380.0;
        int         max_iter    = 20;
        amrex::Real tol_K       = 1.0e-3;
        amrex::Real max_step_K  = 20.0;
    };
    SkinTemperatureSolve skin_solve;
    amrex::Real ext_flux_uniform      = 0.0;

    std::string mo_seed_mode        = "ground";
    std::string w_star_mode = "none";
    amrex::Real w_star_scale           = 1.2;
    std::string mix_depth_mode            = "bulk_ri";
    amrex::Real z_i                 = 1000.0;
    amrex::Real richardson_crit             = 0.25;
    amrex::Real mo_relax       = 0.5;

    void load_settings ()
    {
        amrex::ParmParse pp("sim.ibebal");
        pp.query("enable",        enable);
        pp.query("slab_layer_count", slab_layer_count);
        pp.query("T_surface_init",   T_surface_init);
        pp.query("T_room",    T_room);
        pp.query("report_path",      report_path);
        pp.query("csv_int",       csv_int);
        pp.query("debug",         debug);
        pp.query("face_dump_prefix", face_dump_prefix);
        pp.query("face_dump_tag_step", face_dump_tag_step);
        pp.query("radiativetransfer",        radiativetransfer);
        pp.query("solar_mode",         solar_mode);
        pp.query("sun_zen_angle_deg",   sun_zen_angle_deg);
        pp.query("solar_azimuth_deg",  solar_azimuth_deg);
        pp.query("beam_normal", beam_normal);
        pp.query("diffuse_horiz",       diffuse_horiz);
        pp.query("site_latitude_deg",     site_latitude_deg);
        pp.query("site_east_deg",    site_east_deg);
        pp.query("start_year_day",      start_year_day);
        pp.query("utc_start_s",  utc_start_s);
        pp.query("solar_const_flux",   solar_const_flux);
        pp.query("atmos_transmit",  atmos_transmit);
        pp.query("diffuse_coef", diffuse_coef);
        pp.query("solar_min_elev_deg", solar_min_elev_deg);
        pp.query("shortwave_refl",           shortwave_refl);
        pp.query("ground_reflectance",    ground_reflectance);
        pp.query("emit_factor",       emit_factor);
        pp.query("ground_emit_factor", ground_emit_factor);
        pp.query("ground_sees_shadow", ground_sees_shadow);
        pp.query("ground_sees_sky", ground_sees_sky);
        pp.query("roof_sweep", roof_sweep);
        pp.query("view_az_bins",        view_az_bins);
        pp.query("view_el_bins",        view_el_bins);
        pp.query("lw_method",          lw_method);
        bldg_sweep_given = pp.contains("bldg_sweep");
        pp.query("bldg_sweep", bldg_sweep);
        pp.query("lw_fixed",          lw_fixed);
        pp.query("sky_emit_factor",   sky_emit_factor);
        pp.query("T_terrain",         T_terrain);
        pp.query("rough_wall",          rough_wall);
        pp.query("rough_wall_heat",         rough_wall_heat);
        pp.query("stab_corr_on", stab_corr_on);
        pp.query("stab_method", stab_method);
        pp.query("heat_coupled",      heat_coupled);
        pp.query("material_path",    material_path);
        pp.query("material_fallback", material_fallback);
        pp.queryarr("material_per_building", material_per_building);
        pp.query("conduct_coef",          conduct_coef);
        pp.query("vol_heat_cap",           vol_heat_cap);
        pp.query("slab_depth",        slab_depth);
        pp.query("evolve_temp",       skin_solve.evolve);
        pp.query("T_surface_min",       skin_solve.T_lower);
        pp.query("T_surface_max",       skin_solve.T_upper);
        pp.query("solve_max_iter",  skin_solve.max_iter);
        pp.query("solve_tol_K",     skin_solve.tol_K);
        pp.query("solve_max_step_K", skin_solve.max_step_K);
        pp.query("ext_flux_uniform",    ext_flux_uniform);
        pp.query("mo_seed_mode",        mo_seed_mode);
        pp.query("w_star_mode", w_star_mode);
        pp.query("w_star_scale",           w_star_scale);
        pp.query("mix_depth_mode",            mix_depth_mode);
        pp.query("z_i",                 z_i);
        pp.query("richardson_crit",             richardson_crit);
        pp.query("mo_relax",       mo_relax);
        if (enable) {
            if (radiativetransfer != "prescribed" && radiativetransfer != "two_stream") {
                amrex::Abort("sim.ibebal.radiativetransfer must be \"prescribed\" or \"two_stream\"");
            }
            if (radiativetransfer == "two_stream" && !pp.contains("lw_method")) { lw_method = "two_stream"; }
            if (radiativetransfer == "two_stream") {
                for (const char* k : {"beam_normal", "diffuse_horiz", "atmos_transmit", "diffuse_coef",
                                      "solar_const_flux", "ground_reflectance"}) {
                    if (pp.contains(k)) {
                        amrex::Abort(std::string("sim.ibebal.") + k + " is not used with sim.ibebal.radiativetransfer = two_stream:"
                                     " the faces take the two-stream columns' irradiances and the ground's reflection;"
                                     " remove it");
                    }
                }
            }
            if (solar_mode != "fixed" && solar_mode != "solar" && solar_mode != "two_stream") {
                amrex::Abort("sim.ibebal.solar_mode must be \"fixed\", \"solar\" or \"two_stream\"");
            }
            if (solar_mode == "two_stream") {
                for (const char* k : {"site_latitude_deg", "site_east_deg", "start_year_day", "utc_start_s", "solar_const_flux",
                                      "sun_zen_angle_deg", "solar_azimuth_deg", "beam_normal", "diffuse_horiz"}) {
                    if (pp.contains(k)) {
                        amrex::Abort(std::string("sim.ibebal.") + k + " is not used with sim.ibebal.solar_mode = two_stream:"
                                     " the faces take the two-stream sun (begin_datetime, sim.radiation_ref_latitude / lon,"
                                     " sim.fixed_solar_constant); remove it");
                    }
                }
            }
            if (sun_zen_angle_deg < 0.0 || sun_zen_angle_deg > 180.0) { amrex::Abort("sim.ibebal.sun_zen_angle_deg must be in [0, 180]"); }
            if (site_latitude_deg < -90.0 || site_latitude_deg > 90.0) { amrex::Abort("sim.ibebal.site_latitude_deg must be in [-90, 90]"); }
            if (site_east_deg < -180.0 || site_east_deg > 180.0) { amrex::Abort("sim.ibebal.site_east_deg must be in [-180, 180]"); }
            if (start_year_day < 1.0 || start_year_day > 366.0) { amrex::Abort("sim.ibebal.start_year_day must be in [1, 366]"); }
            if (pp.contains("utc_offset_hours")) {
                amrex::Abort("sim.ibebal.utc_offset_hours is not an input: the sun follows utc_start_s (UTC) and site_east_deg; remove it");
            }
            if (beam_normal < 0.0 || diffuse_horiz < 0.0) { amrex::Abort("sim.ibebal.beam_normal and diffuse_horiz must be >= 0"); }
            if (atmos_transmit <= 0.0 || atmos_transmit > 1.0) { amrex::Abort("sim.ibebal.atmos_transmit must be in (0, 1]"); }
            if (diffuse_coef < 0.0 || diffuse_coef > 1.0) { amrex::Abort("sim.ibebal.diffuse_coef must be in [0, 1]"); }
            if (solar_const_flux <= 0.0) { amrex::Abort("sim.ibebal.solar_const_flux must be > 0"); }
            if (solar_min_elev_deg <= 0.0 || solar_min_elev_deg >= 90.0) {
                amrex::Abort("sim.ibebal.solar_min_elev_deg must be in (0, 90) [deg]");
            }
            if (shortwave_refl < 0.0 || shortwave_refl > 1.0 || ground_reflectance < 0.0 || ground_reflectance > 1.0) {
                amrex::Abort("sim.ibebal.shortwave_refl and ground_reflectance must be in [0, 1]");
            }
            if (emit_factor <= 0.0 || emit_factor > 1.0 || ground_emit_factor <= 0.0 || ground_emit_factor > 1.0 ||
                sky_emit_factor <= 0.0 || sky_emit_factor > 1.0) {
                amrex::Abort("sim.ibebal emissivities must be in (0, 1]");
            }
            if (view_az_bins < 1 || view_el_bins < 1) { amrex::Abort("sim.ibebal.view_az_bins and view_el_bins must be >= 1"); }
            if (lw_method != "fixed" && lw_method != "gray" && lw_method != "two_stream") {
                amrex::Abort("sim.ibebal.lw_method must be \"fixed\", \"gray\" or \"two_stream\"");
            }
            if (lw_method == "two_stream" && radiativetransfer != "two_stream") {
                amrex::Abort("sim.ibebal.lw_method = two_stream needs sim.ibebal.radiativetransfer = two_stream");
            }
            if (lw_method == "two_stream") {
                for (const char* k : {"lw_fixed", "sky_emit_factor", "T_terrain", "ground_emit_factor"}) {
                    if (pp.contains(k)) {
                        amrex::Abort(std::string("sim.ibebal.") + k + " is not used with sim.ibebal.lw_method = two_stream:"
                                     " the faces take the two-stream columns' thermal_ir_flux down and the ground's thermal_ir_flux up;"
                                     " remove it");
                    }
                }
            }
            if (lw_fixed < 0.0 || T_terrain <= 0.0) { amrex::Abort("sim.ibebal.lw_fixed must be >= 0 and T_terrain > 0"); }
            if (rough_wall <= 0.0 || rough_wall_heat <= 0.0) { amrex::Abort("sim.ibebal.rough_wall and rough_wall_heat must be positive [m]"); }
            if (conduct_coef <= 0.0 || vol_heat_cap <= 0.0 || slab_depth <= 0.0) { amrex::Abort("sim.ibebal.conduct_coef, vol_heat_cap and slab_depth must be positive"); }
            if (slab_layer_count > 32) { amrex::Abort("sim.ibebal.slab_layer_count must be <= 32 (the slab kernels keep their layers on the stack)"); }
            if (slab_layer_count < 1) { amrex::Abort("sim.ibebal.slab_layer_count must be >= 1"); }
            if (T_surface_init <= 0.0 || T_room <= 0.0) {
                amrex::Abort("sim.ibebal.T_surface_init and T_room must be positive [K]");
            }
            if (skin_solve.T_lower <= 0.0 || skin_solve.T_upper <= skin_solve.T_lower) {
                amrex::Abort("sim.ibebal.T_surface_min must be positive and below T_surface_max");
            }
            if (skin_solve.evolve && (T_surface_init < skin_solve.T_lower || T_surface_init > skin_solve.T_upper)) {
                amrex::Abort("sim.ibebal.T_surface_init must lie within [T_surface_min, T_surface_max]");
            }
            if (skin_solve.max_iter < 1 || skin_solve.tol_K <= 0.0 || skin_solve.max_step_K <= 0.0) {
                amrex::Abort("sim.ibebal.solve_max_iter must be >= 1, solve_tol_K and solve_max_step_K positive");
            }
            if (ext_flux_uniform < 0.0) { amrex::Abort("sim.ibebal.ext_flux_uniform must be >= 0"); }
            if (mo_seed_mode != "ground" && mo_seed_mode != "neutral") { amrex::Abort("sim.ibebal.mo_seed_mode must be \"ground\" or \"neutral\""); }
            if (w_star_mode != "none" && w_star_mode != "subgridtke") {
                amrex::Abort("sim.ibebal.w_star_mode must be \"none\" or \"subgridtke\"");
            }
            if (mix_depth_mode != "bulk_ri" && mix_depth_mode != "bl_height" && mix_depth_mode != "fixed") {
                amrex::Abort("sim.ibebal.mix_depth_mode must be \"bulk_ri\", \"bl_height\" or \"fixed\"");
            }
            if (w_star_scale <= 0.0 || z_i <= 0.0 || richardson_crit <= 0.0) { amrex::Abort("sim.ibebal.w_star_scale, z_i and richardson_crit must be positive"); }
            if (mo_relax <= 0.0 || mo_relax > 1.0) { amrex::Abort("sim.ibebal.mo_relax must be in (0, 1]"); }
            if (stab_method != "iterative" && stab_method != "rib_stab_scheme") {
                amrex::Abort("sim.ibebal.stab_method must be \"iterative\" or \"rib_stab_scheme\"");
            }
            if (pp.contains("stab_method") && !stab_corr_on) {
                amrex::Abort("sim.ibebal.stab_method selects the roof_field' stability correction; set sim.ibebal.stab_corr_on = true or remove it");
            }
            if (stab_method == "rib_stab_scheme" && (pp.contains("mo_seed_mode") || pp.contains("mo_relax"))) {
                amrex::Abort("sim.ibebal.mo_seed_mode and mo_relax belong to stab_method = \"iterative\"; remove them with \"rib_stab_scheme\"");
            }
        }
    }
};

#endif
