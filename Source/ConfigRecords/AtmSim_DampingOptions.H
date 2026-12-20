#ifndef ATMSIM_DAMPING_OPTIONS_H_
#define ATMSIM_DAMPING_OPTIONS_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>

enum struct DampingMethod {
    None, OuterExplicit, OuterImplicit, AcousticExplicit, AcousticImplicit
};


struct DampingOptions {
  public:
    void load_settings (std::string input_namespace)
    {
        amrex::ParmParse pp(input_namespace);

        static std::string damping_method_name = "OuterExplicit";
        damping_method_given = pp.contains("damping_method");
        pp.queryAdd("damping_method",damping_method_name);

        if (!damping_method_name.compare("OuterExplicit")) {
            damping_method = DampingMethod::OuterExplicit;
        } else if (!damping_method_name.compare("OuterImplicit")) {
            damping_method = DampingMethod::OuterImplicit;
        } else if (!damping_method_name.compare("AcousticExplicit")) {
            damping_method = DampingMethod::AcousticExplicit;
        } else if (!damping_method_name.compare("AcousticImplicit")) {
            damping_method = DampingMethod::AcousticImplicit;
        } else {
            amrex::Error("Don't know this damping_method");
        }

        pp.queryAdd("damp_x_velocity", damp_x_velocity);
        pp.queryAdd("damp_y_velocity", damp_y_velocity);
        pp.queryAdd("damp_z_velocity", damp_z_velocity);
        pp.queryAdd("damp_temperature", damp_temperature);
        pp.queryAdd("damp_rate", damp_rate);
        pp.queryAdd("rayleigh_zlen", rayleigh_zlen);

        if (pp.countval("rayleigh_damp_substep") > 0) {
            amrex::Abort("The input rayleigh_damp_substep is deprecated.  Set damping_method instead.");
        }

        pp.queryAdd("cfl_w_damp_enabled", cfl_w_damp_enabled);
        pp.queryAdd("cfl_w_damp_threshold", cfl_w_damp_threshold);
        pp.queryAdd("cfl_w_damp_const", cfl_w_damp_const);
        pp.queryAdd("cfl_w_damp_coeff", cfl_w_damp_coeff);

        if (cfl_w_damp_enabled && (cfl_w_damp_const < 0 && cfl_w_damp_coeff < 0)) {
            amrex::Abort("Need to specify vertical damping coefficient cfl_w_damp_const (like MESO) or cfl_w_damp_coeff (~ dz/dt**2)");
        }
    }

    void display ()
    {
        amrex::Print() << "RelaxComp damping            :";
        if (damp_x_velocity || damp_y_velocity || damp_z_velocity || damp_temperature) {
            if (damp_x_velocity) amrex::Print() << " U";
            if (damp_y_velocity) amrex::Print() << " V";
            if (damp_z_velocity) amrex::Print() << " W";
            if (damp_temperature) amrex::Print() << " T";
            amrex::Print() << " (coef=" << damp_rate << " 1/s,"
                           << " depth=" << rayleigh_zlen << " m)"
                           << std::endl;
        } else {
            amrex::Print() << " None" << std::endl;
        }

        amrex::Print() << "w damping                   : " << cfl_w_damp_enabled;
        if (!(cfl_w_damp_const > 0)) {
            amrex::Print() << " (coeff = " << cfl_w_damp_coeff << " * dz/dt**2)" << std::endl;
        } else {
            amrex::Print() << " (coeff = " << cfl_w_damp_const << ")" << std::endl;
        }
    }

    bool        damp_x_velocity        = false;
    bool        damp_y_velocity        = false;
    bool        damp_z_velocity        = false;
    bool        damp_temperature        = false;
    amrex::Real damp_rate      = amrex::Real(0.2);
    amrex::Real rayleigh_zlen         = amrex::Real(500.0);
    amrex::Real damp_top_height;

    bool        cfl_w_damp_enabled              = false;
    amrex::Real cfl_w_damp_threshold          = one;
    amrex::Real cfl_w_damp_const        = -1;
    amrex::Real cfl_w_damp_coeff        = -1;

    DampingMethod damping_method = DampingMethod::OuterExplicit;
    bool damping_method_given = false;
};

#endif
