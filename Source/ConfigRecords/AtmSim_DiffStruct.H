#ifndef ATMSIM_DIFFUSION_STRUCT_H_
#define ATMSIM_DIFFUSION_STRUCT_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>

#include "AtmSim_IndexMap.H"
#include "AtmSim_NumConst.H"

enum struct TransportCoeffMode {
    None, Constant, ThermalDiffusivity
};


struct DiffusionSettings {
  public:
    void load_settings (std::string input_namespace)
    {
        amrex::ParmParse pp(input_namespace);

        static std::string transport_coeff_mode_string = "None";
        pp.queryAdd("transport_coeff_mode",transport_coeff_mode_string);

        if (!transport_coeff_mode_string.compare("Constant")) {
            transport_coeff_mode = TransportCoeffMode::Constant;
        } else if (!transport_coeff_mode_string.compare("ThermalDiffusivity")) {
            transport_coeff_mode = TransportCoeffMode::ThermalDiffusivity;
        } else if (!transport_coeff_mode_string.compare("None")) {
            transport_coeff_mode = TransportCoeffMode::None;
        } else {
            amrex::Error("Don't know this transport_coeff_mode");
        }

        if (transport_coeff_mode != TransportCoeffMode::None) {
            pp.queryAdd("thermal_diffusivity", thermal_diffusivity);
            pp.queryAdd("scalar_diffusivity", scalar_diffusivity);
            pp.queryAdd("shear_viscosity", shear_viscosity);
            pp.queryAdd("transport_ref_density", transport_ref_density);
            pp.queryAdd("eb_diffusion_restrict_x", eb_diffusion_restrict_x);
            pp.queryAdd("eb_diffusion_restrict_y", eb_diffusion_restrict_y);
            pp.queryAdd("eb_diffusion_restrict_z", eb_diffusion_restrict_z);
        }

        rhoDiffusivity_T = transport_ref_density * thermal_diffusivity;
        rhoDiffusivity_C = transport_ref_density * scalar_diffusivity;

        if (transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity) {
            amrex::Print() << "Using constant kinematic diffusion coefficients" << std::endl;
            amrex::Print() << "  momentum : " << shear_viscosity/transport_ref_density << " m^2/s" << std::endl;
            amrex::Print() << "  temperature : " << thermal_diffusivity << " m^2/s" << std::endl;
            amrex::Print() << "  scalar : " << scalar_diffusivity << " m^2/s" << std::endl;
        }
        else if (transport_coeff_mode == TransportCoeffMode::Constant) {
            amrex::Print() << "Using constant dynamic diffusion coefficients" << std::endl;
            amrex::Print() << "  momentum : " << shear_viscosity << " kg/(m-s)" << std::endl;
            amrex::Print() << "  temperature : " << rhoDiffusivity_T << " kg/(m-s)" << std::endl;
            amrex::Print() << "  scalar : " << rhoDiffusivity_C << " kg/(m-s)" << std::endl;
        }

    }

    void display ()
    {
        amrex::Print() << "Diffusion choices: " << std::endl;
        amrex::Print() << "    transport_ref_density              : " << transport_ref_density << std::endl;
        amrex::Print() << "    thermal_diffusivity                 : " << thermal_diffusivity << std::endl;
        amrex::Print() << "    scalar_diffusivity                 : " << scalar_diffusivity << std::endl;
        amrex::Print() << "    shear_viscosity       : " << shear_viscosity << std::endl;

        if (transport_coeff_mode == TransportCoeffMode::Constant) {
            amrex::Print() << "Using constant molecular soil_vapor_diffusivity (relevant for DNS)" << std::endl;
        } else if (transport_coeff_mode == TransportCoeffMode::None) {
            amrex::Print() << "Not using any molecular soil_vapor_diffusivity, i.e. using the subgrid_rate turbulent soil_vapor_diffusivity"
            << std::endl;
        }
    }

    TransportCoeffMode transport_coeff_mode = TransportCoeffMode::Constant;

    amrex::Real thermal_diffusivity = zero;
    amrex::Real scalar_diffusivity = zero;

    amrex::Real transport_ref_density = one;

    amrex::Real rhoDiffusivity_T = zero;
    amrex::Real rhoDiffusivity_C = zero;
    amrex::Real shear_viscosity = zero;
    bool eb_diffusion_restrict_x = false;
    bool eb_diffusion_restrict_y = false;
    bool eb_diffusion_restrict_z = false;

    int n_wet_vars = NHUMID_max;
    int nonmoist_species_count = 0;
    amrex::GpuArray<bool, NCOMP_max - RhoMoist1_comp> species_is_diagnostic{};

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool is_host_transported (int n) const noexcept
    {
        AMREX_ASSERT(n >= 0 && n < NCOMP_max);
        return n < RhoMoist1_comp || !species_is_diagnostic[n - RhoMoist1_comp];
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool is_implicit_species (int n) const noexcept
    {
        return n >= RhoMoist1_comp &&
               n < RhoMoist1_comp + n_wet_vars + nonmoist_species_count &&
               is_host_transported(n);
    }
};

#endif
