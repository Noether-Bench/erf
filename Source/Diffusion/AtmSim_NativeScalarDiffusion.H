#ifndef ATMSIM_NATIVE_SCALAR_DIFFUSION_H_
#define ATMSIM_NATIVE_SCALAR_DIFFUSION_H_

#include "ATMSIM_ScalarDiffusion.H"
#include "AtmSim_IndexMap.H"

struct ScalarDiffPolicy
{
    ScalarDiffusionDiffusivities coefficients;
    int advected_comp = 0;
    int rhs_comp    = 0;
    int flux_evaluator   = 0;
    int edge_comp     = 0;
    bool is_pot_temp   = false;
    bool moist_enabled   = false;
    bool is_first_moist_comp      = false;
    bool is_second_moist_comp      = false;
    bool rescale_vert_flux = false;
};

inline ScalarDiffPolicy
ResolveQuantityDiffusionPolicy (const int scalar_slot_id, const DiffusionSettings& choice)
{
    ScalarDiffPolicy policy;
    policy.advected_comp = scalar_slot_id - 1;
    policy.rhs_comp    = scalar_slot_id;
    policy.flux_evaluator   = 0;
    policy.edge_comp     = conserved_to_bc_comp(scalar_slot_id);
    policy.is_pot_temp = (scalar_slot_id == RhoPotTemp_comp);
    policy.moist_enabled = (scalar_slot_id >= RhoMoist1_comp && scalar_slot_id < (RhoMoist1_comp + choice.n_wet_vars));
    policy.is_first_moist_comp    = (scalar_slot_id == RhoMoist1_comp);
    policy.is_second_moist_comp    = (scalar_slot_id == RhoMoist2_comp);
    policy.rescale_vert_flux =
        (policy.is_pot_temp || scalar_slot_id == RhoTurbEnergy_comp || choice.is_implicit_species(scalar_slot_id));

    if (policy.is_pot_temp) {
        policy.coefficients.eddy_horiz_index = EddyCoeffIds::PotTemp_h;
        policy.coefficients.eddy_vertical_comp = EddyCoeffIds::PotTemp_v;
        if (choice.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity) {
            policy.coefficients.base_diffusivity = choice.thermal_diffusivity;
        } else if (choice.transport_coeff_mode == TransportCoeffMode::Constant) {
            policy.coefficients.base_diffusivity = choice.rhoDiffusivity_T;
        }
    } else if (scalar_slot_id == RhoTurbEnergy_comp) {
        policy.coefficients.eddy_horiz_index = EddyCoeffIds::TurbEnergy_h;
        policy.coefficients.eddy_vertical_comp = EddyCoeffIds::TurbEnergy_v;
    } else if (scalar_slot_id >= RhoTracer_comp && scalar_slot_id < RhoTracer_comp + NTRACERS) {
        policy.coefficients.eddy_horiz_index = EddyCoeffIds::Tracer_h;
        policy.coefficients.eddy_vertical_comp = EddyCoeffIds::Tracer_v;
        if (choice.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity) {
            policy.coefficients.base_diffusivity = choice.scalar_diffusivity;
        } else if (choice.transport_coeff_mode == TransportCoeffMode::Constant) {
            policy.coefficients.base_diffusivity = choice.rhoDiffusivity_C;
        }
    } else {
        policy.coefficients.eddy_horiz_index = EddyCoeffIds::Q_h;
        policy.coefficients.eddy_vertical_comp = EddyCoeffIds::Q_v;
        if (policy.moist_enabled) {
            if (choice.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity) {
                policy.coefficients.base_diffusivity = choice.scalar_diffusivity;
            } else if (choice.transport_coeff_mode == TransportCoeffMode::Constant) {
                policy.coefficients.base_diffusivity = choice.rhoDiffusivity_C;
            }
        }
    }
    return policy;
}

inline amrex::Vector<amrex::Real>
VertPrimDiffCoeffs (const DiffusionSettings& choice)
{
    amrex::Vector<amrex::Real> prim_mol_diff(NPRIMITIVE_max, amrex::Real(0));
    const bool fixedDiffusivityMode = (choice.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity);
    const amrex::Real theta_mol_diff = (!(fixedDiffusivityMode) ? (choice.rhoDiffusivity_T) : (choice.thermal_diffusivity));
    const amrex::Real scalar_mol_diff = fixedDiffusivityMode ? choice.scalar_diffusivity : choice.rhoDiffusivity_C;
    prim_mol_diff[PrimPotTemp_comp] = theta_mol_diff;
    for (int n = 0; n < NTRACERS; ++n) {
        prim_mol_diff[PrimTracer_comp + n] = scalar_mol_diff;
    }
    for (int i = PrimMoist1_comp; i < PrimMoist1_comp + choice.n_wet_vars; ++i) {
        prim_mol_diff[i] = scalar_mol_diff;
    }
    return prim_mol_diff;
}

#endif
