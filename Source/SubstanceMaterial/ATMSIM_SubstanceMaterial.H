#ifndef SUBSTANCEMATERIAL_H
#define SUBSTANCEMATERIAL_H

#include <limits>

#include <AMReX_Enum.H>
#include <AMReX_REAL.H>
#include <AMReX_Gpu.H>
#include <AMReX_MultiFab.H>
#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"

namespace Substance
{
    AMREX_ENUM(Name,
        H2O,
        ice,
        NaCl,
        NH42SO4,
        NH4HSO4,
        soil,
        water,
        agua,
        none
    );
}

namespace vapor_models
{
    AMREX_GPU_HOST
    void calc_vapor_pressure_null (  amrex::MultiFab&, const amrex::MultiFab& );
    AMREX_GPU_HOST
    void calc_vapor_pressure_H2O  (  amrex::MultiFab&, const amrex::MultiFab& );
    AMREX_GPU_HOST
    void calc_vapor_pressure_ice  (  amrex::MultiFab&, const amrex::MultiFab& );

    AMREX_GPU_HOST
    void calc_vapor_fraction_null ( amrex::MultiFab&,
                                           const amrex::MultiFab&,
                                           const amrex::MultiFab& );

    AMREX_GPU_HOST
    void calc_vapor_fraction_H2O  ( amrex::MultiFab&,
                                           const amrex::MultiFab&,
                                           const amrex::MultiFab& );
    AMREX_GPU_HOST
    void calc_vapor_fraction_ice  ( amrex::MultiFab&,
                                           const amrex::MultiFab&,
                                           const amrex::MultiFab& );
}

struct SubstanceMaterialCore {

    static constexpr amrex::Real s_avogadro_number = amrex::Real(6.02214076e23);
    static constexpr amrex::Real s_boltzmann_const   = amrex::Real(1.380649e-23);

    static constexpr amrex::Real s_air_molar_mass = amrex::Real(0.0289647);
    static constexpr amrex::Real s_air_kinetic_diameter = amrex::Real(3.62e-10);
    static constexpr amrex::Real s_air_well_depth = 97;

    amrex::Real m_mass_density = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_ion_count = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_molar_mass = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_vaporization_heat = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_fusion_heat = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_vapor_gas_const = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_critical_temp = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_boiling_temp = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_molecules_per_mass = std::numeric_limits<amrex::Real>::max();
    amrex::Real m_molar_heat_coeffs[7] = {  std::numeric_limits<amrex::Real>::max(),
                                        std::numeric_limits<amrex::Real>::max(),
                                        std::numeric_limits<amrex::Real>::max(),
                                        std::numeric_limits<amrex::Real>::max(),
                                        std::numeric_limits<amrex::Real>::max(),
                                        std::numeric_limits<amrex::Real>::max(),
                                        std::numeric_limits<amrex::Real>::max() };
    bool m_solubility_flag = false;
    bool m_is_aqueous = false;
    bool m_is_ice_nucleus = false;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real heatCapacityPoly ( const amrex::Real a_T ) const
    {
        auto retval = zero;
        auto term = one;
        for (auto i = 0; i < 7; i++) {
            retval += (m_molar_heat_coeffs[i] * term);
            term *= a_T;
        }
        return retval;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real interfaceTension ( const amrex::Real a_T ) const
    {
        if (m_is_aqueous) {
            return amrex::Real(0.076148325);
        } else {
            auto term1 = amrex::Real(6.0) * std::cbrt(s_avogadro_number);
            auto term2 = std::cbrt((m_mass_density/m_molar_mass)*(m_mass_density/m_molar_mass));
            auto retval = heatCapacityPoly(a_T)*(term2/term1)*(m_critical_temp - a_T);
            return retval;
        }
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real kelvinCurvature ( const amrex::Real a_T ) const
    {
        auto tension_value = interfaceTension(a_T);
        auto retval = 2 * tension_value / (m_vapor_gas_const * m_mass_density);
        return retval;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real soluteVolumeTerm () const
    {
        auto retval = (amrex::Real(0.75)/PI)*(m_molar_mass/m_mass_density);
        if (m_is_aqueous) {
            retval = amrex::Real(4.3e-06);
        }
        return retval;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real molecularDiffusivity ( const amrex::Real a_T, const amrex::Real a_P ) const
    {
        if (m_is_aqueous) {

            return vapor_diffusion_coeff;

        } else {

            auto vapor_molar_mass = s_avogadro_number/m_molecules_per_mass;
            auto sigma = amrex::Real(1.18e-8) * std::cbrt(vapor_molar_mass/m_mass_density);
            auto vapor_air_diameter = half_value * (sigma + s_air_kinetic_diameter);

            auto vapor_air_well_temp = std::sqrt(amrex::Real(1.15) * m_boiling_temp * s_air_well_depth);
            auto reduced_temp = a_T / vapor_air_well_temp;

            auto collision_integral =    amrex::Real(1.06036) / std::pow(reduced_temp, amrex::Real(0.1561))
                          +  amrex::Real(0.193)   / std::exp(amrex::Real(0.47635)*reduced_temp)
                          +  amrex::Real(1.03587) / std::exp(amrex::Real(1.52996)*reduced_temp)
                          +  amrex::Real(1.76474) / std::exp(amrex::Real(3.89411)*reduced_temp);

            auto kt_energy = s_boltzmann_const * a_T;
            auto term1 = 3 * kt_energy * std::sqrt(kt_energy);
            auto term2 = amrex::Real(8.0) * std::sqrt(2*PI) * a_P * vapor_air_diameter*vapor_air_diameter * collision_integral;
            auto inv_reduced_mass_root = std::sqrt( m_molecules_per_mass + s_avogadro_number/s_air_molar_mass );

            auto retval = term1*inv_reduced_mass_root/term2;
            return retval;
        }
    }

};

struct SubstanceMaterial : public SubstanceMaterialCore {

    Substance::Name m_name = Substance::Name::none;

    decltype(vapor_models::calc_vapor_pressure_null)* m_vapor_pressure_fn = nullptr;

    decltype(vapor_models::calc_vapor_fraction_null)* m_vapor_fraction_fn = nullptr;

    AMREX_GPU_HOST_DEVICE
    SubstanceMaterial ( const Substance::Name& a_name );

    AMREX_GPU_HOST_DEVICE
    SubstanceMaterial ( const SubstanceMaterial& a_source );

    AMREX_GPU_HOST_DEVICE
    ~SubstanceMaterial () = default;

    AMREX_GPU_HOST
    void print () const {
        amrex::Print() << "Material properties of " << amrex::getEnumNameString(m_name) << ":\n";
        amrex::Print() << "    density: " << m_mass_density << "\n";
        amrex::Print() << "    ionization: " << m_ion_count << "\n";
        amrex::Print() << "    mol. weight: " << m_molar_mass << "\n";
        amrex::Print() << "    latent heat (vap.): " << m_vaporization_heat << "\n";
        amrex::Print() << "    latent heat (fus.): " << m_fusion_heat << "\n";
        amrex::Print() << "    Rv: " << m_vapor_gas_const << "\n";
        amrex::Print() << "    Tc: " << m_critical_temp << "\n";
        amrex::Print() << "    Tb: " << m_boiling_temp << "\n";
        amrex::Print() << "    N_av/mol.weight: " << m_molecules_per_mass << "\n";
        amrex::Print() << "    mol. Cp coeffs: ";
        for (int i = 0; i < 7; i++) { amrex::Print() << m_molar_heat_coeffs[i] << ", "; }
        amrex::Print() << "\n";
    }

    AMREX_GPU_HOST_DEVICE
    void setProps_PureWater ();
    AMREX_GPU_HOST_DEVICE
    void setProps_IceCrystal ();
    AMREX_GPU_HOST_DEVICE
    void setProps_LiquidWater ();
    AMREX_GPU_HOST_DEVICE
    void setProps_AqueousPhase ();
    AMREX_GPU_HOST_DEVICE
    void setProps_RockSalt ();
    AMREX_GPU_HOST_DEVICE
    void setProps_AmmSulfate ();
    AMREX_GPU_HOST_DEVICE
    void setProps_AmmBisulfate ();
    AMREX_GPU_HOST_DEVICE
    void setProps_Ground ();

    AMREX_GPU_HOST AMREX_FORCE_INLINE
    void fillVaporPressure ( amrex::MultiFab& a_e, const amrex::MultiFab& a_T) const
    {
        m_vapor_pressure_fn(a_e, a_T);
    }

    AMREX_GPU_HOST AMREX_FORCE_INLINE
    void fillVaporFraction  ( amrex::MultiFab&         a_S,
                                     const amrex::MultiFab&   a_T,
                                     const amrex::MultiFab&   a_p ) const
    {
        m_vapor_fraction_fn(a_S, a_T, a_p);
    }
};

#endif
