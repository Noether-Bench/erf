#include "ATMSIM_SubstanceMaterial.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_Constants.H"
#include "AtmSim_StateData.H"

using namespace amrex;

namespace vapor_models
{
    AMREX_GPU_HOST
    void calc_vapor_pressure_null ( MultiFab&, const MultiFab&) { }

    AMREX_GPU_HOST
    void calc_vapor_pressure_H2O  ( MultiFab&       a_mf_vapor_pressure,
                                            const MultiFab& a_mf_temp_field)
    {
        const auto& ghost_vec = a_mf_vapor_pressure.nGrowVect();
        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        for (MFIter mfi(a_mf_vapor_pressure, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            bx.grow(ghost_vec);
            const Array4<Real>& vapor_press_arr = a_mf_vapor_pressure.array(mfi);
            const Array4<Real const>& temp_fab_view = a_mf_temp_field.array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                            { vapor_press_arr(i,j,k,0) = atmsim_satvp_water(temp_fab_view(i,j,k,0), saturation_formula)*Real(100); } );
        }
    }

    AMREX_GPU_HOST
    void calc_vapor_pressure_ice  ( MultiFab&       a_mf_vapor_pressure,
                                            const MultiFab& a_mf_temp_field)
    {
        const auto& ghost_vec = a_mf_vapor_pressure.nGrowVect();
        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        for (MFIter mfi(a_mf_vapor_pressure, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            bx.grow(ghost_vec);
            const Array4<Real>& vapor_press_arr = a_mf_vapor_pressure.array(mfi);
            const Array4<Real const>& temp_fab_view = a_mf_temp_field.array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                            { vapor_press_arr(i,j,k,0) = atmsim_satvp_ice(temp_fab_view(i,j,k,0), saturation_formula)*Real(100); } );
        }
    }

    AMREX_GPU_HOST
    void calc_vapor_fraction_null ( MultiFab&, const MultiFab&, const MultiFab&) { }

    AMREX_GPU_HOST
    void calc_vapor_fraction_H2O ( MultiFab&          a_mf_vapor_fraction,
                                          const MultiFab&    a_mf_temp_field,
                                          const MultiFab&    a_mf_air_pressure )
    {
        const auto& ghost_vec = a_mf_vapor_fraction.nGrowVect();
        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        for (MFIter mfi(a_mf_vapor_fraction, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            bx.grow(ghost_vec);
            const Array4<Real>& vapor_frac_arr = a_mf_vapor_fraction.array(mfi);
            const Array4<Real const>& temp_fab_view = a_mf_temp_field.array(mfi);
            const Array4<Real const>& press_arr = a_mf_air_pressure.array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                            {
                                atmsim_satq_water(  temp_fab_view(i,j,k,0),
                                            press_arr(i,j,k,0)/Real(100.0),
                                            vapor_frac_arr(i,j,k,0), saturation_formula );
                            } );
        }
    }

    AMREX_GPU_HOST
    void calc_vapor_fraction_ice ( MultiFab&          a_mf_vapor_fraction,
                                          const MultiFab&    a_mf_temp_field,
                                          const MultiFab&    a_mf_air_pressure )
    {
        const auto& ghost_vec = a_mf_vapor_fraction.nGrowVect();
        const SaturationFormula saturation_formula = SolverSettings::saturation_scheme;
        for (MFIter mfi(a_mf_vapor_fraction, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
            Box bx = mfi.tilebox();
            bx.grow(ghost_vec);
            const Array4<Real>& vapor_frac_arr = a_mf_vapor_fraction.array(mfi);
            const Array4<Real const>& temp_fab_view = a_mf_temp_field.array(mfi);
            const Array4<Real const>& press_arr = a_mf_air_pressure.array(mfi);

            ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                            {
                                atmsim_satq_ice(  temp_fab_view(i,j,k,0),
                                            press_arr(i,j,k,0)/amrex::Real(100.0),
                                            vapor_frac_arr(i,j,k,0), saturation_formula );
                            } );
        }
    }
}

AMREX_GPU_HOST_DEVICE
SubstanceMaterial::SubstanceMaterial ( const Substance::Name& a_name )
{
    m_name = a_name;

    if (a_name == Substance::Name::H2O) {
        setProps_PureWater();
    } else if (a_name == Substance::Name::ice) {
        setProps_IceCrystal();
    } else if (a_name == Substance::Name::water) {
        setProps_LiquidWater();
    } else if (a_name == Substance::Name::agua) {
        setProps_AqueousPhase();
    } else if (a_name == Substance::Name::NaCl) {
        setProps_RockSalt();
    } else if (a_name == Substance::Name::NH42SO4) {
        setProps_AmmSulfate();
    } else if (a_name == Substance::Name::NH4HSO4) {
        setProps_AmmBisulfate();
    } else if (!(a_name == Substance::Name::soil)) {
        amrex::Abort("ERROR: undefined material in SubstanceMaterial()");
    } else {
        setProps_Ground();
    }
    m_solubility_flag = (m_ion_count > 0);
}

AMREX_GPU_HOST_DEVICE
SubstanceMaterial::SubstanceMaterial ( const SubstanceMaterial& a_source )
{
    m_name = a_source.m_name;
    m_mass_density = a_source.m_mass_density;
    m_ion_count = a_source.m_ion_count;
    m_molar_mass = a_source.m_molar_mass;
    m_vaporization_heat = a_source.m_vaporization_heat;
    m_fusion_heat = a_source.m_fusion_heat;
    m_vapor_gas_const = a_source.m_vapor_gas_const;
    m_critical_temp = a_source.m_critical_temp;
    m_boiling_temp = a_source.m_boiling_temp;
    m_molecules_per_mass = a_source.m_molecules_per_mass;
    for (auto i = 0; i < 7; i++) { m_molar_heat_coeffs[i] = a_source.m_molar_heat_coeffs[i]; }
    m_solubility_flag = a_source.m_solubility_flag;
    m_is_aqueous = a_source.m_is_aqueous;
    m_is_ice_nucleus = a_source.m_is_ice_nucleus;
    AMREX_IF_ON_HOST((
        m_vapor_pressure_fn = a_source.m_vapor_pressure_fn;
        m_vapor_fraction_fn = a_source.m_vapor_fraction_fn;
    ))
}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_PureWater ()
{
    m_mass_density = bulk_dens_rain;

    m_ion_count = 0;
    m_molar_mass = Real(1.802e-02);
    m_vaporization_heat = L_v;
    m_fusion_heat = latent_fusion;
    m_vapor_gas_const = R_v;
    m_boiling_temp = Real(373.15);
    m_molecules_per_mass = s_avogadro_number / m_molar_mass;
    m_is_aqueous = true;

    AMREX_IF_ON_HOST((
        m_vapor_pressure_fn = vapor_models::calc_vapor_pressure_H2O;
        m_vapor_fraction_fn = vapor_models::calc_vapor_fraction_H2O;
    ))

}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_IceCrystal ()
{
    m_mass_density = amrex::Real(916.80);

    m_ion_count = 0;
    m_molar_mass = amrex::Real(1.802e-02);
    m_vaporization_heat = amrex::Real(2.8342e6);
    m_fusion_heat = latent_fusion;
    m_vapor_gas_const = R_v;
    m_boiling_temp = boil_temp;
    m_molecules_per_mass = s_avogadro_number / m_molar_mass;

    AMREX_IF_ON_HOST((
        m_vapor_pressure_fn = vapor_models::calc_vapor_pressure_ice;
        m_vapor_fraction_fn = vapor_models::calc_vapor_fraction_ice;
    ))

}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_LiquidWater ()
{
    setProps_PureWater();
}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_AqueousPhase ()
{
    setProps_PureWater();
}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_RockSalt ()
{
    m_mass_density = Real(2170.0);

    m_ion_count = 2;
    m_molar_mass = Real(5.844e-02);

    m_vapor_pressure_fn = nullptr;
    m_vapor_fraction_fn = nullptr;
}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_AmmSulfate ()
{
    m_mass_density = Real(1770.0);

    m_ion_count = 3;
    m_molar_mass = Real(1.3214e-01);

    m_vapor_pressure_fn = nullptr;
    m_vapor_fraction_fn = nullptr;
}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_AmmBisulfate ()
{
    m_mass_density = Real(1780.0);

    m_ion_count = 2;
    m_molar_mass = Real(1.1511e-01);

    m_vapor_pressure_fn = nullptr;
    m_vapor_fraction_fn = nullptr;
}

AMREX_GPU_HOST_DEVICE
void SubstanceMaterial::setProps_Ground ()
{
    m_mass_density = Real(1220.0);

    m_ion_count = 0;
    m_is_ice_nucleus = true;

    m_vapor_pressure_fn = nullptr;
    m_vapor_fraction_fn = nullptr;
}
