#include "ATMSIM_Prob.H"
#include "ATMSIM_STATE_LAW.H"
#include "AtmSim_HashRNG.H"
#include "ATMSIM_Microphysics.H"
#include "AtmSim_Constants.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "ATMSIM_TerrainGeometry.H"
#include "CaseSetup/ATMSIM_ProblemDispatch.H"
#include "CaseSetup/ATMSIM_ProbHeights.H"
#include "CaseSetup/ATMSIM_MoistPerturbation.H"

using namespace amrex;

#ifdef ATMSIM_REMORA_FORCE_PROBINIT_LINK
void atmsim_probinit_link_anchor_func () noexcept {}
#endif

std::unique_ptr<ProblemSetup>
amrex_probinit (const amrex_real* problo, const amrex_real* probhi)
{
    return std::make_unique<Problem>(problo, probhi);
}

Problem::Problem (const Real* problo, const Real* probhi)
{
    ParmParse pp_atmsim("sim");
    std::string case_tag;
    pp_atmsim.query("case_tag", case_tag);
    if (amrex::toLower(case_tag) == "condensevapor chamber" ||
        amrex::toLower(case_tag) == "cloudchamber") {
        MoistureScheme chosen_moisture_scheme = MoistureScheme::None;
        pp_atmsim.query_enum_case_insensitive("humidity_treatment", chosen_moisture_scheme);
        m_chamber_init_params = atmsim_cloud_chamber::read_init_settings(
            problo, probhi, chosen_moisture_scheme);
    }

    m_isotropic_turb_config = atmsim_isoturb_anelastic::build_chamber_config();
    if (m_isotropic_turb_config.active) {
        set_reference_values(m_isotropic_turb_config.ref_density, m_isotropic_turb_config.theta_init_val);
        return;
    }

    ParmParse problem_parms("prob");
    Real ref_density =   1.0; int rho0_was_set = problem_parms.query("ref_density", ref_density);
    Real far_field_pressure        ; int p_inf_was_set   = problem_parms.query("far_field_pressure", far_field_pressure);

    Real   T_0 = 300.0; problem_parms.query("T_0", T_0);

    if (!rho0_was_set && p_inf_was_set) {
        ref_density = far_field_pressure / (R_d * T_0);
    }

    set_reference_values(ref_density, T_0);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real saturation_pressure_pa (const Real T_b, const SaturationFormula saturation_formula)
{
    return atmsim_satvp_water(T_b, saturation_formula)*Real(100.0);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real constant_relative_humidity (SaturationFormula  )
{
    return 1.0;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real mixing_ratio_from_rh (const Real p_b, const Real T_b, const Real RH, const SaturationFormula saturation_formula)
{
    Real p_s = saturation_pressure_pa(T_b, saturation_formula);
    Real p_v = vapor_pressure_from_rh(p_s, RH);
    Real q_v = dry_over_vapor_r*p_v/(p_b - p_v);
    return q_v;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
Real dewpoint_from_rh (const Real T_b, const Real RH)
{
    Real dewpoint_temp, gamma, T;
    T = T_b - Real(273.15);

    Real b = Real(18.678), c = Real(257.14), d = Real(234.5);
    gamma = std::log(RH*std::exp((b - T/d)*T/(c + T)));

    dewpoint_temp = c*gamma/(b - gamma);

    return dewpoint_temp;
}

void
Problem::init_state_disturbance (
    const Box& bx,
    Array4<Real const> const& state,
    Array4<Real      > const& state_disturbance,
    Array4<Real      > const& hydrostatic_density,
    Array4<Real      > const& hydrostatic_pressure,
    Array4<Real const> const& z_node_heights,
    Array4<Real const> const& z_cc_field,
    Array4<Real const> const& z_surface_node,
    GeometryData const& geomdata,
    Array4<Real const> const&   mf_m,
    const SolverSettings& sc,
    const int lev)
{
    std::string problem_name_raw;
    std::string problem_name_lower;
    {
        ParmParse pp_atmsim("sim");
        pp_atmsim.get("case_tag",problem_name_raw);
        problem_name_lower = amrex::toLower(problem_name_raw);
    }

    if (problem_name_lower == "abl") {
#include "CaseSetup/ATMSIM_InitCustomPert_ABL.H"
    } else if (problem_name_lower == "constant_rhotheta_src") {
#include "CaseSetup/ATMSIM_InitCustomPert_ABL.H"
    } else if (problem_name_lower == "density current") {
#include "CaseSetup/ATMSIM_InitCustomPert_DensityCurrent.H"
    }
    else if ( (problem_name_lower == "advecting thetauniform vortex") ||
              (problem_name_lower == "stationary thetauniform vortex") ) {
#include "CaseSetup/ATMSIM_InitCustomPert_IsentropicVortex.H"
    }
    else if ( (problem_name_lower == "particles over flat ground") ||
              (problem_name_lower == "particles over witch of agnesi hill") ) {
#include "CaseSetup/ATMSIM_InitCustomPert_ParticleTests.H"
    }
    else if (problem_name_lower == "scalar advection/diffusion") {
#include "CaseSetup/ATMSIM_InitCustomPert_ScalarAdvDiff.H"
    }
    else if (problem_name_lower == "stokes second problem") {
#include "CaseSetup/ATMSIM_InitCustomPert_StokesSecondProblem.H"
    }
    else if (problem_name_lower == "taylor-green vortex") {
#include "CaseSetup/ATMSIM_InitCustomPert_TaylorGreenVortex.H"
    }
    else if (problem_name_lower == "hit_anelastic") {
        atmsim_isoturb_anelastic::init_state_disturbance(m_isotropic_turb_config, bx, state_disturbance, hydrostatic_density, geomdata, sc);
    }
    else if (problem_name_lower == "turbulent inflow") {
#include "CaseSetup/ATMSIM_InitCustomPert_TurbulentInflow.H"
    }
    else if (problem_name_lower == "moving terrain") {
#include "CaseSetup/ATMSIM_InitCustomPert_MovingTerrain.H"
    }
    else if (problem_name_lower == "eb poiseuille") {
#include "CaseSetup/ATMSIM_InitCustomPert_EBPoiseuille.H"
    }
    else if (problem_name_lower == "basedensityweighted wall diffusion") {
#include "CaseSetup/ATMSIM_InitCustomPert_AnelasticWallDiffusion.H"
    }
    else if (problem_name_lower == "condensevapor chamber" ||
             problem_name_lower == "cloudchamber") {
#include "CaseSetup/ATMSIM_InitCustomPert_CloudChamber.H"
    }
    else if (problem_name_lower == "flow in a box") {
#include "CaseSetup/ATMSIM_InitCustomPert_FlowInABox.H"
    }
    else if (problem_name_lower == "userdefined") {
#include "CaseSetup/ATMSIM_InitCustomPert_UserDefined.H"
    }
    else if (problem_name_lower == "risingblob") {
#include "CaseSetup/ATMSIM_InitCustomPert_Bubble.H"
    }
    else if (problem_name_lower == "multispecies risingblob") {
#include "CaseSetup/ATMSIM_InitCustomPert_MultiSpeciesBubble.H"
    }
    else if  (problem_name_lower == "bomex") {
#include "CaseSetup/ATMSIM_InitCustomPert_Bomex.H"
    }
    else if (problem_name_lower == "slm") {
#include "CaseSetup/ATMSIM_InitCustomPert_SLAND.H"
    }
    else if  (   problem_name_lower == "sea_flux"
              || problem_name_lower == "stratocumulus01"
              || problem_name_lower == "dycoms2rf02") {
#include "CaseSetup/ATMSIM_InitCustomPert_RICO.H"
    }
    else if  (problem_name_lower == "superdroplet_congestus3d") {
#include "CaseSetup/ATMSIM_InitCustomPert_SDMCongestus3D.H"
    }
    else if  (problem_name_lower == "squallline") {
#include "CaseSetup/ATMSIM_InitCustomPert_SquallLine.H"
    }
    else if  (problem_name_lower == "supercell") {
#include "CaseSetup/ATMSIM_InitCustomPert_SuperCell.H"
    }
    else if  (problem_name_lower == "tropical_convection_case") {
#include "CaseSetup/ATMSIM_InitCustomPert_GATE.H"
    }
    else if  (problem_name_lower == "superdroplet_congestus3d_cold") {
#include "CaseSetup/ATMSIM_InitCustomPert_SDMCongestus3DCold.H"
    }
    else if  (problem_name_lower == "data_assimilation_isv") {
#include "CaseSetup/ATMSIM_InitCustomPert_DataAssimilation_ISV.H"
    }
    else if  (problem_name_lower == "sinusoidalmassflux") {
#include "CaseSetup/ATMSIM_InitCustomPert_Bomex.H"
    }
    else if (problem_name_lower == "acoustic energy") {
#include "CaseSetup/ATMSIM_InitCustomPert_AcousticEnergy.H"
    }
    else if (problem_name_lower == "bellforest") {
    }
    else if (problem_name_lower == "wps"     ||
             problem_name_lower == "preprocfiles" ||
             problem_name_lower == "perlin07") {
#include "CaseSetup/ATMSIM_InitCustomPert_KE.H"
    }
    else {
        Print() << "Problem name" << " \"" <<  problem_name_lower << "\" "
                << "does not add any state perturbations. \n";
    }

    amrex::Gpu::streamSynchronize();
}

void
Problem::init_velocity_disturbance (
    const Box& xbx,
    const Box& ybx,
    const Box& zbx,
    Array4<Real      > const& x_vel_disturbance,
    Array4<Real      > const& y_vel_disturbance,
    Array4<Real      > const& z_vel_disturbance,
    Array4<Real const> const& z_node_heights,
    Array4<Real const> const& z_surface_node,
    GeometryData const& geomdata,
    Array4<Real const> const& map_factor_u,
    Array4<Real const> const& mf_v,
    const SolverSettings& sc,
    const int lev)
{
    std::string problem_name_raw;
    std::string problem_name_lower;
    {
        ParmParse pp_atmsim("sim");
        pp_atmsim.get("case_tag",problem_name_raw);
        problem_name_lower = amrex::toLower(problem_name_raw);
    }

    if (problem_name_lower == "abl") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_ABL.H"
    }
    else if ( (problem_name_lower == "couette flow") ||
              (problem_name_lower == "poiseuille flow") ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_CouettePoiseuille.H"
    }
    else if (problem_name_lower == "ekman spiral") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_EkmanSpiral.H"
    }
    else if ( (problem_name_lower == "advecting thetauniform vortex") ||
              (problem_name_lower == "stationary thetauniform vortex") ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_IsentropicVortex.H"
    }
    else if ( (problem_name_lower == "particles over flat ground") ||
              (problem_name_lower == "particles over witch of agnesi hill") ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_ParticleTests.H"
    }
    else if (problem_name_lower == "scalar advection/diffusion") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_ScalarAdvDiff.H"
    }
    else if (problem_name_lower == "taylor-green vortex") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_TaylorGreenVortex.H"
    }
    else if (problem_name_lower == "hit_anelastic") {
        atmsim_isoturb_anelastic::init_velocity_disturbance(
            m_isotropic_turb_config, xbx, ybx, zbx, x_vel_disturbance, y_vel_disturbance, z_vel_disturbance, geomdata);
    }
    else if ( (problem_name_lower == "terrain - 2d cylinder") ||
              (problem_name_lower == "eb square cylinder"   ) ||
              (problem_name_lower == "eb poiseuille"        ) ||
              (problem_name_lower == "multispecies risingblob"  ) ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_ConstantU.H"
    }
    else if (problem_name_lower == "terrain - 3d hemisphere") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_Terrain3DHemisphere.H"
    }
    else if (problem_name_lower == "turbulent inflow") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_TurbulentInflow.H"
    }
    else if ( (problem_name_lower == "flow over witch of agnesi hill") ||
              (problem_name_lower == "flow over schar mountain") ||
              (problem_name_lower == "bellforest") ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_WitchOfAgnesi.H"
    }
    else if (problem_name_lower == "acoustic energy") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_AcousticEnergy.H"
    }
    else if (problem_name_lower == "moving terrain") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_MovingTerrain.H"
    }
    else if (problem_name_lower == "risingblob") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_ConstantU.H"
    }
    else if  (problem_name_lower == "bomex") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_Bomex.H"
    }
    else if (problem_name_lower == "slm") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_Bomex.H"
    }
    else if  (   problem_name_lower == "sea_flux"
              || problem_name_lower == "stratocumulus01"
              || problem_name_lower == "dycoms2rf02") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_RICO.H"
    }
    else if  (problem_name_lower == "superdroplet_congestus3d") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_SDMCongestus3D.H"
    }
    else if ( (problem_name_lower == "squallline") ||
              (problem_name_lower == "supercell") ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_SquallLine.H"
    }
    else if (atmsim_problem_dispatch::velocity_init_kind(problem_name_lower) ==
             atmsim_problem_dispatch::VelocityInitKind::MoistChamber) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_CloudChamber.H"
    }
    else if (atmsim_problem_dispatch::velocity_init_kind(problem_name_lower) ==
             atmsim_problem_dispatch::VelocityInitKind::UserProvided) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_UserDefined.H"
    }
    else if ( (problem_name_lower == "tropical_convection_case") ||
              (problem_name_lower == "superdroplet_congestus3d_cold") ) {
#include "CaseSetup/ATMSIM_InitCustomPertVels_Bomex.H"
    }
    else if  (problem_name_lower == "data_assimilation_isv") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_DataAssimilation_ISV.H"
    }
    else if  (problem_name_lower == "sinusoidalmassflux") {
#include "CaseSetup/ATMSIM_InitCustomPertVels_Bomex.H"
    }
    else {
        Print() << "Problem name" << " \"" <<  problem_name_lower << "\" "
                << "does not add any velocity perturbations. \n";
    }

    amrex::Gpu::streamSynchronize();
}

void
Problem::refresh_thermal_sources (const double& time,
                                  amrex::MultiFab* src,
                                  const Geometry& geom,
                                  std::unique_ptr<MultiFab>& z_phys_center,
                                  const Vector<Real>& level_heights_stag)
{
    if (src->empty()) return;

    const int khi = geom.Domain().bigEnd()[2];


    Vector<Real> zlev_vec;
    zlev_vec.resize(khi+1);

    Gpu::DeviceVector<Real> dev_level_heights;
    dev_level_heights.resize(khi+1);

    if (z_phys_center) {
        reduce_to_level_max(zlev_vec, z_phys_center, level_heights_stag);
        for (auto& z : zlev_vec) { z -= geom.ProbLo(2); }
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, zlev_vec.begin(), zlev_vec.end(), dev_level_heights.begin());
    }

    const Real* dev_level_heights_arr = dev_level_heights.dataPtr();

    ParmParse pp_atmsim("sim");
    std::string problem_name_raw; pp_atmsim.get("case_tag",problem_name_raw);
    std::string problem_name_lower = amrex::toLower(problem_name_raw);

    if (problem_name_lower == "bomex") {
    ParmParse problem_parms("prob");

    Real cutoff                 = amrex::Real(500.0); problem_parms.query("source_ceiling", cutoff);
    Real source_ramp      =  amrex::Real(50.0); problem_parms.query("source_cutoff_transition", source_ramp);
    Real heating_source_rate =   zero; problem_parms.query("heating_source_rate", heating_source_rate);

    for (MFIter mfi(*src, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        if (box.length(0) != 1)
        {
            src->setVal(0.0);
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = dev_level_heights_arr[k];
                if (z_cc_field < cutoff) {
                    src_cell_view(i, j, k) = heating_source_rate;
                } else if (z_cc_field < cutoff+source_ramp) {
                    Real slope = -heating_source_rate / source_ramp;
                    src_cell_view(i, j, k) = (z_cc_field-cutoff) * slope + heating_source_rate;
                } else {
                    src_cell_view(i, j, k) = zero;
                }
            });
        }
    }
    } else if (problem_name_lower == "constant_rhotheta_src" ||
               problem_name_lower == "perlin07") {
    ParmParse problem_parms("prob");

    Real heating_source_rate = zero;
    problem_parms.query("heating_source_rate", heating_source_rate);

    src->setVal(heating_source_rate);
    } else if (problem_name_lower == "sea_flux") {
    ParmParse problem_parms("prob");

    Real heating_source_rate =   zero; problem_parms.query("heating_source_rate", heating_source_rate);


    for ( amrex::MFIter mfi(*src, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi )
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        if (box.length(0) == 1) {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                src_cell_view(i, j, k) = heating_source_rate;
            });
        }
    }
    } else if  (problem_name_lower == "superdroplet_congestus3d") {
    ParmParse problem_parms("prob");

    Real heating_source_rate      = amrex::Real(5.4e-5); problem_parms.query("heating_source_rate"     , heating_source_rate);
    Real heating_source_base = amrex::Real(5.4e-5); problem_parms.query("heating_source_base", heating_source_base);

    auto prob_lo = geom.ProbLoArray();
    auto prob_hi = geom.ProbHiArray();
    auto dx = geom.CellSizeArray();
    const bool use_phys_height = is_stretched_mesh();

    const Real xc = half_value * (prob_lo[0] + prob_hi[0]);
    const Real yc = half_value * (prob_lo[1] + prob_hi[1]);

    for (MFIter mfi(*src, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        if (box.length(0) != 1)
        {
            ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                auto x = prob_lo[0] + (i + half_value) * dx[0];
                auto y = prob_lo[1] + (j + half_value) * dx[1];
                auto z = use_phys_height ? dev_level_heights_arr[k] : (k + half_value) * dx[2];

                auto c = amrex::Real(2890000.0);
                auto r  = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc));
                auto rad_sq_local = r*r;
                if (time < 3600) {
                   src_cell_view(i, j, k) = (heating_source_base)*std::exp(-z/100);
                } else {
                   src_cell_view(i, j, k) = (heating_source_rate*std::exp(-rad_sq_local / c)) * std::exp(-z*amrex::Real(0.01));
                }
            });
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                src_cell_view(i, j, k) = heating_source_rate;
            });
        }
    }
    } else if  (problem_name_lower == "tropical_convection_case") {
    const auto dx      = geom.CellSizeArray();
    bool use_height_table = (z_phys_center != nullptr);

    for (MFIter mfi(*src, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        if (box.length(0) != 1)
        {
            src->setVal(0.0);
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = (use_height_table) ? dev_level_heights_arr[k] : (k+0.5)*dx[2];
                if ((z_cc_field < 15000) && (z_cc_field > 380)) {
                    Real f_a[6] = {-1.22998448e-24,  5.86487977e-20, -1.11949167e-15,
                                    1.03417521e-11, -3.80858898e-08, -1.39371490e-05};
                    Real result = f_a[0];
                    for (int ind = 1; ind < 6; ++ind) {
                        result = result * z_cc_field + f_a[ind];
                    }
                    src_cell_view(i, j, k) = result;
                } else if (z_cc_field <= 380) {
                    Real f_a[2] = {1.73461284e-08, -3.00569096e-05};
                    Real result = f_a[0];
                    for (int ind = 1; ind < 2; ++ind) {
                        result = result * z_cc_field + f_a[ind];
                    }
                    src_cell_view(i, j, k) = result;
                } else {
                    src_cell_view(i, j, k) = 0.0;
                }
            });
        }
    }
    } else if  (problem_name_lower == "superdroplet_congestus3d_cold") {
    ParmParse problem_parms("prob");

    Real heating_source_rate = 5.4e-5; problem_parms.query("heating_source_rate", heating_source_rate);
    Real source_ceiling          = 500.0;  problem_parms.query("source_ceiling", source_ceiling);

    auto prob_lo = geom.ProbLoArray();
    auto prob_hi = geom.ProbHiArray();
    auto dx = geom.CellSizeArray();
    const bool use_phys_height = is_stretched_mesh();

    Real xc = 0.5 * (prob_lo[0] + prob_hi[0]);
    Real yc = 0.5 * (prob_lo[1] + prob_hi[1]);

    for (MFIter mfi(*src, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        if (box.length(0) != 1)
        {
            ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                auto x = prob_lo[0] + (i + 0.5) * dx[0];
                auto y = prob_lo[1] + (j + 0.5) * dx[1];
                auto z = use_phys_height ? dev_level_heights_arr[k] : (k + 0.5) * dx[2];

                const auto c = 2890000.0;
                const auto r = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc));
                const auto rad_sq_local = r*r;
                src_cell_view(i, j, k) = (heating_source_rate*exp(-rad_sq_local / c))*exp(-z/source_ceiling);
            });
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                src_cell_view(i, j, k) = heating_source_rate;
            });
        }
    }
    } else if  (problem_name_lower == "sinusoidalmassflux") {
    ParmParse problem_parms("prob");

    Real heating_source_rate =   zero; problem_parms.query("heating_source_rate", heating_source_rate);
    Real cutoff                 = amrex::Real(500.0); problem_parms.query("source_ceiling", cutoff);
    Real source_ramp      =  amrex::Real(50.0); problem_parms.query("source_cutoff_transition", source_ramp);

    for (MFIter mfi(*src, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        if (box.length(0) != 1)
        {
            src->setVal(0.0);
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = dev_level_heights_arr[k];
                if (z_cc_field < cutoff) {
                    src_cell_view(i, j, k) = heating_source_rate;
                } else if (z_cc_field < cutoff+source_ramp) {
                    Real slope = -heating_source_rate / source_ramp;
                    src_cell_view(i, j, k) = (z_cc_field-cutoff) * slope + heating_source_rate;
                } else {
                    src_cell_view(i, j, k) = zero;
                }
            });
        }
    }
    } else if  (problem_name_lower == "acoustic energy") {
    ParmParse problem_parms("prob");
    Real heating_amp       = zero;          problem_parms.query("heating_amp"      , heating_amp);
    Real heating_center_x        = half_value * (geom.ProbLo(0) + geom.ProbHi(0));
                                         problem_parms.query("heating_center_x"       , heating_center_x);
    Real heating_center_z        = Real(2000.);   problem_parms.query("heating_center_z"       , heating_center_z);
    Real heating_radius    = Real(500.);    problem_parms.query("heating_radius"   , heating_radius);
    Real heating_start_time      = zero;          problem_parms.query("heating_start_time"     , heating_start_time);
    Real heating_stop_time     = Real(1.e30);   problem_parms.query("heating_stop_time"    , heating_stop_time);
    Real heating_ramp_time = zero;          problem_parms.query("heating_ramp_time", heating_ramp_time);
    Real heating_period    = zero;          problem_parms.query("heating_period"   , heating_period);

    bool spatial = false; pp_atmsim.query("spatial_rhotheta_source", spatial);
    bool prim_state_view    = false; pp_atmsim.query("custom_forcing_uses_primitive_vars", prim_state_view);
    if (!spatial || !prim_state_view) {
        Abort("The acoustic energy layer_heating_rate needs sim.spatial_rhotheta_source = true and "
              "sim.custom_forcing_uses_primitive_vars = true");
    }

    auto ramp = [heating_ramp_time] (Real s) {
        if (s <= zero) { return zero; }
        if (s >= heating_ramp_time) { return one; }
        const Real sn = std::sin(half_value * PI * s / heating_ramp_time);
        return sn * sn;
    };
    const Real t = static_cast<Real>(time);
    Real amp = heating_amp * (ramp(t - heating_start_time) - ramp(t - heating_stop_time));
    if (heating_period > zero) {
        amp *= std::sin(two * PI * (t - heating_start_time) / heating_period);
    }

    const auto geomdata = geom.data();

    for (MFIter mfi(*src, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& src_cell_view = src->array(mfi);
        const Array4<const Real> z_cc_field = (z_phys_center) ? z_phys_center->const_array(mfi) : Array4<const Real>{};

        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
            const auto prob_lo = geomdata.ProbLo();
            const auto dx      = geomdata.CellSize();

            const Real x = prob_lo[0] + (i + half_value) * dx[0];
            const Real z = (z_cc_field) ? z_cc_field(i,j,k) : prob_lo[2] + (k + half_value) * dx[2];

            const Real r2 = ( (x-heating_center_x)*(x-heating_center_x) + (z-heating_center_z)*(z-heating_center_z) ) / (heating_radius*heating_radius);
            src_cell_view(i, j, k) = amp * std::exp(-r2);
        });
    }
    }
}

void
Problem::refresh_moisture_sources (const double& time,
                               amrex::MultiFab* moist_tend_mf,
                               const Geometry& geom,
                               std::unique_ptr<MultiFab>& z_phys_center,
                               const Vector<Real>& level_heights_stag)
{
    if (moist_tend_mf->empty()) return;

    const int khi       = geom.Domain().bigEnd()[2];


    Vector<Real> zlev_vec;
    zlev_vec.resize(khi+1);

    Gpu::DeviceVector<Real> dev_level_heights;
    dev_level_heights.resize(khi+1);

    if (z_phys_center) {
        reduce_to_level_max(zlev_vec, z_phys_center, level_heights_stag);
        for (auto& z : zlev_vec) { z -= geom.ProbLo(2); }
        amrex::Gpu::copy(amrex::Gpu::hostToDevice, zlev_vec.begin(), zlev_vec.end(), dev_level_heights.begin());
    }

    const Real* dev_level_heights_arr = dev_level_heights.dataPtr();

    ParmParse pp_atmsim("sim");
    std::string problem_name_raw; pp_atmsim.get("case_tag",problem_name_raw);
    std::string problem_name_lower = amrex::toLower(problem_name_raw);

    if  (problem_name_lower == "bomex") {
    ParmParse problem_parms("prob");

    Real moisture_source_rate      = zero; problem_parms.query("moisture_source_rate", moisture_source_rate);
    Real moisture_source_ceiling            = amrex::Real(500.0); problem_parms.query("moisture_source_cutoff", moisture_source_ceiling);
    Real moisture_source_ramp =  amrex::Real(50.0); problem_parms.query("moisture_source_cutoff_transition", moisture_source_ramp);

    for (MFIter mfi(*moist_tend_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& moisture_source_arr = moist_tend_mf->array(mfi);
        if (box.length(0) == 1)
        {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = dev_level_heights_arr[k];
                if (z_cc_field < moisture_source_ceiling) {
                    moisture_source_arr(i, j, k) = moisture_source_rate;
                } else if (z_cc_field < moisture_source_ceiling+moisture_source_ramp) {
                    Real slope = -moisture_source_rate / moisture_source_ramp;
                    moisture_source_arr(i, j, k) = (z_cc_field-moisture_source_ceiling) * slope + moisture_source_rate;
                } else {
                    moisture_source_arr(i, j, k) = zero;
                }
            });
        }
    }
    } else if (problem_name_lower == "sea_flux") {
    ParmParse problem_parms("prob");

    Real moisture_source_rate      = zero; problem_parms.query("moisture_source_rate", moisture_source_rate);
    Real moisture_source_ceiling            = amrex::Real(2980.0); problem_parms.query("moisture_source_cutoff", moisture_source_ceiling);

    for (MFIter mfi(*moist_tend_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& moisture_source_arr = moist_tend_mf->array(mfi);
        if (box.length(0) == 1)
        {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = dev_level_heights_arr[k];
                if (z_cc_field < moisture_source_ceiling) {
                    moisture_source_arr(i, j, k) =  amrex::Real(5.226199353716133e-12)*z_cc_field + moisture_source_rate;
                } else {
                    moisture_source_arr(i, j, k) = amrex::Real(5.226199353716133e-12)*moisture_source_ceiling + moisture_source_rate;
                }
            });
        }
    }
    } else if  (problem_name_lower == "superdroplet_congestus3d") {
    ParmParse problem_parms("prob");

    Real moisture_source_rate      = amrex::Real(1.0e-8); problem_parms.query("moisture_source_rate"     , moisture_source_rate);
    Real moisture_source_base = amrex::Real(1.0e-8); problem_parms.query("moisture_source_base", moisture_source_base);

    auto prob_lo = geom.ProbLoArray();
    auto prob_hi = geom.ProbHiArray();
    auto dx = geom.CellSizeArray();
    const bool use_phys_height = is_stretched_mesh();

    auto xc = half_value * (prob_lo[0] + prob_hi[0]);
    auto yc = half_value * (prob_lo[1] + prob_hi[1]);

    for (MFIter mfi(*moist_tend_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& moisture_source_arr = moist_tend_mf->array(mfi);
        if (box.length(0) != 1)
        {
            ParallelFor( box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                auto x = prob_lo[0] + (i + half_value) * dx[0];
                auto y = prob_lo[1] + (j + half_value) * dx[1];
                auto z = use_phys_height ? dev_level_heights_arr[k] : (k + half_value) * dx[2];

                auto c = amrex::Real(1700.0)*amrex::Real(1700.0);
                auto r  = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc));
                auto rad_sq_local = r*r;
                if (time < 3600) {
                   moisture_source_arr(i, j, k) = (moisture_source_base)*std::exp(-z/100);
                } else {
                   moisture_source_arr(i, j, k) = (moisture_source_rate*std::exp(-rad_sq_local / c))*std::exp(-z/100);
                }
            });
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                moisture_source_arr(i, j, k) = zero;
            });
        }
    }
    } else if  (problem_name_lower == "tropical_convection_case") {
    const auto dx      = geom.CellSizeArray();
    bool use_height_table = (z_phys_center != nullptr);

    for (MFIter mfi(*moist_tend_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& moisture_source_arr = moist_tend_mf->array(mfi);
        if (box.length(0) != 1)
        {
            moist_tend_mf->setVal(0.0);
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = (use_height_table) ? dev_level_heights_arr[k] : (k+0.5)*dx[2];
                Real f_a[9] = {-3.19860779e-39,  2.41718658e-34, -7.62715842e-30,  1.30171558e-25,
                               -1.30129938e-21,  7.71169160e-18, -2.59263914e-14,  4.05941658e-11,
                                2.56947279e-09};
                Real result = f_a[0];
                for (int ind = 1; ind < 9; ++ind) {
                    result = result * z_cc_field + f_a[ind];
                }
                moisture_source_arr(i, j, k) = result;
            });
        }
    }
    } else if  (problem_name_lower == "superdroplet_congestus3d_cold") {
    ParmParse problem_parms("prob");

    Real moisture_source_rate = 1.0e-8; problem_parms.query("moisture_source_rate", moisture_source_rate);
    Real source_ceiling           = 500.0;  problem_parms.query("source_ceiling", source_ceiling);

    auto prob_lo = geom.ProbLoArray();
    auto prob_hi = geom.ProbHiArray();
    auto dx = geom.CellSizeArray();
    const bool use_phys_height = is_stretched_mesh();

    Real xc = 0.5 * (prob_lo[0] + prob_hi[0]);
    Real yc = 0.5 * (prob_lo[1] + prob_hi[1]);

    for (MFIter mfi(*moist_tend_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& moisture_source_arr = moist_tend_mf->array(mfi);
        if (box.length(0) != 1)
        {
            ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
            {
                auto x = prob_lo[0] + (i + 0.5) * dx[0];
                auto y = prob_lo[1] + (j + 0.5) * dx[1];
                auto z = use_phys_height ? dev_level_heights_arr[k] : (k + 0.5) * dx[2];

                const auto c = 1700.0*1700.0;
                const auto r = std::sqrt((x-xc)*(x-xc) + (y-yc)*(y-yc));
                const auto rad_sq_local = r*r;
                moisture_source_arr(i, j, k) = (moisture_source_rate*exp(-rad_sq_local / c))*exp(-z/source_ceiling);
            });
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                moisture_source_arr(i, j, k) = 0.0;
            });
        }
    }
    } else if  (problem_name_lower == "sinusoidalmassflux") {
    ParmParse problem_parms("prob");

    Real moisture_source_rate    =   zero; problem_parms.query("moisture_source_rate", moisture_source_rate);
    Real moisture_source_ceiling            = amrex::Real(500.0); problem_parms.query("moisture_source_cutoff", moisture_source_ceiling);
    Real moisture_source_ramp =  amrex::Real(50.0); problem_parms.query("moisture_source_cutoff_transition", moisture_source_ramp);

    for (MFIter mfi(*moist_tend_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const auto &box = mfi.tilebox();
        const Array4<Real>& moisture_source_arr = moist_tend_mf->array(mfi);
        if (box.length(0) != 1)
        {
            moist_tend_mf->setVal(0.0);
        } else {
            ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) {
                const Real z_cc_field = dev_level_heights_arr[k];
                if (z_cc_field < moisture_source_ceiling) {
                    moisture_source_arr(i, j, k) = moisture_source_rate;
                } else if (z_cc_field < moisture_source_ceiling+moisture_source_ramp) {
                    Real slope = -moisture_source_rate / moisture_source_ramp;
                    moisture_source_arr(i, j, k) = (z_cc_field-moisture_source_ceiling) * slope + moisture_source_rate;
                } else {
                    moisture_source_arr(i, j, k) = zero;
                }
            });
        }
    }
    }
}

void
Problem::add_scalar_forcing (int level,
                                    const double&  ,
                                    const amrex::MultiFab& q_cell_state,
                                    amrex::MultiFab& center_source,
                                    const Geometry& geom)
{
    if (m_isotropic_turb_config.active) {
        atmsim_isoturb_anelastic::accumulate_scalar_source_terms(
            m_isotropic_turb_config, level, q_cell_state, center_source, geom);
    }
}

void
Problem::add_momentum_forcing (int level,
                                      const double& time,
                                      const amrex::MultiFab& q_cell_state,
                                      const amrex::MultiFab& xvel,
                                      const amrex::MultiFab& yvel,
                                      const amrex::MultiFab& zvel,
                                      amrex::MultiFab& xmom_forcing,
                                      amrex::MultiFab& ymom_forcing,
                                      amrex::MultiFab& zmom_forcing,
                                      const Geometry& geom)
{
    if (m_isotropic_turb_config.active) {
        atmsim_isoturb_anelastic::apply_const_power_momentum_source(
            m_isotropic_turb_config, m_isotropic_turb_runtime, level, time,
            q_cell_state, xvel, yvel, zvel, xmom_forcing, ymom_forcing, zmom_forcing, geom);
    }
}

void
Problem::refresh_subsidence_velocity (const double& time,
                              Vector<Real>& w_bar_prof,
                              Gpu::DeviceVector<Real>& dev_subsidence_w,
                              const amrex::MultiFab& state,
                              const Geometry& geom,
                              std::unique_ptr<MultiFab>& z_phys_nd,
                              const Vector<Real>& level_heights_stag)
{
    if (w_bar_prof.empty()) return;

    const int khi       = geom.Domain().bigEnd()[2];

    Vector<Real> zlev_vec;
    zlev_vec.resize(khi+2);
    if (z_phys_nd) {
        reduce_to_level_max(zlev_vec, z_phys_nd, level_heights_stag);
        for (auto& z : zlev_vec) { z -= geom.ProbLo(2); }
    }

    ParmParse pp_atmsim("sim");
    std::string problem_name_raw; pp_atmsim.get("case_tag",problem_name_raw);
    std::string problem_name_lower = amrex::toLower(problem_name_raw);

    if  (problem_name_lower == "bomex") {
    ParmParse problem_parms("prob");

    Real subsidence_peak    = -amrex::Real(0.65) ; problem_parms.query("subsidence_peak", subsidence_peak);
    Real subsidence_ramp_base = amrex::Real(1500.0); problem_parms.query("subsidence_ramp_base", subsidence_ramp_base);
    Real subsidence_ramp_top = amrex::Real(2100.0); problem_parms.query("subsidence_ramp_top", subsidence_ramp_top);
    AMREX_ASSERT_WITH_MESSAGE(subsidence_ramp_top > subsidence_ramp_base, "ERROR: subsidence_ramp_top < subsidence_ramp_base");

    Real z_0    = zlev_vec[0];

    Real ramp_slope_lower =  subsidence_peak / (subsidence_ramp_base - z_0);
    Real slope2 = -subsidence_peak / (subsidence_ramp_top - subsidence_ramp_base);

    w_bar_prof[0]     = zero;

    for (int k = 1; k <= khi+1; k++) {
        const Real z = zlev_vec[k];
        if (z <= subsidence_ramp_base) {
            w_bar_prof[k] = ramp_slope_lower * (z - z_0);
        } else if (z <= subsidence_ramp_top) {
            w_bar_prof[k] = slope2 * (z - subsidence_ramp_base) + subsidence_peak;
        } else {
            w_bar_prof[k] = zero;
        }
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, w_bar_prof.begin(), w_bar_prof.end(), dev_subsidence_w.begin());
    } else if  (problem_name_lower == "sea_flux") {
    ParmParse problem_parms("prob");

    Real subsidence_ramp_base = amrex::Real(2260.0); problem_parms.query("subsidence_ramp_base", subsidence_ramp_base);

    w_bar_prof[0] = zero;
    for (int k = 1; k <= khi+1; k++) {
        const Real z = zlev_vec[k];
        if (z <= subsidence_ramp_base) {
            w_bar_prof[k] = -amrex::Real(0.0000022)*z;
        } else {
            w_bar_prof[k] = -amrex::Real(0.0000022)*subsidence_ramp_base;
        }
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, w_bar_prof.begin(), w_bar_prof.end(), dev_subsidence_w.begin());
    } else if  (   problem_name_lower == "stratocumulus01"
                || problem_name_lower == "dycoms2rf02") {
    w_bar_prof[0] = zero;
    for (int k = 1; k <= khi+1; k++) {
        const Real z = zlev_vec[k];
        w_bar_prof[k] = -amrex::Real(0.00000375)*z;
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, w_bar_prof.begin(), w_bar_prof.end(), dev_subsidence_w.begin());
    } else if  (problem_name_lower == "tropical_convection_case") {
    for (int k = 0; k <= khi+1; k++) {
        w_bar_prof[k] = 0.0;
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, w_bar_prof.begin(), w_bar_prof.end(), dev_subsidence_w.begin());
    } else if  (problem_name_lower == "sinusoidalmassflux") {
    Gpu::DeviceVector<Real> density_list_d(khi+1, zero);
    auto rho_fab_view = density_list_d.data();
    for (MFIter mfi(state, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const auto &box = mfi.tilebox();
        auto state_cell_view = state.const_array(mfi);
        ParallelFor(box, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            Gpu::Atomic::AddNoRet(&rho_fab_view[k], state_cell_view(i, j, k, ConsDensity_comp));
        });
    }

    Vector<Real> rho_center(khi+1, zero);
    Gpu::copy(Gpu::deviceToHost, density_list_d.begin(), density_list_d.end(), rho_center.begin());
    ParallelDescriptor::ReduceRealSum(rho_center.dataPtr(), khi+1);
    {
        const Box& dom = geom.Domain();
        const Real inv_xy_cells = one / static_cast<Real>(dom.length(0)*dom.length(1));
        for (int k = 0; k <= khi; k++) { rho_center[k] *= inv_xy_cells; }
    }

    Vector<Real> rho_stagger_vec(khi+2, zero);
    rho_stagger_vec[0]     = amrex::Real(1.5)*rho_center[0]   - half_value*rho_center[1];
    rho_stagger_vec[khi+1] = amrex::Real(1.5)*rho_center[khi] - half_value*rho_center[khi-1];
    for (int k = 1; k <= khi; k++) {
        rho_stagger_vec[k] = half_value*(rho_center[k-1]+rho_center[k]);
    }

    for (int k = 0; k <= khi+1; k++) {
        if (time < amrex::Real(600)) {
            Real scaled_time = static_cast<Real>(time) / amrex::Real(600);
            w_bar_prof[k] = two*std::sin(PI*scaled_time) / rho_stagger_vec[k];
        } else {
            w_bar_prof[k] = zero;
        }
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, w_bar_prof.begin(), w_bar_prof.end(), dev_subsidence_w.begin());
    }
}

void
Problem::refresh_geostrophic_wind (const double&  ,
                                     Vector<Real>& geo_wind_u,
                                     Gpu::DeviceVector<Real>& dev_geo_wind_u,
                                     Vector<Real>& geo_wind_v,
                                     Gpu::DeviceVector<Real>& dev_geo_wind_v,
                                     const Geometry& geom,
                                     std::unique_ptr<MultiFab>& z_phys_center,
                                     const Vector<Real>& level_heights_stag)
{
    if (geo_wind_u.empty()) return;

    const int khi       = geom.Domain().bigEnd()[2];

    Vector<Real> zlev_vec;
    zlev_vec.resize(khi+1);
    if (z_phys_center) {
        reduce_to_level_max(zlev_vec, z_phys_center, level_heights_stag);
        for (auto& z : zlev_vec) { z -= geom.ProbLo(2); }
    }

    ParmParse pp_atmsim("sim");
    std::string problem_name_raw; pp_atmsim.get("case_tag",problem_name_raw);
    std::string problem_name_lower = amrex::toLower(problem_name_raw);

    if  (problem_name_lower == "bomex") {
    for (int k = 0; k <= khi; k++)
    {
        const Real z_cc_field = zlev_vec[k];
        const Real u_geostrophic = -amrex::Real(10.0) + z_cc_field * amrex::Real(0.0018);

        geo_wind_u[k] =  u_geostrophic;
        geo_wind_v[k] =  0 ;
    }
    } else if  (problem_name_lower == "sea_flux") {
    for (int k = 0; k <= khi; k++)
    {
        const Real z_cc_field = zlev_vec[k];
        const Real u_geostrophic = -amrex::Real(9.9) + z_cc_field * amrex::Real(0.002);

        geo_wind_u[k] = u_geostrophic;
        geo_wind_v[k] = -amrex::Real(3.8);
    }
    } else if  (problem_name_lower == "stratocumulus01") {
    for (int k = 0; k <= khi; k++)
    {
        geo_wind_u[k] =  amrex::Real(7.0);
        geo_wind_v[k] = -amrex::Real(5.5);
    }
    } else if  (problem_name_lower == "dycoms2rf02") {
    for (int k = 0; k <= khi; k++)
    {
        const Real z_cc_field = zlev_vec[k];
        const Real u_geostrophic = amrex::Real(3.0) + amrex::Real(0.0043)*z_cc_field;
        const Real v_geostrophic = -amrex::Real(9.0) + amrex::Real(0.0056)*z_cc_field;

        geo_wind_u[k] = u_geostrophic;
        geo_wind_v[k] = v_geostrophic;
    }
    } else if  (problem_name_lower == "tropical_convection_case") {
    const auto dx = geom.CellSize();

    for (int k = 0; k <= khi; k++) {
        const Real z_cc_field = (z_phys_center) ? zlev_vec[k] : (k+0.5)*dx[2];
        Real f_a[12] = {-1.27239999e-41,  1.11717520e-36, -4.33415278e-32,  9.86488742e-28,
                        -1.46662495e-23,  1.47887323e-19, -9.96258532e-16,  4.17832623e-12,
                        -9.41191724e-09,  8.63378170e-06, -4.29197266e-03, -8.18730365e-01};
        Real u_geostrophic = f_a[0];
        for (int ind = 1; ind < 12; ++ind) {
            u_geostrophic = u_geostrophic * z_cc_field + f_a[ind];
        }
        geo_wind_u[k] = u_geostrophic;
        geo_wind_v[k] = 0.0;
    }
    } else if  (problem_name_lower == "sinusoidalmassflux") {
    for (int k = 0; k <= khi; k++) {
        const Real z_cc_field = zlev_vec[k];
        const Real u_geostrophic = -amrex::Real(10.0) + z_cc_field * amrex::Real(0.0018);

        geo_wind_u[k] = u_geostrophic;
        geo_wind_v[k] = zero;
    }
    }

    amrex::Gpu::copy(amrex::Gpu::hostToDevice, geo_wind_u.begin(), geo_wind_u.end(), dev_geo_wind_u.begin());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, geo_wind_v.begin(), geo_wind_v.end(), dev_geo_wind_v.begin());
}
