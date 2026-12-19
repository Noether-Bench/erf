#ifndef ATMSIM_DATA_STRUCT_H_
#define ATMSIM_DATA_STRUCT_H_

#include <string>
#include <iostream>
#include <cmath>
#include <utility>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_String.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>

#include "AtmSim_Constants.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_LengthScaleCellSize.H"
#include "AtmSim_AdvStruct.H"
#include "AtmSim_DampingOptions.H"
#include "AtmSim_DiffStruct.H"
#include "AtmSim_EmbBoundStruct.H"
#include "ATMSIM_SpongeStruct.H"
#include "ATMSIM_TurbulenceState.H"
#include "AtmSim_TurbPerturb.H"
#include "AtmSim_RadStruct.H"
#include "ATMSIM_SubgridTransportStruct.H"
#include "AtmSim_CanopyTurbStruct.H"
#include "AtmSim_MOSTUtils.H"
#include "ATMSIM_SaturationUtils.H"
#include "ATMSIM_TerrainReconstruction.H"

AMREX_ENUM(OutputFormat,
    None, Amrex, Arrayfile
);

enum MapFactorField {
    m_x, u_x, v_x, num,
    m_y = 0, u_y = 1, v_y = 2
};

enum StressIndex {
    stress_xx, stress_yy, stress_zz, shear_stress_12, stress13_mf, stress23_mf, stress_yx, stress_zx, stress_zy
};

AMREX_ENUM(InitialSource,
    None, Sounding_File, DatasetFile, MESOInput, PreprocFiles, Uniform, HomogeneousDensity, HomogeneousDensityLinearTheta,
    ThetaUniform, MoistHydrostatic, RawBinary
);

AMREX_ENUM(ProfileKind,
    HomogeneousDensity, Parametric, ThetaUniform, DryThetaUniform
);

AMREX_ENUM(BoundaryLayerForcing,
    None, PressureDriven, BalancedWind
);

AMREX_ENUM(FeedbackMode,
    Unilateral, Feedback
);

AMREX_ENUM(AcousticCycleType,
    None, Implicit
);

AMREX_ENUM(CompressionMode,
    DensityEvolving, BaseDensityWeighted, BasePressureWeighted
);

AMREX_ENUM(PressureGradType,
    ChainedGrad, HydroBlended
);

AMREX_ENUM(AnelasticStepScheme,
    RK2, MidPoint
);

AMREX_ENUM(IntegratorKind,
    Split_Implicit, RK3_NoSubcycle, RK2, MidPoint
);

AMREX_ENUM(MeshType,
    UniformSpacing, GradedSpacing, VaryingSpacing
);

AMREX_ENUM(TerrainEllipticMethod,
    krylov_fft, mlmg, krylov_mlmg
);

AMREX_ENUM(TerrainKind,
    None, StaticConforming, DeformingMesh, EB, BodyForcing
);

AMREX_ENUM(BuildingTreatment,
    None, BodyForcing
);

AMREX_ENUM(MicroFrameType,
    GridBased, Lagrangian, Unassigned
);

AMREX_ENUM(MoistureScheme,
    SAM, BULK_NoIce, BULK_NoPrecip_NoIce, WarmRain, WarmCloud, SaturationAdjust, TwoMomentMoist, TwoMomentNoIce, SNGLMOM6, DBLMOM6, LagrangianDroplets, MoistVaporOnly, SBM, None
);

AMREX_ENUM(WindParkKind,
    DiskAreaTke, EWP, UniformDisk, BladeElemDisk, None
);

AMREX_ENUM(TurbineArrayLocType,
    geodetic_coords, x_y, None
);

AMREX_ENUM(LandModelScheme,
    SLM, MULTIPHYS, None
);

AMREX_ENUM(BuiltUpType,
    None
);

AMREX_ENUM(RadiationKind,
    None, CORRELATED_K, Simple, BiStream
);

enum struct Coord {
    x, y, z
};

enum RelaxComp {
    xvel_base, yvel_base, w_bar_prof, theta_bar_rayl, nvars
};

enum Absorb_zone {
    mean_u_sponge, mean_v_sponge, sponge_field_count
};

static const std::string FaceLabelNames[] = {"xlo", "ylo", "zlo", "xhi", "yhi", "zhi"};

struct MoistureSlots {

    static constexpr int absent = -1;
    static constexpr int derived_from_state = -2;

    int qv = absent;
    int qc = absent;
    int qi = absent;
    int qr = absent;
    int qs = absent;
    int qg = absent;

    int nc = absent;
    int ni = absent;
    int nr = absent;
    int ns = absent;
    int ng = absent;
    int nn = absent;

    int rain_precip_sum    = absent;
    int snow_precip_sum    = absent;
    int graupel_precip_sum = absent;
    int total_precip_sum  = absent;
    int humidity_slot       = absent;
    int condense_rate_slot     = absent;

    MoistureSlots (int vap_comp_index, int cloud_water_comp,
                              int ice_idx_slot=absent,
                              int rainwater_comp=absent,
                              int snow_comp_idx=absent,
                              int graup_comp_idx=absent,
                              int cloud_num_comp=absent,
                              int ice_num_comp=absent,
                              int rain_num_comp=absent,
                              int snow_num_comp=absent,
                              int graupel_num_comp=absent,
                              int aux_num_comp=absent)
        : qv(vap_comp_index), qc(cloud_water_comp), qi(ice_idx_slot), qr(rainwater_comp), qs(snow_comp_idx), qg(graup_comp_idx),
                       nc(cloud_num_comp), ni(ice_num_comp), nr(rain_num_comp), ns(snow_num_comp), ng(graupel_num_comp),
                       nn(aux_num_comp) {}

    MoistureSlots () = default;

    static MoistureSlots
    slots_from_moisture_kind (const MoistureScheme moist_physics_kind)
    {
        MoistureSlots mi;

        switch (moist_physics_kind) {

        case MoistureScheme::None:
            break;

        case MoistureScheme::MoistVaporOnly:
        case MoistureScheme::BULK_NoPrecip_NoIce:
        case MoistureScheme::WarmCloud:
            mi.qv = RhoMoist1_comp;
            mi.qc = RhoMoist2_comp;
            break;

        case MoistureScheme::SaturationAdjust:
            mi.qv      = RhoMoist1_comp;
            mi.qc      = RhoMoist2_comp;
            mi.humidity_slot = derived_from_state;
            break;

        case MoistureScheme::WarmRain:
            mi.qv           = RhoMoist1_comp;
            mi.qc           = RhoMoist2_comp;
            mi.qr           = RhoMoist3_comp;
            mi.rain_precip_sum   = 0;
            mi.total_precip_sum = 0;
            break;

        case MoistureScheme::SBM:
            mi.qv = RhoMoist1_comp;
            mi.qc = RhoMoist2_comp;
            mi.qr = RhoMoist3_comp;
            break;

        case MoistureScheme::BULK_NoIce:
            mi.qv           = RhoMoist1_comp;
            mi.qc           = RhoMoist2_comp;
            mi.qr           = RhoMoist4_comp;
            mi.rain_precip_sum   = 0;
            mi.total_precip_sum = 3;
            break;

        case MoistureScheme::SAM:
        case MoistureScheme::SNGLMOM6:
            mi.qv            = RhoMoist1_comp;
            mi.qc            = RhoMoist2_comp;
            mi.qi            = RhoMoist3_comp;
            mi.qr            = RhoMoist4_comp;
            mi.qs            = RhoMoist5_comp;
            mi.qg            = RhoMoist6_comp;
            mi.rain_precip_sum    = 0;
            mi.snow_precip_sum    = 1;
            mi.graupel_precip_sum = 2;
            mi.total_precip_sum  = 3;
            break;

        case MoistureScheme::TwoMomentMoist:
            mi.qv          = RhoMoist1_comp;
            mi.qc          = RhoMoist2_comp;
            mi.qi          = RhoMoist3_comp;
            mi.qr          = RhoMoist4_comp;
            mi.qs          = RhoMoist5_comp;
            mi.qg          = RhoMoist6_comp;
            mi.nc          = RhoMoist7_comp;
            mi.ni          = RhoMoist8_comp;
            mi.nr          = RhoMoist9_comp;
            mi.ns          = RhoMoist10_comp;
            mi.ng          = RhoMoist11_comp;
            mi.rain_precip_sum    = 0;
            mi.snow_precip_sum    = 1;
            mi.graupel_precip_sum = 2;
            mi.total_precip_sum  = 3;
            break;

        case MoistureScheme::TwoMomentNoIce:
            mi.qv         = RhoMoist1_comp;
            mi.qc         = RhoMoist2_comp;
            mi.qr         = RhoMoist4_comp;
            mi.nc           = RhoMoist7_comp;
            mi.nr           = RhoMoist9_comp;
            mi.rain_precip_sum   = 0;
            mi.total_precip_sum = 3;
            break;

        case MoistureScheme::DBLMOM6:
            mi.qv          = RhoMoist1_comp;
            mi.qc          = RhoMoist2_comp;
            mi.qi          = RhoMoist3_comp;
            mi.qr          = RhoMoist4_comp;
            mi.qs          = RhoMoist5_comp;
            mi.qg          = RhoMoist6_comp;
            mi.nc          = RhoMoist7_comp;
            mi.nn          = RhoMoist8_comp;
            mi.nr          = RhoMoist9_comp;
            mi.rain_precip_sum    = 0;
            mi.snow_precip_sum    = 1;
            mi.graupel_precip_sum = 2;
            mi.total_precip_sum  = 3;
            break;

        case MoistureScheme::LagrangianDroplets:
            mi.qv         = RhoMoist1_comp;
            mi.qc         = RhoMoist2_comp;
            mi.qi         = RhoMoist3_comp;
            mi.qr         = RhoMoist4_comp;
            mi.qs         = RhoMoist5_comp;
            mi.qg         = RhoMoist6_comp;
            mi.condense_rate_slot    = 3;
            mi.humidity_slot      = 7;
            mi.rain_precip_sum   = 8;
            mi.snow_precip_sum   = 10;
            mi.total_precip_sum = 11;
            break;

        default:
            amrex::Abort("Unknown MoistureScheme in MoistureSlots::slots_from_moisture_kind");
        }

        return mi;
    }

    struct ComponentIndexList {
        static constexpr int max_size = 6;
        int comp[max_size] = {absent, absent, absent, absent, absent, absent};
        int size = 0;

        void append (int c) {
            if ( (c >= 0) && (size < max_size) ) { comp[size++] = c; }
        }
        [[nodiscard]] bool empty () const { return (size == 0); }
    };

    [[nodiscard]] ComponentIndexList all_water_comps () const {
        ComponentIndexList list;
        list.append(qv); list.append(qc); list.append(qi);
        list.append(qr); list.append(qs); list.append(qg);
        return list;
    }

    [[nodiscard]] ComponentIndexList nonprecip_comps () const {
        ComponentIndexList list;
        list.append(qv); list.append(qc); list.append(qi);
        return list;
    }

    [[nodiscard]] ComponentIndexList precip_comps () const {
        ComponentIndexList list;
        list.append(qr); list.append(qs); list.append(qg);
        return list;
    }

    [[nodiscard]] bool holds_comp (int comp) const {
        return ( (comp >= 0) &&
                 ( (comp == qv) || (comp == qc) || (comp == qi) ||
                   (comp == qr) || (comp == qs) || (comp == qg) ||
                   (comp == nc) || (comp == ni) || (comp == nr) ||
                   (comp == ns) || (comp == ng) || (comp == nn) ) );
    }

    [[nodiscard]] bool has_radar_species () const {
        return ( (qr == RhoMoist4_comp) && (qs == RhoMoist5_comp) && (qg == RhoMoist6_comp) );
    }

    [[nodiscard]] bool vapor_on () const { return (qv >= 0); }

    [[nodiscard]] int component_index_of (const std::string& name) const {
        if (name == "qv")     { return qv; }
        if (name == "qc")     { return qc; }
        if (name == "qi")     { return qi; }
        if (name == "qrain")  { return qr; }
        if (name == "snowfall_rate")  { return qs; }
        if (name == "qgraup") { return qg; }
        if (name == "nc")     { return nc; }
        if (name == "ni")     { return ni; }
        if (name == "nr")     { return nr; }
        if (name == "ns")     { return ns; }
        if (name == "ng")     { return ng; }
        if (name == "nn")     { return nn; }
        return absent;
    }

    [[nodiscard]] int moist_slot_for_var (const std::string& name) const {
        if (name == "rain_precip_sum")        { return rain_precip_sum; }
        if (name == "snow_precip_sum")        { return snow_precip_sum; }
        if (name == "graupel_precip_sum")     { return graupel_precip_sum; }
        if (name == "total_precip_sum")      { return total_precip_sum; }
        if (name == "rel_humidity")      { return humidity_slot; }
        if (name == "condensation_rate") { return condense_rate_slot; }
        return absent;
    }

    struct VarStatus {
        bool governed  = false;
        bool available = false;
    };

    [[nodiscard]] VarStatus query_target (const std::string& name) const {

        if ( (name == "qv") || (name == "qc") || (name == "qi") ||
             (name == "qrain") || (name == "snowfall_rate") || (name == "qgraup") ||
             (name == "nc") || (name == "ni") || (name == "nr") ||
             (name == "ns") || (name == "ng") || (name == "nn") ) {
            return {true, component_index_of(name) >= 0};
        }

        if ( (name == "rain_precip_sum") || (name == "snow_precip_sum") ||
             (name == "graupel_precip_sum") || (name == "total_precip_sum") ||
             (name == "rel_humidity") ||
             (name == "condensation_rate") ) {
            return {true, moist_slot_for_var(name) != absent};
        }

        if (name == "qt") { return {true, !all_water_comps().empty()}; }
        if (name == "qp") { return {true, !precip_comps().empty()}; }

        if ( (name == "qn") || (name == "air_density") ) {
            return {true, (qv >= 0) && (qc >= 0)};
        }

        if ( (name == "saturation_mix") || (name == "precipitable") ) {
            return {true, vapor_on()};
        }

        return {false, false};
    }

    [[nodiscard]] bool can_derive_var (const std::string& name) const {
        const VarStatus status = query_target(name);
        return (!status.governed) || status.available;
    }
};


struct SolverSettings {
  public:
    void load_settings (int max_level, std::string input_namespace)
    {
        amrex::ParmParse pp(input_namespace);

        bool legacy_flag_probe;
        if (pp.query("terrain_enabled",legacy_flag_probe) > 0)  {
            amrex::Error("The input terrain_enabled is deprecated.  Set terrain_mode instead.");
        }

        if (pp.query("use_moist_background",legacy_flag_probe) > 0)  {
            amrex::Error("The input use_moist_background is deprecated.  Set startup_mode = MoistHydrostatic instead.");
        }

        pp.queryAdd("probe_mapfactor", probe_mapfactor);

        pp.queryAdd("probe_mapfactor_amp", probe_mapfactor_amp);
        if (probe_mapfactor && probe_mapfactor_amp != amrex::Real(0)) {
            amrex::Abort("sim.probe_mapfactor and sim.probe_mapfactor_amp cannot be used together");
        }

        if (pp.contains("pressure_grad_type")) {
            std::string pressure_grad_str;
            pp.get("pressure_grad_type", pressure_grad_str);
            if (pressure_grad_str == "0" || pressure_grad_str == "1" || pressure_grad_str == "2") {
                if (pressure_grad_str == "1") {
                    amrex::Abort("sim.pressure_grad_type = 1 has been removed; use sim.pressure_grad_type = HydroBlended");
                }
                pressure_grad_type = (pressure_grad_str == "0") ? PressureGradType::ChainedGrad : PressureGradType::HydroBlended;
                amrex::Print() << "WARNING: integer values of sim.pressure_grad_type are deprecated; use sim.pressure_grad_type = "
                               << amrex::getEnumNameString(pressure_grad_type) << std::endl;
            } else {
                try {
                    pp.query_enum_sloppy("pressure_grad_type", pressure_grad_type, "_");
                } catch (...) {
                    amrex::Abort("sim.pressure_grad_type must be ChainedGrad or HydroBlended, not '"
                                 + pressure_grad_str + "'");
                }
            }
        }

        pp.query("pressure_grad_second_order_boundary", pressure_grad_second_order_boundary);

        pp.queryAdd("use_perturb_pressure_grad", use_perturb_pressure_grad);

        moist_physics_kind = MoistureScheme::None;
        if (pp.query("moist_physics_kind",moist_physics_kind) > 0) {
            amrex::Error("The input moist_physics_kind is deprecated.  Set humidity_treatment instead.");
        }

        pp.query_enum_case_insensitive("humidity_treatment",moist_physics_kind);

        pp.query_enum_case_insensitive("saturation_scheme",saturation_scheme);
        pp.queryAdd("force_shared_saturation",force_shared_saturation);

#ifdef ATMSIM_SBM_AMR_QUALIFICATION
        pp.queryAdd("sbm_amr_check_enable", sbm_amr_check_enable);
        pp.queryAdd("sbm_amr_check_expect_zero_flow",
                    sbm_amr_check_expect_zero_flow);
        pp.queryAdd("sbm_amr_check_expect_split",
                    sbm_amr_check_expect_split);
        pp.queryAdd("sbm_amr_check_expect_empty_fine_rank",
                    sbm_amr_check_expect_empty_fine_rank);
        pp.queryAdd("sbm_amr_check_unique_profile",
                    sbm_amr_check_unique_profile);
        pp.queryAdd("sbm_amr_check_parent_store_fault",
                    sbm_amr_check_parent_store_fault);
        pp.queryAdd("sbm_amr_check_regrid",
                    sbm_amr_check_regrid);
        pp.queryAdd("sbm_amr_check_regrid_reject_fault",
                    sbm_amr_check_regrid_reject_fault);
        pp.queryAdd("sbm_amr_check_uniform_ratio",
                    sbm_amr_check_uniform_ratio);
#else
        for (const char* name : {"sbm_amr_check_enable",
                                 "sbm_amr_check_expect_zero_flow",
                                 "sbm_amr_check_expect_split",
                                 "sbm_amr_check_expect_empty_fine_rank",
                                 "sbm_amr_check_unique_profile",
                                 "sbm_amr_check_parent_store_fault",
                                 "sbm_amr_check_regrid",
                                 "sbm_amr_check_regrid_reject_fault",
                                 "sbm_amr_check_uniform_ratio"}) {
            if (pp.contains(name)) {
                amrex::Error(std::string("sim.") + name + " is available only in "
                             "the isolated ATMSIM_ENABLE_SBM_AMR_QUALIFICATION build");
            }
        }
#endif

        pp.queryAdd("sbm_probe_native_cloud_write", sbm_probe_native_cloud_write);
        pp.queryAdd("sbm_probe_donor_cfl", sbm_probe_donor_cfl);
        if (moist_physics_kind != MoistureScheme::SBM &&
            (sbm_probe_native_cloud_write || sbm_probe_donor_cfl)) {
            amrex::Error("SBM test fault-injection options require humidity_treatment=SBM");
        }
        pp.queryAdd("sbm_budget_audit", sbm_budget_audit);
        if (moist_physics_kind != MoistureScheme::SBM && sbm_budget_audit) {
            amrex::Error("sim.sbm_budget_audit requires sim.humidity_treatment = SBM");
        }

        humid_indices = MoistureSlots::slots_from_moisture_kind(moist_physics_kind);

        if (moist_physics_kind == MoistureScheme::SBM) {
            if (pp.contains("sbm_zero_transport_fixture")) {
                bool legacy_no_transport_flag = false;
                pp.get("sbm_zero_transport_fixture", legacy_no_transport_flag);
                if (legacy_no_transport_flag) {
                    amrex::Error("sim.sbm_zero_transport_fixture=true is obsolete; M3 advances the mapped spectral state, so remove this option");
                }
            }
            pp.queryAdd("sbm_bin_count", sbm_bin_count);
            pp.queryAdd("sbm_moment_order", sbm_moment_order);
            pp.queryAdd("sbm_cloud_rain_cut", sbm_cloud_rain_cut);
            pp.queryarr("sbm_bin_edges", sbm_bin_edges);
            pp.queryarr("sbm_bin_pivots", sbm_bin_pivots);
            pp.queryarr("sbm_seed_state", sbm_seed_state);
            pp.queryarr("sbm_seed_state_upper", sbm_seed_state_upper);
            pp.queryAdd("collect_mixing_settings", collect_mixing_settings);
            pp.queryAdd("sbm_particle_mix_kh", sbm_particle_mix_kh);
            pp.queryAdd("sbm_particle_mix_kv", sbm_particle_mix_kv);
            pp.queryAdd("sbm_particle_mix_terrain_check",
                        sbm_particle_mix_terrain_check);

            if (sbm_bin_count < 2 || (sbm_moment_order != 1 && sbm_moment_order != 2)) {
                amrex::Error("SBM requires sbm_bin_count >= 2 and sbm_moment_order equal to 1 or 2");
            }
            if (sbm_bin_edges.empty()) {
                sbm_bin_edges.resize(static_cast<std::size_t>(sbm_bin_count + 1));
                sbm_bin_pivots.resize(static_cast<std::size_t>(sbm_bin_count));
                for (int b = 0; b <= sbm_bin_count; ++b) {
                    const amrex::Real fraction = static_cast<amrex::Real>(b) /
                                                 static_cast<amrex::Real>(sbm_bin_count);
                    sbm_bin_edges[static_cast<std::size_t>(b)] =
                        std::pow(amrex::Real(10.0), amrex::Real(-18.0) + amrex::Real(6.0) * fraction);
                }
                for (int b = 0; b < sbm_bin_count; ++b) {
                    sbm_bin_pivots[static_cast<std::size_t>(b)] = std::sqrt(
                        sbm_bin_edges[static_cast<std::size_t>(b)] * sbm_bin_edges[static_cast<std::size_t>(b + 1)]);
                }
            } else {
                sbm_bin_count = static_cast<int>(sbm_bin_edges.size()) - 1;
                if (sbm_bin_count < 2) amrex::Error("sbm_bin_edges must define at least two bins");
                if (sbm_bin_pivots.empty()) {
                    sbm_bin_pivots.resize(static_cast<std::size_t>(sbm_bin_count));
                    for (int b = 0; b < sbm_bin_count; ++b) {
                        sbm_bin_pivots[static_cast<std::size_t>(b)] = std::sqrt(
                            sbm_bin_edges[static_cast<std::size_t>(b)] * sbm_bin_edges[static_cast<std::size_t>(b + 1)]);
                    }
                }
            }
            if (sbm_bin_pivots.size() != static_cast<amrex::Long>(sbm_bin_count)) {
                amrex::Error("sbm_bin_pivots must contain one value per SBM bin");
            }
            if (sbm_cloud_rain_cut < 0) sbm_cloud_rain_cut = sbm_bin_count / 2;
            if (sbm_cloud_rain_cut <= 0 || sbm_cloud_rain_cut >= sbm_bin_count) {
                amrex::Error("sbm_cloud_rain_cut must be strictly inside the liquid_distribution bin range");
            }
            int expected_sbm_slot_count = sbm_bin_count * (sbm_moment_order == 2 ? 2 : 1);
#ifdef ATMSIM_SBM_AMR_QUALIFICATION
            if (sbm_amr_check_enable && sbm_moment_order == 2) {
                expected_sbm_slot_count += sbm_bin_count;
            }
#endif
            if (!sbm_seed_state.empty() &&
                sbm_seed_state.size() != static_cast<amrex::Long>(expected_sbm_slot_count)) {
                amrex::Error("sbm_seed_state must match the full runtime SBM component count");
            }
            for (const amrex::Real value : sbm_seed_state) {
                if (!std::isfinite(value) || value < amrex::Real(0.0)) {
                    amrex::Error("sbm_seed_state values must be finite and nonnegative");
                }
            }
            if (!sbm_seed_state_upper.empty() &&
                sbm_seed_state_upper.size() != sbm_seed_state.size()) {
                amrex::Error("sbm_seed_state_upper must have as many values as "
                             "sbm_seed_state");
            }
            for (const amrex::Real value : sbm_seed_state_upper) {
                if (!std::isfinite(value) || value < amrex::Real(0.0)) {
                    amrex::Error("sbm_seed_state_upper values must be finite and nonnegative");
                }
            }
        }

        buoyancy_formulation.resize(max_level+1);
        for (int i = 0; i <= max_level; ++i) {
            buoyancy_formulation[i] = 1;
        }

        if (moist_physics_kind != MoistureScheme::None) {
            pp.queryAdd("moisture_strict_coupling",moisture_strict_coupling);
        }

        pp.queryAdd("lagged_microphys_heating",lagged_microphys_heating);
        if (lagged_microphys_heating && moisture_strict_coupling) {
            amrex::Abort("sim.lagged_microphys_heating needs the microphysics after the dycore: "
                         "it cannot be used with sim.moisture_strict_coupling = true");
        }

        int default_buoyancy_formulation = buoyancy_formulation[0];
        read_int_per_level(max_level, "buoyancy_formulation", buoyancy_formulation, default_buoyancy_formulation);

        land_model_type = LandModelScheme::None;
        pp.query_enum_case_insensitive("land_surface_model",land_model_type);

        urban_model_type = BuiltUpType::None;
        pp.query_enum_case_insensitive("urban_model", urban_model_type);
        read_int_per_level(max_level, "urban_lev_active", urban_active_levels, 1);
        for (int lev = 0; lev <= max_level; ++lev) {
            if (urban_active_levels[lev] != 0 && urban_active_levels[lev] != 1) {
                amrex::Error("urban_lev_active should be 0 or 1");
            }
        }

        pp.queryAdd("use_coupled_sea", use_coupled_sea);

        pp.queryAdd("couple_currents", couple_currents);

        read_int_per_level(max_level, "on_land", on_land, 1);
        for (int lev = 0; lev <= max_level; ++lev) {
            if (on_land[lev] == 1) {
                amrex::Print() << "Level " << lev << " is land" << std::endl;
            } else if (on_land[lev] == 0) {
                amrex::Print() << "Level " << lev << " is water" << std::endl;
            } else {
                amrex::Error("on_land should be 0 or 1");
            }
        }

        radiation_type = RadiationKind::None;
        pp.query_enum_case_insensitive("radiation_model", radiation_type);

        if (radiation_type == RadiationKind::CORRELATED_K)
        {
            amrex::Error("CORRELATED_K radiativetransfer needs ATMSIM compiled with arrayFile (USE_NETCDF=TRUE)");
        }

        std::string terrain_type_text = "";
        pp.queryAdd("terrain_mode", terrain_type_text);
        if (terrain_type_text == "Moving") {
            amrex::Error("sim.terrain_mode = Moving is no longer supported; please replace Moving by DeformingMesh");
        } else if (terrain_type_text == "Static") {
            amrex::Error("sim.terrain_mode = Static is no longer supported; please replace Static by StaticConforming");
        } else {
            pp.query_enum_case_insensitive("terrain_mode",terrain_mode);
        }

        pp.queryAdd("terrain_is_flat", terrain_is_flat);

        std::string buildings_repr_type_text = "";
        pp.queryAdd("buildings_repr_type", buildings_repr_type_text);
        if (buildings_repr_type_text == "BodyForcing") {
            buildings_repr_type = BuildingTreatment::BodyForcing;
        }
        read_int_per_level(max_level, "building_immersed_level_mask", building_immersed_level_mask, 1);
        for (int lev = 0; lev <= max_level; ++lev) {
            if (building_immersed_level_mask[lev] != 0 && building_immersed_level_mask[lev] != 1) {
                amrex::Error("building_immersed_level_mask should be 0 or 1");
            }
        }
        buildings_face_factories =
            buildings_repr_type == BuildingTreatment::BodyForcing &&
            terrain_mode == TerrainKind::None;
        buildings_face_factories_set =
            pp.queryAdd("buildings_face_factories", buildings_face_factories) != 0;

        std::string startup_mode_text;

        int found = pp.queryAdd("startup_mode",startup_mode_text);

        if ( (startup_mode_text == "Real") || (startup_mode_text == "real") ) {
            amrex::Error("sim.startup_mode = Real is deprecated; please replace Real by MESOInput");
        } else if ( (startup_mode_text == "Parametric") || (startup_mode_text == "parametric") ) {
            amrex::Error("sim.startup_mode = Parametric is deprecated; please replace Parametric by MESOInput");
        } else if (amrex::toLower(startup_mode_text) == "hindcast") {
            amrex::Print() << "WARNING: sim.startup_mode = HindCast is deprecated; please replace HindCast by RawBinary" << std::endl;
            startup_mode = InitialSource::RawBinary;
            use_file_driven_bcs = false;
        } else {
            pp.query_enum_case_insensitive("startup_mode",startup_mode);
            use_file_driven_bcs = ( (startup_mode == InitialSource::MESOInput) || (startup_mode == InitialSource::PreprocFiles) );
        }

        if ( (startup_mode == InitialSource::MESOInput) || (startup_mode == InitialSource::PreprocFiles) ) {
            if (terrain_mode != TerrainKind::StaticConforming) {
                amrex::Error("Only terrain_mode = StaticConforming are allowed with startup_mode = MESOInput or PreprocFiles");
            }
        }

        if (startup_mode == InitialSource::MoistHydrostatic) {
            if (moist_physics_kind == MoistureScheme::None) {
                amrex::Error("Makes no sense to have moisture_flag base state with no humidity_in model");
            }
        }

        if (startup_mode == InitialSource::MESOInput) {
            if (moist_physics_kind == MoistureScheme::None) {
                amrex::Error("Can't have moist_physics_kind = None with startup_mode = MESOInput");
            }

            std::string lateral_file_text;
            bool has_lateral_file = pp.queryAdd("lateral_bdy_path", lateral_file_text);
            if (!has_lateral_file) use_file_driven_bcs = false;

            bool use_real_bcs_probe = use_file_driven_bcs;
            pp.queryAdd("use_file_driven_bcs", use_real_bcs_probe);
            if (use_file_driven_bcs && !use_real_bcs_probe) {
                use_file_driven_bcs = false;
            }
        }

        if (found == 0 || startup_mode == InitialSource::None) {
            amrex::Print() << "startup_mode must now be set.  The options are " << std::endl;
            amrex::Print() << " Sounding_File, DatasetFile, MESOInput, PreprocFiles, Uniform, " << std::endl;
            amrex::Print() << " HomogeneousDensity, ThetaUniform, MoistHydrostatic, or RawBinary " << std::endl;
            amrex::Error("Please add a string for startup_mode to your inputs file or command line");
        }

        if (startup_mode == InitialSource::Sounding_File) {
            pp.query_enum_case_insensitive("sounding_profile_type",sounding_profile_type);
        }

        if (terrain_mode == TerrainKind::StaticConforming ||
            terrain_mode == TerrainKind::DeformingMesh) {
            grid_kind = MeshType::VaryingSpacing;
        }

        if (terrain_is_flat && terrain_mode != TerrainKind::StaticConforming) {
            amrex::Error("sim.terrain_is_flat requires terrain_mode = StaticConforming");
        }

        if (terrain_mode == TerrainKind::DeformingMesh && max_level > 0) {
            amrex::Error("sim.terrain_mode = DeformingMesh requires amr.max_level = 0");
        }

        if (lagged_microphys_heating && terrain_mode == TerrainKind::DeformingMesh) {
            amrex::Abort("sim.lagged_microphys_heating cannot be used with sim.terrain_mode = DeformingMesh");
        }

        if (terrain_mode == TerrainKind::EB && buildings_repr_type == BuildingTreatment::BodyForcing) {
            amrex::Error("sim.buildings_repr_type = BodyForcing is not supported with sim.terrain_mode = EB");
        }

        if (terrain_mode == TerrainKind::BodyForcing && buildings_repr_type == BuildingTreatment::BodyForcing) {
            amrex::Error("sim.terrain_mode = BodyForcing and sim.buildings_repr_type = BodyForcing "
                         "cannot be used together");
        }

        if ( (moist_physics_kind == MoistureScheme::SAM                ||
              moist_physics_kind == MoistureScheme::BULK_NoIce          ||
              moist_physics_kind == MoistureScheme::BULK_NoPrecip_NoIce   ) &&
             (grid_kind == MeshType::VaryingSpacing) )
        {
            amrex::Abort("SAM is not correct with variable dz -- choose another humidity_in model");
        }

        const bool have_expansion_ratio = pp.contains("grid_expansion_ratio");
        pp.queryAdd("grid_expansion_ratio", grid_expansion_ratio);
        if (grid_expansion_ratio != 0) {
            AMREX_ASSERT_WITH_MESSAGE((grid_expansion_ratio >= one),
                                      "The grid stretching ratio must be greater than 1");
        }
        const bool solve_expansion_ratio = !have_expansion_ratio && pp.contains("initial_dz");
        if (grid_expansion_ratio >= 1 || solve_expansion_ratio) {
            if (terrain_mode == TerrainKind::None) {
                terrain_mode = TerrainKind::StaticConforming;
            }
            if (grid_kind == MeshType::UniformSpacing) {
                grid_kind = MeshType::GradedSpacing;
            }
            pp.get("initial_dz", dz0);
        }

        if (pp.contains("zsurface")) {
            amrex::Abort("sim.zsurface is no longer supported: a stretched vertical grid now starts "
                         "at geometry.prob_lo[2], so set the bottom of the domain there instead");
        }

        int n_terrain_levels = pp.countval("terrain_z_levels");
        if (n_terrain_levels > 0)
        {
            if (terrain_mode == TerrainKind::None) {
                terrain_mode = TerrainKind::StaticConforming;
            }
            if (grid_kind == MeshType::UniformSpacing) {
                grid_kind = MeshType::GradedSpacing;
            }
        }

        pp.queryAdd("use_lagged_rt_delta", use_lagged_rt_delta);

        {
            std::string const error = read_terrain_scheme(pp, terrain_scheme);
            if (!error.empty()) { amrex::Abort(error); }
        }

        pp.queryAdd("mesoinput_zlevels_from_file",mesoinput_zlevels_from_file);

        if (pp.contains("use_meso_height_grid")) {
            amrex::Abort("sim.use_meso_height_grid has been renamed. "
                         "Set sim.terrain_scheme = average instead; it "
                         "carries the same meaning (average the input z-face "
                         "heights onto the nodes rather than reconstructing them).");
        }

        pp.queryAdd("interp_atmos_from_parent", interp_atmos_from_parent);

        if (pp.contains("rebalance_meso_input")) {
            bool rebalance_meso_input = true;
            pp.query("rebalance_meso_input", rebalance_meso_input);
            if (rebalance_meso_input) {
                amrex::Print() << "WARNING: sim.rebalance_meso_input is deprecated and will be ignored; "
                                  "the MESO state is always rebalanced.\n";
            } else {
                amrex::Abort("sim.rebalance_meso_input = false is no longer supported; the MESO state "
                             "is always rebalanced.  Remove sim.rebalance_meso_input from the inputs.");
            }
        }

        pp.queryAdd("apply_gravity", apply_gravity);

        if ( !apply_gravity && ( (startup_mode == InitialSource::MESOInput) || (startup_mode == InitialSource::PreprocFiles) ) ) {
            amrex::Print() << "Setting apply_gravity to true due to startup_mode = MESOInput / PreprocFiles " << std::endl;
            apply_gravity = true;
        }

        gravity = apply_gravity? GRAVITY_ACCEL: zero;

        pp.queryAdd("c_p", c_p);
        rdOverCp = R_d / c_p;


        compressibility_mode.resize(max_level+1);
        for (int i = 0; i <= max_level; ++i) {
            compressibility_mode[i] = CompressionMode::DensityEvolving;
        }
        if (pp.contains("compressibility_mode") && pp.contains("basedensityweighted")) {
            amrex::Abort("Specify only one of sim.compressibility_mode and sim.basedensityweighted "
                         "(sim.basedensityweighted is deprecated)");
        }
        if (pp.contains("basedensityweighted")) {
            amrex::Print() << "WARNING: sim.basedensityweighted is deprecated; use sim.compressibility_mode"
                           << " = DensityEvolving, BaseDensityWeighted or BasePressureWeighted" << std::endl;
            amrex::Vector<int> basedensityweighted;
            read_int_per_level(max_level, "basedensityweighted", basedensityweighted, 0);
            for (int i = 0; i <= max_level; ++i) {
                if (basedensityweighted[i] != 0 && basedensityweighted[i] != 1) {
                    amrex::Abort("sim.basedensityweighted must be 0 or 1");
                }
                compressibility_mode[i] = (basedensityweighted[i] != 0) ? CompressionMode::BaseDensityWeighted
                                                              : CompressionMode::DensityEvolving;
            }
        } else {
            for (int i = 0; i <= max_level; ++i) {
                query_enum_per_level_nocase(
                    pp, "compressibility_mode", compressibility_mode[i], i, max_level);
            }
        }
        const bool density_pinned_given =
            read_int_per_level(max_level, "density_pinned", density_pinned, 0);
        read_int_per_level(max_level, "enforce_initial_divergence_free", enforce_initial_divergence_free, 0);

        bool some_level_anelastic = false;
        bool some_level_compressible  = false;
        for (int i = 0; i <= max_level; ++i) {
            if (compressibility_mode[i] == CompressionMode::BaseDensityWeighted) {
                if (density_pinned_given && density_pinned[i] == 0) {
                    amrex::Print() << "WARNING: sim.density_pinned = 0 is ignored at level " << i
                                   << " because sim.compressibility_mode is BaseDensityWeighted there; the basedensityweighted"
                                   << " equations always hold the density fixed in time." << std::endl;
                }
                enforce_initial_divergence_free[i] = 1;
                density_pinned[i]            = 1;
                buoyancy_formulation[i]            = 3;
                some_level_anelastic               = true;
            } else if (compressibility_mode[i] == CompressionMode::BasePressureWeighted) {
                if (density_pinned_given && density_pinned[i] == 1) {
                    amrex::Print() << "WARNING: sim.density_pinned = 1 is ignored at level " << i
                                   << " because sim.compressibility_mode is BasePressureWeighted there; the"
                                   << " pseudo-incompressible equations evolve the density." << std::endl;
                }
                if (buoyancy_formulation[i] != 1) {
                    amrex::Print() << "WARNING: sim.buoyancy_formulation = " << buoyancy_formulation[i] << " is replaced by 1 at level "
                                   << i << " because sim.compressibility_mode is BasePressureWeighted there; the"
                                   << " pseudo-incompressible buoy_force is -(rho - rho0) g." << std::endl;
                }
                enforce_initial_divergence_free[i] = 1;
                density_pinned[i]            = 0;
                buoyancy_formulation[i]            = 1;
                some_level_anelastic               = true;
            } else {
                some_level_compressible                = true;
            }
        }

        if (some_level_anelastic) {
            immersed_forcing_subcycle  = false;
            immersed_cd_momentum            = amrex::Real(50.0);
            immersed_cd_scalar              = amrex::Real(5.0);
        } else {
            immersed_forcing_subcycle  = true;
            immersed_cd_momentum            = amrex::Real(500.0);
            immersed_cd_scalar              = amrex::Real(50.0);
        }

        stepping_scheme.resize(max_level+1);
        for (int i = 0; i <= max_level; i++) {
            stepping_scheme[i] = (compressibility_mode[i] == CompressionMode::DensityEvolving)
                                 ? IntegratorKind::Split_Implicit : IntegratorKind::MidPoint;
        }

        const bool cycle_type_given = pp.contains("substepping_type");
        const bool anelastic_key_given   = pp.contains("anelastic_type");
        if (pp.contains("stepping_scheme")) {
            if (cycle_type_given || anelastic_key_given) {
                amrex::Abort("Specify sim.stepping_scheme or the deprecated sim.substepping_type / "
                             "sim.anelastic_type, not both");
            }
            for (int i = 0; i <= max_level; i++) {
                query_enum_per_level_nocase(
                    pp, "stepping_scheme", stepping_scheme[i], i, max_level);
            }
        } else {
            if (cycle_type_given) {
                amrex::Print() << "WARNING: sim.substepping_type is deprecated; use sim.stepping_scheme"
                               << " = Split_Implicit or RK3_NoSubcycle" << std::endl;
                for (int i = 0; i <= max_level; i++) {
                    AcousticCycleType sub = AcousticCycleType::Implicit;
                    query_enum_per_level_nocase(pp, "substepping_type", sub, i, max_level);
                    if (compressibility_mode[i] == CompressionMode::DensityEvolving) {
                        stepping_scheme[i] = (sub == AcousticCycleType::None)
                                             ? IntegratorKind::RK3_NoSubcycle
                                             : IntegratorKind::Split_Implicit;
                    }
                }
            }
            if (anelastic_key_given) {
                amrex::Print() << "WARNING: sim.anelastic_type is deprecated; use sim.stepping_scheme"
                               << " = RK2 or MidPoint" << std::endl;
                if (!some_level_anelastic) {
                    amrex::Print() << "Ignoring sim.anelastic_type because every level is DensityEvolving"
                                   << std::endl;
                }
                for (int i = 0; i <= max_level; i++) {
                    AnelasticStepScheme anelastic_step_kind = AnelasticStepScheme::MidPoint;
                    query_enum_per_level_nocase(pp, "anelastic_type", anelastic_step_kind, i, max_level);
                    if (compressibility_mode[i] != CompressionMode::DensityEvolving) {
                        stepping_scheme[i] = (anelastic_step_kind == AnelasticStepScheme::MidPoint)
                                             ? IntegratorKind::MidPoint : IntegratorKind::RK2;
                    }
                }
            }
        }

        for (int i = 0; i <= max_level; i++) {
            const bool fc = (compressibility_mode[i] == CompressionMode::DensityEvolving);
            const bool rk3 = (stepping_scheme[i] == IntegratorKind::Split_Implicit ||
                              stepping_scheme[i] == IntegratorKind::RK3_NoSubcycle);
            if (fc != rk3) {
                amrex::Abort("sim.stepping_scheme at level " + std::to_string(i) + " must be " +
                             (fc ? "Split_Implicit or RK3_NoSubcycle because the level is "
                                   "DensityEvolving"
                                 : "RK2 or MidPoint because the level is not DensityEvolving"));
            }
        }

        if (terrain_mode == TerrainKind::DeformingMesh) {
            for (int i = 0; i <= max_level; i++) {
                if (compressibility_mode[i] != CompressionMode::DensityEvolving) {
                    amrex::Abort("sim.terrain_mode = DeformingMesh requires sim.stepping_scheme = "
                                 "Split_Implicit or RK3_NoSubcycle (a DensityEvolving level) "
                                 "at level " + std::to_string(i));
                }
            }
        }

        pp.queryAdd("cycle_diag", cycle_diag);

        pp.queryAdd("acoustic_offcenter", acoustic_offcenter);
        acoustic_offcenter_input = acoustic_offcenter;

        pp.queryAdd("damp_coef", damp_coef);
        if (!(damp_coef >= amrex::Real(0.0) && damp_coef <= amrex::Real(1.0))) {
            amrex::Abort("sim.damp_coef must lie in [0, 1]; got " + std::to_string(damp_coef));
        }

        pp.query("face_sync_int", face_sync_int);

        auto_raise_offcenter = !pp.contains("use_variable_offcenter");
        pp.queryAdd("use_variable_offcenter", use_variable_offcenter);

        pp.queryAdd("acoustic_offcenter_margin", acoustic_offcenter_margin);
        if (!(acoustic_offcenter_margin >= amrex::Real(0.8) && acoustic_offcenter_margin <= amrex::Real(1.0))) {
            amrex::Abort("sim.acoustic_offcenter_margin must lie in [0.8, 1]; got " + std::to_string(acoustic_offcenter_margin));
        }

        int legacy_key_count = pp.countval("inner_stepping_off");
        if (legacy_key_count > 0) {
            amrex::Error("The inner_stepping_off flag is deprecated -- set sim.stepping_scheme instead");
        }

        legacy_key_count = pp.countval("beta_s_min");
        if (legacy_key_count > 0) {
            amrex::Error("The beta_s_min flag is deprecated -- remove it from the inputs file");
        }
        legacy_key_count = pp.countval("beta_s_max");
        if (legacy_key_count > 0) {
            amrex::Error("The beta_s_max flag is deprecated -- remove it from the inputs file");
        }

        pp.queryAdd("corr_passes", corr_passes);
        pp.queryAdd("wall_distance_method", wall_distance_method);
        if (wall_distance_method != "poisson" && wall_distance_method != "terrain_height") {
            amrex::Error("sim.wall_distance_method must be poisson or terrain_height");
        }
        pp.queryAdd("elliptic_abs_tol", elliptic_abs_tol);
        pp.queryAdd("pressure_drift_factor", pressure_drift_factor);
        if (pressure_drift_factor < zero) {
            amrex::Abort("sim.pressure_drift_factor must be non-negative");
        }
        pp.queryAdd("elliptic_rel_tol", elliptic_rel_tol);
        pp.query_enum_case_insensitive("terrain_elliptic_method", terrain_elliptic_method);
        if (pp.contains("terrain_elliptic_method") &&
            (grid_kind != MeshType::VaryingSpacing || terrain_mode == TerrainKind::EB)) {
            amrex::Print() << "WARNING: sim.terrain_elliptic_method is ignored: it applies only to the "
                           << "projection on a terrain-fitted mesh (sim.terrain_mode = StaticConforming "
                           << "or DeformingMesh)" << std::endl;
        }
#ifdef AMREX_USE_FLOAT
        elliptic_abs_tol = amrex::max(elliptic_abs_tol,amrex::Real(1e-6));
        elliptic_rel_tol = amrex::max(elliptic_rel_tol,amrex::Real(1e-6));
#endif
        pp.queryAdd("force_stage1_single_cycle", force_stage1_single_cycle);

        pp.queryAdd("apply_coriolis", apply_coriolis);
        if (startup_mode == InitialSource::RawBinary) { coriolis_var_on = true; }
        pp.queryAdd("coriolis_var_on", coriolis_var_on);

        pp.queryAdd("quad_stream_radiation", quad_stream_radiation);

        pp.queryAdd("immersed_forcing_subcycle", immersed_forcing_subcycle);
        pp.queryAdd("canopy_subcycle", canopy_subcycle);

        pp.query("canopy_biophysics",       canopy_biophysics);
        pp.query("canopy_biophysics_heat",  canopy_biophysics_heat);
        pp.query("canopy_leaf_theta_fixed", canopy_leaf_theta_fixed);

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !canopy_biophysics_heat || canopy_biophysics,
            "canopy_biophysics_heat requires canopy_biophysics = true");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !(canopy_biophysics && canopy_biophysics_heat) ||
                canopy_leaf_theta_fixed > zero,
            "canopy_biophysics_heat requires a positive canopy_leaf_theta_fixed");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            canopy_leaf_theta_fixed <= zero || canopy_biophysics_heat,
            "canopy_leaf_theta_fixed requires canopy_biophysics_heat = true");

        canopyMixing.load_settings(pp);

        pp.queryAdd("immersed_cd_momentum", immersed_cd_momentum);
        pp.queryAdd("immersed_momentum_ramp_delay", immersed_momentum_ramp_delay);
        pp.queryAdd("immersed_momentum_ramp_duration", immersed_momentum_ramp_duration);
        if (immersed_momentum_ramp_delay < zero || immersed_momentum_ramp_duration < zero) {
            amrex::Abort("sim.immersed_momentum_ramp_delay and sim.immersed_momentum_ramp_duration must be nonnegative");
        }
        pp.queryAdd("immersed_cd_scalar", immersed_cd_scalar);
        pp.queryAdd("immersed_implicit_drag", immersed_implicit_drag);
        pp.queryAdd("immersed_z0", immersed_z0);
        pp.queryAdd("immersed_surf_temp_flux", immersed_surf_temp_flux);
        pp.queryAdd("immersed_init_surf_temp", immersed_init_surf_temp);

        pp.queryAdd("immersed_surf_heating_rate", immersed_surf_heating_rate);

        immersed_surf_heating_rate /= amrex::Real(3600.0);

        pp.queryAdd("if_Olen", immersed_mo_len_in);
        pp.queryAdd("immersed_surf_moist_flux", immersed_surf_moist_flux);
        pp.queryAdd("immersed_surf_moist", immersed_surf_moist);
        pp.queryAdd("immersed_use_most",immersed_use_most);
        pp.queryAdd("immersed_snap_partial_cells",immersed_snap_partial_cells);
        if (immersed_snap_partial_cells && !immersed_implicit_drag) {
            amrex::Print() << "sim.immersed_snap_partial_cells: using the point-implicit drag (sim.immersed_implicit_drag = true)\n";
            immersed_implicit_drag = true;
        }
        pp.queryAdd("immersed_stability_correction",immersed_stability_correction);

        std::string immersed_wall_form_in = "legacy";
        pp.queryAdd("if_wall_form", immersed_wall_form_in);
        if (immersed_wall_form_in == "fractional_wall_stress") {
            immersed_fraction_stress = true;
        } else if (immersed_wall_form_in != "legacy") {
            amrex::Abort("sim.if_wall_form must be legacy or fractional_wall_stress, not " + immersed_wall_form_in);
        }
        std::string immersed_wall_face_spacing_in = "log";
        pp.queryAdd("immersed_wall_face_spacing", immersed_wall_face_spacing_in);
        if (immersed_wall_face_spacing_in != "log" && !immersed_fraction_stress) {
            amrex::Abort("sim.immersed_wall_face_spacing belongs to sim.if_wall_form = fractional_wall_stress");
        }
        if      (immersed_wall_face_spacing_in == "grid")     { immersed_wall_face_spacing = 0; }
        else if (immersed_wall_face_spacing_in == "physical") { immersed_wall_face_spacing = 1; }
        else if (immersed_wall_face_spacing_in == "log")      { immersed_wall_face_spacing = 2; }
        else { amrex::Abort("sim.immersed_wall_face_spacing must be log, physical or grid"); }
        pp.queryAdd("immersed_wall_tke", immersed_wall_tke);
        pp.queryAdd("immersed_wall_tke_time_factor", immersed_wall_tke_time_factor);
        if ((immersed_wall_tke || immersed_wall_tke_time_factor != one) && !immersed_fraction_stress) {
            amrex::Abort("sim.immersed_wall_tke = true and sim.immersed_wall_tke_time_factor != 1 belong to sim.if_wall_form = fractional_wall_stress");
        }
        if (!(immersed_wall_tke_time_factor >= one)) {
            amrex::Abort("sim.immersed_wall_tke_time_factor must be >= 1 (steps over which the wall TKE is relaxed)");
        }
        immersed_flat_wall_dissipation = immersed_fraction_stress;
        pp.query("immersed_flat_wall_dissipation", immersed_flat_wall_dissipation);
        if (immersed_flat_wall_dissipation && !immersed_fraction_stress) {
            amrex::Abort("sim.immersed_flat_wall_dissipation = true belongs to sim.if_wall_form = fractional_wall_stress");
        }
        if (immersed_fraction_stress) {
            if (terrain_mode != TerrainKind::BodyForcing) {
                amrex::Abort("sim.if_wall_form = fractional_wall_stress needs sim.terrain_mode = BodyForcing");
            }
            if (buildings_repr_type == BuildingTreatment::BodyForcing) {
                amrex::Abort("sim.if_wall_form = fractional_wall_stress is not available with sim.buildings_repr_type = BodyForcing");
            }
            if (!immersed_use_most) {
                amrex::Abort("sim.if_wall_form = fractional_wall_stress is a wall law: it needs sim.immersed_use_most = true");
            }
            if (grid_kind != MeshType::UniformSpacing) {
                amrex::Abort("sim.if_wall_form = fractional_wall_stress needs a constant-dz mesh");
            }
            if (immersed_forcing_subcycle) {
                amrex::Abort("sim.if_wall_form = fractional_wall_stress runs only where sim.compressibility_mode is not DensityEvolving on "
                             "every level; it does not support sim.immersed_forcing_subcycle = true");
            }
            for (int lev = 0; lev <= max_level; ++lev) {
                if (compressibility_mode[lev] == CompressionMode::DensityEvolving) {
                    amrex::Abort("sim.if_wall_form = fractional_wall_stress needs sim.compressibility_mode not DensityEvolving on every level (level " +
                                 std::to_string(lev) + " is compressible)");
                }
            }
            if (immersed_surf_heating_rate != zero && !(immersed_init_surf_temp > zero)) {
                amrex::Abort("sim.immersed_surf_heating_rate needs sim.immersed_init_surf_temp");
            }
            if (immersed_stability_correction) {
                amrex::Abort("sim.if_wall_form = fractional_wall_stress always applies the stability functions; "
                             "sim.immersed_stability_correction is for the legacy wall law");
            }
        }
        {
            const bool moist_flux_given = (immersed_surf_moist_flux != zero);
            const bool moist_surf_given = (immersed_surf_moist >= zero);
            if (moist_flux_given || moist_surf_given) {
                if (!immersed_fraction_stress) {
                    amrex::Abort("sim.immersed_surf_moist_flux and sim.immersed_surf_moist belong to sim.if_wall_form = fractional_wall_stress");
                }
                if (moist_flux_given && moist_surf_given) {
                    amrex::Abort("sim.immersed_surf_moist_flux and sim.immersed_surf_moist: give one surface humidity_in condition, not both");
                }
                if (humid_indices.qv == MoistureSlots::absent) {
                    amrex::Abort("sim.immersed_surf_moist_flux / sim.immersed_surf_moist need a humidity_in model that carries water vap_transfer "
                                 "(sim.humidity_treatment)");
                }
                if (!(std::abs(immersed_surf_moist_flux) <= amrex::Real(0.01))) {
                    amrex::Abort("sim.immersed_surf_moist_flux must be in [-0.01, 0.01] kg/kg m/s (a kinematic surface humidity_in flux; "
                                 "0.0001 is a strong evap_total)");
                }
                if (moist_surf_given && !(immersed_surf_moist <= amrex::Real(0.1))) {
                    amrex::Abort("sim.immersed_surf_moist must be in [0, 0.1] kg/kg (a surface water vap_transfer mixing ratio)");
                }
            }
        }
        if (immersed_use_most && (immersed_stability_correction || immersed_fraction_stress)) {
            similarity_funcs = read_stability_funcs(pp, "Immersed wall law");
        }
        pp.queryAdd("immersed_ws_floor",immersed_ws_floor);
        pp.queryAdd("immersed_damp_alpha",immersed_damp_alpha);
        pp.queryAdd("immersed_stability_wind_floor",immersed_stability_wind_floor);
        pp.queryAdd("immersed_psi_cap_factor",immersed_psi_cap_factor);
        if (!(immersed_stability_wind_floor >= zero)) {
            amrex::Abort("sim.immersed_stability_wind_floor must be >= 0 [m/s] (0 leaves the wind as it is)");
        }
        if (!(immersed_psi_cap_factor > zero && immersed_psi_cap_factor <= one)) {
            amrex::Abort("sim.immersed_psi_cap_factor must be in (0, 1] (1 caps psi at ln(z/z0))");
        }
        pp.queryAdd("immersed_average_down", immersed_average_down);
        if (immersed_average_down != "plain" && immersed_average_down != "fluid_mass") {
            amrex::Abort("sim.immersed_average_down must be plain or fluid_mass");
        }
        if (immersed_average_down == "fluid_mass" &&
            terrain_mode != TerrainKind::BodyForcing && buildings_repr_type != BuildingTreatment::BodyForcing)
        {
            amrex::Abort("sim.immersed_average_down = fluid_mass needs sim.terrain_mode = BodyForcing "
                         "or sim.buildings_repr_type = BodyForcing");
        }
        pp.queryAdd("immersed_coarse_fine_warn", immersed_coarse_fine_warn);
        if (!(immersed_coarse_fine_warn >= zero && immersed_coarse_fine_warn <= one)) {
            amrex::Abort("sim.immersed_coarse_fine_warn must be in [0, 1] (a spread of solid fractions; 0 turns it off)");
        }

        pp.queryAdd("immersed_building_edge_cells", immersed_building_edge_cells);
        if (immersed_building_edge_cells < 0) {
            amrex::Abort("sim.immersed_building_edge_cells must be nonnegative (0 disables the buffer)");
        }

        if (pp.contains("momentum_flux_correction")) {
            bool momentum_flux_correction = false;
            pp.query("momentum_flux_correction", momentum_flux_correction);
            if (momentum_flux_correction) {
                amrex::Abort("sim.momentum_flux_correction has been removed: under two-way coupling, on fully "
                             "compressible levels of a flat mesh the fine level advances the momentum "
                             "on its x- and y- coarse/fine faces itself, and rho and (rho pottemp) are refluxed");
            }
            amrex::Warning("sim.momentum_flux_correction has been removed and is ignored");
        }

        pp.queryAdd("coarse_loglaw_fill", coarse_loglaw_fill);
        const bool z0_provided = pp.query("coarse_loglaw_roughness", coarse_loglaw_roughness);
        if (z0_provided && !coarse_loglaw_fill) {
            amrex::Abort("sim.coarse_loglaw_roughness belongs to sim.coarse_loglaw_fill = true");
        }
        if (coarse_loglaw_fill) {
            if (grid_kind != MeshType::UniformSpacing) {
                amrex::Abort("sim.coarse_loglaw_fill needs a constant-dz mesh");
            }
            if (terrain_mode == TerrainKind::EB) {
                amrex::Abort("sim.coarse_loglaw_fill is not implemented for sim.terrain_mode = EB "
                             "(its wall is not the bottom of the domain)");
            }
            if (!z0_provided) {
                if (terrain_mode == TerrainKind::BodyForcing || buildings_repr_type == BuildingTreatment::BodyForcing) {
                    coarse_loglaw_roughness = immersed_z0;
                } else {
                    coarse_loglaw_roughness = amrex::Real(0.1);
                    pp.query("most.z0", coarse_loglaw_roughness);
                    pp.query("zlo.most.z0", coarse_loglaw_roughness);
                }
            }
            if (!(coarse_loglaw_roughness > zero)) {
                amrex::Abort("sim.coarse_loglaw_roughness must be > 0 [m] (the rough_len length of the log-law coarse/fine fill)");
            }
        }
        if ((terrain_mode == TerrainKind::BodyForcing || buildings_repr_type == BuildingTreatment::BodyForcing) &&
            (immersed_use_most || immersed_surf_temp_flux != amrex::Real(1e-8) || immersed_mo_len_in != amrex::Real(1e-8)) &&
            (immersed_psi_cap_factor < one || immersed_stability_wind_floor > zero))
        {
            amrex::Print() << "Immersed wall law: sim.immersed_psi_cap_factor = " << immersed_psi_cap_factor
                           << ", sim.immersed_stability_wind_floor = " << immersed_stability_wind_floor
                           << " m/s (MESO-style bounds; the defaults 1 and 0 turn them off)\n";
        }

        if ((immersed_init_surf_temp > zero        && immersed_surf_temp_flux != amrex::Real(1e-8)) ||
            (immersed_init_surf_temp > zero        && immersed_mo_len_in        != amrex::Real(1e-8)) ||
            (immersed_mo_len_in != amrex::Real(1e-8) && immersed_surf_temp_flux != amrex::Real(1e-8)))
        {
            amrex::Error("Can only specify one of base_surf_temp, boundary_temp_flux, or MoLen");
        }
        if (immersed_mo_len_in == zero &&
            (terrain_mode == TerrainKind::BodyForcing || buildings_repr_type == BuildingTreatment::BodyForcing)) {
            amrex::Abort("sim.if_Olen = 0 is not an Obukhov length: give a nonzero length [m] (a large |L| is near neutral)");
        }

        if (terrain_mode == TerrainKind::BodyForcing || buildings_repr_type == BuildingTreatment::BodyForcing) {
            amrex::ParmParse eb2_pp("eb2");
            eb2_pp.queryAdd("small_volfrac", immersed_small_volfrac);
            if (!(immersed_small_volfrac >= zero && immersed_small_volfrac < one)) {
                amrex::Abort("eb2.small_volfrac must be in [0, 1) with immersed_somewhere forcing");
            }
        }

        pp.queryAdd("immersed_implicit_projection", immersed_implicit_projection);
        if (immersed_implicit_projection && buildings_repr_type == BuildingTreatment::BodyForcing &&
            (immersed_momentum_ramp_delay > zero || immersed_momentum_ramp_duration > zero)) {
            amrex::Abort("Building momentum ramp is not supported with sim.immersed_implicit_projection");
        }
        if (immersed_implicit_projection) {
            const bool immersed_terrain   = (terrain_mode   == TerrainKind::BodyForcing);
            const bool if_obstacle_forcing = (buildings_repr_type == BuildingTreatment::BodyForcing);
            if (!immersed_terrain && !if_obstacle_forcing) {
                amrex::Abort("sim.immersed_implicit_projection needs sim.terrain_mode = BodyForcing or "
                             "sim.buildings_repr_type = BodyForcing");
            }
            if (grid_kind == MeshType::VaryingSpacing) {
                amrex::Abort("sim.immersed_implicit_projection needs a mesh without terrain-fitted coordinates "
                             "(constant or stretched dz)");
            }
            bool some_level_projects = false;
            for (int lev = 0; lev <= max_level; ++lev) {
                if (compressibility_mode[lev] != CompressionMode::DensityEvolving) {
                    some_level_projects = true;
                }
            }
            if (!some_level_projects) {
                amrex::Abort("sim.immersed_implicit_projection needs sim.compressibility_mode not DensityEvolving on at least one level");
            }
        }

        pp.queryAdd("rotate_surface_flux",rotate_surface_flux);
        if (rotate_surface_flux) {
            AMREX_ASSERT_WITH_MESSAGE(terrain_mode != TerrainKind::None,"SIMILARITY stress rotations are only valid with terrain!");
        }

        boundary_layer_forcing = BoundaryLayerForcing::None;
        pp.query_enum_case_insensitive("boundary_layer_forcing",boundary_layer_forcing);
        pp.queryAdd("fixed_massflux_u", fixed_massflux_u);
        pp.queryAdd("fixed_massflux_v", fixed_massflux_v);
        pp.queryAdd("fixed_massflux_relax_time", fixed_massflux_relax_time);
        if (!(fixed_massflux_relax_time > amrex::Real(0))) {
            amrex::Abort("sim.fixed_massflux_relax_time must be > 0 (got " +
                         std::to_string(fixed_massflux_relax_time) + ")");
        }
        pp.queryAdd("fixed_massflux_layer_bottom", fixed_massflux_layer_bottom);
        pp.queryAdd("fixed_massflux_layer_top", fixed_massflux_layer_top);

        perturb_auto = (startup_mode == InitialSource::MESOInput || startup_mode == InitialSource::PreprocFiles);
        pp.queryAdd("perturb_auto", perturb_auto);
        pp.queryAdd("perturb_auto_period", perturb_auto_period);
        pp.queryAdd("perturb_auto_pbl_fraction", perturb_auto_pbl_fraction);
        if (perturb_auto &&
            (!(perturb_auto_period > zero) || !std::isfinite(perturb_auto_period) ||
             !(perturb_auto_pbl_fraction > zero && perturb_auto_pbl_fraction <= one))) {
            amrex::Abort("Automatic perturbations require perturb_auto_period > 0 and "
                         "0 < perturb_auto_pbl_fraction <= 1");
        }
        disturb_type.resize(max_level+1);
        for (int lev = 0; lev <= max_level; ++lev) {
            disturb_type[lev] = InjectionMode::None;
            query_enum_per_level_nocase(
                pp, "perturbation_type", disturb_type[lev], lev, max_level);
        }

        amrex::Vector<amrex::Real> boundary_layer_pressure_grad_in = {zero, zero, zero};
        pp.queryarr("boundary_layer_pressure_grad",boundary_layer_pressure_grad_in);
        for(int i = 0; i < AMREX_SPACEDIM; ++i) boundary_layer_pressure_grad[i] = boundary_layer_pressure_grad_in[i];

        amrex::Vector<amrex::Real> boundary_layer_geo_force_in = {zero, zero, zero};
        if(pp.queryarr("boundary_layer_geo_force",boundary_layer_geo_force_in)) {
            amrex::Print() << "Specified boundary_layer_geo_force: (";
            for (int i = 0; i < AMREX_SPACEDIM; ++i) {
                boundary_layer_geo_force[i] = boundary_layer_geo_force_in[i];
                amrex::Print() << boundary_layer_geo_force[i] << " ";
            }
            amrex::Print() << ")" << std::endl;
        }

        if (apply_coriolis)
        {
            setup_constant_latitude_coriolis(input_namespace);
        }

        pp.queryAdd("add_custom_rhotheta_forcing", user_rhotheta_forcing);
        pp.queryAdd("user_rhotheta_forcing_post_step", user_rhotheta_forcing_post_step);
        pp.queryAdd("add_custom_moisture_forcing", user_moisture_forcing);
        pp.queryAdd("add_custom_scalar_forcing", user_scalar_forcing);
        pp.queryAdd("add_custom_momentum_forcing", user_momentum_forcing);
        pp.queryAdd("add_custom_w_subsidence", user_w_subsidence);
        pp.queryAdd("add_do_theta_advection", run_theta_advection);
        pp.queryAdd("add_do_mom_advection", run_momentum_advection);
        pp.queryAdd("add_custom_geostrophic_profile", user_geo_profile);
        pp.queryAdd("custom_forcing_uses_primitive_vars", forcing_on_primitive_vars);
        pp.queryAdd("spatial_rhotheta_source", spatial_rhotheta_source);
        pp.queryAdd("spatial_moisture_source", spatial_moisture_source);

        pp.queryAdd("relax_from_input_sounding", relax_from_input_sounding);

        pp.queryAdd("relax_from_observations", relax_from_observations);
        if (relax_from_observations && terrain_mode == TerrainKind::EB) {
            amrex::Abort("sim.relax_from_observations does not support sim.terrain_mode = EB; "
                         "use a terrain-fitted mesh or immersed_somewhere forcing");
        }

        int relax_u_z1_set = pp.queryAdd("relax_u_z1", relax_u_z1);
        int relax_u_z2_set = pp.queryAdd("relax_u_z2", relax_u_z2);
        pp.queryAdd("relax_t_z1", relax_t_z1);
        pp.queryAdd("relax_t_z2", relax_t_z2);
        pp.queryAdd("relax_q_z1", relax_q_z1);
        pp.queryAdd("relax_q_z2", relax_q_z2);

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(relax_u_z1 <= relax_u_z2,
            "relax_u_z1 must be less than or equal to relax_u_z2");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(relax_t_z1 <= relax_t_z2,
            "relax_t_z1 must be less than or equal to relax_t_z2");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(relax_q_z1 <= relax_q_z2,
            "relax_q_z1 must be less than or equal to relax_q_z2");

        pp.queryAdd("relax_u", relax_u);
        pp.queryAdd("relax_t", relax_t);
        pp.queryAdd("relax_q", relax_q);

        pp.queryAdd("synoptic_forcing", synoptic_forcing);

        if (relax_from_input_sounding && synoptic_forcing) {
            if (!relax_u) {
                amrex::Print() << "WARNING: sim.relax_u = false has no effect when sim.synoptic_forcing "
                                  "= true; momentum nudging is then controlled solely by synoptic_forcing.\n";
            }
            if (relax_u_z1_set || relax_u_z2_set) {
                amrex::Print() << "WARNING: sim.relax_u_z1/sim.relax_u_z2 are ignored when "
                                  "sim.synoptic_forcing = true; momentum nudging is then applied "
                                  "at all heights.\n";
            }
        }

        have_balanced_wind_profile = (!boundary_layer_geo_wind_table.empty() || user_geo_profile);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(!boundary_layer_geo_wind_table.empty() && user_geo_profile),
            "Should not have both boundary_layer_geo_wind_table and user_geo_profile set.");

        pp.queryAdd("Ave_Plane", average_plane_axis);

        pp.queryAdd("numeric_mixing_coeff",numeric_mixing_coeff);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(numeric_mixing_coeff == zero,
            "sim.numeric_mixing_coeff must be 0: the 6th-order numerical diffusion is currently "
            "deactivated. Remove sim.numeric_mixing_coeff or set it to 0.");
        use_numeric_mixing = false;

            advectionSettings.load_settings(input_namespace);
           diffusionSettings.load_settings(input_namespace);
        dampingSettings.load_settings(input_namespace);
         absorbSettings.load_settings(input_namespace);

        if (immersed_implicit_projection && advectionSettings.has_no_flux_faces) {
            amrex::Abort("sim.immersed_implicit_projection is not supported with thin immersed_somewhere bodies "
                         "(sim.zero_xflux_faces, sim.zero_yflux_faces, sim.zero_zflux_faces): "
                         "set sim.immersed_implicit_projection = false or remove the thin bodies");
        }

        if (advectionSettings.has_no_flux_faces) {
            for (int lev = 0; lev <= max_level; ++lev) {
                if (compressibility_mode[lev] == CompressionMode::BasePressureWeighted) {
                    amrex::Abort("Thin immersed_somewhere bodies (sim.zero_xflux_faces, sim.zero_yflux_faces, "
                                 "sim.zero_zflux_faces) are not supported with "
                                 "sim.compressibility_mode = BasePressureWeighted (level " +
                                 std::to_string(lev) + ")");
                }
            }
        }

        bool projection_on_some_level = false;
        if (terrain_mode == TerrainKind::EB) {
            auto eb_scheme_allowed = [] (AdvectionMethod t) {
                return (t == AdvectionMethod::Symmetric_2nd || t == AdvectionMethod::Upwind_Order3 ||
                        t == AdvectionMethod::Central_Order4 || t == AdvectionMethod::Upwind_Quintic ||
                        t == AdvectionMethod::Symmetric_6th);
            };
            auto validate_eb_advection = [&] (const std::string& name, AdvectionMethod t) {
                if (!eb_scheme_allowed(t)) {
                    amrex::Abort("sim." + name + " = " + advectionSettings.scheme_code_to_name(t) +
                                 " is not supported with sim.terrain_mode = EB; use Symmetric_2nd, "
                                 "Upwind_Order3, Central_Order4, Upwind_Quintic or Symmetric_6th");
                }
            };
            validate_eb_advection("dynamics_horizontal_scheme",  advectionSettings.dynamics_horizontal_scheme);
            validate_eb_advection("dynamics_vertical_scheme",   advectionSettings.dynamics_vertical_scheme);
            validate_eb_advection("dry_scalar_horizontal_scheme", advectionSettings.dry_scalar_horizontal_scheme);
            validate_eb_advection("dry_scalar_vertical_scheme",  advectionSettings.dry_scalar_vertical_scheme);
            if (moist_physics_kind != MoistureScheme::None) {
                validate_eb_advection("moist_scalar_horizontal_scheme", advectionSettings.moist_scalar_horizontal_scheme);
                validate_eb_advection("moist_scalar_vertical_scheme",  advectionSettings.moist_scalar_vertical_scheme);
            }

            for (int lev = 0; lev <= max_level; ++lev) {
                projection_on_some_level |= (compressibility_mode[lev] != CompressionMode::DensityEvolving);
            }
        }
        ebSettings.load_settings(input_namespace, projection_on_some_level);

        if (dampingSettings.damping_method == DampingMethod::OuterImplicit) {
            for (int lev = 0; lev <= max_level; ++lev) {
                if (level_has_subcycles(lev)) {
                    amrex::Abort("sim.damping_method = OuterImplicit needs a level without acoustic"
                                 " substeps (basedensityweighted, pseudo-incompressible or RK3_NoSubcycle); level " +
                                 std::to_string(lev) + " takes them: use AcousticImplicit");
                }
            }
        }

        for (int lev = 0; lev <= max_level; ++lev) {
            if (level_has_subcycles(lev)) { continue; }
            if (dampingSettings.damping_method == DampingMethod::AcousticExplicit ||
                dampingSettings.damping_method == DampingMethod::AcousticImplicit) {
                amrex::Print() << "Level " << lev << " takes no acoustic substeps: RelaxComp damping is"
                               << " applied on the slow step there" << std::endl;
            }
            if (canopy_subcycle) {
                amrex::Print() << "Level " << lev << " takes no acoustic substeps: sim.canopy_subcycle is"
                               << " ignored there and canopy_params drag is applied on the slow step" << std::endl;
            }
            if (immersed_forcing_subcycle && pp.contains("immersed_forcing_subcycle")) {
                amrex::Print() << "Level " << lev << " takes no acoustic substeps: sim.immersed_forcing_subcycle"
                               << " is ignored there and immersed_somewhere forcing is applied on the slow step" << std::endl;
            }
        }

        turbSettings.resize(max_level+1);
        for (int lev = 0; lev <= max_level; lev++) {
            turbSettings[lev].load_settings(lev,max_level,input_namespace);
            if (turbSettings[lev].rans_buoyancy_with_moisture &&
                humid_indices.qv == MoistureSlots::absent) {
                amrex::Abort("sim.rans_buoyancy_with_moisture needs a humidity_in model that carries water vap_transfer "
                             "(sim.humidity_treatment; level " + std::to_string(lev) + ")");
            }
            if (turbSettings[lev].rans_shear_scheme == ReynoldsShearStencil::log_profile) {
                if (terrain_mode == TerrainKind::EB || terrain_mode == TerrainKind::BodyForcing ||
                    buildings_repr_type == BuildingTreatment::BodyForcing) {
                    amrex::Abort("sim.rans_shear_scheme = log_profile is not available with sim.terrain_mode = EB or "
                                 "BodyForcing or sim.buildings_repr_type = BodyForcing");
                }
                if (terrain_mode == TerrainKind::DeformingMesh) {
                    amrex::Abort("sim.rans_shear_scheme = log_profile is not available with sim.terrain_mode = "
                                 "DeformingMesh");
                }
                if (advectionSettings.has_no_flux_faces) {
                    amrex::Abort("sim.rans_shear_scheme = log_profile is not available with thin immersed_somewhere bodies "
                                 "(sim.zero_xflux_faces, sim.zero_yflux_faces, sim.zero_zflux_faces)");
                }
            }
        }

        if (perturb_auto) {
            for (int lev = 0; lev <= max_level; ++lev) {
                const auto& tc = turbSettings[lev];
                if (lev == 0 || tc.large_eddy_model == SubgridType::None || tc.planar_smag ||
                    tc.pbl_scheme != LayerScheme::None) {
                    disturb_type[lev] = InjectionMode::None;
                }
            }
        }

        bool strain2d_requested = false;
        bool strain2d_somewhere = false;
        for (int lev = 0; lev <= max_level; lev++) {
            strain2d_requested = strain2d_requested || turbSettings[lev].planar_smag_limits_requested;
            strain2d_somewhere = strain2d_somewhere || turbSettings[lev].planar_smag;
        }
        if (strain2d_requested && !strain2d_somewhere) {
            amrex::Error("sim.planar_smag_slope_limiter and sim.planar_smag_kh_cap apply only to "
                         "sim.large_eddy_model = PlanarSmagorinsky, which no level uses");
        }
        for (int lev = 0; lev <= max_level; lev++) {
            const bool fitted = (terrain_mode == TerrainKind::StaticConforming ||
                                 terrain_mode == TerrainKind::DeformingMesh);
            if (turbSettings[lev].planar_smag_slope_limiter && !fitted) {
                amrex::Error("sim.planar_smag_slope_limiter requires sim.terrain_mode = StaticConforming "
                             "or DeformingMesh");
            }
            if (turbSettings[lev].planar_smag_kh_cap > zero && terrain_mode == TerrainKind::EB) {
                amrex::Error("sim.planar_smag_kh_cap is not supported with sim.terrain_mode = EB");
            }
        }

        radiationSettings.load_settings(radiation_type == RadiationKind::BiStream,
                              radiation_type == RadiationKind::CORRELATED_K, input_namespace);
        if ((radiationSettings.ebal_soil_type_from_file || radiationSettings.ebal_vegetation_type_from_file) &&
            (land_model_type != LandModelScheme::None || urban_model_type != BuiltUpType::None)) {
            amrex::Abort(std::string("sim.radiativetransfer.seb_") +
                         (radiationSettings.ebal_soil_type_from_file ? "soil" : "veg_type_map") +
                         "_type_from_file = true cannot be used with a land-surface, urban_module "
                         "or surface model: it owns the surface, and the two-stream balance "
                         "does not supply the surface's humidity_in");
        }
        if (radiation_type == RadiationKind::CORRELATED_K) {
            shortwaveSolarSettings.read(input_namespace);
        }
        if (radiation_type == RadiationKind::CORRELATED_K) {
            topoShadeSettings.read(input_namespace, shortwaveSolarSettings.pinned_mu,
                shortwaveSolarSettings.geo_latitude, shortwaveSolarSettings.geo_longitude,
                shortwaveSolarSettings.radiation_period);
        } else {
            topoShadeSettings.read(input_namespace, radiationSettings.fixed_zenith_cosine,
                radiationSettings.radiation_ref_latitude, radiationSettings.radiation_ref_longitude, 1);
        }
        if (topoShadeSettings.active()) {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                (!topoShadeSettings.terrain_shading_enabled && !topoShadeSettings.slope_correction) ||
                terrain_mode == TerrainKind::StaticConforming,
                "Terrain shading and slope radiativetransfer require sim.terrain_mode = StaticConforming");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!topoShadeSettings.building_shading_enabled ||
                buildings_repr_type == BuildingTreatment::BodyForcing,
                "sim.building_shading_enabled requires sim.buildings_repr_type = BodyForcing");
            if (topoShadeSettings.building_shading_enabled) {
                amrex::ParmParse eb2_pp("eb2");
                std::string geometry = "terrain";
                eb2_pp.query("geometry", geometry);
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(geometry == "terrain",
                    "sim.building_shading_enabled requires height-map building_mask (eb2.geometry = terrain)");
            }
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(radiation_type == RadiationKind::CORRELATED_K ||
                radiation_type == RadiationKind::BiStream,
                "Terrain and immersed_somewhere-building shading require sim.radiation_model = CORRELATED_K or BiStream");
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(radiation_type != RadiationKind::BiStream || rad_feeds_landmodel(),
                "BiStream terrain, building, and slope shading require "
                "sim.land_surface_model = SLM or MULTIPHYS");
        }

        if (land_model_type == LandModelScheme::MULTIPHYS && !rad_feeds_landmodel()) {
            amrex::Print() << "WARNING: sim.land_surface_model = MULTIPHYS with sim.radiation_model = "
                           << amrex::getEnumNameString(radiation_type)
                           << ": only CORRELATED_K and BiStream supply the downwelling sw_flux, "
                              "downwelling thermal_ir_flux and solar zenith_angle angle LSM-MP needs. LSM-MP "
                              "will run with no radiative forcing (zero SWDOWN, GLW and COSZEN).\n";
        }

        vert_implicit_factor.resize(max_level+1);
        for (int lev = 0; lev <= max_level; lev++) {
            vert_implicit_factor[lev].resize(3);
            vert_implicit_factor[lev][0] = one;
            vert_implicit_factor[lev][1] = one;
            vert_implicit_factor[lev][2] = zero;
        }

        for (int lev = 0; lev <= max_level; lev++) {
            if (!turbSettings[lev].pbl_ysu_use_consistent_inertial) { continue; }
            if (apply_coriolis) {
                turbSettings[lev].pbl_ysu_inertial_freq = coriolis_freq * sin_lat_fcor;
                if (lev == 0) {
                    amrex::Print() << "YSU PBL using ATMSIM coriolis frequency: " << turbSettings[lev].pbl_ysu_inertial_freq << std::endl;
                }
            } else {
                amrex::Error("YSU cannot use ATMSIM coriolis frequency if not using coriolis");
            }
        }
        for (int lev = 0; lev <= max_level; lev++) {
            if (turbSettings[lev].pbl_ysu_use_consistent_inertial) {
                if (apply_coriolis) {
                    turbSettings[lev].pbl_ysu_inertial_freq = coriolis_freq * sin_lat_fcor;
                    if (lev == 0) {
                        amrex::Print() << "MRF PBL using ATMSIM coriolis frequency: " << turbSettings[lev].pbl_ysu_inertial_freq << std::endl;
                    }
                } else {
                    amrex::Error("MRF cannot use ATMSIM coriolis frequency if not using coriolis");
                }
            }
        }

        pp.queryAdd("boundary_nudge_weight",boundary_nudge_weight);

        if (!compressibility_mode.empty() &&
            compressibility_mode[0] != CompressionMode::DensityEvolving) {
            use_meso_bdy_density = false;
        }
        pp.queryAdd("use_meso_bdy_density", use_meso_bdy_density);

        if (!use_file_driven_bcs || startup_mode != InitialSource::MESOInput) {
            use_meso_bdy_density = false;
        }

        pp.queryAdd("boundary_density_nudge_weight", boundary_density_nudge_weight);

        pp.queryAdd("boundary_moisture_nudge_kind",boundary_moisture_nudge_kind);
        if (boundary_moisture_nudge_kind < 0 || boundary_moisture_nudge_kind > 2) {
            amrex::Error("sim.boundary_moisture_nudge_kind must be one of 0, 1, or 2");
        }

        pp.queryAdd("transport_passive",transport_passive);

        for (int lev = 0; lev <= max_level; ++lev) {
            if (turbSettings[lev].uses_native_closure()) {
                use_native_tke = true;
                read_tke_transport_modes(tke_transport_mode, tke_momentum_transport);
            }
            if (turbSettings[lev].pbl_handles_vertical_mix()) {
                use_pbl_column_mix = true;
            }
        }

        int n_impl_factors = pp.countval("vert_implicit_factor");
        AMREX_ALWAYS_ASSERT(n_impl_factors == 0 || n_impl_factors == 1 || n_impl_factors==3);
        if (n_impl_factors == 1) {
            amrex::Real implicit_factor_in;
            pp.get("vert_implicit_factor", implicit_factor_in);
            for (int lev = 0; lev <= max_level; lev++) {
                for (int i=0; i<3; ++i) {
                    vert_implicit_factor[lev][i] = implicit_factor_in;
                }
            }
        } else if (n_impl_factors == 3) {
            for (int lev = 0; lev <= max_level; lev++) {
                pp.getarr("vert_implicit_factor", vert_implicit_factor[lev]);
            }
        }

        const bool user_set_implicit_thermal  = pp.contains("implicit_thermal_mixing");
        const bool user_set_implicit_moisture = pp.contains("implicit_moisture_mixing");
        const bool user_set_implicit_ke       = pp.contains("implicit_ke_mixing");
        const bool user_set_implicit_momentum = pp.contains("implicit_momentum_mixing");

        pp.queryAdd("implicit_thermal_mixing", implicit_thermal_mixing);

        pp.queryAdd("implicit_moisture_mixing", implicit_moisture_mixing);

        pp.queryAdd("implicit_ke_mixing", implicit_ke_mixing);

        pp.queryAdd("implicit_momentum_mixing", implicit_momentum_mixing);

        pp.queryAdd("implicit_terrain_coupling", implicit_terrain_coupling);

        pp.queryAdd("implicit_before_subcycle", implicit_before_subcycle);
        for (int lev = 0; lev <= max_level; lev++) {
            if ( (stepping_scheme[lev] != IntegratorKind::Split_Implicit) && !implicit_before_subcycle) {
                amrex::Print() << "implicit_before_subcycle cannot be false without substepping; setting to true." << "\n";
                implicit_before_subcycle = true;
            }
        }

        {
            std::string skipped_scalar_levels, skipped_momentum_levels, fully_off_levels, partial_level_list;
            int partial_level_index = -1;
            for (int lev = 0; lev <= max_level; ++lev) {
                if (!turbSettings[lev].pbl_handles_vertical_mix()) {
                    continue;
                }
                const std::string lev_label = " " + std::to_string(lev);
                const bool host_claims_scalars  = host_claims_vert_scalar_mixing(lev);
                const bool host_claims_momentum = host_claims_vert_momentum_mixing(lev);
                if (!host_claims_scalars &&
                    ( (user_set_implicit_thermal  && implicit_thermal_mixing ) ||
                      (user_set_implicit_moisture && implicit_moisture_mixing) ||
                      (user_set_implicit_ke       && implicit_ke_mixing      ) ) ) {
                    skipped_scalar_levels += lev_label;
                }
                if (!host_claims_momentum && user_set_implicit_momentum && implicit_momentum_mixing) {
                    skipped_momentum_levels += lev_label;
                }
                if (!host_claims_scalars && !host_claims_momentum) {
                    fully_off_levels += lev_label;
                } else {
                    partial_level_list += lev_label;
                    partial_level_index = lev;
                }
            }

            if (!skipped_scalar_levels.empty()) {
                amrex::Print() << "Ignoring sim.implicit_{thermal,humidity_in,ke}_diffusion = true at level(s)"
                               << skipped_scalar_levels << "; the PBL scheme owns vertical scalar diffusion there." << "\n";
            }
            if (!skipped_momentum_levels.empty()) {
                amrex::Print() << "Ignoring sim.implicit_momentum_mixing = true at level(s)"
                               << skipped_momentum_levels << "; the PBL scheme owns vertical momentum diffusion there." << "\n";
            }
            if (!fully_off_levels.empty()) {
                amrex::Print() << "Turning off vertical implicit solve for all components at level(s)"
                               << fully_off_levels << " since the PBL scheme owns diffusion there." << "\n";
            }
            if (partial_level_index >= 0) {
                amrex::Print() << "At level(s)" << partial_level_list << ", the PBL scheme hands vertical diffusion of"
                               << (host_claims_vert_scalar_mixing(partial_level_index)   ? " scalars"  : "")
                               << (host_claims_vert_momentum_mixing(partial_level_index) ? " momentum" : "")
                               << " to the host; keeping the vertical implicit solve on (pottemp = "
                               << run_implicit_thermal_mixing(partial_level_index)
                               << ", humidity_in = " << run_implicit_moisture_mixing(partial_level_index)
                               << ", tke = "      << run_implicit_ke_mixing(partial_level_index)
                               << ", momenta = "  << run_implicit_momentum_mixing(partial_level_index) << ")." << "\n";
            }
        }

        bool run_vert_implicit = true;
        pp.queryAdd("implicit_vert_flag", run_vert_implicit);
        if (!run_vert_implicit) {
            for (int lev = 0; lev <= max_level; lev++) {
                amrex::Print() << "Turning off native vertical implicit solve from implicit_vert_flag flag at level " << lev << std::endl;
                vert_implicit_factor[lev][0] = zero;
                vert_implicit_factor[lev][1] = zero;
                vert_implicit_factor[lev][2] = zero;
            }
        }

        for (int lev = 0; lev <= max_level; lev++) {
            if (compressibility_mode[lev] == CompressionMode::DensityEvolving) { continue; }
            if (stepping_scheme[lev] == IntegratorKind::RK2) {
                amrex::Print() << "Turning off native vertical implicit solve flag because basedensityweighted at level " << lev
                               << " with RK2 scheme." << std::endl;
                vert_implicit_factor[lev][0] = zero;
                vert_implicit_factor[lev][1] = zero;
                vert_implicit_factor[lev][2] = zero;
            } else if (stepping_scheme[lev] == IntegratorKind::MidPoint) {
                if (run_vert_implicit && vert_implicit_factor[lev][0] != one) {
                    amrex::Print() << "Forcing implicit factor 1 in first stage of MidPoint to ensure second-order accuracy." << std::endl;
                    vert_implicit_factor[lev][0] = one;
                }
                if (vert_implicit_factor[lev][1] > zero) {
                    amrex::Print() << "Turning off the second-stage vertical implicit solve at level " << lev
                                   << " because basedensityweighted with MidPoint solves in the first stage only."
                                   << std::endl;
                }
                vert_implicit_factor[lev][1] = zero;
                vert_implicit_factor[lev][2] = zero;
            }
        }

        if (terrain_mode == TerrainKind::EB) {
            for (int lev = 0; lev <= max_level; lev++) {
                if (run_vert_implicit) {
                    amrex::Print() << "Implicit diffusion is not supported with EB; turning off at level " << lev << "\n";
                    vert_implicit_factor[lev][0] = zero;
                    vert_implicit_factor[lev][1] = zero;
                    vert_implicit_factor[lev][2] = zero;
                }
            }
        }

        if (terrain_mode == TerrainKind::EB) {
            for (int lev = 0; lev <= max_level; lev++) {
                if (turbSettings[lev].use_k_equation) {
                    amrex::Error("sim.terrain_mode = EB cannot be used with sim.large_eddy_model = SubgridTke "
                                 "or sim.rans_model = tkeTransport: the EB diffusion path has no TKE sources");
                }
                const bool theta_countergrad = turbSettings[lev].uses_theta_nonlocal_flux();
                const bool moist_countergrad = turbSettings[lev].uses_moisture_nonlocal_flux();
                const bool mom_countergrad   = turbSettings[lev].uses_momentum_nonlocal_flux();
                if (theta_countergrad || moist_countergrad || mom_countergrad) {
                    const std::string countergrad_key = (turbSettings[lev].pbl_scheme == LayerScheme::YSU)
                                             ? "sim.enable_ysu_nonlocal_flux"
                                             : "sim.enable_mrf_nonlocal_flux";
                    amrex::Abort(countergrad_key + " is not supported with sim.terrain_mode = EB at level " +
                                 std::to_string(lev) +
                                 ": the EB diffusion path does not carry countergradient fluxes");
                }
            }
        }

        {
            std::string fully_off_levels;
            for (int lev = 0; lev <= max_level; lev++) {
                if (!run_implicit_thermal_mixing(lev)  &&
                    !run_implicit_moisture_mixing(lev) &&
                    !run_implicit_ke_mixing(lev)       &&
                    !run_implicit_momentum_mixing(lev)) {
                    fully_off_levels += " " + std::to_string(lev);
                    vert_implicit_factor[lev][0] = zero;
                    vert_implicit_factor[lev][1] = zero;
                    vert_implicit_factor[lev][2] = zero;
                }
            }
            if (!fully_off_levels.empty()) {
                amrex::Print() << "Thermal, humidity_in, KE, and momentum diffusion are all turned off at level(s)"
                               << fully_off_levels << "; turning off vertical implicit solve there." << std::endl;
            }
        }

        coupling_mode = FeedbackMode::Feedback;
        pp.query_enum_case_insensitive("coupling_mode",coupling_mode);

        if (some_level_anelastic && some_level_compressible) {
            coupling_mode = FeedbackMode::Unilateral;
        }

        turbine_array_type = WindParkKind::None;
        pp.query_enum_case_insensitive("turbine_array_type",turbine_array_type);

        turbine_array_loc_type = TurbineArrayLocType::None;
        pp.query_enum_case_insensitive("turbine_array_loc_type",turbine_array_loc_type);

        pp.queryAdd("turbine_array_loc_table",  turbine_array_loc_table);
        pp.queryAdd("turbine_array_spec_table", turbine_array_spec_table);
        pp.queryAdd("turbine_array_blade_table", turbine_array_blade_table);
        pp.queryAdd("turbine_array_airfoil_tables", turbine_array_airfoil_tables);
        pp.queryAdd("turbine_array_extra_table", turbine_array_extra_table);

        pp.queryAdd("sampling_distance_by_diameter", sampling_distance_by_diameter);
        pp.queryAdd("turb_disk_angle_from_x", turbine_disk_angle);

        pp.queryAdd("turbine_array_x_shift",turbine_array_x_shift);
        pp.queryAdd("turbine_array_y_shift",turbine_array_y_shift);
        pp.queryAdd("time_avg_velocity",time_avg_velocity);

        pp.queryAdd("accumulate_mean_vars", accumulate_mean_vars);
        pp.queryAdd("mean_vars_restart_mode", mean_vars_restart_mode);
        pp.queryAdd("mean_vars_restart_time", mean_vars_restart_time);

        if (accumulate_mean_vars &&
            mean_vars_restart_mode != "plotfile" && mean_vars_restart_mode != "time") {
            amrex::Error("sim.mean_vars_restart_mode must be either 'plotfile' or 'time'");
        }
        if (accumulate_mean_vars && mean_vars_restart_mode == "time" &&
            mean_vars_restart_time < zero) {
            amrex::Error("sim.mean_vars_restart_time must be non-negative when "
                         "sim.mean_vars_restart_mode = 'time'");
        }

        amrex::ParmParse pp_packed("sim.custom_binary");
        auto query_packed_input = [&] (const char* name, const char* old_name, auto& val) {
            const bool has_new_key = pp_packed.contains(name);
            const bool has_legacy = pp.contains(old_name);
            if (has_new_key && has_legacy) {
                amrex::Error(std::string("ERROR: sim.custom_binary.") + name +
                             " is also given under its former name sim." + old_name);
            }
            if (has_legacy) {
                amrex::Print() << "WARNING: sim." << old_name << " is deprecated; please replace it by "
                               << "sim.custom_binary." << name << std::endl;
                pp.query(old_name, val);
            } else {
                pp_packed.queryAdd(name, val);
            }
        };

        query_packed_input("lateral_forcing", "hindcast_lateral_forcing", packed_input_lateral_forcing);

        if (startup_mode == InitialSource::RawBinary && apply_coriolis && !coriolis_var_on) {
            amrex::Print() << "WARNING: sim.startup_mode = RawBinary with sim.coriolis_var_on = false:"
                           << " Coriolis uses the constant sim.geo_latitude, not the geo_latitude of the file"
                           << (pp.contains("geo_latitude") ? "" : ", and sim.geo_latitude is not set (default 90 degrees)")
                           << std::endl;
        }

        if (packed_input_lateral_forcing) {
            query_packed_input("boundary_data_dir", "hindcast_boundary_data_dir", packed_input_boundary_dir);

            if(packed_input_boundary_dir.empty()) {
                amrex::Error("ERROR: Missing input parameter 'sim.custom_binary.boundary_data_dir' for boundary data for lateral forcing");
            }
            query_packed_input("data_interval_in_hrs", "hindcast_data_interval_in_hrs", packed_input_interval_hrs);
            if(packed_input_interval_hrs < zero) {
                amrex::Error("ERROR: Input parameter 'sim.custom_binary.data_interval_in_hrs' which is the time interval between the "
                             "data files is either missing or set to less than zero");
            }
            query_packed_input("lateral_sponge_strength", "hindcast_lateral_sponge_strength", packed_input_lateral_absorb_strength);
            query_packed_input("lateral_sponge_length", "hindcast_lateral_sponge_length", forcing_lateral_sponge_length);

            query_packed_input("zhi_sponge_length", "hindcast_zhi_sponge_length", forcing_z_high_sponge_length);
            query_packed_input("zhi_sponge_strength", "hindcast_zhi_sponge_strength", packed_input_top_absorb_strength);

            query_packed_input("zhi_sponge_damping", "hindcast_zhi_sponge_damping", packed_input_top_absorb_damping);

            if (packed_input_lateral_forcing and packed_input_lateral_absorb_strength < zero) {
                amrex::Error("ERROR: Missing input parameter 'sim.custom_binary.lateral_sponge_strength' or it is specified to be less than zero");
            }

            if (packed_input_lateral_forcing and forcing_lateral_sponge_length < zero) {
                amrex::Error("ERROR: Missing input parameter 'sim.custom_binary.lateral_sponge_length' or it is specified to be less than zero");
            }

            if (packed_input_top_absorb_damping and forcing_z_high_sponge_length < zero) {
                amrex::Error("ERROR: Missing input parameter 'sim.custom_binary.zhi_sponge_length' or it is specified to be less than zero");
            }

            if (packed_input_top_absorb_damping and packed_input_top_absorb_strength < zero) {
                amrex::Error("ERROR: Missing input parameter 'sim.custom_binary.zhi_sponge_strength' or it is specified to be less than zero");
            }
        }

        if (packed_input_lateral_forcing && use_file_driven_bcs) {
            amrex::Error("ERROR: 'sim.custom_binary.lateral_forcing' cannot be used with the real-data lateral "
                         "boundary conditions; set sim.use_file_driven_bcs = false");
        }

        query_packed_input("surface_forcing", "hindcast_surface_bcs", packed_input_surface_forcing);
        if(packed_input_surface_forcing) {
            pp_packed.queryAdd("mask_check", packed_input_mask_check);
            if (packed_input_mask_check != "abort" && packed_input_mask_check != "warn" &&
                packed_input_mask_check != "off") {
                amrex::Error("ERROR: sim.custom_binary.mask_check must be abort, warn or off");
            }
            query_packed_input("surface_data_dir", "hindcast_surface_data_dir", packed_input_surface_dir);
            if (packed_input_surface_dir.empty()) {
                amrex::Error("ERROR: Missing input parameter 'sim.custom_binary.surface_data_dir' for the surface data");
            }
            if (!packed_input_lateral_forcing) {
                query_packed_input("data_interval_in_hrs", "hindcast_data_interval_in_hrs", packed_input_interval_hrs);
            }
            if (packed_input_interval_hrs <= zero) {
                amrex::Error("ERROR: Input parameter 'sim.custom_binary.data_interval_in_hrs' which is the time interval between the "
                             "data files is either missing or not positive");
            }
        }

        amrex::ParmParse pp_tracker("sim.hurricane_tracker");
        auto query_eye_tracker = [&] (const char* name, const char* old_name, auto& val) {
            const bool has_new_key = pp_tracker.contains(name);
            const bool has_legacy = pp.contains(old_name);
            if (has_new_key && has_legacy) {
                amrex::Error(std::string("ERROR: sim.hurricane_tracker.") + name +
                             " is also given under its former name sim." + old_name);
            }
            if (has_legacy) {
                amrex::Print() << "WARNING: sim." << old_name << " is deprecated; please replace it by "
                               << "sim.hurricane_tracker." << name << std::endl;
                pp.query(old_name, val);
            } else {
                pp_tracker.queryAdd(name, val);
            }
        };
        query_eye_tracker("output", "io_cyclone_eye_tracker", io_cyclone_eye_tracker);
        if (io_cyclone_eye_tracker) {
            query_eye_tracker("eye_latitude", "cyclone_eye_latitude", cyclone_eye_latitude);
            query_eye_tracker("eye_longitude", "cyclone_eye_longitude", cyclone_eye_longitude);
            if(cyclone_eye_latitude == amrex::Real(-1e10) or cyclone_eye_longitude == amrex::Real(-1e10)) {
                amrex::Error("ERROR: 'sim.hurricane_tracker.output' writes out the files that track the eye of the hurricane,"
                             " and needs its approximate location in the initial condition:"
                             " sim.hurricane_tracker.eye_latitude and sim.hurricane_tracker.eye_longitude");
            }
            if (startup_mode != InitialSource::MESOInput && startup_mode != InitialSource::PreprocFiles &&
                startup_mode != InitialSource::RawBinary) {
                amrex::Error("ERROR: 'sim.hurricane_tracker.output' needs the geo_latitude and geo_longitude of each"
                             " column: sim.startup_mode must be MESOInput, PreprocFiles or RawBinary");
            }
        }

        pp.queryAdd("is_ensemble_member_init", is_ensemble_member_init);
        if(is_ensemble_member_init) {
            amrex::ParmParse pp_ensemble("ensemble");
            pp_ensemble.queryAdd("n_members", n_ensemble_members);
            if(n_ensemble_members < 2) {
                amrex::Abort("You are using an ensemble run. There needs to be at least 2 ensemble members. "
                             "sim.n_ensemble_members must be >=2.");
            }
            pp_ensemble.queryAdd("coarse_base_state_file", coarse_base_state_file);
            if (coarse_base_state_file.empty()) {
                amrex::Abort("coarse_base_state_file is empty! For ensmeble simulations, there needs to be a coarse background file which "
                             "contains the data which will be interpolated onto the fine mesh. There has to a entry ensemble.coarse_base_state_file "
                             "which contains the filename in the inputs.");
            }
            pp_ensemble.queryAdd("ensemble_perturb_amplitude", ensemble_perturb_amplitude);
            if(ensemble_perturb_amplitude <= 0.0) {
                amrex::Error("You are using initialization for ensemble simulations using the inputs option "
                             "ensemble.is_ensemble_member_init=true. In this case, there has to be an option "
                             "ensemble.ensemble_perturb_amplitude which is the value of the bump_magnitude of the perturbation  "
                             "to be added to the background state and has to be greater than 0.0");
            }
            pp_ensemble.queryAdd("ensemble_correlation_radius", ensemble_correlation_radius);
            if(ensemble_correlation_radius <= 0.0) {
                amrex::Error("You are using initialization with spatially correlated perturbations using the inputs option "
                             "ensemble.is_ensemble_member_init=true. In this case, there has to be an option "
                             "ensemble.ensemble_correlation_radius which is the value of the the spatial correlation radius, "
                             "and has to be greater than 0.0");
            }
        }
    }

    void validate_solver_settings (int max_level, const amrex::Vector<amrex::Geometry>& geometry_list, amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2> physical_bc_kind)
    {
        if (immersed_average_down == "fluid_mass") {
            if (max_level > 0 && coupling_mode == FeedbackMode::Feedback) {
                amrex::Print() << "Immersed forcing: sim.immersed_average_down = fluid_mass (the cell average down "
                               << "over refined levels is weighted by the fluid mass of the fine cells)\n";
            } else {
                amrex::Warning("sim.immersed_average_down = fluid_mass has no effect without refined levels "
                               "(amr.max_level > 0) and sim.coupling_mode = Feedback");
            }
        }
        if (immersed_fraction_stress) {
            for (int lev = 0; lev <= max_level; ++lev) {
                const amrex::Real dz = geometry_list[lev].CellSize(2);
                if (!(immersed_z0 < amrex::Real(0.25) * dz)) {
                    amrex::Abort("sim.if_wall_form = fractional_wall_stress needs sim.immersed_z0 < dz/4 on every level (level " +
                                 std::to_string(lev) + ": z0 = " + std::to_string(immersed_z0) + " m, dz = " +
                                 std::to_string(dz) + " m)");
                }
            }
        }
        if (immersed_fraction_stress && (immersed_wall_tke || immersed_flat_wall_dissipation)) {
            bool some_level_tke_closure = false;
            for (int lev = 0; lev <= max_level; ++lev) {
                some_level_tke_closure = some_level_tke_closure || (turbSettings[lev].rans_model == ClosureType::tkeTransport);
            }
            if (!some_level_tke_closure) {
                amrex::Abort("sim.immersed_wall_tke and sim.immersed_flat_wall_dissipation act on the k-eqn RANS closure: "
                             "set sim.rans_model = tkeTransport on a level, or turn them off (sim.immersed_flat_wall_dissipation = false)");
            }
        }
        if (immersed_fraction_stress) {
            amrex::Print() << "Immersed forcing: sim.if_wall_form = fractional_wall_stress (wall stress in the wall cell, "
                           << "the wall face closed to diffusion; face spacing "
                           << ((immersed_wall_face_spacing == 2) ? "log" : (immersed_wall_face_spacing == 1) ? "physical" : "grid")
                           << ", wall TKE " << (immersed_wall_tke ? "on" : "off")
                           << ", flat-wall density_dissip_rate " << (immersed_flat_wall_dissipation ? "on" : "off") << ")\n";
            if (moist_physics_kind != MoistureScheme::None) {
                amrex::Print() << "Immersed forcing: the humidity_in species see a closed wall "
                               << "(no diffusion through the wall face, held in the solid); surface humidity_in condition: ";
                if (immersed_surf_moist_flux != zero) {
                    amrex::Print() << "flux sim.immersed_surf_moist_flux = " << immersed_surf_moist_flux << " kg/kg m/s (q* = -F_q/u*)";
                } else if (immersed_surf_moist >= zero) {
                    amrex::Print() << "surface mixing ratio sim.immersed_surf_moist = " << immersed_surf_moist << " kg/kg";
                } else {
                    amrex::Print() << "none (q* = 0)";
                }
                if (humid_indices.qv != MoistureSlots::absent &&
                    (immersed_surf_temp_flux != amrex::Real(1e-8) || immersed_init_surf_temp > zero || immersed_mo_len_in != amrex::Real(1e-8) ||
                     immersed_surf_moist_flux != zero || immersed_surf_moist >= zero)) {
                    amrex::Print() << "; the Obukhov length uses theta_virtual and theta_virtual* = pottemp* (1 + virtual_temp_coef qv) + virtual_temp_coef pottemp q*";
                }
                amrex::Print() << "\n";
            }
        }
        if (coarse_loglaw_fill) {
            const bool immersed_somewhere = (terrain_mode == TerrainKind::BodyForcing ||
                                   buildings_repr_type == BuildingTreatment::BodyForcing);
            if (!immersed_somewhere && physical_bc_kind[amrex::Orientation(amrex::Direction::z, amrex::Orientation::low)] != ATMSIM_BC::sfc_layer) {
                amrex::Abort("sim.coarse_loglaw_fill needs an immersed_somewhere surface (sim.terrain_mode or "
                             "sim.buildings_repr_type = BodyForcing) or zlo.type = sfc_layer");
            }
            if (max_level > 0) {
                amrex::Print() << "Coarse/fine faces: sim.coarse_loglaw_fill = true (the wall coarse face's flux is shared "
                               << "among its fine sub-faces by the integral of ln(1 + z/z0), z0 = " << coarse_loglaw_roughness << " m)\n";
            } else {
                amrex::Warning("sim.coarse_loglaw_fill has no effect without refined levels (amr.max_level > 0)");
            }
        }
        if (perturb_auto && perturbation_active_anywhere() &&
            (terrain_mode == TerrainKind::EB || terrain_mode == TerrainKind::BodyForcing)) {
            amrex::Abort("Automatic perturbations currently support flat, stretched, and fitted-terrain meshes; "
                         "immersed_somewhere/embedded terrain requires a ground-relative parent PBL-height conversion");
        }
        for (int lev = 0; lev <= max_level; lev++) {
            if (buoyancy_formulation[lev] != 1 && buoyancy_formulation[lev] != 2 && buoyancy_formulation[lev] != 3 && buoyancy_formulation[lev] != 4) {
                amrex::Error("buoyancy_formulation must be 1, 2, 3 or 4");
            }
        }

        if (!use_lagged_rt_delta && !(terrain_mode == TerrainKind::DeformingMesh)) {
            amrex::Error("Can't turn off lagged_rt_increment when terrain not moving");
        }

        if (turbine_array_type==WindParkKind::UniformDisk and sampling_distance_by_diameter < zero) {
             amrex::Error("To use simplified actuator disks, you need to provide a variable"
                           " sim.sampling_distance_by_diameter in the inputs which specifies the upstream"
                           " distance as a factor of the turbine diameter at which the incoming free stream"
                           " velocity will be computed at.");
        }
        if ( (turbine_array_type==WindParkKind::UniformDisk ||
              turbine_array_type==WindParkKind::BladeElemDisk ) && turbine_disk_angle < zero) {
            amrex::Error("To use simplified actuator disks, you need to provide a variable"
                          " sim.turb_disk_angle_from_x in the inputs which is the angle of the face of the"
                          " turbine disk from the x-axis. A turbine facing an oncoming flow in the x-direction"
                          " will have turbine_disk_angle value of 90 deg.");
        }
        if (turbine_array_type != WindParkKind::None && turbine_array_loc_type == TurbineArrayLocType::None) {
            amrex::Error(std::string("sim.turbine_array_type = ") + amrex::getEnumNameString(turbine_array_type)
                         + " needs sim.turbine_array_loc_type, either geodetic_coords or x_y, with the turbine locations"
                         " in sim.turbine_array_loc_table and their specifications in sim.turbine_array_spec_table.");
        }
        if (turbine_array_loc_type == TurbineArrayLocType::geodetic_coords and (turbine_array_x_shift < zero or turbine_array_y_shift < zero)) {
            amrex::Error("You are using windfarms with geo_latitude-logitude option to position the turbines."
                         " For this you should provide the inputs sim.turbine_array_x_shift and"
                         " sim.turbine_array_y_shift which are the values by which the bounding box of the"
                         " wind_farm_obj is shifted from the x and the y axes.");
        }


        if ( (fixed_massflux_u != 0) && !(geometry_list[0].isPeriodic(0)) ) {
            amrex::Error("Constant mass flux (in x) should be used with periodic boundaries");
        }

        if ( (fixed_massflux_v != 0) && !(geometry_list[0].isPeriodic(1)) ) {
            amrex::Error("Constant mass flux (in y) should be used with periodic boundaries");
        }

        for (int lev = 0; lev <= max_level; lev++) {
            if ((geometry_list[lev].CellSize(0) > amrex::Real(2000.)) || (geometry_list[lev].CellSize(1) > amrex::Real(2000.)))
            {
                if ( (turbSettings[lev].large_eddy_model == SubgridType::StrainEddy) && !turbSettings[lev].planar_smag ) {
                    amrex::Warning("Should use 2-D StrainEddy for mesoscale resolution");
                } else if (turbSettings[lev].large_eddy_model == SubgridType::SubgridTke) {
                    amrex::Warning("Should not use SubgridTke LES for mesoscale resolution");
                }
            }
        }

        bool l_use_eddy_visc = turbSettings[0].use_eddy_diffusivity;
        for (int lev = 1; lev <= max_level; lev++) {
            l_use_eddy_visc = (l_use_eddy_visc || turbSettings[lev].use_eddy_diffusivity);
        }
        bool l_diffusion_on    = ( (diffusionSettings.transport_coeff_mode != TransportCoeffMode::None) || l_use_eddy_visc );

        for (int lev = 0; lev <= max_level; lev++) {
            bool l_vert_implicit_on = (vert_implicit_factor[lev][0] > zero ||
                                    vert_implicit_factor[lev][1] > zero ||
                                    vert_implicit_factor[lev][2] > zero);
            if (l_vert_implicit_on && !l_diffusion_on) {
                amrex:: Print() << "No molecular or turbulent diffusion, turning off implicit solve at level " << lev << std::endl;
                vert_implicit_factor[lev][0] = zero;
                vert_implicit_factor[lev][1] = zero;
                vert_implicit_factor[lev][2] = zero;
            }
        }

        if (coupling_mode == FeedbackMode::Feedback && terrain_mode == TerrainKind::EB &&
            max_level > 0 && l_diffusion_on) {
            amrex::Warning("sim.coupling_mode = Feedback with sim.terrain_mode = EB does not reflux the "
                           "diffusive fluxes: diffusion does not conserve the scalars across "
                           "coarse/fine boundaries");
        }

        if (implicit_terrain_coupling) {
            if (grid_kind != MeshType::VaryingSpacing) {
                amrex::Abort("sim.implicit_terrain_coupling = true requires a terrain-fitted mesh with "
                             "non-flat terrain (sim.terrain_mode = StaticConforming or DeformingMesh); "
                             "on a flat or a purely stretched mesh there are no terrain-metric terms");
            }
            for (int lev = 0; lev <= max_level; lev++) {
                for (int i = 0; i < 3; ++i) {
                    if (vert_implicit_factor[lev][i] <= zero) {
                        amrex::Abort("sim.implicit_terrain_coupling = true needs the vertical implicit solve "
                                     "in every Runge-Kutta stage at every level, but sim.vert_implicit_factor "
                                     "is not positive in stage " + std::to_string(i+1) + " at level " +
                                     std::to_string(lev) + ".  Set sim.vert_implicit_factor = 1 1 1; the "
                                     "option cannot be used where the implicit solve is turned off "
                                     "(sim.implicit_vert_flag = false, every sim.implicit_*_diffusion = false, "
                                     "no molecular or turbulent diffusion, or basedensityweighted, which solves in "
                                     "its first stage only or not at all)");
                    }
                }
            }
            std::string explicit_momentum_levels;
            for (int lev = 0; lev <= max_level; lev++) {
                if (!run_implicit_momentum_mixing(lev)) {
                    explicit_momentum_levels += " " + std::to_string(lev);
                }
            }
            if (!explicit_momentum_levels.empty()) {
                amrex::Print() << "WARNING: sim.implicit_terrain_coupling = true with "
                               << "implicit momentum diffusion off at level(s)" << explicit_momentum_levels
                               << ": there the momentum terrain-metric terms stay explicit; only the "
                               << "scalars are treated implicitly" << std::endl;
            }
        } else if (grid_kind == MeshType::VaryingSpacing) {
            bool explicit_stage_with_diffusivity = false;
            for (int lev = 0; lev <= max_level; lev++) {
                if (turbSettings[lev].large_eddy_model == SubgridType::None) { continue; }
                for (int i = 0; i < 3; ++i) {
                    if (vert_implicit_factor[lev][i] <= zero) { explicit_stage_with_diffusivity = true; }
                }
            }
            if (explicit_stage_with_diffusivity) {
                amrex::Print() << "NOTE: terrain-fitted mesh with an LES closure (horizontal eddy "
                               << "viscosity K_h) and an explicit vertical-diffusion stage "
                               << "(sim.vert_implicit_factor has a zero): the terrain-metric term "
                               << "K_h h^2 d2/dz2 stays explicit there and limits the time step on "
                               << "steep slopes.  To relax it, use sim.vert_implicit_factor = 1 1 1 with "
                               << "sim.implicit_terrain_coupling = true, or sim.planar_smag_slope_limiter = true "
                               << "for PlanarSmagorinsky; sim.viscous_dt_check reports the limit."
                               << std::endl;
            }
        }

        for (int lev = 0; lev <= max_level; lev++) {
            turbSettings[lev].validate_solver_settings(physical_bc_kind);
        }
    }

    void display (int max_level, std::string input_namespace)
    {
        amrex::Print() << "SOLVER CHOICE: " << std::endl;
        if (perturb_auto) {
            amrex::Print() << "Automatic LES-nest perturbations: parent update period = "
                           << perturb_auto_period << " s, PBL height fraction = "
                           << perturb_auto_pbl_fraction << std::endl;
        }
        for (int lev = 0; lev <= max_level; lev++) {
            amrex::Print() << "At level " << lev << " : " << std::endl;
            if (compressibility_mode[lev] != CompressionMode::DensityEvolving) {
                amrex::Print() << ((compressibility_mode[lev] == CompressionMode::BasePressureWeighted)
                                   ? "   pseudo-incompressible" : "   basedensityweighted")
                               << " with no substepping, using the "
                               << ((stepping_scheme[lev] == IntegratorKind::MidPoint) ? "MidPoint" : "RK2")
                               << " integrator" << std::endl;
            } else {
               if (stepping_scheme[lev] == IntegratorKind::RK3_NoSubcycle) {
                   amrex::Print() << "   compressible with no substepping" << std::endl;
               } else if (stepping_scheme[lev] == IntegratorKind::Split_Implicit) {
                   amrex::Print() << "   compressible with implicit substepping" << std::endl;
               }
           }
           if (density_pinned[lev]) {
               amrex::Print() << "   and fixed density" << std::endl;
           }
        }

        for (int lev = 0; lev <= max_level; lev++) {
            amrex::Print() << "vert_implicit_factor at level " << lev << " : "
                           << vert_implicit_factor[lev][0] << " "
                           << vert_implicit_factor[lev][1] << " "
                           << vert_implicit_factor[lev][2];
            if (vert_implicit_factor[lev][0] > zero ||
                vert_implicit_factor[lev][1] > zero ||
                vert_implicit_factor[lev][2] > zero)
            {
                amrex::Print() << " (pottemp = " << run_implicit_thermal_mixing(lev)
                               << ", humidity_in = " << run_implicit_moisture_mixing(lev)
                               << ", tke = " << run_implicit_ke_mixing(lev)
                               << ", momenta = " << run_implicit_momentum_mixing(lev);
                if (implicit_terrain_coupling) {
                    amrex::Print() << "; terrain metric implicit";
                }
                amrex::Print() << ")";
            }
            amrex::Print() << std::endl;
        }
        amrex::Print() << "apply_coriolis                : " << apply_coriolis << std::endl;
        amrex::Print() << "apply_gravity                 : " << apply_gravity << std::endl;

        static const std::pair<MoistureScheme, const char*> moisture_labels[] = {
            {MoistureScheme::SAM,                 "SAM"},
            {MoistureScheme::BULK_NoIce,          "SAM No Ice"},
            {MoistureScheme::BULK_NoPrecip_NoIce, "SAM No Hydrometeor_Update No Ice"},
            {MoistureScheme::TwoMomentMoist,      "TwoMomentMoist"},
            {MoistureScheme::TwoMomentNoIce,      "TwoMomentNoIce"},
            {MoistureScheme::SNGLMOM6,            "SNGLMOM6"},
            {MoistureScheme::DBLMOM6,             "DBLMOM6"},
            {MoistureScheme::WarmRain,            "WarmRain"},
            {MoistureScheme::WarmCloud,           "WarmRain No Hydrometeor"},
            {MoistureScheme::SaturationAdjust,    "Saturation Adjustment"},
            {MoistureScheme::LagrangianDroplets,  "LagrangianDroplets"},
            {MoistureScheme::MoistVaporOnly,      "MoistVaporOnly"},
            {MoistureScheme::SBM,                 "SBM mapped spectral advection (M3)"},
        };
        const char* moisture_label = "None";
        for (const auto& entry : moisture_labels) {
            if (entry.first == moist_physics_kind) { moisture_label = entry.second; }
        }
        amrex::Print() << "Moisture Model: " << moisture_label << std::endl;
        amrex::Print() << "Saturation Method: " << amrex::getEnumNameString(saturation_scheme);
        if (force_shared_saturation) {
            amrex::Print() << " (overrides the TwoMomentMoist/SNGLMOM6/DBLMOM6 correlations)";
        }
        amrex::Print() << std::endl;

        if (terrain_mode == TerrainKind::StaticConforming) {
            amrex::Print() << "Terrain Type: StaticConforming" << std::endl;
        } else if (terrain_mode == TerrainKind::DeformingMesh) {
            amrex::Print() << "Terrain Type: DeformingMesh" << std::endl;
        } else if (terrain_mode == TerrainKind::EB) {
            amrex::Print() << "Terrain Type: EB" << std::endl;
            ebSettings.display();
        } else if (terrain_mode == TerrainKind::BodyForcing) {
            amrex::Print() << "Terrain Type: BodyForcing" << std::endl;
        } else {
            amrex::Print() << "Terrain Type: None" << std::endl;
        }

        amrex::Print() << "Flat fitted terrain: "
                       << (terrain_is_flat ? "true" : "false") << std::endl;

        if (buildings_repr_type == BuildingTreatment::BodyForcing) {
            amrex::Print() << "Building_mask Type: BodyForcing" << std::endl;
            amrex::Print() << "   Active levels:";
            for (int lev = 0; lev <= max_level; ++lev) {
                amrex::Print() << " " << building_immersed_level_mask[lev];
            }
            amrex::Print() << std::endl;
        } else {
            amrex::Print() << "Building_mask Type: None" << std::endl;
        }

        if (grid_kind == MeshType::UniformSpacing) {
            amrex::Print() << "   Mesh Type: UniformSpacing" << std::endl;
        } else if (grid_kind == MeshType::GradedSpacing) {
            amrex::Print() << "   Mesh Type: GradedSpacing" << std::endl;
        } else if (grid_kind == MeshType::VaryingSpacing) {
            amrex::Print() << "   Mesh Type: VaryingSpacing" << std::endl;
        } else {
            amrex::Error("No grid_kind set!");
        }

        amrex::Print() << "ABL Driver Type: " << std::endl;
        if (boundary_layer_forcing == BoundaryLayerForcing::None) {
            amrex::Print() << "    None" << std::endl;
        } else if (boundary_layer_forcing == BoundaryLayerForcing::PressureDriven) {
            amrex::Print() << "    Pressure Gradient "
                           << amrex::RealVect(boundary_layer_pressure_grad[0],boundary_layer_pressure_grad[1],boundary_layer_pressure_grad[2])
                           << std::endl;
        } else if (boundary_layer_forcing == BoundaryLayerForcing::BalancedWind) {
            amrex::Print() << "    Geostrophic Wind "
                           << amrex::RealVect(boundary_layer_geo_force[0],boundary_layer_geo_force[1],boundary_layer_geo_force[2])
                           << std::endl;
        }

        if (max_level > 0) {
            amrex::Print() << "Coupling Type: " << std::endl;
            if (coupling_mode == FeedbackMode::Feedback) {
                amrex::Print() << "    Two-way" << std::endl;
            } else if (coupling_mode == FeedbackMode::Unilateral) {
                amrex::Print() << "    One-way" << std::endl;
            }
        }

        if (radiation_type == RadiationKind::CORRELATED_K) {
            amrex::Print() << "RadiativeTransfer Model: CORRELATED_K" << std::endl;
        } else if (radiation_type == RadiationKind::Simple) {
            amrex::Print() << "RadiativeTransfer Model: Simple" << std::endl;
        } else if (radiation_type == RadiationKind::BiStream) {
            amrex::Print() << "RadiativeTransfer Model: BiStream" << std::endl;
        } else {
            amrex::Print() << "RadiativeTransfer Model: None" << std::endl;
        }

        amrex::Print() << "Gradp_type                  : " << amrex::getEnumNameString(pressure_grad_type) << std::endl;
        amrex::Print() << "Gradp_2nd_order_bndry       : " << pressure_grad_second_order_boundary << std::endl;

        for (int lev = 0; lev <= max_level; lev++) {
            amrex::Print() << "Buoyancy_type at level " << lev << " : " << buoyancy_formulation[lev] << std::endl;
        }

            advectionSettings.display(input_namespace);
           diffusionSettings.display();
         absorbSettings.display();
        dampingSettings.display();

        for (int lev = 0; lev <= max_level; lev++) {
            turbSettings[lev].display(lev);
        }
    }

    void setup_constant_latitude_coriolis (std::string input_namespace)
    {
        amrex::ParmParse pp(input_namespace);

        double rotation_period = 86400.0;
        pp.queryAdd("rotational_time_period", rotation_period);

        coriolis_freq = static_cast<amrex::Real>(4.0 * PI / rotation_period);

        pp.queryAdd("coriolis_three_d", coriolis_three_d);

        amrex::Real coriolis_latitude = amrex::Real(90.0);
        pp.queryAdd("geo_latitude", coriolis_latitude);
        coriolis_latitude *= (PI/amrex::Real(180.));
        sin_lat_fcor = std::sin(coriolis_latitude);

        if (coriolis_three_d) {
            coriolis_cosine = std::cos(coriolis_latitude);
        }

        amrex::Print() << "Coriolis frequency, f = " << coriolis_freq * sin_lat_fcor << " 1/s" << std::endl;

        if (boundary_layer_forcing == BoundaryLayerForcing::BalancedWind) {
            amrex::Vector<amrex::Real> boundary_layer_geo_wind(3);
            pp.queryarr("boundary_layer_geo_wind",boundary_layer_geo_wind);

            if(!pp.queryAdd("boundary_layer_geo_wind_table",boundary_layer_geo_wind_table)) {
                boundary_layer_geo_force = {
                    -coriolis_freq * (boundary_layer_geo_wind[1]*sin_lat_fcor - boundary_layer_geo_wind[2]*coriolis_cosine),
                     coriolis_freq *  boundary_layer_geo_wind[0]*sin_lat_fcor,
                    -coriolis_freq *  boundary_layer_geo_wind[0]*coriolis_cosine
                };
            } else {
                amrex::Print() << "NOTE: boundary_layer_geo_wind_table provided, ignoring input boundary_layer_geo_wind" << std::endl;
            }
        }
    }

    bool read_int_per_level (int max_level, const char* key_to_read,
                          amrex::Vector<int>& fill_target, int default_int)
    {
        amrex::ParmParse pp("sim");
        int nvals = pp.countval(key_to_read);
        AMREX_ALWAYS_ASSERT(nvals == 0 || nvals == 1 || nvals >= max_level+1);
        amrex::Vector<int> temp; temp.resize(nvals);
        pp.queryarr(key_to_read,temp);

        if (fill_target.size() < max_level+1) {
            fill_target.resize(max_level+1);
        }

        if (nvals == 0) {
            for (int i = 0; i <= max_level; ++i) fill_target[i] = default_int;
        } else if (nvals == 1) {
            for (int i = 0; i <= max_level; ++i) fill_target[i] = temp[0];
        } else {
            for (int i = 0; i <= max_level; ++i) fill_target[i] = temp[i];
        }
        return (nvals > 0);
    }

    inline static
    InitialSource startup_mode = InitialSource::None;

    inline static
    ProfileKind sounding_profile_type = ProfileKind::Parametric;

    inline static
    TerrainKind terrain_mode = TerrainKind::None;

    inline static
    bool terrain_is_flat = false;

    inline static
    BuildingTreatment buildings_repr_type = BuildingTreatment::None;

    inline static
    bool buildings_face_factories = false;

    inline static
    bool buildings_face_factories_set = false;

    amrex::Vector<int> building_immersed_level_mask;

    inline static
    bool use_file_driven_bcs = false;

    inline static
    MeshType grid_kind = MeshType::UniformSpacing;

    inline static
    SaturationFormula saturation_scheme = SaturationFormula::PolyFitVapor;

    inline static
    bool force_shared_saturation = false;

    static
    void assign_mesh_type (MeshType next_mesh_type)
    {
        grid_kind = next_mesh_type;
    }

    AdvectionOptions     advectionSettings;
    DiffusionSettings    diffusionSettings;
    DampingOptions dampingSettings;
    SpongeSettings  absorbSettings;
    amrex::Vector<TurbulenceConfig>  turbSettings;
    EBSettings      ebSettings;
    RadiationChoice     radiationSettings;
    SolarGeometryChoice shortwaveSolarSettings;
    TerrainShadingChoice topoShadeSettings;

    int         force_stage1_single_cycle = 1;

    amrex::Vector<CompressionMode> compressibility_mode;
    amrex::Vector<IntegratorKind> stepping_scheme;
    amrex::Vector<int> density_pinned;
    amrex::Vector<int> enforce_initial_divergence_free;
    amrex::Vector<int> buoyancy_formulation;
    amrex::Vector<int> on_land;

    bool cycle_diag = false;

    amrex::Real acoustic_offcenter = amrex::Real(0.1);
    amrex::Real acoustic_offcenter_input = amrex::Real(0.1);
    int face_sync_int = 1;

    bool use_variable_offcenter = false;
    bool auto_raise_offcenter = true;
    amrex::Real acoustic_offcenter_margin = amrex::Real(0.98);

    amrex::Real damp_coef = amrex::Real(0.1);

    amrex::Vector<amrex::Vector<amrex::Real>> vert_implicit_factor;

    bool implicit_thermal_mixing  = true;
    bool implicit_moisture_mixing = true;
    bool implicit_ke_mixing       = true;
    bool implicit_momentum_mixing = true;
    bool implicit_before_subcycle     = true;
    bool implicit_terrain_coupling     = false;

    int         corr_passes               = 1;
    std::string wall_distance_method      = "poisson";
    TerrainEllipticMethod  terrain_elliptic_method  = TerrainEllipticMethod::krylov_fft;
#ifdef AMREX_USE_FLOAT
    amrex::Real elliptic_abs_tol      = amrex::Real(1e-6);
    amrex::Real elliptic_rel_tol      = amrex::Real(1e-6);
#else
    amrex::Real elliptic_abs_tol      = amrex::Real(1e-8);
    amrex::Real elliptic_rel_tol      = amrex::Real(1e-8);
#endif

    amrex::Real pressure_drift_factor     = half_value;

    bool        probe_mapfactor         = false;
    amrex::Real probe_mapfactor_amp     = amrex::Real(0);

    PressureGradType   pressure_grad_type             = PressureGradType::ChainedGrad;

    bool        pressure_grad_second_order_boundary  = false;

    bool        use_perturb_pressure_grad = true;

    bool        apply_gravity            = false;
    bool        apply_coriolis           = false;
    bool        coriolis_three_d            = true;

    bool        quad_stream_radiation  = false;

    bool        immersed_forcing_subcycle  = false;
    bool        canopy_subcycle            = false;

    amrex::Real immersed_cd_momentum        = amrex::Real(50.0);
    amrex::Real immersed_momentum_ramp_delay = zero;
    amrex::Real immersed_momentum_ramp_duration = zero;
    amrex::Real immersed_cd_scalar          = amrex::Real(10.0);
    bool        immersed_implicit_drag      = false;
    bool        immersed_implicit_projection = false;
    amrex::Real immersed_z0                    = amrex::Real(0.1);
    amrex::Real immersed_surf_temp_flux        = amrex::Real(1e-8);
    amrex::Real immersed_init_surf_temp        = zero;
    amrex::Real immersed_surf_heating_rate     = zero;
    amrex::Real immersed_mo_len_in               = amrex::Real(1e-8);
    amrex::Real immersed_surf_moist_flux       = zero;
    amrex::Real immersed_surf_moist            = amrex::Real(-1.0);
    bool        immersed_use_most              = false;
    bool        immersed_snap_partial_cells    = false;
    bool        immersed_stability_correction  = false;
    stability_funcs similarity_funcs;
    bool        immersed_fraction_stress       = false;
    int         immersed_wall_face_spacing     = 2;
    bool        immersed_wall_tke              = false;
    amrex::Real immersed_wall_tke_time_factor  = amrex::Real(1.0);
    bool        immersed_flat_wall_dissipation = false;
    amrex::Real immersed_ws_floor              = 0.001;
    amrex::Real immersed_damp_alpha            = 0.5;
    amrex::Real immersed_stability_wind_floor  = amrex::Real(0.0);
    amrex::Real immersed_psi_cap_factor        = amrex::Real(1.0);
    amrex::Real immersed_small_volfrac         = amrex::Real(0.005);
    std::string immersed_average_down          = "plain";
    amrex::Real immersed_coarse_fine_warn   = amrex::Real(0.75);
    int         immersed_building_edge_cells = 0;
    bool        coarse_loglaw_fill           = false;
    amrex::Real coarse_loglaw_roughness             = amrex::Real(-1.0);

    bool        use_lagged_rt_delta   = true;

    amrex::Real gravity;
    amrex::Real c_p = dry_spheat;
    amrex::Real rdOverCp;

    amrex::Real grid_expansion_ratio   = 0;
    amrex::Real dz0                     = zero;

    amrex::Real coriolis_freq = zero;
    amrex::Real coriolis_cosine          = zero;
    amrex::Real sin_lat_fcor          = zero;

    bool user_rhotheta_forcing  = false;
    bool user_rhotheta_forcing_post_step = false;
    bool user_moisture_forcing  = false;
    bool user_scalar_forcing    = false;
    bool user_momentum_forcing  = false;
    bool user_w_subsidence      = false;
    bool run_theta_advection       = true;
    bool run_momentum_advection         = true;
    bool user_geo_profile = false;
    bool forcing_on_primitive_vars = false;
    bool spatial_rhotheta_source = false;
    bool spatial_moisture_source = false;

    bool relax_from_input_sounding = false;

    bool relax_from_observations = false;

    amrex::Real relax_u_z1 = amrex::Real(-1.0e36);
    amrex::Real relax_u_z2 = amrex::Real(1.0e36);
    amrex::Real relax_t_z1 = zero;
    amrex::Real relax_t_z2 = amrex::Real(10000.0);
    amrex::Real relax_q_z1 = zero;
    amrex::Real relax_q_z2 = amrex::Real(10000.0);

    bool relax_u = true;
    bool relax_t = true;
    bool relax_q = true;

    bool synoptic_forcing = false;
    std::string lsforce_file = "";
    amrex::Real lsforce_timescale = zero;

    bool rotate_surface_flux = false;

    bool use_native_tke = false;
    bool use_pbl_column_mix = false;

    SubgridTransportMode     tke_transport_mode     = SubgridTransportMode::DirectUpdate;
    SubgridMomentumMode tke_momentum_transport = SubgridMomentumMode::DirectUpdate;

    bool transport_passive = true;

    bool time_avg_velocity = false;

    bool accumulate_mean_vars = false;

    std::string mean_vars_restart_mode = "plotfile";
    amrex::Real mean_vars_restart_time = -one;

    [[nodiscard]] bool immersed_drag_in_projection (int lev) const noexcept
    {
        return immersed_implicit_projection &&
               (compressibility_mode[lev] != CompressionMode::DensityEvolving);
    }

    [[nodiscard]] bool obstacle_forcing_gridded (const amrex::Geometry& geom) const noexcept
    {
        const auto len = CellSpacingArray(geom);
        return buildings_repr_type == BuildingTreatment::BodyForcing &&
               std::sqrt(len[0] * len[1]) <=
                   amrex::Real(50.0) * (one + amrex::Real(1.e-6));
    }

    [[nodiscard]] bool bldg_forcing_enabled (int lev,
                                                       const amrex::Geometry& geom) const noexcept
    {
        const bool level_building_on = building_immersed_level_mask.empty() ||
            (lev < static_cast<int>(building_immersed_level_mask.size()) &&
             building_immersed_level_mask[lev] != 0);
        return level_building_on && obstacle_forcing_gridded(geom);
    }

    [[nodiscard]] bool level_has_subcycles (int lev) const noexcept
    {
        return stepping_scheme[lev] == IntegratorKind::Split_Implicit;
    }

    [[nodiscard]] bool relax_fast_uvT (int lev) const noexcept
    {
        return level_has_subcycles(lev) &&
               (dampingSettings.damping_method == DampingMethod::AcousticExplicit ||
                dampingSettings.damping_method == DampingMethod::AcousticImplicit);
    }

    [[nodiscard]] bool relax_fast_w (int lev) const noexcept
    {
        return level_has_subcycles(lev) &&
               dampingSettings.damping_method == DampingMethod::AcousticExplicit;
    }

    [[nodiscard]] static bool fine_momentum_mesh_ok () noexcept
    {
        return grid_kind != MeshType::VaryingSpacing &&
               terrain_mode != TerrainKind::EB &&
               terrain_mode != TerrainKind::DeformingMesh;
    }

    [[nodiscard]] bool fine_momentum_coupled (int lev) const noexcept
    {
        return lev > 0 && lev < static_cast<int>(compressibility_mode.size()) &&
               coupling_mode == FeedbackMode::Feedback &&
               fine_momentum_mesh_ok() &&
               compressibility_mode[lev  ] == CompressionMode::DensityEvolving &&
               compressibility_mode[lev-1] == CompressionMode::DensityEvolving;
    }

    [[nodiscard]] bool cell_center_metric_on (int lev) const noexcept
    {
        if (grid_kind != MeshType::UniformSpacing) { return true; }
        return lev >= 0 && lev < static_cast<int>(cell_center_metric_levels.size()) &&
               cell_center_metric_levels[lev] != 0;
    }
    amrex::Vector<int> cell_center_metric_levels;

    [[nodiscard]] bool relax_implicit_w (int lev) const noexcept
    {
        return level_has_subcycles(lev) && dampingSettings.damp_z_velocity &&
               dampingSettings.damping_method == DampingMethod::AcousticImplicit;
    }

    [[nodiscard]] bool relax_slow_implicit_w (int lev) const noexcept
    {
        if (level_has_subcycles(lev) || !dampingSettings.damp_z_velocity) { return false; }
        if (dampingSettings.damping_method == DampingMethod::OuterImplicit) { return true; }
        return !dampingSettings.damping_method_given &&
               compressibility_mode[lev] != CompressionMode::DensityEvolving;
    }

    [[nodiscard]] bool canopy_fast_active (int lev) const noexcept
    {
        return level_has_subcycles(lev) && canopy_subcycle;
    }

    [[nodiscard]] bool immersed_forcing_fast_active (int lev) const noexcept
    {
        return level_has_subcycles(lev) && immersed_forcing_subcycle;
    }

    bool perturb_active (int lev) const
    {
        return disturb_type[lev] == InjectionMode::Source ||
               disturb_type[lev] == InjectionMode::Direct ||
               disturb_type[lev] == InjectionMode::CPM ||
               disturb_type[lev] == InjectionMode::BUOYANT_W;
    }

    bool direct_perturb_active (int lev) const
    {
        return disturb_type[lev] == InjectionMode::Direct ||
               disturb_type[lev] == InjectionMode::CPM ||
               disturb_type[lev] == InjectionMode::BUOYANT_W;
    }

    bool source_perturb_active (int lev) const
    {
        return disturb_type[lev] == InjectionMode::Source;
    }

    bool wvel_perturb_active (int lev) const
    {
        return disturb_type[lev] == InjectionMode::BUOYANT_W;
    }

    bool uses_tke_family () const noexcept
    {
        return use_native_tke;
    }

    bool uses_tke_family (int lev) const
    {
        if (turbSettings.empty()) {
            return uses_tke_family();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            lev >= 0 && lev < static_cast<int>(turbSettings.size()),
            "SolverSettings::uses_tke_family(lev): level index out of range");
        return turbSettings[lev].uses_tke_family();
    }

    bool dycore_z_periodic_at (bool z_periodic_flag, int lev) const noexcept
    {
        if (!z_periodic_flag || !z_periodic_mesh_ok()) { return false; }
        if (compressibility_mode[lev] == CompressionMode::BaseDensityWeighted) { return true; }
        return compressibility_mode[lev] == CompressionMode::DensityEvolving &&
               stepping_scheme[lev] == IntegratorKind::RK3_NoSubcycle;
    }

    bool z_periodic_mesh_ok () const noexcept
    {
        return terrain_mode == TerrainKind::None &&
               grid_kind == MeshType::UniformSpacing &&
               buildings_repr_type == BuildingTreatment::None;
    }

    bool host_claims_vert_momentum_mixing () const noexcept
    {
        if (!turbSettings.empty()) {
            for (const auto& tc : turbSettings) {
                const bool host_claims_mixing = tc.uses_native_closure()
                                     ? tke_disables_momentum_transport(tke_momentum_transport)
                                     : !tc.pbl_handles_vertical_mix();
                if (!host_claims_mixing) { return false; }
            }
            return true;
        }
        if (!use_native_tke) { return !use_pbl_column_mix; }
        return tke_disables_momentum_transport(tke_momentum_transport);
    }

    bool host_claims_vert_momentum_mixing (int lev) const
    {
        if (turbSettings.empty()) {
            return host_claims_vert_momentum_mixing();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            lev >= 0 && lev < static_cast<int>(turbSettings.size()),
            "SolverSettings::host_claims_vert_momentum_mixing(lev): level index out of range");
        if (turbSettings[lev].uses_native_closure()) {
            return tke_disables_momentum_transport(tke_momentum_transport);
        }
        return !turbSettings[lev].pbl_handles_vertical_mix();
    }

    bool host_claims_vert_scalar_mixing () const noexcept
    {
        if (!turbSettings.empty()) {
            for (const auto& tc : turbSettings) {
                if (tc.pbl_handles_vertical_mix()) { return false; }
            }
            return true;
        }
        if (!use_native_tke && !use_pbl_column_mix) { return true; }
        return false;
    }

    bool host_claims_vert_scalar_mixing (int lev) const
    {
        if (turbSettings.empty()) {
            return host_claims_vert_scalar_mixing();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            lev >= 0 && lev < static_cast<int>(turbSettings.size()),
            "SolverSettings::host_claims_vert_scalar_mixing(lev): level index out of range");
        return !turbSettings[lev].pbl_handles_vertical_mix();
    }

    bool run_implicit_thermal_mixing (int lev) const
    {
        return implicit_thermal_mixing && host_claims_vert_scalar_mixing(lev);
    }

    bool run_implicit_moisture_mixing (int lev) const
    {
        return implicit_moisture_mixing && host_claims_vert_scalar_mixing(lev);
    }

    bool run_implicit_ke_mixing (int lev) const
    {
        return implicit_ke_mixing && host_claims_vert_scalar_mixing(lev);
    }

    bool run_implicit_momentum_mixing (int lev) const
    {
        return implicit_momentum_mixing && host_claims_vert_momentum_mixing(lev);
    }

    bool pbl_blocks_condensation () const noexcept
    {
        return uses_tke_family();
    }

    bool pbl_blocks_condensation (int lev) const
    {
        if (turbSettings.empty()) {
            return pbl_blocks_condensation();
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            lev >= 0 && lev < static_cast<int>(turbSettings.size()),
            "SolverSettings::pbl_blocks_condensation(lev): level index out of range");
        return turbSettings[lev].pbl_blocks_condensation();
    }

    bool perturbation_active_anywhere () const
    {
        for (const auto& type : disturb_type) {
            if (type == InjectionMode::Source ||
                type == InjectionMode::Direct ||
                type == InjectionMode::CPM ||
                type == InjectionMode::BUOYANT_W) {
                return true;
            }
        }
        return false;
    }

    int perturb_pbl_level_of (int lev) const
    {
        for (int source = lev-1; source >= 0; --source) {
            if (turbSettings[source].pbl_scheme != LayerScheme::None) { return source; }
        }
        for (int source = lev-1; source >= 0; --source) {
            const auto& tc = turbSettings[source];
            if (tc.large_eddy_model != SubgridType::None && !tc.planar_smag) { return source; }
        }
        return -1;
    }

    amrex::Vector<InjectionMode> disturb_type;
    bool perturb_auto{false};
    amrex::Real perturb_auto_period{amrex::Real(600.0)};
    amrex::Real perturb_auto_pbl_fraction{amrex::Real(0.9)};

    bool use_numeric_mixing{false};
    amrex::Real numeric_mixing_coeff{zero};

    FeedbackMode coupling_mode;
    MoistureScheme moist_physics_kind;
    int sbm_bin_count{4};
    int sbm_moment_order{1};
    int sbm_cloud_rain_cut{-1};
    bool sbm_amr_check_enable{false};
    bool sbm_amr_check_expect_zero_flow{false};
    bool sbm_amr_check_expect_split{false};
    bool sbm_amr_check_expect_empty_fine_rank{false};
    bool sbm_amr_check_unique_profile{false};
    bool sbm_amr_check_parent_store_fault{false};
    bool sbm_amr_check_regrid{false};
    bool sbm_amr_check_regrid_reject_fault{false};
    bool sbm_amr_check_uniform_ratio{false};
    bool sbm_probe_native_cloud_write{false};
    bool sbm_probe_donor_cfl{false};
    bool sbm_budget_audit{false};
    amrex::Vector<amrex::Real> sbm_bin_edges;
    amrex::Vector<amrex::Real> sbm_bin_pivots;
    amrex::Vector<amrex::Real> sbm_seed_state;
    amrex::Vector<amrex::Real> sbm_seed_state_upper;
    std::string collect_mixing_settings{"None"};
    amrex::Real sbm_particle_mix_kh{0};
    amrex::Real sbm_particle_mix_kv{0};
    bool sbm_particle_mix_terrain_check{false};
    WindParkKind turbine_array_type;
    TurbineArrayLocType turbine_array_loc_type;
    LandModelScheme land_model_type;
    BuiltUpType urban_model_type;
    amrex::Vector<int> urban_active_levels;
    RadiationKind radiation_type;

    [[nodiscard]] bool rad_uses_iface () const {
        return (radiation_type == RadiationKind::CORRELATED_K) || (radiation_type == RadiationKind::Simple);
    }

    [[nodiscard]] bool rad_feeds_landmodel () const {
        return (radiation_type == RadiationKind::CORRELATED_K) ||
               (radiation_type == RadiationKind::BiStream &&
                (land_model_type == LandModelScheme::MULTIPHYS || land_model_type == LandModelScheme::SLM));
    }

    bool use_coupled_sea = false;
    bool couple_currents = false;

    BoundaryLayerForcing boundary_layer_forcing;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> boundary_layer_pressure_grad;
    amrex::GpuArray<amrex::Real, AMREX_SPACEDIM> boundary_layer_geo_force;
    std::string boundary_layer_geo_wind_table;
    bool have_balanced_wind_profile {false};

    bool coriolis_var_on{false};

    int average_plane_axis {2};

    MoistureSlots humid_indices;

    bool moisture_strict_coupling {false};
    bool lagged_microphys_heating {false};

    std::string turbine_array_loc_table, turbine_array_spec_table, turbine_array_extra_table;
    std::string turbine_array_blade_table, turbine_array_airfoil_tables;
    amrex::Real sampling_distance_by_diameter = -one;
    amrex::Real turbine_disk_angle  = -one;
    amrex::Real turbine_array_x_shift = -one;
    amrex::Real turbine_array_y_shift = -one;

    amrex::Real boundary_nudge_weight = amrex::Real(10.0);

    bool use_meso_bdy_density = true;

    amrex::Real boundary_density_nudge_weight = amrex::Real(-1.0);

    int boundary_moisture_nudge_kind = 1;

    NodalTerrainScheme terrain_scheme {NodalTerrainScheme::Limited4};

    bool mesoinput_zlevels_from_file {true};

    bool interp_atmos_from_parent {false};

    bool forest_drag_enabled {false};

    bool        canopy_biophysics       {false};
    bool        canopy_biophysics_heat  {false};
    amrex::Real canopy_leaf_theta_fixed {-one};
    ForestTurbClosure canopyMixing;

    amrex::Real fixed_massflux_u = zero;
    amrex::Real fixed_massflux_v = zero;
    amrex::Real fixed_massflux_relax_time = one;
    amrex::Real fixed_massflux_layer_bottom = amrex::Real(-sentinel_large_value);
    amrex::Real fixed_massflux_layer_top = amrex::Real( sentinel_large_value);
    int fixed_massflux_k_bottom {0};
    int fixed_massflux_k_top {0};

    std::string packed_input_boundary_dir, packed_input_surface_dir;
    amrex::Real packed_input_interval_hrs = -one;
    bool packed_input_lateral_forcing = false;
    bool packed_input_surface_forcing = false;
    amrex::Real packed_input_lateral_absorb_strength = -one, forcing_lateral_sponge_length = -one;
    amrex::Real packed_input_top_absorb_strength = -one, forcing_z_high_sponge_length = -one;
    bool packed_input_top_absorb_damping = false;
    std::string packed_input_mask_check = "abort";

    bool io_cyclone_eye_tracker = false;
    amrex::Real cyclone_eye_latitude = -1e10, cyclone_eye_longitude = -1e10;

    bool is_ensemble_member_init = false;
    int n_ensemble_members = -1;
    amrex::Real ensemble_correlation_radius = -1.0;
    amrex::Real ensemble_perturb_amplitude = -1.0;
    std::string coarse_base_state_file;
};

#endif
