#ifndef ATMSIM_DIAG2DPROBED_LEVEL_H_
#define ATMSIM_DIAG2DPROBED_LEVEL_H_

#include <optional>
#include <string>

#include <AMReX_ParmParse.H>
#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include "AtmSim_Plotfile2DCatalog.H"
#include "ATMSIM_Diag2DProbedField.H"


namespace plotfile_slab
{

enum class ProbedCoordinate
{
    LevelIndex,
    HeightAboveSeaLevel,
    HeightAboveGround,
    Pressure
};

enum class ProbedInterp
{
    None,
    Linear
};

struct ProbedVerticalInfo
{
    std::string type;
    amrex::Real value = amrex::Real(0.0);
    std::string units;
    amrex::Real standard_value = amrex::Real(0.0);
    std::string standard_units;
    std::string interpolation;
};

struct ProbedLevelInfo
{
    std::string level_spec_name;
    std::string input_field;
    ProbedVerticalInfo vertical_info;
};

struct Diag2DOutputDescriptor
{
    std::string name;
    std::string verbose_name;
    std::string units;
    DiagnosticGroup category = DiagnosticGroup::InterpolatedLevel;
    AbsentFieldPolicy absent_field_policy = AbsentFieldPolicy::SentinelFillIfAbsent;
    amrex::Real no_data_value = amrex::Real(-999.0);
    const DiagnosticSpec* builtin_diag_link = nullptr;
    std::optional<ProbedLevelInfo> probed_level_meta;
};

struct ProbedLevelSpec
{
    std::string name;
    ProbedCoordinate coordinate = ProbedCoordinate::LevelIndex;
    std::string units;
    amrex::Vector<amrex::Real> values;
    amrex::Vector<std::string> fields;
    ProbedInterp interpolation = ProbedInterp::None;
    amrex::Real no_data_value = amrex::Real(-999.0);
};

const char* probed_coord_text (ProbedCoordinate coordinate) noexcept;
const char* probed_coord_tag (ProbedCoordinate coordinate) noexcept;
const char* probed_coord_default_units (ProbedCoordinate coordinate) noexcept;
const char* probed_coord_default_interp (ProbedCoordinate coordinate) noexcept;

const char* probed_interp_text (ProbedInterp interpolation) noexcept;
ProbedCoordinate parse_level_coordinate (const std::string& value);
ProbedInterp probed_interp_parse (const std::string& value);
std::string check_probed_coord_text (const std::string& level_spec_name,
                                                const std::string& value);

std::string probed_error_prefix (const std::string& level_spec_name,
                                       const std::string& option_key);

std::string probed_level_value_text (amrex::Real value, const std::string& units);
std::string compose_probed_var_name (const std::string& sampled_var_name,
                                ProbedCoordinate coordinate,
                                amrex::Real value,
                                const std::string& units);

std::string check_probed_level_spec (const ProbedLevelSpec& level_spec);

ProbedLevelSpec read_probed_level_spec (const std::string& level_spec_name,
                                                      const std::string& input_namespace);

amrex::Vector<std::string> read_probed_level_names (const std::string& input_namespace,
                                                               int which);

amrex::Vector<Diag2DOutputDescriptor> build_probed_descs_from_specs (
    const amrex::Vector<ProbedLevelSpec>& level_specs,
    const amrex::Vector<std::string>& builtin_plot_vars,
    const SolverSettings& solver_config);

amrex::Vector<Diag2DOutputDescriptor> build_probed_level_descriptors (
    const std::string& input_namespace,
    int which,
    const amrex::Vector<std::string>& builtin_plot_vars,
    const SolverSettings& solver_config);

}

#endif
