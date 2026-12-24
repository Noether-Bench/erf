#include "AtmSim_Plotfile2DSampledLevel.H"

#include <cctype>
#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <utility>
#include <unordered_set>

#include <AMReX_ParallelDescriptor.H>

namespace plotfile_slab
{

namespace
{

const char*
coord_unit_fallback (ProbedCoordinate coordinate) noexcept
{
    switch (coordinate) {
    case ProbedCoordinate::LevelIndex: return "1";
    case ProbedCoordinate::HeightAboveSeaLevel:   return "m";
    case ProbedCoordinate::HeightAboveGround:   return "m";
    case ProbedCoordinate::Pressure:    return "Pa";
    }
    return "";
}

const char*
coord_interp_fallback (ProbedCoordinate coordinate) noexcept
{
    switch (coordinate) {
    case ProbedCoordinate::LevelIndex: return "none";
    case ProbedCoordinate::HeightAboveSeaLevel:   return "linear";
    case ProbedCoordinate::HeightAboveGround:   return "linear";
    case ProbedCoordinate::Pressure:    return "linear";
    }
    return "";
}

bool ci_text_equal (const std::string& lhs, const char* rhs) noexcept
{
    if (lhs.size() != std::char_traits<char>::length(rhs)) {
        return false;
    }

    for (std::size_t i = 0; i < lhs.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
            std::tolower(static_cast<unsigned char>(rhs[i]))) {
            return false;
        }
    }

    return true;
}

std::string drop_trailing_zero_digits (std::string value)
{
    auto pos = value.find('.');
    if (pos == std::string::npos) {
        return value;
    }

    while (!value.empty() && value.back() == '0') {
        value.pop_back();
    }
    if (!value.empty() && value.back() == '.') {
        value.pop_back();
    }
    if (value.empty() || value == "-") {
        return "0";
    }
    return value;
}

std::string numeric_tag_text (amrex::Real value)
{
    std::ostringstream os;
    os.setf(std::ios::fixed, std::ios::floatfield);
    os.precision(8);
    os << value;

    std::string tag = drop_trailing_zero_digits(os.str());
    for (char& c : tag) {
        if (c == '.') {
            c = 'p';
        }
    }
    if (!tag.empty() && tag.front() == '-') {
        tag.front() = 'm';
    }
    return tag;
}

std::string duplicate_name_error (const std::string& name)
{
    std::ostringstream os;
    os << "Duplicate sampled-level output variable name '" << name << "'";
    return os.str();
}

std::string missing_key_error (const std::string& level_spec_name,
                                       const std::string& option_key)
{
    std::ostringstream os;
    os << "Sampled-level definition '" << level_spec_name << "' is missing required parameter '"
       << option_key << "'";
    return os.str();
}

}

const char*
probed_coord_text (ProbedCoordinate coordinate) noexcept
{
    switch (coordinate) {
    case ProbedCoordinate::LevelIndex: return "model_index";
    case ProbedCoordinate::HeightAboveSeaLevel:   return "height_msl";
    case ProbedCoordinate::HeightAboveGround:   return "altitude_above_ground";
    case ProbedCoordinate::Pressure:    return "pressure";
    }
    return "unknown";
}

const char*
probed_coord_tag (ProbedCoordinate coordinate) noexcept
{
    switch (coordinate) {
    case ProbedCoordinate::LevelIndex: return "k";
    case ProbedCoordinate::HeightAboveSeaLevel:   return "z_msl";
    case ProbedCoordinate::HeightAboveGround:   return "z_above_terrain";
    case ProbedCoordinate::Pressure:    return "p";
    }
    return "unknown";
}

const char*
probed_coord_default_units (ProbedCoordinate coordinate) noexcept
{
    return coord_unit_fallback(coordinate);
}

const char*
probed_coord_default_interp (ProbedCoordinate coordinate) noexcept
{
    return coord_interp_fallback(coordinate);
}

const char*
probed_interp_text (ProbedInterp interpolation) noexcept
{
    switch (interpolation) {
    case ProbedInterp::None:   return "none";
    case ProbedInterp::Linear: return "linear";
    }
    return "unknown";
}

ProbedCoordinate
parse_level_coordinate (const std::string& value)
{
    if (ci_text_equal(value, "model_index")) {
        return ProbedCoordinate::LevelIndex;
    }
    if (ci_text_equal(value, "height_msl")) {
        return ProbedCoordinate::HeightAboveSeaLevel;
    }
    if (ci_text_equal(value, "altitude_above_ground")) {
        return ProbedCoordinate::HeightAboveGround;
    }
    if (ci_text_equal(value, "pressure")) {
        return ProbedCoordinate::Pressure;
    }

    amrex::Abort("Unknown sampled-level coordinate '" + value + "'");
    return ProbedCoordinate::LevelIndex;
}

ProbedInterp
probed_interp_parse (const std::string& value)
{
    if (ci_text_equal(value, "none")) {
        return ProbedInterp::None;
    }
    if (ci_text_equal(value, "linear")) {
        return ProbedInterp::Linear;
    }

    amrex::Abort("Unknown sampled-level interpolation '" + value + "'");
    return ProbedInterp::None;
}

std::string
check_probed_coord_text (const std::string& level_spec_name,
                                    const std::string& value)
{
    if (ci_text_equal(value, "thetauniform")) {
        return probed_error_prefix(level_spec_name, "coordinate") +
               "thetauniform output needs a crossing policy";
    }

    if (ci_text_equal(value, "model_index") ||
        ci_text_equal(value, "height_msl") ||
        ci_text_equal(value, "altitude_above_ground") ||
        ci_text_equal(value, "pressure")) {
        return {};
    }

    return "Unknown sampled-level coordinate '" + value + "'";
}

std::string
probed_error_prefix (const std::string& level_spec_name,
                            const std::string& option_key)
{
    std::ostringstream os;
    os << "Sampled-level definition '" << level_spec_name << "' parameter '"
       << option_key << "': ";
    return os.str();
}

std::string
probed_level_value_text (amrex::Real value, const std::string& units)
{
    std::string tag = numeric_tag_text(value);
    if (!units.empty() && units != "1") {
        tag += units;
    }
    return tag;
}

std::string
compose_probed_var_name (const std::string& sampled_var_name,
                     ProbedCoordinate coordinate,
                     amrex::Real value,
                     const std::string& units)
{
    std::ostringstream os;
    os << sampled_var_name << "_" << probed_coord_tag(coordinate) << "_"
       << probed_level_value_text(value, units);
    return os.str();
}

std::string
check_probed_level_spec (const ProbedLevelSpec& level_spec)
{
    if (level_spec.name.empty()) {
        return "Sampled-level definition name is empty";
    }

    if (level_spec.fields.empty()) {
        return probed_error_prefix(level_spec.name, "fields") + "missing fields";
    }

    if (level_spec.values.empty()) {
        return probed_error_prefix(level_spec.name, "values") + "missing values";
    }

    const char* fallback_unit = probed_coord_default_units(level_spec.coordinate);
    if (level_spec.units.empty() || level_spec.units == fallback_unit) {
    } else if (level_spec.coordinate == ProbedCoordinate::Pressure &&
               (level_spec.units == "Pa" || level_spec.units == "hPa")) {
    } else {
        return probed_error_prefix(level_spec.name, "units") +
               "unsupported units '" + level_spec.units + "'";
    }

    const char* fallback_interp = probed_coord_default_interp(level_spec.coordinate);
    if (level_spec.interpolation == ProbedInterp::None) {
        if (std::string(fallback_interp) != "none") {
            return probed_error_prefix(level_spec.name, "interpolation") +
                   "unsupported interpolation 'none' for coordinate '" +
                   probed_coord_text(level_spec.coordinate) + "'";
        }
    } else if (level_spec.interpolation == ProbedInterp::Linear) {
        if (std::string(fallback_interp) == "none" && level_spec.coordinate == ProbedCoordinate::LevelIndex) {
            return probed_error_prefix(level_spec.name, "interpolation") +
                   "unsupported interpolation 'linear' for coordinate 'model_index'";
        }
    }

    if (level_spec.coordinate == ProbedCoordinate::LevelIndex) {
        for (const auto value : level_spec.values) {
            const auto rounded = std::nearbyint(value);
            if (std::abs(value - rounded) > amrex::Real(1.0e-12)) {
                return probed_error_prefix(level_spec.name, "values") +
                       "non-integer model_index value '" + std::to_string(value) + "'";
            }
        }
    }

    std::unordered_set<std::string> distinct_fields(level_spec.fields.begin(), level_spec.fields.end());
    const auto n_distinct_fields    = static_cast<int>(distinct_fields.size());
    const auto n_listed_fields = static_cast<int>(level_spec.fields.size());
    if (n_distinct_fields != n_listed_fields) {
        return probed_error_prefix(level_spec.name, "fields") +
               duplicate_name_error(level_spec.name);
    }

    return {};
}

ProbedLevelSpec
read_probed_level_spec (const std::string& level_spec_name,
                                const std::string& input_namespace)
{
    ProbedLevelSpec level_spec;
    level_spec.name = level_spec_name;

    amrex::ParmParse pp(input_namespace);
    const std::string base = "plot2d.level_spec." + level_spec_name + ".";

    std::string level_coordinate;
    if (!pp.queryAdd((base + "coordinate").c_str(), level_coordinate)) {
        amrex::Abort(missing_key_error(level_spec_name, "coordinate"));
    }
    const std::string coord_problem =
        check_probed_coord_text(level_spec_name, level_coordinate);
    if (!coord_problem.empty()) {
        amrex::Abort(coord_problem);
    }
    level_spec.coordinate = parse_level_coordinate(level_coordinate);

    if (pp.queryAdd((base + "units").c_str(), level_spec.units) == 0) {
        level_spec.units = probed_coord_default_units(level_spec.coordinate);
    }

    std::string interp_raw;
    if (pp.queryAdd((base + "interpolation").c_str(), interp_raw) == 0) {
        level_spec.interpolation =
            probed_interp_parse(probed_coord_default_interp(level_spec.coordinate));
    } else {
        level_spec.interpolation = probed_interp_parse(interp_raw);
    }

    pp.queryAdd((base + "no_data_value").c_str(), level_spec.no_data_value);

    int n_values = pp.countval((base + "values").c_str());
    if (n_values <= 0) {
        amrex::Abort(missing_key_error(level_spec_name, "values"));
    }
    level_spec.values.resize(n_values);
    pp.getarr((base + "values").c_str(), level_spec.values, 0, n_values);

    int n_fields = pp.countval((base + "fields").c_str());
    if (n_fields <= 0) {
        amrex::Abort(missing_key_error(level_spec_name, "fields"));
    }
    level_spec.fields.resize(n_fields);
    pp.getarr((base + "fields").c_str(), level_spec.fields, 0, n_fields);

    const std::string error = check_probed_level_spec(level_spec);
    if (!error.empty()) {
        amrex::Abort(error);
    }

    return level_spec;
}

amrex::Vector<std::string>
read_probed_level_names (const std::string& input_namespace,
                                    int which)
{
    amrex::Vector<std::string> names;
    amrex::ParmParse pp(input_namespace);

    const std::string spec_list_key = "plot2d_level_sets_" + std::to_string(which);
    if (!pp.contains(spec_list_key.c_str())) {
        return names;
    }

    const int n_specs = pp.countval(spec_list_key.c_str());
    names.resize(n_specs);
    pp.getarr(spec_list_key.c_str(), names, 0, n_specs);
    return names;
}

amrex::Vector<Diag2DOutputDescriptor>
build_probed_descs_from_specs (
    const amrex::Vector<ProbedLevelSpec>& level_specs,
    const amrex::Vector<std::string>& builtin_plot_vars,
    const SolverSettings& solver_config)
{
    amrex::Vector<Diag2DOutputDescriptor> descriptors;
    descriptors.reserve(builtin_plot_vars.size());

    std::unordered_set<std::string> used_out_names;

    for (const auto& name : builtin_plot_vars) {
        const auto* builtin_diag_ptr = lookup_diagnostic(name);
        if (builtin_diag_ptr == nullptr) {
            builtin_diag_ptr = lookup_dynamic_soil_diagnostic(name);
        }
        if (builtin_diag_ptr == nullptr) {
            amrex::Abort("Unknown built-in 2D plotfile diagnostic '" + name + "'");
        }

        Diag2DOutputDescriptor descriptor;
        descriptor.name = builtin_diag_ptr->name;
        descriptor.verbose_name = builtin_diag_ptr->verbose_name;
        descriptor.units = builtin_diag_ptr->units;
        descriptor.category = builtin_diag_ptr->category;
        descriptor.absent_field_policy = builtin_diag_ptr->absent_field_policy;
        descriptor.no_data_value =
            (descriptor.absent_field_policy == AbsentFieldPolicy::ZeroFillIfAbsent) ? amrex::Real(0.0)
                                                                                  : amrex::Real(-999.0);
        descriptor.builtin_diag_link = builtin_diag_ptr;

        if (!used_out_names.insert(descriptor.name).second) {
            amrex::Abort(duplicate_name_error(descriptor.name));
        }

        descriptors.push_back(std::move(descriptor));
    }

    for (const auto& level_spec : level_specs) {
        const auto field_pick = pick_probed_fields(level_spec.fields, solver_config);
        if (!field_pick.unavailable.empty()) {
            if (amrex::ParallelDescriptor::IOProcessor()) {
                for (const auto& sampled_var_name : field_pick.unavailable) {
                    amrex::Warning(probed_error_prefix(level_spec.name, "fields") +
                                   "skipping unavailable field '" + sampled_var_name + "'");
                }
            }
        }

        if (field_pick.accepted.empty()) {
            amrex::Abort(probed_error_prefix(level_spec.name, "fields") +
                         "all requested fields unavailable");
        }

        const std::string coord_unit_text = level_spec.units.empty()
            ? probed_coord_default_units(level_spec.coordinate)
            : level_spec.units;
        const std::string interp_label = probed_interp_text(level_spec.interpolation);
        const std::string standard_units =
            (level_spec.coordinate == ProbedCoordinate::Pressure && coord_unit_text == "hPa") ? "Pa"
                                                                                               : coord_unit_text;

        for (const auto& value : level_spec.values) {
            amrex::Real standard_value = value;
            if (level_spec.coordinate == ProbedCoordinate::Pressure &&
                coord_unit_text == "hPa") {
                standard_value = value * amrex::Real(100.0);
            }

            for (const auto& field : field_pick.accepted) {
                const std::string field_interp_name =
                    probed_field_is_immersed(field.id) ? "nearest" : interp_label;
                Diag2DOutputDescriptor descriptor;
                descriptor.name = compose_probed_var_name(field.name, level_spec.coordinate, value, coord_unit_text);
                descriptor.verbose_name = std::string(field.verbose_name) + " sampled on " +
                                       probed_coord_text(level_spec.coordinate) + " levels";
                descriptor.units = field.units;
                descriptor.category = DiagnosticGroup::InterpolatedLevel;
                descriptor.absent_field_policy = AbsentFieldPolicy::SentinelFillIfAbsent;
                descriptor.no_data_value = level_spec.no_data_value;
                descriptor.probed_level_meta = ProbedLevelInfo{
                    level_spec.name,
                    field.name,
                    ProbedVerticalInfo{
                        probed_coord_text(level_spec.coordinate),
                        value,
                        coord_unit_text,
                        standard_value,
                        standard_units,
                        field_interp_name
                    }
                };

                if (!used_out_names.insert(descriptor.name).second) {
                    amrex::Abort(duplicate_name_error(descriptor.name));
                }

                descriptors.push_back(std::move(descriptor));
            }
        }
    }

    return descriptors;
}

amrex::Vector<Diag2DOutputDescriptor>
build_probed_level_descriptors (const std::string& input_namespace,
                                        int which,
                                        const amrex::Vector<std::string>& builtin_plot_vars,
                                        const SolverSettings& solver_config)
{
    amrex::Vector<ProbedLevelSpec> level_specs;
    for (const auto& level_spec_name : read_probed_level_names(input_namespace, which)) {
        level_specs.push_back(read_probed_level_spec(level_spec_name, input_namespace));
    }

    return build_probed_descs_from_specs(level_specs,
                                                                   builtin_plot_vars,
                                                                   solver_config);
}

}
