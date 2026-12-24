#include "ATMSIM_Snapshot2DMetadata.H"

#include <fstream>
#include <sstream>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Utility.H>

namespace plotfile_slab
{

namespace
{

void put_escaped_codepoint (std::string& out, unsigned char c)
{
    static constexpr char hex_glyphs[] = "0123456789abcdef";

    out += "\\u00";
    out += hex_glyphs[(c >> 4) & 0x0f];
    out += hex_glyphs[c & 0x0f];
}

void put_json_quoted (std::ostringstream& os, const std::string& value)
{
    os << '\"' << json_escape_text(value) << '\"';
}

void put_probed_level_block (std::ostringstream& os,
                                    const ProbedLevelInfo& metadata)
{
    os << "      \"input_field\": ";
    put_json_quoted(os, metadata.input_field);
    os << ",\n";
    os << "      \"vertical_info\": {\n";
    os << "        \"type\": ";
    put_json_quoted(os, metadata.vertical_info.type);
    os << ",\n";
    os << "        \"value\": " << metadata.vertical_info.value << ",\n";
    os << "        \"units\": ";
    put_json_quoted(os, metadata.vertical_info.units);
    os << ",\n";
    os << "        \"standard_value\": " << metadata.vertical_info.standard_value << ",\n";
    os << "        \"standard_units\": ";
    put_json_quoted(os, metadata.vertical_info.standard_units);
    os << ",\n";
    os << "        \"interpolation\": ";
    put_json_quoted(os, metadata.vertical_info.interpolation);
    os << "\n";
    os << "      }\n";
}

void emit_var_record (std::ostringstream& os,
                             const Diag2DOutputDescriptor& descriptor,
                             int plot_comp_slot,
                             bool is_final_entry)
{
    os << "    {\n";
    os << "      \"plot_comp_slot\": " << plot_comp_slot << ",\n";
    os << "      \"name\": ";
    put_json_quoted(os, descriptor.name);
    os << ",\n";
    os << "      \"verbose_name\": ";
    put_json_quoted(os, descriptor.verbose_name);
    os << ",\n";
    os << "      \"units\": ";
    put_json_quoted(os, descriptor.units);
    os << ",\n";
    os << "      \"category\": ";
    put_json_quoted(os, category_label(descriptor.category));
    os << ",\n";
    os << "      \"absent_field_policy\": ";
    put_json_quoted(os, nodata_policy_label(descriptor.absent_field_policy));
    os << ",\n";
    os << "      \"no_data_value\": ";
    if (descriptor.probed_level_meta) {
        os << descriptor.no_data_value;
    } else {
        os << nodata_value_json(descriptor.absent_field_policy);
    }
    if (descriptor.probed_level_meta) {
        os << ",\n";
        put_probed_level_block(os, *descriptor.probed_level_meta);
    } else {
        os << "\n";
    }
    os << "    }";
    if (!is_final_entry) {
        os << ",";
    }
    os << "\n";
}

}

const char*
category_label (DiagnosticGroup category) noexcept
{
    switch (category) {
    case DiagnosticGroup::Geometry:        return "Geometry";
    case DiagnosticGroup::SurfaceBoundary:     return "SurfaceBoundary";
    case DiagnosticGroup::RadiativeTransfer:        return "RadiativeTransfer";
    case DiagnosticGroup::SurfaceExchange:      return "SurfaceExchange";
    case DiagnosticGroup::PBL:              return "PBL";
    case DiagnosticGroup::SurfaceConditions:     return "SurfaceConditions";
    case DiagnosticGroup::SurfaceFallout:    return "SurfaceFallout";
    case DiagnosticGroup::ColumnTotals:   return "ColumnTotals";
    case DiagnosticGroup::LandModelHost:      return "LandModelHost";
    case DiagnosticGroup::LowLevel:      return "LowLevel";
    case DiagnosticGroup::InterpolatedLevel:     return "InterpolatedLevel";
    }

    amrex::Abort("Unhandled DiagnosticGroup in 2D metadata writer");
    return "";
}

const char*
nodata_policy_label (AbsentFieldPolicy policy) noexcept
{
    switch (policy) {
    case AbsentFieldPolicy::NeverMissing:            return "NeverMissing";
    case AbsentFieldPolicy::ZeroFillIfAbsent:     return "ZeroFillIfAbsent";
    case AbsentFieldPolicy::SentinelFillIfAbsent: return "SentinelFillIfAbsent";
    }

    amrex::Abort("Unhandled AbsentFieldPolicy in 2D metadata writer");
    return "";
}

std::string
nodata_value_json (AbsentFieldPolicy policy)
{
    switch (policy) {
    case AbsentFieldPolicy::NeverMissing:            return "null";
    case AbsentFieldPolicy::ZeroFillIfAbsent:     return "0";
    case AbsentFieldPolicy::SentinelFillIfAbsent: return "-999";
    }

    amrex::Abort("Unhandled AbsentFieldPolicy in 2D metadata writer");
    return {};
}

std::string
json_escape_text (const std::string& value)
{
    std::string escaped;
    escaped.reserve(value.size() + 8);

    for (unsigned char c : value) {
        switch (c) {
        case '\"': escaped += "\\\""; break;
        case '\\': escaped += "\\\\"; break;
        case '\n': escaped += "\\n"; break;
        case '\t': escaped += "\\t"; break;
        case '\r': escaped += "\\r"; break;
        default:
            if (c < 0x20) {
                put_escaped_codepoint(escaped, c);
            } else {
                escaped.push_back(static_cast<char>(c));
            }
            break;
        }
    }

    return escaped;
}

std::string
sidecar_json_path (const std::string& plotfilename)
{
    return plotfilename + "/2DMetadata.json";
}

std::string
render_metadata_json (const amrex::Vector<std::string>& varnames)
{
    amrex::Vector<Diag2DOutputDescriptor> descriptors;
    descriptors.reserve(varnames.size());

    for (const auto& name : varnames) {
        const auto* builtin_diag_ptr = lookup_diagnostic(name);
        if (builtin_diag_ptr == nullptr) {
            builtin_diag_ptr = lookup_dynamic_soil_diagnostic(name);
        }
        if (builtin_diag_ptr == nullptr) {
            amrex::Abort("2D metadata requested for unknown diagnostic '" + name + "'");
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
        descriptors.push_back(std::move(descriptor));
    }

    return render_metadata_json(descriptors);
}

std::string
render_metadata_json (const amrex::Vector<Diag2DOutputDescriptor>& descriptors)
{
    std::ostringstream os;
    os << "{\n";
    os << "  \"format_version\": 2,\n";
    os << "  \"kind\": \"ATMSIM 2D plotfile metadata\",\n";
    os << "  \"n_variables\": " << static_cast<int>(descriptors.size()) << ",\n";
    os << "  \"variables\": [\n";

    for (int i = 0; i < static_cast<int>(descriptors.size()); ++i) {
        emit_var_record(os, descriptors[i], i, i == static_cast<int>(descriptors.size()) - 1);
    }

    os << "  ]\n";
    os << "}\n";
    return os.str();
}

void
save_snapshot_sidecar (const std::string& plotfilename,
                        const amrex::Vector<std::string>& varnames)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) {
        return;
    }

    const std::string filename = sidecar_json_path(plotfilename);
    std::ofstream outfile(filename, std::ios::out | std::ios::trunc);
    if (!outfile.good()) {
        amrex::FileOpenFailed(filename);
    }

    outfile << render_metadata_json(varnames);
    if (!outfile.good()) {
        amrex::FileOpenFailed(filename);
    }
}

void
save_snapshot_sidecar (const std::string& plotfilename,
                        const amrex::Vector<Diag2DOutputDescriptor>& descriptors)
{
    if (!amrex::ParallelDescriptor::IOProcessor()) {
        return;
    }

    const std::string filename = sidecar_json_path(plotfilename);
    std::ofstream outfile(filename, std::ios::out | std::ios::trunc);
    if (!outfile.good()) {
        amrex::FileOpenFailed(filename);
    }

    outfile << render_metadata_json(descriptors);
    if (!outfile.good()) {
        amrex::FileOpenFailed(filename);
    }
}

}
