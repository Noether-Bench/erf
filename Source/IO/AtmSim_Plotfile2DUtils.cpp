#include "AtmSim_Plotfile2DUtils.H"

#include <sstream>
#include <unordered_set>

namespace plotfile_slab
{

namespace
{

std::string join_name_list (const amrex::Vector<std::string>& names)
{
    if (names.empty()) {
        return "(none)";
    }

    std::ostringstream os;
    for (int i = 0; i < static_cast<int>(names.size()); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << names[i];
    }
    return os.str();
}

}

Diag2DVarChoice
pick_requested_diag2d_vars (const amrex::Vector<std::string>& requested,
                                 const amrex::Vector<std::string>& available)
{
    Diag2DVarChoice selection;

    std::unordered_set<std::string> asked_set(requested.begin(), requested.end());
    std::unordered_set<std::string> offered_set(available.begin(), available.end());
    std::unordered_set<std::string> reported_missing;

    for (const auto& name : available) {
        if (asked_set.count(name) != 0) {
            selection.accepted.push_back(name);
        }
    }

    for (const auto& name : requested) {
        if (offered_set.count(name) == 0) {
            if (reported_missing.insert(name).second) {
                selection.unavailable.push_back(name);
            }
        }
    }

    return selection;
}

std::string
unavailable_diag2d_message (const std::string& option_key,
                                        const std::string& missing_var_name,
                                        const amrex::Vector<std::string>& plottable_names)
{
    std::ostringstream os;
    os << "WARNING: Requested 2D plot variable '" << missing_var_name
       << "' from '" << option_key
       << "' is not available and will be skipped. Available built-in 2D plot variables are: "
       << join_name_list(plottable_names) << ".";
    return os.str();
}

std::string
label_diag2d_param (const std::string& input_namespace,
                              const std::string& option_key)
{
    if (input_namespace.empty()) {
        return option_key;
    }

    return input_namespace + "." + option_key;
}

std::string
describe_planar_count_error (int lev, int filled, int expected)
{
    std::ostringstream os;
    os << "Save2DPlotFile internal error at level " << lev
       << ": filled " << filled
       << " components but expected " << expected
       << ". The 2D plot variable list and fill blocks are inconsistent.";
    return os.str();
}

std::string
describe_bad_stream_index (int which)
{
    std::ostringstream os;
    os << "Save2DPlotFile received invalid stream index " << which
       << "; expected 1 or 2.";
    return os.str();
}

}
