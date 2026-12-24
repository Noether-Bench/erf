#ifndef ATMSIM_TIMED_BINARY_INPUT_H_
#define ATMSIM_TIMED_BINARY_INPUT_H_


#include <AMReX.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace timed_binary_input {

inline long
epoch_day_count (long y, long m, long d)
{
    y -= (!((m <= 2)) ? (0) : (1));
    const long era = (y >= 0 ? y : y - 399) / 400;
    const long yoe = y - era * 400;
    const long doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

inline bool
parse_hours_from_name (const std::string& path, double& hours)
{
    static const std::regex pattern(R"((\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})(?:_(\d{3}))?\.bin$)");
    const std::string name = std::filesystem::path(path).filename().string();
    std::smatch m;
    if (!std::regex_search(name, m, pattern)) { return false; }
    const long day = epoch_day_count(std::stol(m[1]), std::stol(m[2]), std::stol(m[3]));
    hours = 24.0 * double(day) + std::stod(m[4]) + std::stod(m[5]) / 60.0;
    if (m[6].matched) { hours += std::stod(m[6]); }
    return true;
}

inline std::vector<std::string>
list_binary_files (const std::string& folder, double step_hours, const std::string& key)
{
    namespace fs = std::filesystem;
    if (!fs::exists(folder) || !fs::is_directory(folder)) {
        amrex::Abort(key + ": the folder '" + folder + "' does not exist or is not a directory");
    }

    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(folder)) {
        if (!entry.is_regular_file()) { continue; }
        const std::string name = entry.path().filename().string();
        if (name.size() >= 4 && name.substr(name.size() - 4) == ".bin") {
            files.push_back(entry.path().string());
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        amrex::Abort(key + ": no .bin files in the folder '" + folder + "'");
    }

    static std::set<std::string> checked;
    if (checked.insert(folder).second) {
        std::vector<double> t(files.size());
        bool all_names_timed = true;
        for (std::size_t n = 0; n < files.size() && all_names_timed; ++n) {
            all_names_timed = parse_hours_from_name(files[n], t[n]);
        }
        if (!all_names_timed) {
            amrex::Print() << "WARNING: " << key << ": the names of the files in '" << folder
                           << "' do not all end in YYYY_MM_DD_HH_MM.bin, so their times are not checked;"
                           << " they are taken in alphabetical order, one every " << step_hours
                           << " hours" << std::endl;
        } else {
            for (std::size_t n = 1; n < files.size(); ++n) {
                if (std::abs((t[n] - t[n-1]) - step_hours) > 1.e-6) {
                    amrex::Abort(key + ": the files are taken one every sim.custom_binary.data_interval_in_hrs = " +
                                 std::to_string(step_hours) + " hours, in alphabetical order, but by their names " +
                                 fs::path(files[n-1]).filename().string() + " and " +
                                 fs::path(files[n]).filename().string() + " are " +
                                 std::to_string(t[n] - t[n-1]) + " hours apart.  Check that the folder holds "
                                 "one source's files, with none missing and no others.");
                }
            }
        }
    }
    return files;
}

}

#endif
