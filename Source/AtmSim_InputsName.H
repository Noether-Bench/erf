#ifndef ATMSIM_INPUTS_NAME_H_
#define ATMSIM_INPUTS_NAME_H_

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

extern std::string input_file_name;

namespace
{
    std::string strip_blanks (std::string s)
    {
        auto b = s.find_first_not_of(" \t\r");
        if (b == std::string::npos) return "";

        auto e = s.find_last_not_of(" \t\r");
        return s.substr(b, e - b + 1);
    }
}

namespace atmsim_inputs_detail
{
    struct EntryRecord {
        std::string file;
        int source_line_no;
        std::string value;
        std::vector<int> includes;
    };

    struct ScanContext {
        std::unordered_map<std::string, EntryRecord> seen;
        std::vector<int> includes;
        std::vector<std::filesystem::path> include_stack;
        int next_include_id = 0;
        bool duplicates_found = false;
        std::string error;
    };

    inline std::string
    apply_path_prefix (const std::string& name)
    {
        const char* prefix = std::getenv("AMREX_INPUTS_FILE_PREFIX");
        if (prefix == nullptr || prefix[0] == 0) { return name; }
        std::string p(prefix);
        if (p.back() != '/') { p += '/'; }
        return p + name;
    }

    inline std::vector<std::string>
    split_value_list (const std::string& rhs)
    {
        std::vector<std::string> vals;
        std::size_t i = 0;
        while (i < rhs.size()) {
            if (rhs[i] == ' ' || rhs[i] == '\t' || rhs[i] == '\r') { ++i; continue; }
            if (rhs[i] == '"') {
                auto e = rhs.find('"', i + 1);
                if (e == std::string::npos) { e = rhs.size(); }
                vals.push_back(rhs.substr(i + 1, e - i - 1));
                i = e + 1;
            } else {
                auto e = rhs.find_first_of(" \t\r", i);
                if (e == std::string::npos) { e = rhs.size(); }
                vals.push_back(rhs.substr(i, e - i));
                i = e;
            }
        }
        return vals;
    }

    inline bool
    is_superseded (const EntryRecord& first, const std::vector<int>& includes)
    {
        if (first.includes.size() <= includes.size()) { return false; }
        for (std::size_t n = 0; n < includes.size(); ++n) {
            if (first.includes[n] != includes[n]) { return false; }
        }
        return true;
    }

    inline void
    scan_input_file (const std::string& input_path, ScanContext& state)
    {
        const std::string name = apply_path_prefix(input_path);
        std::ifstream ifs(name);

        if (!ifs.is_open()) {
            state.error = "Could not open inputs file: " + name;
            return;
        }
        std::error_code ec;
        auto canonical = std::filesystem::weakly_canonical(name, ec);
        if (ec) { canonical = std::filesystem::absolute(name); }
        for (const auto& f : state.include_stack) {
            if (f == canonical) {
                state.error = "The inputs file " + name + " includes itself (FILE = ...)";
                return;
            }
        }
        state.include_stack.push_back(canonical);
        state.includes.push_back(state.next_include_id++);

        static const std::regex if_regex(R"(^\s*#\s*if\s+\(?\s*AMREX_SPACEDIM\s*(>|<|==|>=|<=|!=)\s*([1-3])\s*\)?\s*$)");
        static const std::regex elif_regex(R"(^\s*#\s*elif\s+\(?\s*AMREX_SPACEDIM\s*(>|<|==|>=|<=|!=)\s*([1-3])\s*\)?\s*$)");
        static const std::regex else_regex(R"(^\s*#\s*else\s*$)");
        static const std::regex endif_regex(R"(^\s*#\s*endif\s*$)");
        static const std::regex if_gpu_regex(R"(^\s*#\s*ifdef\s+AMREX_USE_GPU\s*$)");
        static const std::regex if_not_gpu_regex(R"(^\s*#\s*ifndef\s+AMREX_USE_GPU\s*$)");
        static const std::regex section_header_regex(R"(^\[\s*([A-Za-z][A-Za-z0-9_.\-]*)\s*\]$)");
#ifdef AMREX_USE_GPU
        constexpr bool use_gpu = true;
#else
        constexpr bool use_gpu = false;
#endif
        auto dim_matches = [] (const std::smatch& sm) {
            const std::string op = sm[1].str();
            const int dim = std::stoi(sm[2].str());
            return (op == "<"  && AMREX_SPACEDIM <  dim) || (op == ">"  && AMREX_SPACEDIM >  dim) ||
                   (op == "==" && AMREX_SPACEDIM == dim) || (op == "<=" && AMREX_SPACEDIM <= dim) ||
                   (op == ">=" && AMREX_SPACEDIM >= dim) || (op == "!=" && AMREX_SPACEDIM != dim);
        };
        std::vector<bool> region_active;
        std::vector<bool> branch_taken;

        std::string table;
        std::string line;
        int source_line_no = 0;

        while (std::getline(ifs, line))
        {
            ++source_line_no;

            std::smatch sm;
            if (std::regex_match(line, if_gpu_regex) || std::regex_match(line, if_not_gpu_regex)) {
                const bool r = std::regex_match(line, if_gpu_regex) ? use_gpu : !use_gpu;
                region_active.push_back(r); branch_taken.push_back(r);
                continue;
            } else if (std::regex_match(line, sm, if_regex)) {
                const bool r = dim_matches(sm);
                region_active.push_back(r); branch_taken.push_back(r);
                continue;
            } else if (!region_active.empty() && std::regex_match(line, sm, elif_regex)) {
                const bool r = !branch_taken.back() && dim_matches(sm);
                region_active.back() = r;
                if (r) { branch_taken.back() = true; }
                continue;
            } else if (!region_active.empty() && std::regex_match(line, else_regex)) {
                region_active.back() = !branch_taken.back();
                branch_taken.back() = true;
                continue;
            } else if (!region_active.empty() && std::regex_match(line, endif_regex)) {
                region_active.pop_back(); branch_taken.pop_back();
                continue;
            }
            bool skip = false;
            for (bool r : region_active) { if (!r) { skip = true; } }
            if (skip) { continue; }

            auto comment_start_pos = line.find('#');
            if (comment_start_pos != std::string::npos) {
                line = line.substr(0, comment_start_pos);
            }

            line = strip_blanks(line);

            if (line.empty()) continue;

            if (std::regex_match(line, sm, section_header_regex)) {
                table = sm[1].str();
                continue;
            }

            auto equal_sign_pos = line.find('=');
            if (equal_sign_pos == std::string::npos) continue;

            const std::string def   = strip_blanks(line.substr(0, equal_sign_pos));
            const std::string value = strip_blanks(line.substr(equal_sign_pos + 1));
            const auto vals = split_value_list(value);

            if (def == amrex::ParmParse::FileKeyword && vals.size() == 1) {
                scan_input_file(vals.front(), state);
                if (!state.error.empty()) { break; }
                continue;
            }

            if (def == amrex::ParmParse::UnsetKeyword) {
                for (const auto& k : vals) { state.seen.erase(k); }
                continue;
            }

            const std::string key = table.empty() ? def : table + "." + def;
            auto it = state.seen.find(key);

            if (it == state.seen.end())
            {
                state.seen.emplace(key, EntryRecord{name, source_line_no, value, state.includes});
            }
            else if (is_superseded(it->second, state.includes))
            {
                it->second = EntryRecord{name, source_line_no, value, state.includes};
            }
            else
            {
                state.duplicates_found = true;

                amrex::Print()
                    << "\nDuplicate input detected:\n"
                    << "    Key         : " << key << "\n"
                    << "    First line  : " << it->second.source_line_no << " of " << it->second.file << "\n"
                    << "    Value       : " << it->second.value << "\n"
                    << "    Second line : " << source_line_no << " of " << name << "\n"
                    << "    Value       : " << value << "\n";
            }
        }

        state.includes.pop_back();
        state.include_stack.pop_back();
    }
}

inline void
VerifyUniqueInputs (const std::string& input_path)
{
    atmsim_inputs_detail::ScanContext state;
    atmsim_inputs_detail::scan_input_file(input_path, state);

    if (!state.error.empty()) {
        amrex::Abort(state.error);
    }
    if (state.duplicates_found)
    {
        amrex::Abort("Duplicate inputs detected in inputs file");
    }
}

#endif
