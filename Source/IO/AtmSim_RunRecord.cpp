#include "AtmSim_RunRecord.H"

#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <random>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace
{

using atmsim_provenance::ArtifactKind;
using atmsim_provenance::ChainState;
using atmsim_provenance::ProvenanceLoadStatus;

bool is_hex_digit (char c)
{
    return (c >= '0' && c <= '9') ||
           (c >= 'a' && c <= 'f') ||
           (c >= 'A' && c <= 'F');
}

bool has_guid_shape (std::string_view uuid)
{
    if (uuid.size() != 36) {
        return false;
    }
    for (std::size_t i = 0; i < uuid.size(); ++i) {
        const bool is_dash_slot = i == 8 || i == 13 || i == 18 || i == 23;
        if (is_dash_slot ? uuid[i] != '-' : !is_hex_digit(uuid[i])) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> tokenize_chain (std::string_view value)
{
    std::vector<std::string> result;
    std::size_t start = 0;
    while (start <= value.size()) {
        const std::size_t comma = value.find(',', start);
        const std::size_t end = comma == std::string_view::npos ? value.size() : comma;
        if (end == start) {
            return {};
        }
        result.emplace_back(value.substr(start, end - start));
        if (comma == std::string_view::npos) break;
        start = comma + 1;
    }
    return result;
}

bool parse_int (std::string_view text, int& value)
{
    try {
        std::size_t used = 0;
        const std::string input(text);
        const long parsed = std::stol(input, &used, 10);
        if (used != input.size() || parsed < std::numeric_limits<int>::min() ||
            parsed > std::numeric_limits<int>::max()) {
            return false;
        }
        value = static_cast<int>(parsed);
        return true;
    } catch (...) {
        return false;
    }
}

bool decode_double (std::string_view text, double& value)
{
    try {
        std::size_t used = 0;
        const std::string input(text);
        value = std::stod(input, &used);
        return used == input.size();
    } catch (...) {
        return false;
    }
}

bool decode_bool (std::string_view text, bool& value)
{
    if (text == "true") {
        value = true;
        return true;
    }
    if (text == "false") {
        value = false;
        return true;
    }
    return false;
}

bool decode_artifact_kind (std::string_view text, ArtifactKind& type)
{
    if (text == "checkpoint") {
        type = ArtifactKind::Checkpoint;
    } else if (text == "plotfile_2d") {
        type = ArtifactKind::PlanarPlotfile;
    } else if (text == "plotfile_3d") {
        type = ArtifactKind::Snapshot3D;
    } else {
        return false;
    }
    return true;
}

bool decode_chain_state (std::string_view text, ChainState& status)
{
    if (text == "complete") status = ChainState::Complete;
    else if (text == "incomplete_ancestor") status = ChainState::UpstreamIncomplete;
    else if (text == "missing_job_info") status = ChainState::AbsentJobFile;
    else if (text == "missing_provenance_block") status = ChainState::AbsentProvenanceBlock;
    else if (text == "malformed_provenance") status = ChainState::CorruptProvenance;
    else if (text == "unsupported_schema") status = ChainState::UnknownSchemaVersion;
    else if (text == "artifact_type_mismatch") status = ChainState::WrongArtifactKind;
    else return false;
    return true;
}

ChainState status_for_failure (ProvenanceLoadStatus status)
{
    switch (status) {
    case ProvenanceLoadStatus::AbsentJobFile: return ChainState::AbsentJobFile;
    case ProvenanceLoadStatus::AbsentProvenanceBlock: return ChainState::AbsentProvenanceBlock;
    case ProvenanceLoadStatus::CorruptProvenance: return ChainState::CorruptProvenance;
    case ProvenanceLoadStatus::UnknownSchemaVersion: return ChainState::UnknownSchemaVersion;
    case ProvenanceLoadStatus::WrongArtifactKind: return ChainState::WrongArtifactKind;
    case ProvenanceLoadStatus::Valid: break;
    }
    return ChainState::CorruptProvenance;
}

void share_string_from_io (std::string& value)
{
    const int io_rank = amrex::ParallelDescriptor::IOProcessorNumber();
    int length = amrex::ParallelDescriptor::IOProcessor()
               ? static_cast<int>(value.size()) : 0;
    amrex::ParallelDescriptor::Bcast(&length, 1, io_rank);
    value.resize(static_cast<std::size_t>(length));
    if (length > 0) {
        amrex::ParallelDescriptor::Bcast(value.data(), length, io_rank);
    }
}

std::string trim_carriage_return (std::string line)
{
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line;
}

bool check_record_fields (const atmsim_provenance::ProvenanceEntry& record, std::string& diagnostic)
{
    const auto& execution = record.execution;
    const auto& artifact = record.artifact;
    if (execution.prov_schema_rev != atmsim_provenance::prov_schema_rev) {
        diagnostic = "unsupported provenance schema";
        return false;
    }
    if (!atmsim_provenance::is_well_formed_guid4(execution.chain_root_guid) ||
        !atmsim_provenance::is_well_formed_guid4(execution.run_guid) ||
        (!execution.parent_run_guid.empty() &&
         !atmsim_provenance::is_well_formed_guid4(execution.parent_run_guid)) ||
        !atmsim_provenance::is_well_formed_guid4(artifact.artifact_guid)) {
        diagnostic = "provenance contains an invalid UUID";
        return false;
    }
    if (execution.run_chain_guids.empty()) {
        diagnostic = "execution lineage is empty";
        return false;
    }
    for (const auto& uuid : execution.run_chain_guids) {
        if (!atmsim_provenance::is_well_formed_guid4(uuid)) {
            diagnostic = "execution lineage contains an invalid UUID";
            return false;
        }
    }
    if (execution.run_chain_guids.back() != execution.run_guid) {
        diagnostic = "lineage does not end at execution UUID";
        return false;
    }
    if (execution.chain_intact) {
        if (execution.run_chain_guids.front() != execution.chain_root_guid ||
            execution.resume_depth != static_cast<int>(execution.run_chain_guids.size()) - 1 ||
            (execution.run_chain_guids.size() == 1 && !execution.parent_run_guid.empty()) ||
            (execution.run_chain_guids.size() > 1 &&
             execution.parent_run_guid != execution.run_chain_guids[execution.run_chain_guids.size()-2]) ||
            execution.chain_state != ChainState::Complete) {
            diagnostic = "complete lineage invariants failed";
            return false;
        }
    } else {
        if (execution.resume_depth != -1 ||
            execution.chain_state == ChainState::Complete ||
            (execution.run_chain_guids.size() == 1 && !execution.parent_run_guid.empty()) ||
            (execution.run_chain_guids.size() > 1 &&
             execution.parent_run_guid != execution.run_chain_guids[execution.run_chain_guids.size()-2])) {
            diagnostic = "incomplete lineage invariants failed";
            return false;
        }
    }
    if (!execution.source_file_guid.empty() &&
        !atmsim_provenance::is_well_formed_guid4(execution.source_file_guid)) {
        diagnostic = "source checkpoint UUID is invalid";
        return false;
    }
    if (execution.run_chain_guids.size() > 1 &&
        execution.source_file_guid.empty()) {
        diagnostic = "restart lineage has no source checkpoint UUID";
        return false;
    }
    if (!std::isfinite(artifact.written_time_seconds)) {
        diagnostic = "artifact time is not finite";
        return false;
    }
    if (artifact.written_step < 0 || execution.run_started_utc.empty() ||
        artifact.artifact_written_utc.empty()) {
        diagnostic = "required provenance value is empty or invalid";
        return false;
    }
    return true;
}

atmsim_provenance::ProvenanceDecodeResult failure (ProvenanceLoadStatus status,
                                               std::string diagnostic)
{
    atmsim_provenance::ProvenanceDecodeResult result;
    result.status = status;
    result.diagnostic = std::move(diagnostic);
    return result;
}

}

namespace atmsim_provenance
{

std::string format_guid4_bytes (const std::array<std::uint8_t, 16>& bytes)
{
    static constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(36);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) result.push_back('-');
        result.push_back(digits[(bytes[i] >> 4) & 0x0f]);
        result.push_back(digits[bytes[i] & 0x0f]);
    }
    return result;
}

bool is_well_formed_guid4 (std::string_view uuid)
{
    if (!has_guid_shape(uuid) || uuid[14] != '4') return false;
    const char variant = uuid[19];
    return variant == '8' || variant == '9' || variant == 'a' || variant == 'b' ||
           variant == 'A' || variant == 'B';
}

std::string make_random_guid ()
{
    std::array<std::uint8_t, 16> bytes{};
    bool generated = false;
    try {
        std::random_device random;
        for (auto& byte : bytes) byte = static_cast<std::uint8_t>(random());
        generated = true;
    } catch (...) {
        generated = false;
    }
    const auto now = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    const auto steady = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto address = reinterpret_cast<std::uintptr_t>(&bytes);
    if (!generated) {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::uint8_t>((now >> ((i % 8) * 8)) ^
                                                 (steady >> (((i + 3) % 8) * 8)) ^
                                                 (address >> ((i % sizeof(std::uintptr_t)) * 8)));
        }
    } else {
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            bytes[i] ^= static_cast<std::uint8_t>((now >> ((i % 8) * 8)) ^
                                                   (steady >> (((i + 3) % 8) * 8)) ^
                                                   (address >> ((i % sizeof(std::uintptr_t)) * 8)));
        }
    }
    bytes[6] = static_cast<std::uint8_t>((bytes[6] & 0x0f) | 0x40);
    bytes[8] = static_cast<std::uint8_t>((bytes[8] & 0x3f) | 0x80);
    return format_guid4_bytes(bytes);
}

std::string utc_timestamp_text (std::time_t time_value)
{
    std::tm utc{};
#if defined(_WIN32)
    epoch_to_utc_s(&utc, &time_value);
#else
    gmtime_r(&time_value, &utc);
#endif
    std::ostringstream out;
    out << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return out.str();
}

std::string now_utc_string ()
{
    return utc_timestamp_text(std::time(nullptr));
}

const char* chain_state_text (ChainState status) noexcept
{
    switch (status) {
    case ChainState::Complete: return "complete";
    case ChainState::UpstreamIncomplete: return "incomplete_ancestor";
    case ChainState::AbsentJobFile: return "missing_job_info";
    case ChainState::AbsentProvenanceBlock: return "missing_provenance_block";
    case ChainState::CorruptProvenance: return "malformed_provenance";
    case ChainState::UnknownSchemaVersion: return "unsupported_schema";
    case ChainState::WrongArtifactKind: return "artifact_type_mismatch";
    }
    return "malformed_provenance";
}

const char* artifact_kind_name (ArtifactKind type) noexcept
{
    switch (type) {
    case ArtifactKind::Checkpoint: return "checkpoint";
    case ArtifactKind::PlanarPlotfile: return "plotfile_2d";
    case ArtifactKind::Snapshot3D: return "plotfile_3d";
    }
    return "checkpoint";
}

std::string encode_provenance_block (const ProvenanceEntry& record)
{
    std::ostringstream out;
    out << record_open_tag << '\n';
    out << "prov_schema_rev=" << record.execution.prov_schema_rev << '\n';
    out << "chain_root_guid=" << record.execution.chain_root_guid << '\n';
    out << "run_guid=" << record.execution.run_guid << '\n';
    out << "parent_run_guid=" << record.execution.parent_run_guid << '\n';
    out << "run_chain_guids=";
    for (std::size_t i = 0; i < record.execution.run_chain_guids.size(); ++i) {
        if (i != 0) out << ',';
        out << record.execution.run_chain_guids[i];
    }
    out << '\n';
    out << "resume_depth=" << record.execution.resume_depth << '\n';
    out << "chain_intact=" << (record.execution.chain_intact ? "true" : "false") << '\n';
    out << "chain_state=" << chain_state_text(record.execution.chain_state) << '\n';
    out << "source_file_guid=" << record.execution.source_file_guid << '\n';
    out << "source_file_path=" << record.execution.source_file_path << '\n';
    out << "run_started_utc=" << record.execution.run_started_utc << '\n';
    out << "artifact_guid=" << record.artifact.artifact_guid << '\n';
    out << "written_kind=" << artifact_kind_name(record.artifact.written_kind) << '\n';
    out << "written_step=" << record.artifact.written_step << '\n';
    out << "written_time_seconds=" << std::setprecision(17)
        << record.artifact.written_time_seconds << '\n';
    out << "artifact_written_utc=" << record.artifact.artifact_written_utc << '\n';
    out << record_close_tag << '\n';
    return out.str();
}

ProvenanceDecodeResult decode_provenance_block (std::string_view text)
{
    enum class ScanPhase { AwaitingStart, Collecting, PastEnd };
    ScanPhase state = ScanPhase::AwaitingStart;
    std::vector<std::string> collected_lines;
    std::istringstream input{std::string(text)};
    std::string line;
    while (std::getline(input, line)) {
        line = trim_carriage_return(std::move(line));
        const bool opens_block = line == record_open_tag;
        const bool closes_block = line == record_close_tag;
        if (state == ScanPhase::AwaitingStart) {
            if (closes_block) {
                return failure(ProvenanceLoadStatus::CorruptProvenance,
                               "provenance end marker precedes begin marker");
            }
            if (opens_block) state = ScanPhase::Collecting;
        } else if (state == ScanPhase::Collecting) {
            if (opens_block) {
                return failure(ProvenanceLoadStatus::CorruptProvenance,
                               "provenance block has a nested begin marker");
            }
            if (closes_block) {
                state = ScanPhase::PastEnd;
            } else {
                collected_lines.push_back(line);
            }
        } else if (opens_block || closes_block) {
            return failure(ProvenanceLoadStatus::CorruptProvenance,
                           "job_info has multiple provenance blocks");
        }
    }
    if (state == ScanPhase::AwaitingStart) {
        return failure(ProvenanceLoadStatus::AbsentProvenanceBlock,
                       "job_info has no exact ATMSIM provenance block");
    }
    if (state == ScanPhase::Collecting) {
        return failure(ProvenanceLoadStatus::CorruptProvenance,
                       "provenance block has no matching end marker");
    }

    std::unordered_map<std::string, std::string> fields;
    static const std::unordered_set<std::string> required = {
        "prov_schema_rev", "chain_root_guid", "run_guid", "parent_run_guid",
        "run_chain_guids", "resume_depth", "chain_intact", "chain_state",
        "source_file_guid", "source_file_path", "run_started_utc",
        "artifact_guid", "written_kind", "written_step", "written_time_seconds",
        "artifact_written_utc"
    };
    for (const auto& entry_line : collected_lines) {
        if (entry_line.empty()) continue;
        const std::size_t equals = entry_line.find('=');
        if (equals == std::string::npos || equals == 0) {
            return failure(ProvenanceLoadStatus::CorruptProvenance,
                           "provenance line is not a key=value pair");
        }
        const std::string key = entry_line.substr(0, equals);
        if (required.count(key) != 0 && fields.count(key) != 0) {
            return failure(ProvenanceLoadStatus::CorruptProvenance,
                           "duplicate required provenance key: " + key);
        }
        if (required.count(key) != 0) fields.emplace(key, entry_line.substr(equals + 1));
    }
    ProvenanceDecodeResult result;
    int schema = 0;
    if (fields.count("prov_schema_rev") == 0 ||
        !parse_int(fields.at("prov_schema_rev"), schema)) {
        return failure(ProvenanceLoadStatus::CorruptProvenance, "invalid provenance prov_schema_rev");
    }
    if (schema != atmsim_provenance::prov_schema_rev) {
        return failure(ProvenanceLoadStatus::UnknownSchemaVersion, "unsupported provenance prov_schema_rev");
    }
    for (const auto& key : required) {
        if (fields.count(key) == 0) {
            return failure(ProvenanceLoadStatus::CorruptProvenance,
                           "missing required provenance key: " + key);
        }
    }
    result.record.execution.prov_schema_rev = schema;
    result.record.execution.chain_root_guid = fields.at("chain_root_guid");
    result.record.execution.run_guid = fields.at("run_guid");
    result.record.execution.parent_run_guid = fields.at("parent_run_guid");
    result.record.execution.run_chain_guids = tokenize_chain(fields.at("run_chain_guids"));
    if (result.record.execution.run_chain_guids.empty()) {
        return failure(ProvenanceLoadStatus::CorruptProvenance, "invalid run_chain_guids");
    }
    if (!parse_int(fields.at("resume_depth"), result.record.execution.resume_depth) ||
        !decode_bool(fields.at("chain_intact"), result.record.execution.chain_intact) ||
        !decode_chain_state(fields.at("chain_state"), result.record.execution.chain_state) ||
        !decode_artifact_kind(fields.at("written_kind"), result.record.artifact.written_kind) ||
        !parse_int(fields.at("written_step"), result.record.artifact.written_step) ||
        !decode_double(fields.at("written_time_seconds"), result.record.artifact.written_time_seconds)) {
        return failure(ProvenanceLoadStatus::CorruptProvenance, "invalid typed provenance field");
    }
    result.record.execution.source_file_guid = fields.at("source_file_guid");
    result.record.execution.source_file_path = fields.at("source_file_path");
    result.record.execution.run_started_utc = fields.at("run_started_utc");
    result.record.artifact.artifact_guid = fields.at("artifact_guid");
    result.record.artifact.artifact_written_utc = fields.at("artifact_written_utc");

    std::string diagnostic;
    if (!check_record_fields(result.record, diagnostic)) {
        return failure(ProvenanceLoadStatus::CorruptProvenance, std::move(diagnostic));
    }
    result.status = ProvenanceLoadStatus::Valid;
    return result;
}

ProvenanceLoadResult load_job_file (const std::string& path)
{
    int load_code = static_cast<int>(ProvenanceLoadStatus::Valid);
    std::string contents;
    if (amrex::ParallelDescriptor::IOProcessor()) {
        std::ifstream input(path, std::ios::in | std::ios::binary);
        if (!input.good()) {
            load_code = static_cast<int>(ProvenanceLoadStatus::AbsentJobFile);
        } else {
            contents.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
            if (!input.good() && !input.eof()) {
                load_code = static_cast<int>(ProvenanceLoadStatus::CorruptProvenance);
            }
        }
    }
    const int io_rank = amrex::ParallelDescriptor::IOProcessorNumber();
    amrex::ParallelDescriptor::Bcast(&load_code, 1, io_rank);
    share_string_from_io(contents);
    if (load_code != static_cast<int>(ProvenanceLoadStatus::Valid)) {
        return failure(static_cast<ProvenanceLoadStatus>(load_code),
                       load_code == static_cast<int>(ProvenanceLoadStatus::AbsentJobFile)
                           ? "job_info does not exist" : "job_info could not be read");
    }
    return decode_provenance_block(contents);
}

RunProvenance make_fresh_provenance (const std::string& run_guid,
                                                const std::string& run_started_utc)
{
    RunProvenance result;
    result.chain_root_guid = run_guid;
    result.run_guid = run_guid;
    result.run_chain_guids = {run_guid};
    result.run_started_utc = run_started_utc;
    return result;
}

RunProvenance make_resumed_provenance (const RunProvenance& current_run,
                                             const ProvenanceEntry& parent_record,
                                             const std::string& resume_source_path)
{
    RunProvenance result = current_run;
    const auto& parent = parent_record.execution;
    result.chain_root_guid = parent.chain_root_guid;
    result.parent_run_guid = parent.run_guid;
    result.run_chain_guids = parent.run_chain_guids;
    result.run_chain_guids.push_back(current_run.run_guid);
    result.source_file_guid = parent_record.artifact.artifact_guid;
    result.source_file_path = resume_source_path;
    if (parent.chain_intact) {
        result.resume_depth = parent.resume_depth + 1;
        result.chain_intact = true;
        result.chain_state = ChainState::Complete;
    } else {
        result.resume_depth = -1;
        result.chain_intact = false;
        result.chain_state = ChainState::UpstreamIncomplete;
    }
    return result;
}

RunProvenance make_partial_resumed_provenance (const RunProvenance& current_run,
                                                         ProvenanceLoadStatus provenance_read_error,
                                                         const std::string& resume_source_path)
{
    RunProvenance result = current_run;
    result.chain_root_guid = current_run.run_guid;
    result.parent_run_guid.clear();
    result.run_chain_guids = {current_run.run_guid};
    result.resume_depth = -1;
    result.chain_intact = false;
    result.chain_state = status_for_failure(provenance_read_error);
    result.source_file_guid.clear();
    result.source_file_path = resume_source_path;
    return result;
}

RunProvenance get_run_provenance ()
{
    static bool initialized = false;
    static RunProvenance invocation;
    if (!initialized) {
        std::string run_guid;
        std::string run_started_utc;
        if (amrex::ParallelDescriptor::IOProcessor()) {
            run_guid = make_random_guid();
            run_started_utc = now_utc_string();
        }
        share_string_from_io(run_guid);
        share_string_from_io(run_started_utc);
        invocation = make_fresh_provenance(run_guid, run_started_utc);
        initialized = true;
    }
    return invocation;
}

}
