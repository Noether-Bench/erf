#ifndef ATMSIM_PROVENANCE_H_
#define ATMSIM_PROVENANCE_H_

#include <array>
#include <cstdint>
#include <ctime>
#include <string>
#include <string_view>
#include <vector>

namespace atmsim_provenance
{

constexpr int prov_schema_rev = 1;
constexpr const char* record_open_tag = "ATMSIM_PROVENANCE_BEGIN";
constexpr const char* record_close_tag = "ATMSIM_PROVENANCE_END";

enum class ChainState
{
    Complete,
    UpstreamIncomplete,
    AbsentJobFile,
    AbsentProvenanceBlock,
    CorruptProvenance,
    UnknownSchemaVersion,
    WrongArtifactKind
};

enum class ArtifactKind
{
    Checkpoint,
    PlanarPlotfile,
    Snapshot3D
};

enum class ProvenanceLoadStatus
{
    Valid,
    AbsentJobFile,
    AbsentProvenanceBlock,
    CorruptProvenance,
    UnknownSchemaVersion,
    WrongArtifactKind
};

struct RunProvenance
{
    int prov_schema_rev = atmsim_provenance::prov_schema_rev;
    std::string chain_root_guid;
    std::string run_guid;
    std::string parent_run_guid;
    std::vector<std::string> run_chain_guids;
    int resume_depth = 0;
    bool chain_intact = true;
    ChainState chain_state = ChainState::Complete;
    std::string source_file_guid;
    std::string source_file_path;
    std::string run_started_utc;
};

struct ArtifactMetadata
{
    std::string artifact_guid;
    ArtifactKind written_kind = ArtifactKind::Checkpoint;
    int written_step = -1;
    double written_time_seconds = 0.0;
    std::string artifact_written_utc;
};

struct ProvenanceEntry
{
    RunProvenance execution;
    ArtifactMetadata artifact;
};

struct ProvenanceDecodeResult
{
    ProvenanceLoadStatus status = ProvenanceLoadStatus::AbsentProvenanceBlock;
    ProvenanceEntry record;
    std::string diagnostic;

    [[nodiscard]] bool valid () const noexcept
    {
        return status == ProvenanceLoadStatus::Valid;
    }
};

using ProvenanceLoadResult = ProvenanceDecodeResult;

std::string format_guid4_bytes (const std::array<std::uint8_t, 16>& bytes);

bool is_well_formed_guid4 (std::string_view uuid);

std::string make_random_guid ();

std::string utc_timestamp_text (std::time_t time_value);

std::string now_utc_string ();

std::string encode_provenance_block (const ProvenanceEntry& record);

ProvenanceDecodeResult decode_provenance_block (std::string_view job_file_text);

ProvenanceLoadResult load_job_file (const std::string& job_file_path);

RunProvenance make_fresh_provenance (const std::string& run_guid,
                                                const std::string& run_started_utc);

RunProvenance make_resumed_provenance (const RunProvenance& current_run,
                                             const ProvenanceEntry& parent_record,
                                             const std::string& resume_source_path);

RunProvenance make_partial_resumed_provenance (const RunProvenance& current_run,
                                                         ProvenanceLoadStatus failure,
                                                         const std::string& resume_source_path);

const char* chain_state_text (ChainState status) noexcept;

const char* artifact_kind_name (ArtifactKind type) noexcept;

RunProvenance get_run_provenance ();

}

#endif
