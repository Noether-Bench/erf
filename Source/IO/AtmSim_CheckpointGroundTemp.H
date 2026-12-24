#ifndef ATMSIM_CHECKPOINT_GROUND_TEMP_H_
#define ATMSIM_CHECKPOINT_GROUND_TEMP_H_

#include <cctype>
#include <iomanip>
#include <istream>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include <AMReX_Box.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Periodicity.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_RestartFieldLoader.H"
#include "ATMSIM_SkinTemperature.H"

namespace atmsim_checkpoint_surface_temperature {

constexpr int marker_format_version = 2;

constexpr const char* marker_file_name = "surface_temperature_contract";

constexpr const char* init_format_key = "legacy_surface_temperature_init_type";

inline void
save_terms_version (std::ostream& output)
{
    output << marker_format_version << "\n";
}

inline int
first_ground_temp_level (const std::string& checkpointname,
                                         const int finest_level)
{
    for (int lev = 0; lev <= finest_level; ++lev) {
        const bool has_sea_temp = atmsim_checkpoint::path_present_on_io(
            amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "SST_0_H"));
        const bool has_skin_temp = atmsim_checkpoint::path_present_on_io(
            amrex::MultiFabFileFullPrefix(lev, checkpointname, "Level_", "TSK_0_H"));
        if (has_sea_temp || has_skin_temp) {
            return lev;
        }
    }
    return -1;
}

enum class MarkerReadResult {
    Valid,
    Unparseable,
    UnsupportedVersion
};

enum class InitFileFormat {
    MESOInput,
    PreprocFiles,
    Unknown
};

enum class StoredTempKind {
    Absolute,
    ThetaValued,
    UntracedOrigin
};

inline InitFileFormat
parse_init_format_value (std::string value)
{
    for (char& character : value) {
        character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
    }
    if (value == "mesoinput") {
        return InitFileFormat::MESOInput;
    }
    if (value == "preprocfiles") {
        return InitFileFormat::PreprocFiles;
    }
    return InitFileFormat::Unknown;
}

inline const char*
init_format_name (const InitFileFormat type)
{
    switch (type) {
    case InitFileFormat::MESOInput:
        return "MESOInput";
    case InitFileFormat::PreprocFiles:
        return "PreprocFiles";
    default:
        return "unknown";
    }
}

inline MarkerReadResult
read_marker_version (std::istream& input, int& version)
{
    if (!(input >> version)) {
        return MarkerReadResult::Unparseable;
    }

    std::string extra;
    if (input >> extra) {
        return MarkerReadResult::Unparseable;
    }

    return (version >= 1 && version <= marker_format_version) ? MarkerReadResult::Valid
                                                          : MarkerReadResult::UnsupportedVersion;
}

inline InitFileFormat
parse_init_format_from_job_info (std::istream& input)
{
    constexpr const char* key = "sim.startup_mode";
    constexpr std::size_t key_char_count = 13;
    InitFileFormat result = InitFileFormat::Unknown;
    std::string line;

    while (std::getline(input, line)) {
        std::size_t pos = 0;
        while (pos < line.size() &&
               std::isspace(static_cast<unsigned char>(line[pos]))) {
            ++pos;
        }
        if (line.compare(pos, key_char_count, key) != 0) {
            continue;
        }
        pos += key_char_count;
        if (pos < line.size() && !std::isspace(static_cast<unsigned char>(line[pos])) &&
            line[pos] != '=') {
            continue;
        }
        while (pos < line.size() &&
               std::isspace(static_cast<unsigned char>(line[pos]))) {
            ++pos;
        }
        if (pos == line.size() || line[pos] != '=') {
            result = InitFileFormat::Unknown;
            continue;
        }
        ++pos;
        while (pos < line.size() &&
               std::isspace(static_cast<unsigned char>(line[pos]))) {
            ++pos;
        }

        std::string value;
        bool malformed = (pos == line.size());
        if (!malformed && line[pos] == '"') {
            ++pos;
            const std::size_t closing_quote_pos = line.find('"', pos);
            if (closing_quote_pos == std::string::npos) {
                malformed = true;
            } else {
                value = line.substr(pos, closing_quote_pos - pos);
                pos = closing_quote_pos + 1;
            }
        } else if (!malformed) {
            const std::size_t token_begin = pos;
            while (pos < line.size() &&
                   !std::isspace(static_cast<unsigned char>(line[pos]))) {
                ++pos;
            }
            value = line.substr(token_begin, pos - token_begin);
        }

        while (pos < line.size() &&
               std::isspace(static_cast<unsigned char>(line[pos]))) {
            ++pos;
        }
        if (malformed || pos != line.size()) {
            result = InitFileFormat::Unknown;
            continue;
        }

        result = parse_init_format_value(value);
    }

    return result;
}

inline StoredTempKind
classify_stored_ground_temp (const int stored_version,
                                     const bool has_ground_arrays,
                                     const InitFileFormat init_file_format)
{
    if (!has_ground_arrays || stored_version >= 2) {
        return StoredTempKind::Absolute;
    }
    if (stored_version == 1 || init_file_format == InitFileFormat::MESOInput) {
        return StoredTempKind::ThetaValued;
    }
    if (init_file_format == InitFileFormat::PreprocFiles) {
        return StoredTempKind::Absolute;
    }
    return StoredTempKind::UntracedOrigin;
}

enum class EvidenceKind {
    RunRecordFile,
    Assertion,
    None
};

struct GroundTempOrigin {
    int stored_version = 0;
    int first_stored_level    = -1;
    InitFileFormat source   = InitFileFormat::Unknown;
    EvidenceKind origin = EvidenceKind::None;
    InitFileFormat asserted = InitFileFormat::Unknown;
    StoredTempKind stored = StoredTempKind::Absolute;
};

inline GroundTempOrigin
resolve_ground_temp_origin (const int stored_version,
                                        const int first_stored_level,
                                        const InitFileFormat job_info_format,
                                        const InitFileFormat declared_source)
{
    GroundTempOrigin result;
    result.stored_version = stored_version;
    result.first_stored_level = first_stored_level;
    result.asserted = declared_source;
    if (job_info_format != InitFileFormat::Unknown) {
        result.source = job_info_format;
        result.origin = EvidenceKind::RunRecordFile;
    } else if (declared_source != InitFileFormat::Unknown) {
        result.source = declared_source;
        result.origin = EvidenceKind::Assertion;
    }
    result.stored = classify_stored_ground_temp(stored_version, first_stored_level >= 0,
                                                        result.source);
    return result;
}

enum class GroundTempRemap {
    None,
    InitFilePressure,
    CheckpointPressure,
    StopRun
};

struct GroundTempRemapPlan {
    GroundTempRemap method = GroundTempRemap::None;
    GroundTempOrigin provenance;
    std::string reason;
};

inline GroundTempRemapPlan
choose_surface_temperature_path (const GroundTempOrigin& provenance,
                                    const bool restart_reads_mesoinput,
                                    const std::string& checkpointname)
{
    GroundTempRemapPlan plan;
    plan.provenance = provenance;
    if (provenance.stored == StoredTempKind::Absolute) {
        return plan;
    }

    const std::string holds = "Restart checkpoint '" + checkpointname + "' holds SST_0/TSK_0 " +
                              "(from AMR level " + std::to_string(provenance.first_stored_level) + ")";
    const std::string set_declaration_text = "Set sim." + std::string(init_format_key) +
                                      " to the sim.startup_mode of the run that wrote it: ";
    plan.method = GroundTempRemap::StopRun;
    if (provenance.stored == StoredTempKind::UntracedOrigin) {
        plan.reason = holds + " without a surface-temperature contract marker, and its job_info "
                      "does not record the sim.startup_mode that wrote them. " + set_declaration_text +
                      "MESOInput, which stored them as potential temperature, or PreprocFiles, which "
                      "stored them as absolute temperature.";
        return plan;
    }

    switch (provenance.source) {
    case InitFileFormat::MESOInput:
        if (restart_reads_mesoinput) {
            plan.method = GroundTempRemap::InitFilePressure;
        } else {
            plan.reason = holds + " as potential temperature, which a MESOInput run converted with "
                          "the surface pressure (PSFC) of its mesoinput files. Recovering them "
                          "needs that PSFC: restart with sim.startup_mode = MESOInput, in a build "
                          "with ArrayFile, and the sim.nc_init_file_<lev> of the original run.";
        }
        break;
    case InitFileFormat::PreprocFiles:
        plan.method = GroundTempRemap::CheckpointPressure;
        break;
    case InitFileFormat::Unknown:
        plan.reason = holds + " as potential temperature (surface-temperature contract version " +
                      std::to_string(provenance.stored_version) + "), but its job_info does not "
                      "record the sim.startup_mode that converted them, so the surface pressure "
                      "they were converted with is not known. " + set_declaration_text +
                      "MESOInput, to use available mesoinput PSFC (fine-level regrids may be "
                      "approximate), or PreprocFiles, to migrate them approximately with restarted "
                      "ground pressure and parent ground pressure for aloft-only levels.";
        break;
    }
    return plan;
}

enum class GroundPressureOrigin {
    OwnLevelFile,
    ParentLevel,
    NoSourceFound
};

inline int
first_later_input_file (const std::vector<double>& file_start_times,
                               const double parent_start_time,
                               const double snapshot_time)
{
    for (int i = 1; i < static_cast<int>(file_start_times.size()); ++i) {
        if (file_start_times[i] <= parent_start_time + snapshot_time) { return i; }
    }
    return -1;
}

inline GroundPressureOrigin
mesoinput_pressure_origin (const int lev,
                                 const int own_input_file_count,
                                 const bool later_input_started,
                                 const bool level0_reads_lower_file,
                                 const bool has_own_lower_input,
                                 const bool parent_level_restored)
{
    if (lev == 0) {
        return (own_input_file_count > 0) ? GroundPressureOrigin::OwnLevelFile
                                        : GroundPressureOrigin::NoSourceFound;
    }
    const bool from_parent_level = (own_input_file_count == 0) ||
                                    (level0_reads_lower_file && !has_own_lower_input);
    if (from_parent_level) {
        return parent_level_restored ? GroundPressureOrigin::ParentLevel
                                       : GroundPressureOrigin::NoSourceFound;
    }
    return (own_input_file_count == 1 || !later_input_started)
               ? GroundPressureOrigin::OwnLevelFile
               : GroundPressureOrigin::NoSourceFound;
}

struct GroundTempUsage {
    const amrex::iMultiFab* land_flag = nullptr;
    bool have_sea_temp   = false;
    bool have_skin_temp   = false;
    bool drop_sst = false;
};

inline GroundTempUsage
restart_surface_temperature_scope (const amrex::iMultiFab* land_flag, const bool have_sea_temp,
                                 const bool have_skin_temp)
{
    return GroundTempUsage{land_flag, have_sea_temp, have_skin_temp,
                                 atmsim_surface_temperature::sea_is_ignored(false, have_skin_temp)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real
surface_pressure_or_parent (const bool ground_is_covered,
                          const amrex::Real ground_press_field,
                          const amrex::Real parent_base_pressure)
{
    return ground_is_covered ? ground_press_field : parent_base_pressure;
}

inline const char*
surface_field_label (const atmsim_surface_temperature::SkinTempOrigin source)
{
    return (source == atmsim_surface_temperature::SkinTempOrigin::tsk) ? "TSK" : "SST";
}

struct TemperatureConversionTally {
    int count     = 0;
    int border_fail_count = 0;
    int preserved = 0;
    int claimed   = 0;
    int i = 0;
    int j = 0;
    int land = 0;
    int used = 0;
    int ghost = 0;
    amrex::Real pottemp    = amrex::Real(0.0);
    amrex::Real pressure = amrex::Real(0.0);
};

inline TemperatureConversionTally
theta_to_absolute_temp (amrex::MultiFab& field,
                                   const atmsim_surface_temperature::SkinTempOrigin source,
                                   const GroundTempUsage& use,
                                   const amrex::MultiFab& pressure,
                                   const amrex::Real rdOverCp,
                                   const amrex::Periodicity& period)
{
    AMREX_ALWAYS_ASSERT(source != atmsim_surface_temperature::SkinTempOrigin::prescribed);
    AMREX_ALWAYS_ASSERT(!use.land_flag || (use.land_flag->boxArray() == field.boxArray() &&
                                       use.land_flag->DistributionMap() == field.DistributionMap()));
    amrex::Gpu::DeviceScalar<TemperatureConversionTally> d_tally(TemperatureConversionTally{});
    TemperatureConversionTally* fail = d_tally.dataPtr();
    const bool have_sea_temp = use.have_sea_temp;
    const bool have_skin_temp = use.have_skin_temp;
    const bool drop_sst = use.drop_sst;
    amrex::iMultiFab converted(field.boxArray(), field.DistributionMap(), 1,
                               field.nGrowVect());
    converted.setVal(0);

    for (amrex::MFIter mfi(field); mfi.isValid(); ++mfi) {
        const amrex::Box& vbx = mfi.validbox();
        const amrex::Array4<amrex::Real> f = field.array(mfi);
        const amrex::Array4<const amrex::Real> p = pressure.const_array(mfi);
        const amrex::Array4<const int> mask = (use.land_flag) ? use.land_flag->const_array(mfi)
                                                          : amrex::Array4<const int>{};
        const amrex::Array4<int> conversion_flag = converted.array(mfi);
        amrex::ParallelFor(vbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const amrex::Real pottemp = f(i,j,k);
            const amrex::Real p_s = p(i,j,k);
            amrex::Real temperature = pottemp;
            if (atmsim_surface_temperature::potential_to_temperature(pottemp, p_s, rdOverCp, temperature)) {
                f(i,j,k) = temperature;
                conversion_flag(i,j,k) = 1;
                return;
            }
            const int land = (mask) ? mask(i,j,k) : 1;
            const bool used = have_sea_temp &&
                              atmsim_surface_temperature::pick_temp_source(
                                  land != 0, have_skin_temp, drop_sst) == source;
            if (!used && !atmsim_surface_temperature::usable_temperature(pottemp)) {
                amrex::Gpu::Atomic::Add(&fail->preserved, 1);
                return;
            }
            amrex::Gpu::Atomic::Add(&fail->count, 1);
            if (amrex::Gpu::Atomic::CAS(&fail->claimed, 0, 1) == 0) {
                fail->i = i;
                fail->j = j;
                fail->land = land;
                fail->used = used ? 1 : 0;
                fail->ghost = 0;
                fail->pottemp = pottemp;
                fail->pressure = p_s;
            }
        });
    }

    for (amrex::MFIter mfi(field); mfi.isValid(); ++mfi) {
        const amrex::Box& vbx = mfi.validbox();
        const amrex::IntVect lo = vbx.smallEnd();
        const amrex::IntVect hi = vbx.bigEnd();
        const amrex::Array4<amrex::Real> f = field.array(mfi);
        const amrex::Array4<const amrex::Real> p = pressure.const_array(mfi);
        const amrex::Array4<const int> mask = (use.land_flag) ? use.land_flag->const_array(mfi)
                                                          : amrex::Array4<const int>{};
        const amrex::Array4<int> conversion_flag = converted.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (i >= lo[0] && i <= hi[0] && j >= lo[1] && j <= hi[1] &&
                k >= lo[2] && k <= hi[2]) {
                return;
            }
            const int li = amrex::min(amrex::max(i, lo[0]), hi[0]);
            const int lj = amrex::min(amrex::max(j, lo[1]), hi[1]);
            const int lk = amrex::min(amrex::max(k, lo[2]), hi[2]);
            const amrex::Real pottemp = f(i,j,k);
            const amrex::Real p_s = p(li,lj,lk);
            amrex::Real temperature = pottemp;
            if (atmsim_surface_temperature::potential_to_temperature(pottemp, p_s, rdOverCp, temperature)) {
                f(i,j,k) = temperature;
                conversion_flag(i,j,k) = 1;
                return;
            }

            if (!atmsim_surface_temperature::usable_temperature(pottemp)) {
                if (conversion_flag(li,lj,lk) != 0) {
                    f(i,j,k) = f(li,lj,lk);
                    conversion_flag(i,j,k) = 1;
                }
                return;
            }

            const int land = (mask) ? mask(li,lj,lk) : 1;
            const bool used = have_sea_temp &&
                              atmsim_surface_temperature::pick_temp_source(
                                  land != 0, have_skin_temp, drop_sst) == source;
            if (conversion_flag(li,lj,lk) != 0) {
                f(i,j,k) = f(li,lj,lk);
                conversion_flag(i,j,k) = 1;
                return;
            }

            const amrex::Real reference_theta = f(li,lj,lk);
            if (atmsim_surface_temperature::usable_temperature(reference_theta) &&
                pottemp == reference_theta) {
                return;
            }

            amrex::Gpu::Atomic::Add(&fail->count, 1);
            amrex::Gpu::Atomic::Add(&fail->border_fail_count, 1);
            if (amrex::Gpu::Atomic::CAS(&fail->claimed, 0, 1) == 0) {
                fail->i = i;
                fail->j = j;
                fail->land = land;
                fail->used = used ? 1 : 0;
                fail->ghost = 1;
                fail->pottemp = pottemp;
                fail->pressure = p_s;
            }
        });
    }
    amrex::Gpu::streamSynchronize();
    field.FillBoundary(period);
    return d_tally.dataValue();
}

inline void
abort_on_temp_conversion_error (const TemperatureConversionTally& fail,
                                    const atmsim_surface_temperature::SkinTempOrigin source,
                                    const std::string& what)
{
    const std::string name = surface_field_label(source);
    int counts[3] = {fail.count, fail.preserved, fail.border_fail_count};
    amrex::ParallelDescriptor::ReduceIntSum(counts, 3);
    const int count = counts[0];
    const int preserved = counts[1];
    const int ghosts = counts[2];
    if (preserved > 0) {
        amrex::Print() << what << ": kept " << preserved << " cells where the surface layer "
                       << "does not take the " << name << " as they are, placeholders without "
                       << "a finite, positive temperature\n";
    }
    if (count == 0) {
        return;
    }
    if (fail.count > 0) {
        std::ostringstream msg;
        msg << std::setprecision(10) << what << " [rank " << amrex::ParallelDescriptor::MyProc()
            << "]: " << fail.count << " cells cannot be converted; the first, (" << fail.i
            << "," << fail.j << "), a " << ((fail.ghost != 0) ? "ghost " : "")
            << ((fail.land != 0) ? "land" : "water") << " cell "
            << "where the surface layer " << ((fail.used != 0) ? "takes" : "does not take")
            << " the " << name << ", has pottemp = " << fail.pottemp << ", surface pressure = "
            << fail.pressure << " Pa\n";
        amrex::AllPrint() << msg.str() << std::flush;
    }
    amrex::ParallelDescriptor::Barrier();
    amrex::Abort(what + ": " + std::to_string(count) + " cells (" +
                 std::to_string(ghosts) + " ghosts) could not be converted to "
                 "absolute temperature (see above). A cell where the surface layer takes the " +
                 name + " needs a finite, positive potential temperature, and any cell that "
                 "holds one a finite, positive surface pressure to convert it with");
}

inline void
extend_edge_values (amrex::MultiFab& mf, const amrex::Geometry& geom)
{
    const amrex::Box& domain = geom.Domain();
    const amrex::IntVect dlo = domain.smallEnd();
    const amrex::IntVect dhi = domain.bigEnd();
    const bool periodic_x = geom.isPeriodic(0);
    const bool cyclic_y = geom.isPeriodic(1);
    const int ncomp = mf.nComp();
    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
        const amrex::Array4<amrex::Real> a = mf.array(mfi);
        amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const int ni = periodic_x ? i : amrex::min(amrex::max(i, dlo[0]), dhi[0]);
            const int nj = cyclic_y ? j : amrex::min(amrex::max(j, dlo[1]), dhi[1]);
            if (ni != i || nj != j) {
                for (int n = 0; n < ncomp; ++n) {
                    a(i,j,k,n) = a(ni,nj,k,n);
                }
            }
        });
    }
}

inline GroundTempOrigin
load_surface_temperature_record (const std::string& checkpointname,
                                     const int finest_level)
{
    int stored_version = 0;
    const std::string marker_path = checkpointname + "/" + marker_file_name;
    if (atmsim_checkpoint::path_present_on_io(marker_path)) {
        amrex::Vector<char> marker_text;
        amrex::ParallelDescriptor::ReadAndBcastFile(marker_path, marker_text);
        std::istringstream marker_reader(std::string(marker_text.dataPtr()),
                                         std::istringstream::in);
        const auto status = read_marker_version(marker_reader, stored_version);
        if (status == MarkerReadResult::Unparseable) {
            amrex::Abort("Unparseable surface-temperature contract marker in '" + marker_path + "'");
        }
        if (status == MarkerReadResult::UnsupportedVersion) {
            amrex::Abort("Unsupported surface-temperature contract version " +
                         std::to_string(stored_version) + " in '" + marker_path + "'");
        }
    }
    const int first_stored_level = first_ground_temp_level(checkpointname, finest_level);

    InitFileFormat job_info_format = InitFileFormat::Unknown;
    InitFileFormat declared_source = InitFileFormat::Unknown;
    if (classify_stored_ground_temp(stored_version, first_stored_level >= 0,
                                            InitFileFormat::Unknown) !=
        StoredTempKind::Absolute)
    {
        const std::string run_meta_path = checkpointname + "/job_info";
        if (atmsim_checkpoint::path_present_on_io(run_meta_path)) {
            amrex::Vector<char> run_meta_bytes;
            amrex::ParallelDescriptor::ReadAndBcastFile(run_meta_path, run_meta_bytes);
            std::istringstream job_info_reader(std::string(run_meta_bytes.dataPtr()),
                                               std::istringstream::in);
            job_info_format = parse_init_format_from_job_info(job_info_reader);
        }

        amrex::ParmParse pp_atmsim("sim");
        if (pp_atmsim.countval(init_format_key) > 0) {
            std::string value;
            pp_atmsim.get(init_format_key, value);
            declared_source = parse_init_format_value(value);
            if (declared_source == InitFileFormat::Unknown) {
                amrex::Abort("Invalid sim." + std::string(init_format_key) + " value '" +
                             value + "'; accepted values are MESOInput and PreprocFiles "
                             "(case-insensitive).");
            }
        }
    }

    const auto provenance = resolve_ground_temp_origin(
        stored_version, first_stored_level, job_info_format, declared_source);
    if (provenance.origin == EvidenceKind::Assertion) {
        amrex::Print() << "WARNING: checkpoint '" << checkpointname << "' does not record the "
                       << "sim.startup_mode that wrote its SST_0/TSK_0; trusting the explicit sim."
                       << init_format_key << " = " << init_format_name(declared_source)
                       << " assertion.\n";
    } else if (declared_source != InitFileFormat::Unknown && declared_source != job_info_format) {
        amrex::Print() << "WARNING: ignoring sim." << init_format_key << " = "
                       << init_format_name(declared_source) << ": checkpoint '"
                       << checkpointname << "' records sim.startup_mode = "
                       << init_format_name(job_info_format) << " in its job_info.\n";
    }
    return provenance;
}

}

#endif
