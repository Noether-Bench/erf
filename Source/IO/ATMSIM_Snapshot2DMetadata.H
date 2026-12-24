#ifndef ATMSIM_SNAPSHOT2DMETADATA_H_
#define ATMSIM_SNAPSHOT2DMETADATA_H_

#include <string>

#include <AMReX_Vector.H>

#include "AtmSim_Plotfile2DCatalog.H"
#include "AtmSim_Plotfile2DSampledLevel.H"


namespace plotfile_slab
{

const char* category_label (DiagnosticGroup category) noexcept;
const char* nodata_policy_label (AbsentFieldPolicy policy) noexcept;

std::string nodata_value_json (AbsentFieldPolicy policy);

std::string json_escape_text (const std::string& value);

std::string render_metadata_json (const amrex::Vector<Diag2DOutputDescriptor>& descriptors);
std::string render_metadata_json (const amrex::Vector<std::string>& varnames);

std::string sidecar_json_path (const std::string& plotfilename);

void save_snapshot_sidecar (const std::string& plotfilename,
                             const amrex::Vector<Diag2DOutputDescriptor>& descriptors);

void save_snapshot_sidecar (const std::string& plotfilename,
                             const amrex::Vector<std::string>& varnames);

}

#endif
