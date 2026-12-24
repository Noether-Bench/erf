#ifndef ATMSIM_DIAG2DPRECIP_H_
#define ATMSIM_DIAG2DPRECIP_H_

#include <string>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include "AtmSim_StateData.H"
#include "AtmSim_Plotfile2DCatalog.H"
#include "ATMSIM_SurfaceRainfall.H"


namespace plotfile_slab
{

static constexpr int MaxPrecipAccumSlots = 6;

struct PrecipAccumSelection
{
    int n = 0;
    amrex::GpuArray<int, MaxPrecipAccumSlots> dst_comp{};
    amrex::GpuArray<DiagnosticKey, MaxPrecipAccumSlots> id{};
};

bool is_precip_accum_id (DiagnosticKey id) noexcept;

bool is_precip_accum_label (const std::string& name);

bool precip_accum_supported (DiagnosticKey id,
                                         const MoistureSlots& humid_indices) noexcept;

PrecipAccumSelection
pick_precip_accum_comps (const amrex::Vector<std::string>& plot_var_list,
                                                const SfcPrecipAccumFields& sources);

void write_precip_accum_fields (amrex::MultiFab& dst,
                                       const SfcPrecipAccumFields& sources,
                                       const PrecipAccumSelection& selected,
                                       const int klo);

}

#endif
