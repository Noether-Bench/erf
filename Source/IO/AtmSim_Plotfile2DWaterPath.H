#ifndef ATMSIM_DIAG2DWATERPATH_H_
#define ATMSIM_DIAG2DWATERPATH_H_

#include <string>

#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Vector.H>

#include "AtmSim_StateData.H"
#include "AtmSim_Plotfile2DCatalog.H"


namespace plotfile_slab
{

static constexpr int MaxCondensedPathSlots = 5;

struct CondensedPathDiag
{
    DiagnosticKey id;
    const char* name;
    int source_slot;
};

struct CondensedPathPlan
{
    int n = 0;
    amrex::GpuArray<int, MaxCondensedPathSlots> dst_comp{};
    amrex::GpuArray<int, MaxCondensedPathSlots> src_comp{};
};

amrex::Vector<CondensedPathDiag>
active_condensed_path_diags (const SolverSettings& solver_config);

bool is_condensed_path (DiagnosticKey id) noexcept;

bool is_condensed_path_label (const std::string& name);

amrex::Vector<std::string>
offered_diag_names (const SolverSettings& solver_config);

amrex::Vector<std::string>
offered_diag_names (const SolverSettings& solver_config,
                            bool has_sfc_layer_model);

amrex::Vector<std::string>
offered_diag_names (const SolverSettings& solver_config,
                            bool has_sfc_layer_model,
                            const amrex::Vector<std::string>& lsm_active_field_names);

CondensedPathPlan
pick_condensate_path_comps (const amrex::Vector<std::string>& plot_var_list,
                                          const SolverSettings& solver_config);

void fill_condensed_paths (amrex::MultiFab& dst,
                                 const amrex::MultiFab& cons,
                                 const CondensedPathPlan& selected,
                                 const amrex::Geometry& geom,
                                 const amrex::MultiFab& detJ);

}

#endif
