#ifndef ATMSIM_SNAPSHOT2DCLOUDYPBL_H_
#define ATMSIM_SNAPSHOT2DCLOUDYPBL_H_

#include <string>

#include <AMReX_MultiFab.H>
#include "AtmSim_StateData.H"
#include "AtmSim_NumConst.H"

namespace plotfile_slab {

struct CloudyPBLSettings
{
    amrex::Real inversion_base_z         = amrex::Real(50.0);
    amrex::Real inversion_top_z         = amrex::Real(5000.0);
    amrex::Real inversion_grad_floor      = amrex::Real(0.0);
    amrex::Real tke_cutoff_from_max     = amrex::Real(0.05);
    amrex::Real tke_search_top_z         = amrex::Real(5000.0);
    amrex::Real cloud_mixing_floor = amrex::Real(1.0e-5);
};

constexpr amrex::Real cloudy_pbl_nodata = amrex::Real(-999.0);

std::string
cloudy_pbl_settings_error (const CloudyPBLSettings& parameters);

CloudyPBLSettings read_cloudy_layer_params ();

void report_cloudy_pbl_params (const CloudyPBLSettings& parameters);

bool pblh_tke_supported (const SolverSettings& solver_config) noexcept;

bool cloud_heights_supported (const MoistureSlots& indices) noexcept;

void compute_cloudy_pbl (amrex::MultiFab& dst,
                      int inversion_height_comp,
                      int pbl_height_tke_comp,
                      int cloud_ceiling_comp,
                      int cloud_floor_comp,
                      const amrex::MultiFab& cons,
                      const amrex::MultiFab& z_phys_nd,
                      const amrex::MultiFab& z_surface_node,
                      const MoistureSlots& indices,
                      const CloudyPBLSettings& parameters,
                      int klo,
                      int khi,
                      const amrex::MultiFab* hydrostatic_pressure = nullptr);

}
#endif
