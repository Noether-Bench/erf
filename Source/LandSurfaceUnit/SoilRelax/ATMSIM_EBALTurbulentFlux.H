#ifndef ATMSIM_EBAL_TURBULENT_FLUX_H_
#define ATMSIM_EBAL_TURBULENT_FLUX_H_


#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include <AtmSim_RadStruct.H>

enum class EBALFluxOrigin { LandModelHost, SurfaceBoundary, Default };

enum class EBALTurbulentFlux { TempFlux, VaporFlux };

[[nodiscard]] inline EBALFluxOrigin
select_ebal_flux_origin (bool land_model_field_present,
                        EbalTurbulentFluxSource source,
                        bool surf_layer_flux_present) noexcept
{
    if (land_model_field_present) { return EBALFluxOrigin::LandModelHost; }
    if (source == EbalTurbulentFluxSource::SurfaceBoundary && surf_layer_flux_present) {
        return EBALFluxOrigin::SurfaceBoundary;
    }
    return EBALFluxOrigin::Default;
}

EBALFluxOrigin
fill_ebal_turbulent_flux (amrex::MultiFab& ebal_flux,
                         EBALTurbulentFlux kind,
                         const amrex::MultiFab* land_model_field,
                         const amrex::MultiFab* surf_layer_flux,
                         int surface_level_index,
                         EbalTurbulentFluxSource source,
                         amrex::Real fallback);


void
fill_ebal_field_from_land (amrex::MultiFab& ebal_field,
                                  const amrex::MultiFab* field,
                                  amrex::Real fallback,
                                  amrex::Real scale = amrex::Real(1.0),
                                  const amrex::MultiFab* extra_field = nullptr);

#endif
