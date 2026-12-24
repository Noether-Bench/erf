#include <AMReX_MultiFab.H>
#include <AMReX_ArrayLim.H>
#include <AMReX_GpuContainers.H>

#include <AtmSim_Constants.H>
#include <ATMSIM_STATE_LAW.H>
#include <AtmSim_IndexMap.H>
#include <ATMSIM_SourceTermHeaders.H>
#include <AtmSim_BuoyancyUtils.H>
#include <ATMSIM_EMBBOUND.H>

using namespace amrex;


void build_buoyancy (int lev,
                    const Vector<MultiFab>& S_data,
                    const MultiFab& primitive_state,
                    const MultiFab& qt,
                          MultiFab& buoy_force,
                    const Geometry geom,
                    const SolverSettings& solveConfig,
                    const MultiFab& background_state,
                    const int n_micro_vars,
                    const eb_& ebfact,
                    const int basedensityweighted)
{
    BL_PROFILE("build_buoyancy()");

    const    Array<Real,AMREX_SPACEDIM> gravitational_accel{zero, zero, -solveConfig.gravity};
    const GpuArray<Real,AMREX_SPACEDIM> gravity_device{gravitational_accel[0], gravitational_accel[1], gravitational_accel[2]};

    const int klo = geom.Domain().smallEnd()[2];
    const int khi = geom.Domain().bigEnd()[2] + 1;

    MultiFab r0 (background_state, make_alias, ReferenceProfile::base_density_comp , 1);
    MultiFab p0 (background_state, make_alias, ReferenceProfile::pbase_comp , 1);
    MultiFab th0(background_state, make_alias, ReferenceProfile::base_theta_comp, 1);
    MultiFab qv0(background_state, make_alias, ReferenceProfile::base_vapor_comp, 1);

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(buoy_force,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbz = mfi.tilebox();

        if (!solveConfig.dycore_z_periodic_at(geom.isPeriodic(2), lev)) {
            if (tbz.smallEnd(2) == klo) tbz.growLo(2,-1);
            if (tbz.bigEnd(2)   == khi) tbz.growHi(2,-1);
        }

        const Array4<const Real> & cell_values  = S_data[InteriorVarIds::cons].array(mfi);
        const Array4<const Real> & cell_primitives  = primitive_state.array(mfi);
        const Array4<const Real> &    total_water_arr  = qt.array(mfi);
        const Array4<      Real> & buoy_force_arr = buoy_force.array(mfi);

        const Array4<const Real>&  ref_density_arr =  r0.const_array(mfi);
        const Array4<const Real>&  ref_pressure_arr =  p0.const_array(mfi);
        const Array4<const Real>& theta_ref_arr = th0.const_array(mfi);
        const Array4<const Real>& qv_ref_arr = qv0.const_array(mfi);

        if (solveConfig.terrain_mode != TerrainKind::EB) {

            if ( basedensityweighted && (solveConfig.moist_physics_kind == MoistureScheme::None) )
            {
                ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    buoy_force_arr(i, j, k) = buoyancy_dry_relpert(i,j,k,gravity_device[2],
                                                                   ref_density_arr,theta_ref_arr,cell_values);
                });
            }
            else if ( basedensityweighted && (solveConfig.moist_physics_kind != MoistureScheme::None) )
            {
                ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    buoy_force_arr(i, j, k) = buoyancy_moist_theta_pert(i,j,k,n_micro_vars,gravity_device[2],
                                                                  ref_density_arr,theta_ref_arr,qv_ref_arr,cell_primitives,total_water_arr);
                });
            }
            else if ( !basedensityweighted && (solveConfig.moist_physics_kind == MoistureScheme::None) )
            {
                if (solveConfig.buoyancy_formulation[lev] == 1) {

                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_density_pert(i,j,k,gravity_device[2],
                                                                 ref_density_arr,qv_ref_arr,cell_values,total_water_arr);
                    });
                }
                else if (solveConfig.buoyancy_formulation[lev] == 2 || solveConfig.buoyancy_formulation[lev] == 3)
                {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_dry_temp_pert(i,j,k,gravity_device[2],
                                                                   ref_density_arr,ref_pressure_arr,theta_ref_arr,cell_values);
                    });
                }
                else if (solveConfig.buoyancy_formulation[lev] == 4)
                {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_dry_theta_pert(i,j,k,gravity_device[2],
                                                                    ref_density_arr,theta_ref_arr,cell_primitives);
                    });
                }
            }
            else
            {

                if ( (solveConfig.moist_physics_kind == MoistureScheme::WarmCloud) ||
                     (solveConfig.moist_physics_kind == MoistureScheme::SAM)            ||
                     (solveConfig.moist_physics_kind == MoistureScheme::BULK_NoPrecip_NoIce) )
                {
                    AMREX_ALWAYS_ASSERT(solveConfig.buoyancy_formulation[lev] == 1);
                }

                if (solveConfig.buoyancy_formulation[lev] == 1)
                {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_density_pert(i,j,k,gravity_device[2],
                                                                 ref_density_arr,qv_ref_arr,cell_values,total_water_arr);
                    });
                }
                else if (solveConfig.buoyancy_formulation[lev] == 2 || solveConfig.buoyancy_formulation[lev] == 3)
                {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_moist_temp_pert(i,j,k,n_micro_vars,gravity_device[2],
                                                                     ref_density_arr,theta_ref_arr,qv_ref_arr,ref_pressure_arr,
                                                                     cell_primitives,cell_values,total_water_arr);
                    });
                }
                else if (solveConfig.buoyancy_formulation[lev] == 4)
                {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_moist_theta_pert(i,j,k,n_micro_vars,gravity_device[2],
                                                                      ref_density_arr,theta_ref_arr,qv_ref_arr,cell_primitives,total_water_arr);
                    });
                }
            }

        } else {

            if ( basedensityweighted && (solveConfig.moist_physics_kind == MoistureScheme::None) ) {

                if (gravity_device[2]==0) {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = zero;
                    });
                } else {

                    Array4<const EBCellFlag> eb_cell_flags_arr = (ebfact.get_readonly_eb_factory())->getMultiEBCellFlagFab()[mfi].const_array();

                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_dry_relpert_eb(i,j,k,gravity_device[2],
                                                                          ref_density_arr,theta_ref_arr,cell_values,eb_cell_flags_arr);
                    });
                }
            }
            else
            {
                if (gravity_device[2]==0) {
                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = zero;
                    });
                } else {
                    AMREX_ASSERT( !basedensityweighted && (solveConfig.moist_physics_kind == MoistureScheme::None) && solveConfig.buoyancy_formulation[lev] == 1 );

                    Array4<const EBCellFlag> eb_cell_flags_arr = (ebfact.get_readonly_eb_factory())->getMultiEBCellFlagFab()[mfi].const_array();

                    ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                    {
                        buoy_force_arr(i, j, k) = buoyancy_density_pert_eb(i,j,k,gravity_device[2],
                                                                    ref_density_arr,qv_ref_arr,cell_values,total_water_arr,eb_cell_flags_arr);
                    });
                }
            }
        }
    }
}
