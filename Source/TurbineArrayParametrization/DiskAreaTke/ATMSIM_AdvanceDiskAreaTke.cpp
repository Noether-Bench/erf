#include <AtmSim_WindFarmTkeDrag.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_LengthScaleCellSize.H>
#include <cmath>
#include <AtmSim_NumConst.H>
#include <AtmSim_Interpolation_1D.H>

using namespace amrex;

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
Real disk_slice_area (const Real z,
                const Real hub_altitude,
                const Real disk_radius)
{

    Real d     = std::min(std::fabs(z - hub_altitude), disk_radius);
    Real pottemp = std::acos(d/disk_radius);
    Real A_s   = disk_radius*disk_radius*pottemp - d*std::pow(std::max(disk_radius*disk_radius - d*d,Real(0.)), Real(0.5));
    Real A     = PI*disk_radius*disk_radius/two - A_s;

    return A;
}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
Real cell_disk_area (const Real z_k,
                   const Real z_next_k,
                   const Real hub_altitude,
                   const Real disk_radius)
{

    Real A_k   = disk_slice_area(z_k, hub_altitude, disk_radius);
    Real slice_area_top = disk_slice_area(z_next_k, hub_altitude, disk_radius);

    Real check = (z_k - hub_altitude)*(z_next_k - hub_altitude);
    Real cell_slab_area;
    if(check > 0){
        cell_slab_area = std::fabs(A_k - slice_area_top);
    }
    else{
        cell_slab_area = A_k + slice_area_top;
    }

    return cell_slab_area;
}


void
DiskAreaTke::advance (const Geometry& geom,
                const double& advance_timestep,
                MultiFab& state_working,
                MultiFab& mf_area_sources,
                MultiFab& x_vel_old,
                MultiFab& y_vel_old,
                MultiFab& vert_vel_old,
                const MultiFab& mf_turbine_count,
                const MultiFab& mf_sample_mask,
                const MultiFab* z_phys_nd,
                const MultiFab* z_phys_center,
                const double& time)
{
    AMREX_ALWAYS_ASSERT(vert_vel_old.nComp() > 0);
    AMREX_ALWAYS_ASSERT(mf_sample_mask.nComp() > 0);
    AMREX_ALWAYS_ASSERT(time > -one);
    amrex::ignore_unused(z_phys_center);
    fill_cell_sources(geom, state_working, mf_area_sources, x_vel_old, y_vel_old, vert_vel_old, mf_turbine_count, z_phys_nd);
    update(advance_timestep, state_working, x_vel_old, y_vel_old, mf_area_sources);
    tally_turbine_power(state_working, x_vel_old, y_vel_old, mf_sample_mask, mf_turbine_count, time);
}

void
DiskAreaTke::update (const double& advance_timestep,
               MultiFab& state_working,
               MultiFab& x_vel_old, MultiFab& y_vel_old,
               const MultiFab& mf_area_sources)
{

    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        Box bx  = mfi.tilebox();
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        auto state_view  = state_working.array(mfi);
        auto area_source_arr = mf_area_sources.array(mfi);
        auto u_field_arr       = x_vel_old.array(mfi);
        auto v_field_arr       = y_vel_old.array(mfi);

        ParallelFor(tbx, tby, bx,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            u_field_arr(i,j,k) = u_field_arr(i,j,k) + (area_source_arr(i-1,j,k,2) + area_source_arr(i,j,k,2))/two*advance_timestep;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            v_field_arr(i,j,k) = v_field_arr(i,j,k) + (area_source_arr(i,j-1,k,3) + area_source_arr(i,j,k,3))/two*advance_timestep;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            state_view(i,j,k,RhoTurbEnergy_comp) = state_view(i,j,k,RhoTurbEnergy_comp) + area_source_arr(i,j,k,4)*advance_timestep;
        });
    }
}

void
DiskAreaTke::tally_turbine_power (const MultiFab& state_working,
                             const MultiFab& x_vel_old,
                             const MultiFab& y_vel_old,
                             const MultiFab& mf_sample_mask,
                             const MultiFab& mf_turbine_count,
                             const double& time)
{
     fetch_disk_xy(x_loc_arr, y_loc_arr);
     fetch_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

     const int table_size = static_cast<int>(wind_speed_mf.size());

     Gpu::DeviceVector<Real> dev_speed_table(wind_speed_mf.size());
     Gpu::DeviceVector<Real> dev_power_table(wind_speed_mf.size());
     Gpu::copy(Gpu::hostToDevice, wind_speed_mf.begin(), wind_speed_mf.end(), dev_speed_table.begin());
     Gpu::copy(Gpu::hostToDevice, power.begin(), power.end(), dev_power_table.begin());

    Gpu::DeviceScalar<Real> dev_total_power(zero);
    Real* dev_total_power_ptr = dev_total_power.dataPtr();

     const Real* dev_speed_table_ptr  = dev_speed_table.dataPtr();
     const Real* dev_power_table_ptr  = dev_power_table.dataPtr();

     for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        auto disk_mark_arr    = mf_sample_mask.array(mfi);
        auto turbine_count_arr    = mf_turbine_count.array(mfi);
        auto u_field_arr          = x_vel_old.array(mfi);
        auto v_field_arr          = y_vel_old.array(mfi);
        Box tbx = mfi.tilebox();

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {

            if(disk_mark_arr(i,j,k,0) == one) {
                Real cell_speed = std::pow(u_field_arr(i,j,k)*u_field_arr(i,j,k) + v_field_arr(i,j,k)*v_field_arr(i,j,k),half_value);
                Real cell_power = lerp_1d(dev_speed_table_ptr, dev_power_table_ptr, cell_speed, table_size);
                cell_power = cell_power*turbine_count_arr(i,j,k,0);
                Gpu::Atomic::Add(dev_total_power_ptr,cell_power);
            }
        });
    }

    Real host_total_power = zero;
    Gpu::copy(Gpu::deviceToHost, dev_total_power.dataPtr(), dev_total_power.dataPtr()+1, &host_total_power);

    amrex::ParallelAllReduce::Sum(&host_total_power, 1, amrex::ParallelContext::CommunicatorAll());

    if (ParallelDescriptor::IOProcessor()){
        static std::ofstream file("power_output_Fitch.txt", std::ios::app);
        if (!file.is_open()) {
            std::cerr << "Error opening file!" << std::endl;
            Abort("Could not open file to write power output in ATMSIM_UniformDiskAdvance.cpp");
        }
        file << time << " " << host_total_power << "\n";
        file.flush();
    }
}

void
DiskAreaTke::fill_cell_sources (const Geometry& geom,
                                  const MultiFab& state_working,
                                  MultiFab& mf_area_sources,
                                  const MultiFab& x_vel_old,
                                  const MultiFab& y_vel_old,
                                  const MultiFab& vert_vel_old,
                                  const MultiFab& mf_turbine_count,
                                  const MultiFab* z_phys_nd)
{

  fetch_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

  auto dx = CellSpacingArray(geom);

  const amrex::Box& domain = geom.Domain();
  int domlo_z = domain.smallEnd(2);
  int domhi_z = domain.bigEnd(2) + 1;
  int top_cell_index = domain.bigEnd(2);



  mf_area_sources.setVal(0.0);
  Real dev_hub_height = hub_altitude;
  Real dev_disk_radius = disk_radius;
  Gpu::DeviceVector<Real> dev_speed_table(wind_speed_mf.size());
  Gpu::DeviceVector<Real> dev_thrust_table(thrust_curve.size());

  Gpu::copy(Gpu::hostToDevice, wind_speed_mf.begin(), wind_speed_mf.end(), dev_speed_table.begin());
  Gpu::copy(Gpu::hostToDevice, thrust_curve.begin(), thrust_curve.end(), dev_thrust_table.begin());

  for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        const Box& gbx = mfi.growntilebox(1);
        auto area_source_arr = mf_area_sources.array(mfi);
        auto turbine_count_arr = mf_turbine_count.array(mfi);
        auto u_field_arr       = x_vel_old.array(mfi);
        auto v_field_arr       = y_vel_old.array(mfi);
        auto w_comp_field       = vert_vel_old.array(mfi);
        const Array4<const Real> zp = (z_phys_nd) ? z_phys_nd->const_array(mfi) : Array4<const Real>{};

        const Real* dev_speed_data     = dev_speed_table.dataPtr();
        const Real* dev_thrust_data   = dev_thrust_table.dataPtr();
        const int table_size = static_cast<int>(dev_speed_table.size());

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int kk = amrex::min(amrex::max(k, domlo_z), domhi_z);
            int kc = amrex::min(amrex::max(k, domlo_z), top_cell_index);

            Real z_k   = face_height_above_ground(zp, i, j, kc  , domlo_z, dx[2]);
            Real z_next_k = face_height_above_ground(zp, i, j, kc+1, domlo_z, dx[2]);

            Real cell_slab_area = cell_disk_area(z_k, z_next_k, dev_hub_height, dev_disk_radius);


            Real SpeedMagnitude = std::pow(u_field_arr(i,j,k)*u_field_arr(i,j,k) +
                                 v_field_arr(i,j,k)*v_field_arr(i,j,k) +
                                 w_comp_field(i,j,kk)*w_comp_field(i,j,kk), half_value);

            Real C_T = lerp_1d(dev_speed_data, dev_thrust_data, SpeedMagnitude, table_size);
            Real TKE_SOURCE_COEF = zero;

            area_source_arr(i,j,k,0) = SpeedMagnitude;
            area_source_arr(i,j,k,1) =  -half_value*turbine_count_arr(i,j,k)/(dx[0]*dx[1])*C_T*SpeedMagnitude*SpeedMagnitude*cell_slab_area/(z_next_k - z_k);
            area_source_arr(i,j,k,2) = (SpeedMagnitude > zero) ? u_field_arr(i,j,k)/SpeedMagnitude*area_source_arr(i,j,k,1) : zero;
            area_source_arr(i,j,k,3) = (SpeedMagnitude > zero) ? v_field_arr(i,j,k)/SpeedMagnitude*area_source_arr(i,j,k,1) : zero;
            area_source_arr(i,j,k,4) = half_value*turbine_count_arr(i,j,k)/(dx[0]*dx[1])*TKE_SOURCE_COEF*amrex::Math::powi<3>(SpeedMagnitude)*cell_slab_area/(z_next_k - z_k);

        });
    }
}
