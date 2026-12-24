#include <ATMSIM_SimpleActDisk.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_LengthScaleCellSize.H>
#include <AtmSim_Interpolation_1D.H>

using namespace amrex;

void
UniformDisk::advance (const Geometry& geom,
                   const double& advance_timestep,
                   MultiFab& state_working,
                   MultiFab& mf_uniform_forces,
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
    AMREX_ALWAYS_ASSERT(mf_turbine_count.nComp() > 0);
    amrex::ignore_unused(z_phys_nd, z_phys_center);
    sample_disk_inflow(state_working, x_vel_old, y_vel_old, mf_sample_mask);
    fill_cell_sources(geom, state_working, mf_sample_mask, mf_uniform_forces);
    update(advance_timestep, state_working, x_vel_old, y_vel_old, mf_uniform_forces);
    tally_turbine_power(time);
}

void
UniformDisk::tally_turbine_power (const double& time)
{
     fetch_disk_xy(x_loc_arr, y_loc_arr);
     fetch_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

     const int table_size = static_cast<int>(wind_speed_mf.size());

    if (ParallelDescriptor::IOProcessor()){
        static std::ofstream file("power_output_SimpleAD.txt", std::ios::app);
        if (!file.is_open()) {
            std::cerr << "Error opening file!" << std::endl;
            Abort("Could not open file to write power output in ATMSIM_UniformDiskAdvance.cpp");
        }
        Real power_sum = zero;
        for(int it=0; it<static_cast<int>(x_loc_arr.size()); it++){
            Real cell_speed = disk_speed_sum[it]/(cells_per_disk[it] + Real(1e-10));
            Real cell_power = lerp_1d(wind_speed_mf.data(), power.data(), cell_speed, table_size);
            power_sum = power_sum + cell_power;
        }
        file << time << " " << power_sum << "\n";
        file.flush();
    }
}

void
UniformDisk::update (const double& advance_timestep,
                  MultiFab& state_working,
                  MultiFab& x_vel_old, MultiFab& y_vel_old,
                  const MultiFab& mf_uniform_forces)
{

    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        auto uniform_force_arr = mf_uniform_forces.array(mfi);
        auto u_field_arr       = x_vel_old.array(mfi);
        auto v_field_arr       = y_vel_old.array(mfi);

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            u_field_arr(i,j,k) = u_field_arr(i,j,k) + (uniform_force_arr(i-1,j,k,0) + uniform_force_arr(i,j,k,0))/two*advance_timestep;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            v_field_arr(i,j,k) = v_field_arr(i,j,k) + (uniform_force_arr(i,j-1,k,1) + uniform_force_arr(i,j,k,1))/two*advance_timestep;
        });
    }
}

void UniformDisk::sample_disk_inflow (const MultiFab& state_working,
                                            const MultiFab& x_vel_old,
                                            const MultiFab& y_vel_old,
                                            const MultiFab& mf_sample_mask)
{
     fetch_disk_xy(x_loc_arr, y_loc_arr);
     disk_speed_sum.clear();
     disk_angle_sum.clear();
     cells_per_disk.clear();
     disk_speed_sum.resize(x_loc_arr.size(),zero);
     disk_angle_sum.resize(x_loc_arr.size(),zero);
     cells_per_disk.resize(x_loc_arr.size(),zero);

     Gpu::DeviceVector<Real> d_disk_speed_sum(x_loc_arr.size());
     Gpu::DeviceVector<Real> d_disk_angle_sum(y_loc_arr.size());
     Gpu::DeviceVector<Real> d_cells_per_disk(y_loc_arr.size());
     Gpu::copy(Gpu::hostToDevice, disk_speed_sum.begin(), disk_speed_sum.end(), d_disk_speed_sum.begin());
     Gpu::copy(Gpu::hostToDevice, disk_angle_sum.begin(), disk_angle_sum.end(), d_disk_angle_sum.begin());
     Gpu::copy(Gpu::hostToDevice, cells_per_disk.begin(), cells_per_disk.end(), d_cells_per_disk.begin());

     Real* d_disk_speed_sum_ptr = d_disk_speed_sum.data();
     Real* d_disk_angle_sum_ptr = d_disk_angle_sum.data();
     Real* d_cells_per_disk_ptr     = d_cells_per_disk.data();


     for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        auto disk_mark_arr    = mf_sample_mask.array(mfi);
        auto u_field_arr          = x_vel_old.array(mfi);
        auto v_field_arr          = y_vel_old.array(mfi);
        Box tbx = mfi.tilebox();

        ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {

            if(disk_mark_arr(i,j,k,0) != -one) {
                int disk_index = static_cast<int>(disk_mark_arr(i,j,k,0));
                Real phi = std::atan2(v_field_arr(i,j,k),u_field_arr(i,j,k));
                Gpu::Atomic::Add(&d_disk_speed_sum_ptr[disk_index],std::pow(u_field_arr(i,j,k)*u_field_arr(i,j,k) + v_field_arr(i,j,k)*v_field_arr(i,j,k),half_value));
                Gpu::Atomic::Add(&d_cells_per_disk_ptr[disk_index],one);
                Gpu::Atomic::Add(&d_disk_angle_sum_ptr[disk_index],phi);
            }
        });
    }

    Gpu::copy(Gpu::deviceToHost, d_disk_speed_sum.begin(), d_disk_speed_sum.end(), disk_speed_sum.begin());
    Gpu::copy(Gpu::deviceToHost, d_disk_angle_sum.begin(), d_disk_angle_sum.end(), disk_angle_sum.begin());
    Gpu::copy(Gpu::deviceToHost, d_cells_per_disk.begin(), d_cells_per_disk.end(), cells_per_disk.begin());

    amrex::ParallelAllReduce::Sum(disk_speed_sum.data(),
                                  static_cast<int>(disk_speed_sum.size()),
                                  amrex::ParallelContext::CommunicatorAll());

    amrex::ParallelAllReduce::Sum(disk_angle_sum.data(),
                                  static_cast<int>(disk_angle_sum.size()),
                                  amrex::ParallelContext::CommunicatorAll());


   amrex::ParallelAllReduce::Sum(cells_per_disk.data(),
                                 static_cast<int>(cells_per_disk.size()),
                                 amrex::ParallelContext::CommunicatorAll());

    fetch_disk_xy(x_loc_arr, y_loc_arr);
}

void
UniformDisk::fill_cell_sources (const Geometry& geom,
                                     const MultiFab& state_working,
                                     const MultiFab& mf_sample_mask,
                                     MultiFab& mf_uniform_forces)
{

    fetch_disk_xy(x_loc_arr, y_loc_arr);
    fetch_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

    Gpu::DeviceVector<Real> dev_turb_x(x_loc_arr.size());
    Gpu::DeviceVector<Real> dev_turb_y(y_loc_arr.size());
    if (!x_loc_arr.empty()) {
        Gpu::copy(Gpu::hostToDevice, x_loc_arr.begin(), x_loc_arr.end(), dev_turb_x.begin());
        Gpu::copy(Gpu::hostToDevice, y_loc_arr.begin(), y_loc_arr.end(), dev_turb_y.begin());
    }

      auto dx = CellSpacingArray(geom);

      const amrex::Box& domain = geom.Domain();
      int domlo_x = domain.smallEnd(0);
      int domhi_x = domain.bigEnd(0) + 1;
      int domlo_y = domain.smallEnd(1);
      int domhi_y = domain.bigEnd(1) + 1;
      int domlo_z = domain.smallEnd(2);
      int domhi_z = domain.bigEnd(2) + 1;

      mf_uniform_forces.setVal(0.0);

      long unsigned int n_disks = static_cast<long unsigned int>(x_loc_arr.size());

     Gpu::DeviceVector<Real> d_disk_speed_sum(n_disks);
     Gpu::DeviceVector<Real> d_disk_angle_sum(n_disks);
     Gpu::DeviceVector<Real> d_cells_per_disk(n_disks);
     Gpu::copy(Gpu::hostToDevice, disk_speed_sum.begin(), disk_speed_sum.end(), d_disk_speed_sum.begin());
     Gpu::copy(Gpu::hostToDevice, disk_angle_sum.begin(), disk_angle_sum.end(), d_disk_angle_sum.begin());
     Gpu::copy(Gpu::hostToDevice, cells_per_disk.begin(), cells_per_disk.end(), d_cells_per_disk.begin());

     Real* d_disk_speed_sum_ptr = d_disk_speed_sum.data();
     Real* d_disk_angle_sum_ptr = d_disk_angle_sum.data();
     Real* d_cells_per_disk_ptr     = d_cells_per_disk.data();

    fetch_disk_angle(turbine_disk_angle);
    Real nx = -std::cos(turbine_disk_angle);
    Real ny = -std::sin(turbine_disk_angle);

    Real area_per_volume = one/(std::abs(nx)*dx[0] + std::abs(ny)*dx[1]);

    Gpu::DeviceVector<Real> dev_speed_table(wind_speed_mf.size());
    Gpu::DeviceVector<Real> dev_thrust_table(thrust_curve.size());

    Gpu::copy(Gpu::hostToDevice, wind_speed_mf.begin(), wind_speed_mf.end(), dev_speed_table.begin());
    Gpu::copy(Gpu::hostToDevice, thrust_curve.begin(), thrust_curve.end(), dev_thrust_table.begin());

    const Real* dev_speed_data     = dev_speed_table.dataPtr();
    const Real* dev_thrust_data   = dev_thrust_table.dataPtr();
    const int table_size = static_cast<int>(dev_speed_table.size());

    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        const Box& gbx      = mfi.growntilebox(1);
        auto disk_mark_arr    = mf_sample_mask.array(mfi);
        auto uniform_force_arr = mf_uniform_forces.array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
            int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);
            int kk = amrex::min(amrex::max(k, domlo_z), domhi_z);


            Real force_x = zero;
            Real force_y = zero;

            int it = static_cast<int>(disk_mark_arr(ii,jj,kk,1));

              if(it != -1) {
                Real cell_speed  = d_disk_speed_sum_ptr[it]/(d_cells_per_disk_ptr[it] + Real(1e-10));
                Real phi      = d_disk_angle_sum_ptr[it]/(d_cells_per_disk_ptr[it] + Real(1e-10));

                Real C_T = lerp_1d(dev_speed_data, dev_thrust_data, cell_speed, table_size);
                Real a;
                if(C_T <= 1) {
                    a = half_value - half_value*std::pow(one-C_T,half_value);
                }
                Real speed_dot_normal = cell_speed*(std::cos(phi)*nx + std::sin(phi)*ny);
                    if(C_T <= 1) {
                        force_x = -two*std::pow(speed_dot_normal, two)*a*(one-a)*area_per_volume*std::cos(phi);
                        force_y = -two*std::pow(speed_dot_normal, two)*a*(one-a)*area_per_volume*std::sin(phi);
                    }
                    else {
                        force_x = -half_value*C_T*std::pow(speed_dot_normal, two)*area_per_volume*std::cos(phi);
                        force_y = -half_value*C_T*std::pow(speed_dot_normal, two)*area_per_volume*std::sin(phi);
                    }
             }

            uniform_force_arr(i,j,k,0) = force_x;
            uniform_force_arr(i,j,k,1) = force_y;
         });
    }
}
