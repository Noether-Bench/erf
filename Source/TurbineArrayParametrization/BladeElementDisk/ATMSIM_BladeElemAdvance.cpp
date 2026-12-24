#include <AtmSim_GenActuatorDisk.H>
#include <AtmSim_IndexMap.H>
#include <AtmSim_LengthScaleCellSize.H>
#include <AtmSim_Interpolation_1D.H>
#include <cmath>
#include <AtmSim_NumConst.H>

using namespace amrex;

void
BladeElemDisk::advance (const Geometry& geom,
                    const double& advance_timestep,
                    MultiFab& state_working,
                    MultiFab& mf_blade_forces,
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
    AMREX_ALWAYS_ASSERT(mf_blade_forces.nComp() > 0);
    AMREX_ALWAYS_ASSERT(time > -one);
    amrex::ignore_unused(z_phys_nd);
    sample_disk_inflow(state_working, x_vel_old, y_vel_old, mf_sample_mask);
    fill_cell_sources(geom, state_working, mf_sample_mask, mf_blade_forces, z_phys_center);
    update(advance_timestep, state_working, x_vel_old, y_vel_old, vert_vel_old, mf_blade_forces);
    tally_turbine_power(time);
}

void
BladeElemDisk::tally_turbine_power (const double& time)
{
     fetch_disk_xy(x_loc_arr, y_loc_arr);
     fetch_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

     const int table_size = static_cast<int>(wind_speed_mf.size());

    if (ParallelDescriptor::IOProcessor()){
        static std::ofstream file("power_output_GeneralAD.txt", std::ios::app);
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
BladeElemDisk::update (const double& advance_timestep,
                   MultiFab& state_working,
                   MultiFab& x_vel_old,
                   MultiFab& y_vel_old,
                   MultiFab& vert_vel_old,
                   const MultiFab& mf_blade_forces)
{

    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);
        Box tbz = mfi.nodaltilebox(2);

        auto blade_force_arr = mf_blade_forces.array(mfi);
        auto u_field_arr       = x_vel_old.array(mfi);
        auto v_field_arr       = y_vel_old.array(mfi);
        auto w_comp_field       = vert_vel_old.array(mfi);

        ParallelFor(tbx, tby, tbz,
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            u_field_arr(i,j,k) = u_field_arr(i,j,k) + (blade_force_arr(i-1,j,k,0) + blade_force_arr(i,j,k,0))/two*advance_timestep;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            v_field_arr(i,j,k) = v_field_arr(i,j,k) + (blade_force_arr(i,j-1,k,1) + blade_force_arr(i,j,k,1))/two*advance_timestep;
        },
        [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            w_comp_field(i,j,k) = w_comp_field(i,j,k) + (blade_force_arr(i,j,k-1,2) + blade_force_arr(i,j,k,2))/two*advance_timestep;
        });

    }
}

void BladeElemDisk::sample_disk_inflow (const MultiFab& state_working,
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

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
int lookup_radial_index (const Real rad,
                        const Real* section_radii,
                        const int n_radial_stations)
{
    int index=-1;
    Real hub_radius = two;
    Real radius_above_hub = rad - hub_radius;
    if(radius_above_hub < zero) {
        index = 0;
    }
    else {
        for(int i=0;i<n_radial_stations;i++){
            if(section_radii[i] > rad) {
                index = i;
                break;
            }
        }
    }
    if(index == -1 and rad > section_radii[n_radial_stations-1]) {
        index = n_radial_stations-1;
    }
    if(index == -1) {
        Abort("Could not find index of the radial section.");
    }

    return index;
}

AMREX_FORCE_INLINE
AMREX_GPU_DEVICE
std::array<Real,2>
compute_section_forces (const Real rad,
                            const Real cell_speed,
                            const Real* section_radii,
                            const Real* blade_twist,
                            const Real* blade_chord,
                            int n_radial_stations,
                            const Real* section_incidence,
                            const Real* blade_airfoil_lift,
                            const Real* blade_airfoil_drag,
                            const int airfoil_npts,
                            const Real* velocity,
                            const Real* rpm_table,
                            const Real* pitch_table,
                            const int n_table_rows)
{

    Real rpm = lerp_1d(velocity, rpm_table, cell_speed, n_table_rows);
    Real pitch_setting = lerp_1d(velocity, pitch_table, cell_speed, n_table_rows);

    Real Omega = rpm/Real(60.0)*two*PI;
    Real rho = Real(1.226);

    Real B = three;
    Real hub_radius = two;
    Real tip_radius = Real(63.5);

    Real twist = lerp_1d(section_radii, blade_twist, rad, n_radial_stations);
    Real c = lerp_1d(section_radii, blade_chord, rad, n_radial_stations);


    Real s = half_value*c*B/(PI*rad);

    Real at, an, V1, Vt, Vr, psi, L, D, Cn, Ct;
    Real tip_loss, hub_loss, F, Cl, Cd, tang_ind_new, norm_ind_new;

    at = Real(0.1);
    an = Real(0.1);

    bool iter_settled = false;

    for(int i=0;i<100;i++) {
        V1 = cell_speed*(1-an);
        Vt = Omega*(one+at)*rad;
        Vr = std::pow(V1*V1+Vt*Vt,half_value);

        psi = std::atan2(V1,Vt);

        Real aoa = psi*Real(180.0)/PI - twist + pitch_setting;

        Cl = lerp_1d(section_incidence, blade_airfoil_lift, aoa, airfoil_npts);
        Cd = lerp_1d(section_incidence, blade_airfoil_drag, aoa, airfoil_npts);



        Cn = Cl*std::cos(psi) + Cd*std::sin(psi);
        Ct = Cl*std::sin(psi) - Cd*std::cos(psi);

        tip_loss = B*(tip_radius-rad)/(two*rad*std::sin(psi)+Real(1e-10));
        hub_loss = B*(rad-hub_radius)/(two*rad*std::sin(psi)+Real(1e-10));

        AMREX_ALWAYS_ASSERT(std::fabs(std::exp(-hub_loss))<=one);
        AMREX_ALWAYS_ASSERT(std::fabs(std::exp(-tip_loss))<=one);

        F = two/PI*(std::acos(std::exp(-tip_loss)) + std::acos(std::exp(-hub_loss)) );

        tang_ind_new = one/ ( Real(4.0)*F*std::sin(psi)*std::cos(psi)/(s*Ct+Real(1e-10)) - one );
        norm_ind_new = one/ ( one + Real(4.0)*F*amrex::Math::powi<2>(std::sin(psi))/(s*Cn + Real(1e-10)) );
        tang_ind_new = std::max(Real(0.), tang_ind_new);

        if(std::fabs(tang_ind_new-at) < Real(1e-5) and std::fabs(norm_ind_new-an) < Real(1e-5)) {
            at = tang_ind_new;
            an = norm_ind_new;
            iter_settled = true;
            break;
        }
        at = tang_ind_new;
        an = norm_ind_new;
    }

    if(!iter_settled) {
        Abort("The iteration procedure for the generalized actuator disk did not converge. Exiting...");
    }


    L = half_value*rho*Vr*Vr*c*Cl;
    D = half_value*rho*Vr*Vr*c*Cd;

    Real Fn = L*std::cos(psi) + D*std::sin(psi);
    Real Ft = L*std::sin(psi) - D*std::cos(psi);


    std::array<Real, 2> normal_tang_forces;
    normal_tang_forces[0] = Fn;
    normal_tang_forces[1] = Ft;

    return normal_tang_forces;

}


void
BladeElemDisk::fill_cell_sources (const Geometry& geom,
                                      const MultiFab& state_working,
                                      const MultiFab& mf_sample_mask,
                                      MultiFab& mf_blade_forces,
                                      const MultiFab* z_phys_center)
{

    fetch_disk_xy(x_loc_arr, y_loc_arr);

    fetch_turbine_params(disk_radius, hub_altitude, static_thrust_coef,
                  wind_speed_mf, thrust_curve, power);

    fetch_blade_profile(section_radii,blade_twist,blade_chord);

    fetch_airfoil_tables(section_incidence, blade_airfoil_lift, blade_airfoil_drag);

    fetch_rotor_tables(velocity, C_P, C_T, rpm_table, pitch_table);

    Real dev_hub_height = hub_altitude;
    Real dev_disk_radius = disk_radius;

    Gpu::DeviceVector<Real> dev_turb_x(x_loc_arr.size());
    Gpu::DeviceVector<Real> dev_turb_y(y_loc_arr.size());
    Gpu::copy(Gpu::hostToDevice, x_loc_arr.begin(), x_loc_arr.end(), dev_turb_x.begin());
    Gpu::copy(Gpu::hostToDevice, y_loc_arr.begin(), y_loc_arr.end(), dev_turb_y.begin());

    Vector<Real> host_turb_z(x_loc_arr.size(), zero);
    if (m_turb_z.size() == x_loc_arr.size()) { host_turb_z = m_turb_z; }
    Gpu::DeviceVector<Real> dev_turb_z(host_turb_z.size());
    Gpu::copy(Gpu::hostToDevice, host_turb_z.begin(), host_turb_z.end(), dev_turb_z.begin());

      auto dx = geom.CellSizeArray();
      const Real kernel_width = CellSpacingArray(geom)[0];

      const amrex::Box& domain = geom.Domain();
      auto domain_origin = geom.ProbLoArray();
      int domlo_x = domain.smallEnd(0);
      int domhi_x = domain.bigEnd(0) + 1;
      int domlo_y = domain.smallEnd(1);
      int domhi_y = domain.bigEnd(1) + 1;
      int domlo_z = domain.smallEnd(2);
      int domhi_z = domain.bigEnd(2) + 1;

      mf_blade_forces.setVal(0.0);

     long unsigned int n_disks = static_cast<long unsigned int>(x_loc_arr.size());

    fetch_disk_angle(turbine_disk_angle);
    Real d_disk_angle = turbine_disk_angle;

    Gpu::DeviceVector<Real> d_disk_speed_sum(n_disks);
    Gpu::DeviceVector<Real> d_cells_per_disk(n_disks);
    Gpu::copy(Gpu::hostToDevice, disk_speed_sum.begin(), disk_speed_sum.end(), d_disk_speed_sum.begin());
    Gpu::copy(Gpu::hostToDevice, cells_per_disk.begin(), cells_per_disk.end(), d_cells_per_disk.begin());

    Real* dev_turb_x_ptr = dev_turb_x.data();
    Real* dev_turb_y_ptr = dev_turb_y.data();
    Real* dev_turb_z_ptr = dev_turb_z.data();
    Real* d_disk_speed_sum_ptr = d_disk_speed_sum.data();
    Real* d_cells_per_disk_ptr     = d_cells_per_disk.data();

    int n_radial_stations = static_cast<int>(section_radii.size());

    Gpu::DeviceVector<Real>    d_blade_rad_loc(n_radial_stations);
    Gpu::DeviceVector<Real>    d_blade_twist(n_radial_stations);
    Gpu::DeviceVector<Real>    d_blade_chord(n_radial_stations);

    Gpu::copy(Gpu::hostToDevice, section_radii.begin(), section_radii.end(), d_blade_rad_loc.begin());
    Gpu::copy(Gpu::hostToDevice, blade_twist.begin(), blade_twist.end(), d_blade_twist.begin());
    Gpu::copy(Gpu::hostToDevice, blade_chord.begin(), blade_chord.end(), d_blade_chord.begin());

    Real* blade_rad_loc_ptr = d_blade_rad_loc.data();
    Real* blade_twist_ptr = d_blade_twist.data();
    Real* blade_chord_ptr = d_blade_chord.data();

    Vector<Gpu::DeviceVector<Real>> d_blade_airfoil_attack(n_radial_stations);
    Vector<Gpu::DeviceVector<Real>> d_blade_airfoil_lift(n_radial_stations);
    Vector<Gpu::DeviceVector<Real>> d_blade_airfoil_drag(n_radial_stations);

    Vector<int> h_airfoil_npts(n_radial_stations);
    Gpu::DeviceVector<int> d_airfoil_npts(n_radial_stations);

    for (int i = 0; i < n_radial_stations; ++i) {
        h_airfoil_npts[i] = static_cast<int>(section_incidence[i].size());

        d_blade_airfoil_attack[i].resize(section_incidence[i].size());
        d_blade_airfoil_lift[i].resize(blade_airfoil_lift[i].size());
        d_blade_airfoil_drag[i].resize(blade_airfoil_drag[i].size());

        Gpu::copy(Gpu::hostToDevice,
                  section_incidence[i].begin(), section_incidence[i].end(),
                  d_blade_airfoil_attack[i].begin());

        Gpu::copy(Gpu::hostToDevice,
                  blade_airfoil_lift[i].begin(), blade_airfoil_lift[i].end(),
                  d_blade_airfoil_lift[i].begin());

        Gpu::copy(Gpu::hostToDevice,
                  blade_airfoil_drag[i].begin(), blade_airfoil_drag[i].end(),
                  d_blade_airfoil_drag[i].begin());
    }

    Gpu::copy(Gpu::hostToDevice,
              h_airfoil_npts.begin(), h_airfoil_npts.end(),
              d_airfoil_npts.begin());

    int* d_airfoil_npts_ptr = d_airfoil_npts.data();

    Vector<Real*> hp_blade_airfoil_attack, hp_blade_airfoil_lift, hp_blade_airfoil_drag;
    for (auto & v :d_blade_airfoil_attack) {
        hp_blade_airfoil_attack.push_back(v.data());
    }
    for (auto & v :d_blade_airfoil_lift) {
        hp_blade_airfoil_lift.push_back(v.data());
    }
    for (auto & v :d_blade_airfoil_drag) {
        hp_blade_airfoil_drag.push_back(v.data());
    }

    Gpu::AsyncArray<Real*> aoa(hp_blade_airfoil_attack.data(), n_radial_stations);
    Gpu::AsyncArray<Real*> Cl(hp_blade_airfoil_lift.data(), n_radial_stations);
    Gpu::AsyncArray<Real*> Cd(hp_blade_airfoil_drag.data(), n_radial_stations);

    auto d_blade_airfoil_attack_ptr = aoa.data();
    auto d_blade_airfoil_lift_ptr  = Cl.data();
    auto d_blade_airfoil_drag_ptr  = Cd.data();

    int n_table_rows = static_cast<int>(velocity.size());

    Gpu::DeviceVector<Real> d_speed_table(n_table_rows);
    Gpu::DeviceVector<Real> d_rpm_table(n_table_rows);
    Gpu::DeviceVector<Real> d_pitch_table(n_table_rows);

    Gpu::copy(Gpu::hostToDevice, velocity.begin(), velocity.end(), d_speed_table.begin());
    Gpu::copy(Gpu::hostToDevice, rpm_table.begin(), rpm_table.end(), d_rpm_table.begin());
    Gpu::copy(Gpu::hostToDevice, pitch_table.begin(), pitch_table.end(), d_pitch_table.begin());

    auto d_speed_table_ptr = d_speed_table.data();
    auto d_rpm_table_ptr = d_rpm_table.data();
    auto d_pitch_table_ptr = d_pitch_table.data();

    for ( MFIter mfi(state_working,TilingIfNotGPU()); mfi.isValid(); ++mfi) {

        const Box& gbx      = mfi.growntilebox(1);
        auto disk_mark_arr    = mf_sample_mask.array(mfi);
        auto blade_force_arr = mf_blade_forces.array(mfi);
        const Array4<const Real> z_cc_field = (z_phys_center) ? z_phys_center->const_array(mfi) : Array4<const Real>{};

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
            int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);
            int kk = amrex::min(amrex::max(k, domlo_z), domhi_z);

            Real x   = domain_origin[0] + (ii+half_value)*dx[0];
            Real y   = domain_origin[1] + (jj+half_value)*dx[1];

            int check_int = 0;

            Real force_x = zero, force_y = zero, force_z = zero;
            std::array<Real,2> normal_tang_forces;

            for(long unsigned int it=0;it<n_disks;it++) {
                 Real cell_speed  = d_disk_speed_sum_ptr[it]/(d_cells_per_disk_ptr[it] + Real(1e-10));
                 Real phi = d_disk_angle;

                if(disk_mark_arr(ii,jj,kk,1) == static_cast<double>(it)) {
                    check_int++;

                    Real dzh = (z_cc_field) ? z_cc_field(ii,jj,kk) - (dev_hub_height + dev_turb_z_ptr[it])
                                      : (kk - domlo_z + half_value)*dx[2] - dev_hub_height;

                    Real rad = std::pow( (x-dev_turb_x_ptr[it])*(x-dev_turb_x_ptr[it]) +
                                         (y-dev_turb_y_ptr[it])*(y-dev_turb_y_ptr[it]) +
                                         dzh*dzh, half_value );

                    int index = lookup_radial_index(rad, blade_rad_loc_ptr, n_radial_stations);

                    if(rad >= two and rad <= dev_disk_radius) {

                        Real in_plane_proj = (x-dev_turb_x_ptr[it])*(std::sin(phi)) +
                                        (y-dev_turb_y_ptr[it])*(-std::cos(phi));


                        Real zeta = std::atan2(dzh, in_plane_proj);
                        normal_tang_forces = compute_section_forces(rad, cell_speed,
                                                               blade_rad_loc_ptr,
                                                               blade_twist_ptr,
                                                               blade_chord_ptr,
                                                               n_radial_stations,
                                                               d_blade_airfoil_attack_ptr[index],
                                                               d_blade_airfoil_lift_ptr[index],
                                                               d_blade_airfoil_drag_ptr[index],
                                                               d_airfoil_npts_ptr[index],
                                                               d_speed_table_ptr,
                                                               d_rpm_table_ptr,
                                                               d_pitch_table_ptr,
                                                               n_table_rows);

                        Real Fn = three*normal_tang_forces[0];
                        Real Ft = three*normal_tang_forces[1];

                        Real Fx = Fn*std::cos(phi) + Ft*std::sin(zeta)*std::sin(phi);
                        Real Fy = Fn*std::sin(phi) - Ft*std::sin(zeta)*std::cos(phi);
                        Real Fz = -Ft*std::cos(zeta);


                        force_x = -Fx/(two*PI*rad*kernel_width)*one/std::pow(two*PI,half_value);
                        force_y = -Fy/(two*PI*rad*kernel_width)*one/std::pow(two*PI,half_value);
                        force_z = -Fz/(two*PI*rad*kernel_width)*one/std::pow(two*PI,half_value);


                    }
                }
            }

            if(check_int > 1){
                amrex::Error("Actuator disks are overlapping. Visualize actuator_disks.vtk "
                             "and check the windturbine locations input file. Exiting..");
            }

            blade_force_arr(i,j,k,0) = force_x;
            blade_force_arr(i,j,k,1) = force_y;
            blade_force_arr(i,j,k,2) = force_z;
         });
    }
}
