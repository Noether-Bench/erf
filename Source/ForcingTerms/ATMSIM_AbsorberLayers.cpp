#include <AMReX_MultiFab.H>
#include <ATMSIM_SourceTermHeaders.H>
#include <AtmSim_SpongeInput.H>

using namespace amrex;

void
ApplyAbsorberZoneBCsForCC (const SpongeSettings& absorbSettings,
                         const Geometry geom,
                         const Box& bx,
                         const Array4<Real>& cell_tendency,
                         const Array4<const Real>& cell_values,
                         const Array4<const Real>& r0,
                         const Array4<const Real>& th0,
                         const Array4<const Real>& qv0,
                         const Array4<const Real>& z_phys_center,
                         int n_micro_vars)
{
    auto dx = geom.CellSizeArray();
    auto DomainHighCoords = geom.ProbHiArray();
    auto domain_origin = geom.ProbLoArray();

    const Real sponge_damping_coeff = absorbSettings.sponge_damping_coeff;
    const int use_xlo_damping = absorbSettings.use_xlo_damping;
    const int use_xhi_damping = absorbSettings.use_xhi_damping;
    const int use_ylo_damping = absorbSettings.use_ylo_damping;
    const int use_yhi_damping = absorbSettings.use_yhi_damping;
    const int use_zlo_damping = absorbSettings.use_zlo_damping;
    const int use_zhi_damping = absorbSettings.use_zhi_damping;
    if (!use_xlo_damping &&
        !use_xhi_damping &&
        !use_ylo_damping &&
        !use_yhi_damping &&
        !use_zlo_damping &&
        !use_zhi_damping)
        return;

    const Real xlo_zone_edge   = absorbSettings.xlo_zone_edge;
    const Real x_high_sponge_start = absorbSettings.x_high_sponge_start;
    const Real ylo_zone_edge   = absorbSettings.ylo_zone_edge;
    const Real y_high_sponge_start = absorbSettings.y_high_sponge_start;
    const Real zlo_zone_edge   = absorbSettings.zlo_zone_edge;
    const Real z_high_sponge_start = absorbSettings.z_high_sponge_start;

    const Real sponge_density_input = absorbSettings.reference.density;
    const Real sponge_rhotheta_input = absorbSettings.reference.masstheta;
    const Real sponge_rhomoist_input = absorbSettings.reference.rhomoist;
    const bool density_from_base = (sponge_density_input < zero);
    const bool rhotheta_from_base = (sponge_rhotheta_input < zero);
    const bool rhomoist_from_base = (sponge_rhomoist_input < zero);

    const Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0);
    int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1);
    int domhi_y = domain.bigEnd(1) + 1;

    if(use_xlo_damping)AMREX_ALWAYS_ASSERT(xlo_zone_edge   > domain_origin[0]);
    if(use_xhi_damping)AMREX_ALWAYS_ASSERT(x_high_sponge_start < DomainHighCoords[0]);
    if(use_ylo_damping)AMREX_ALWAYS_ASSERT(ylo_zone_edge   > domain_origin[1]);
    if(use_yhi_damping)AMREX_ALWAYS_ASSERT(y_high_sponge_start < DomainHighCoords[1]);
    if(use_zlo_damping)AMREX_ALWAYS_ASSERT(zlo_zone_edge   > domain_origin[2]);
    if(use_zhi_damping)AMREX_ALWAYS_ASSERT(z_high_sponge_start < DomainHighCoords[2]);

    const Real width_x_low = use_xlo_damping ? (xlo_zone_edge - domain_origin[0]) : one;
    const Real width_x_high = use_xhi_damping ? (DomainHighCoords[0] - x_high_sponge_start) : one;
    const Real width_y_low = use_ylo_damping ? (ylo_zone_edge - domain_origin[1]) : one;
    const Real width_y_high = use_yhi_damping ? (DomainHighCoords[1] - y_high_sponge_start) : one;
    const Real width_z_low = use_zlo_damping ? (zlo_zone_edge - domain_origin[2]) : one;
    const Real width_z_high = use_zhi_damping ? (DomainHighCoords[2] - z_high_sponge_start) : one;

    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + (ii+half_value) * dx[0];
        Real y = domain_origin[1] + (jj+half_value) * dx[1];
        Real z = z_phys_center(i,j,k);

        Real sponge_reference_density = (density_from_base) ? r0(i,j,k) : sponge_density_input;
        Real sponge_reference_rhotheta = (rhotheta_from_base) ? r0(i,j,k)*th0(i,j,k) : sponge_rhotheta_input;
        Real sponge_reference_rhomoist = (rhomoist_from_base) ? r0(i,j,k)*qv0(i,j,k) : sponge_rhomoist_input;

        if(use_xlo_damping){
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / width_x_low;
                cell_tendency(i, j, k, 0) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 0) - sponge_reference_density);
                cell_tendency(i, j, k, 1) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 1) - sponge_reference_rhotheta);
                if (n_micro_vars > 0) {
                    cell_tendency(i, j, k, RhoMoist1_comp) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, RhoMoist1_comp) - sponge_reference_rhomoist);
                    for (int n = RhoMoist2_comp; n < RhoMoist1_comp+n_micro_vars; ++n) {
                        cell_tendency(i, j, k, n) -= sponge_damping_coeff * xi * xi * cell_values(i, j, k, n);
                    }
                }
            }
        }
        if(use_xhi_damping){
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / width_x_high;
                cell_tendency(i, j, k, 0) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 0) - sponge_reference_density);
                cell_tendency(i, j, k, 1) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 1) - sponge_reference_rhotheta);
                if (n_micro_vars > 0) {
                    cell_tendency(i, j, k, RhoMoist1_comp) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, RhoMoist1_comp) - sponge_reference_rhomoist);
                    for (int n = RhoMoist2_comp; n < RhoMoist1_comp+n_micro_vars; ++n) {
                        cell_tendency(i, j, k, n) -= sponge_damping_coeff * xi * xi * cell_values(i, j, k, n);
                    }
                }
            }
        }

        if(use_ylo_damping){
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / width_y_low;
                cell_tendency(i, j, k, 0) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 0) - sponge_reference_density);
                cell_tendency(i, j, k, 1) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 1) - sponge_reference_rhotheta);
                if (n_micro_vars > 0) {
                    cell_tendency(i, j, k, RhoMoist1_comp) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, RhoMoist1_comp) - sponge_reference_rhomoist);
                    for (int n = RhoMoist2_comp; n < RhoMoist1_comp+n_micro_vars; ++n) {
                        cell_tendency(i, j, k, n) -= sponge_damping_coeff * xi * xi * cell_values(i, j, k, n);
                    }
                }
            }
        }
        if(use_yhi_damping){
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / width_y_high;
                cell_tendency(i, j, k, 0) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 0) - sponge_reference_density);
                cell_tendency(i, j, k, 1) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 1) - sponge_reference_rhotheta);
                if (n_micro_vars > 0) {
                    cell_tendency(i, j, k, RhoMoist1_comp) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, RhoMoist1_comp) - sponge_reference_rhomoist);
                    for (int n = RhoMoist2_comp; n < RhoMoist1_comp+n_micro_vars; ++n) {
                        cell_tendency(i, j, k, n) -= sponge_damping_coeff * xi * xi * cell_values(i, j, k, n);
                    }
                }
            }
        }

        if(use_zlo_damping){
            if (z < zlo_zone_edge) {
                Real xi = (zlo_zone_edge - z) / width_z_low;
                cell_tendency(i, j, k, 0) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 0) - sponge_reference_density);
                cell_tendency(i, j, k, 1) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 1) - sponge_reference_rhotheta);
                if (n_micro_vars > 0) {
                    cell_tendency(i, j, k, RhoMoist1_comp) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, RhoMoist1_comp) - sponge_reference_rhomoist);
                    for (int n = RhoMoist2_comp; n < RhoMoist1_comp+n_micro_vars; ++n) {
                        cell_tendency(i, j, k, n) -= sponge_damping_coeff * xi * xi * cell_values(i, j, k, n);
                    }
                }
            }
        }
        if(use_zhi_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / width_z_high;
                cell_tendency(i, j, k, 0) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 0) - sponge_reference_density);
                cell_tendency(i, j, k, 1) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, 1) - sponge_reference_rhotheta);
                if (n_micro_vars > 0) {
                    cell_tendency(i, j, k, RhoMoist1_comp) -= sponge_damping_coeff * xi * xi * (cell_values(i, j, k, RhoMoist1_comp) - sponge_reference_rhomoist);
                    for (int n = RhoMoist2_comp; n < RhoMoist1_comp+n_micro_vars; ++n) {
                        cell_tendency(i, j, k, n) -= sponge_damping_coeff * xi * xi * cell_values(i, j, k, n);
                    }
                }
            }
        }
    });
}

void
ApplyAbsorberZoneBCsForMom (const SpongeSettings& absorbSettings,
                          const Geometry geom,
                          const Box& tbx,
                          const Box& tby,
                          const Box& tbz,
                          const Array4<Real>& x_momentum_tendency,
                          const Array4<Real>& y_momentum_tendency,
                          const Array4<Real>& z_momentum_tendency,
                          const Array4<const Real>& x_momentum_arr,
                          const Array4<const Real>& y_momentum_arr,
                          const Array4<const Real>& rho_zface_store,
                          const Array4<const Real>& r0,
                          const Array4<const Real>& z_phys_nd,
                          const Array4<const Real>& z_phys_center)
{
    auto dx = geom.CellSizeArray();
    auto DomainHighCoords = geom.ProbHiArray();
    auto domain_origin = geom.ProbLoArray();

    const Real sponge_damping_coeff = absorbSettings.sponge_damping_coeff;
    const int use_xlo_damping = absorbSettings.use_xlo_damping;
    const int use_xhi_damping = absorbSettings.use_xhi_damping;
    const int use_ylo_damping = absorbSettings.use_ylo_damping;
    const int use_yhi_damping = absorbSettings.use_yhi_damping;
    const int use_zlo_damping = absorbSettings.use_zlo_damping;
    const int use_zhi_damping = absorbSettings.use_zhi_damping;
    if (!use_xlo_damping &&
        !use_xhi_damping &&
        !use_ylo_damping &&
        !use_yhi_damping &&
        !use_zlo_damping &&
        !use_zhi_damping)
        return;

    const Real xlo_zone_edge   = absorbSettings.xlo_zone_edge;
    const Real x_high_sponge_start = absorbSettings.x_high_sponge_start;
    const Real ylo_zone_edge   = absorbSettings.ylo_zone_edge;
    const Real y_high_sponge_start = absorbSettings.y_high_sponge_start;
    const Real zlo_zone_edge   = absorbSettings.zlo_zone_edge;
    const Real z_high_sponge_start = absorbSettings.z_high_sponge_start;

    const Real sponge_reference_u = absorbSettings.reference.u;
    const Real sponge_reference_v = absorbSettings.reference.v;
    const Real sponge_reference_w = absorbSettings.reference.w;

    const Real sponge_density_input = absorbSettings.reference.density;
    const bool anelastic_ref = (sponge_density_input < zero);

    const Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0);
    int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1);
    int domhi_y = domain.bigEnd(1) + 1;

    if(use_xlo_damping)AMREX_ALWAYS_ASSERT(xlo_zone_edge   > domain_origin[0]);
    if(use_xhi_damping)AMREX_ALWAYS_ASSERT(x_high_sponge_start < DomainHighCoords[0]);
    if(use_ylo_damping)AMREX_ALWAYS_ASSERT(ylo_zone_edge   > domain_origin[1]);
    if(use_yhi_damping)AMREX_ALWAYS_ASSERT(y_high_sponge_start < DomainHighCoords[1]);
    if(use_zlo_damping)AMREX_ALWAYS_ASSERT(zlo_zone_edge   > domain_origin[2]);
    if(use_zhi_damping)AMREX_ALWAYS_ASSERT(z_high_sponge_start < DomainHighCoords[2]);

    const Real width_x_low = use_xlo_damping ? (xlo_zone_edge - domain_origin[0]) : one;
    const Real width_x_high = use_xhi_damping ? (DomainHighCoords[0] - x_high_sponge_start) : one;
    const Real width_y_low = use_ylo_damping ? (ylo_zone_edge - domain_origin[1]) : one;
    const Real width_y_high = use_yhi_damping ? (DomainHighCoords[1] - y_high_sponge_start) : one;
    const Real width_z_low = use_zlo_damping ? (zlo_zone_edge - domain_origin[2]) : one;
    const Real width_z_high = use_zhi_damping ? (DomainHighCoords[2] - z_high_sponge_start) : one;

    ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + ii * dx[0];
        Real y = domain_origin[1] + (jj+half_value) * dx[1];
        Real z = half_value * (z_phys_center(i-1,j,k) + z_phys_center(i,j,k));

        Real sponge_reference_density = (anelastic_ref) ? half_value * (r0(i,j,k) + r0(i-1,j,k)) : sponge_density_input;

        if(use_xlo_damping){
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / width_x_low;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_u);
            }
        }
        if(use_xhi_damping){
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / width_x_high;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_u);
            }
        }

        if(use_ylo_damping){
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / width_y_low;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_u);
            }
        }
        if(use_yhi_damping){
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / width_y_high;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_u);
            }
        }

        if(use_zlo_damping){
            if (z < zlo_zone_edge) {
                Real xi = (zlo_zone_edge - z) / width_z_low;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_u);
            }
        }


        if(use_zhi_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / width_z_high;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_u);
            }
        }
    });


    ParallelFor(tby, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + (ii+half_value) * dx[0];
        Real y = domain_origin[1] + jj * dx[1];
        Real z = half_value * (z_phys_center(i,j-1,k) + z_phys_center(i,j,k));

        Real sponge_reference_density = (anelastic_ref) ?  half_value * (r0(i,j,k) + r0(i,j-1,k)) : sponge_density_input;

        if(use_xlo_damping){
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / width_x_low;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_v);
            }
        }
        if(use_xhi_damping){
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / width_x_high;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_v);
            }
        }

        if(use_ylo_damping){
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / width_y_low;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_v);
            }
        }
        if(use_yhi_damping){
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / width_y_high;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_v);
            }
        }

        if(use_zlo_damping){
            if (z < zlo_zone_edge) {
                Real xi = (zlo_zone_edge - z) / width_z_low;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_v);
            }
        }


        if(use_zhi_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / width_z_high;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - sponge_reference_density*sponge_reference_v);
            }
        }
    });


    ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + (ii+half_value) * dx[0];
        Real y = domain_origin[1] + (jj+half_value) * dx[1];
        Real z = half_value * ( half_value * (z_phys_nd(i,j  ,k) + z_phys_nd(i+1,j  ,k))
                          + half_value * (z_phys_nd(i,j+1,k) + z_phys_nd(i+1,j+1,k)) );

        Real sponge_reference_density = (anelastic_ref) ? half_value * (r0(i,j,k) + r0(i,j,k-1)) : sponge_density_input;

        if(use_xlo_damping){
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / width_x_low;
                z_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (rho_zface_store(i, j, k) - sponge_reference_density*sponge_reference_w);
            }
        }
        if(use_xhi_damping){
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / width_x_high;
                z_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (rho_zface_store(i, j, k) - sponge_reference_density*sponge_reference_w);
            }
        }

        if(use_ylo_damping){
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / width_y_low;
                z_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (rho_zface_store(i, j, k) - sponge_reference_density*sponge_reference_w);
            }
        }
        if(use_yhi_damping){
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / width_y_high;
                z_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (rho_zface_store(i, j, k) - sponge_reference_density*sponge_reference_w);
            }
        }

        if(use_zlo_damping){
            if (z < zlo_zone_edge) {
                Real xi = (zlo_zone_edge - z) / width_z_low;
                z_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (rho_zface_store(i, j, k) - sponge_reference_density*sponge_reference_w);
            }
        }


        if(use_zhi_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / width_z_high;
                z_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (rho_zface_store(i, j, k) - sponge_reference_density*sponge_reference_w);
            }
        }
    });
}

void
ApplyAbsorberZoneBCsForMom_ReadFromFile (const SpongeSettings& absorbSettings,
                                       const Geometry geom,
                                       const Box& tbx,
                                       const Box& tby,
                                       const Array4<const Real>& cell_values,
                                       const Array4<const Real>& z_phys_center,
                                       const Array4<Real>& x_momentum_tendency,
                                       const Array4<Real>& y_momentum_tendency,
                                       const Array4<const Real>& x_momentum_arr,
                                       const Array4<const Real>& y_momentum_arr,
                                       const Vector<Real*> device_sponge_pointers_at_lev)
{
    auto dx = geom.CellSizeArray();
    auto DomainHighCoords = geom.ProbHiArray();
    auto domain_origin = geom.ProbLoArray();

    const Real sponge_damping_coeff = absorbSettings.sponge_damping_coeff;
    const int use_xlo_damping = absorbSettings.use_xlo_damping;
    const int use_xhi_damping = absorbSettings.use_xhi_damping;
    const int use_ylo_damping = absorbSettings.use_ylo_damping;
    const int use_yhi_damping = absorbSettings.use_yhi_damping;
    const int use_zlo_damping = absorbSettings.use_zlo_damping;
    const int use_zhi_damping = absorbSettings.use_zhi_damping;

    const Real xlo_zone_edge   = absorbSettings.xlo_zone_edge;
    const Real x_high_sponge_start = absorbSettings.x_high_sponge_start;
    const Real ylo_zone_edge   = absorbSettings.ylo_zone_edge;
    const Real y_high_sponge_start = absorbSettings.y_high_sponge_start;
    const Real zlo_zone_edge   = absorbSettings.zlo_zone_edge;
    const Real z_high_sponge_start = absorbSettings.z_high_sponge_start;

    const Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0);
    int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1);
    int domhi_y = domain.bigEnd(1) + 1;

    Real*     mean_u_sponge = device_sponge_pointers_at_lev[Absorb_zone::mean_u_sponge];
    Real*     mean_v_sponge = device_sponge_pointers_at_lev[Absorb_zone::mean_v_sponge];

    if(use_xlo_damping)AMREX_ALWAYS_ASSERT(xlo_zone_edge   > domain_origin[0]);
    if(use_xhi_damping)AMREX_ALWAYS_ASSERT(x_high_sponge_start < DomainHighCoords[0]);
    if(use_ylo_damping)AMREX_ALWAYS_ASSERT(ylo_zone_edge   > domain_origin[1]);
    if(use_yhi_damping)AMREX_ALWAYS_ASSERT(y_high_sponge_start < DomainHighCoords[1]);
    if(use_zlo_damping)AMREX_ALWAYS_ASSERT(zlo_zone_edge   > domain_origin[2]);
    if(use_zhi_damping)AMREX_ALWAYS_ASSERT(z_high_sponge_start < DomainHighCoords[2]);

    const Real width_x_low = use_xlo_damping ? (xlo_zone_edge - domain_origin[0]) : one;
    const Real width_x_high = use_xhi_damping ? (DomainHighCoords[0] - x_high_sponge_start) : one;
    const Real width_y_low = use_ylo_damping ? (ylo_zone_edge - domain_origin[1]) : one;
    const Real width_y_high = use_yhi_damping ? (DomainHighCoords[1] - y_high_sponge_start) : one;
    const Real width_z_low = use_zlo_damping ? (zlo_zone_edge - domain_origin[2]) : one;
    const Real width_z_high = use_zhi_damping ? (DomainHighCoords[2] - z_high_sponge_start) : one;

    ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + ii * dx[0];
        Real y = domain_origin[1] + (jj+half_value) * dx[1];
        Real z = half_value * (z_phys_center(i-1,j,k) + z_phys_center(i,j,k));
        Real density_on_u_face = half_value * (cell_values(i-1,j,k,0) + cell_values(i,j,k,0));

        if(use_xlo_damping){
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / width_x_low;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - density_on_u_face*mean_u_sponge[k]);
            }
        }
        if(use_xhi_damping){
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / width_x_high;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - density_on_u_face*mean_u_sponge[k]);
            }
        }

        if(use_ylo_damping){
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / width_y_low;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - density_on_u_face*mean_u_sponge[k]);
            }
        }
        if(use_yhi_damping){
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / width_y_high;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - density_on_u_face*mean_u_sponge[k]);
            }
        }

        if(use_zlo_damping){
            if (z < zlo_zone_edge) {
                Real xi = (zlo_zone_edge - z) / width_z_low;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - density_on_u_face*mean_u_sponge[k]);
            }
        }


        if(use_zhi_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / width_z_high;
                x_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (x_momentum_arr(i, j, k) - density_on_u_face*mean_u_sponge[k]);
            }
        }
    });


    ParallelFor(tby, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + (ii+half_value) * dx[0];
        Real y = domain_origin[1] + jj * dx[1];
        Real z = half_value * (z_phys_center(i,j-1,k) + z_phys_center(i,j,k));
        Real density_on_v_face = half_value * (cell_values(i,j-1,k,0) + cell_values(i,j,k,0));

        if(use_xlo_damping){
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / width_x_low;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - density_on_v_face*mean_v_sponge[k]);
            }
        }
        if(use_xhi_damping){
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / width_x_high;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - density_on_v_face*mean_v_sponge[k]);
            }
        }

        if(use_ylo_damping){
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / width_y_low;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - density_on_v_face*mean_v_sponge[k]);
            }
        }
        if(use_yhi_damping){
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / width_y_high;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - density_on_v_face*mean_v_sponge[k]);
            }
        }

        if(use_zlo_damping){
            if (z < zlo_zone_edge) {
                Real xi = (zlo_zone_edge - z) / width_z_low;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - density_on_v_face*mean_v_sponge[k]);
            }
        }


        if(use_zhi_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / width_z_high;
                y_momentum_tendency(i, j, k) -= sponge_damping_coeff * xi * xi * (y_momentum_arr(i, j, k) - density_on_v_face*mean_v_sponge[k]);
            }
        }
    });
}
