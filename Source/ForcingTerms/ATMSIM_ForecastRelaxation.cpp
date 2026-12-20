#include <AMReX_MultiFab.H>
#include <ATMSIM_SourceTermHeaders.H>
#include <AMReX_ParmParse.H>

using namespace amrex;

void
ApplyBoundaryForcing_FromForecast (
  const SolverSettings& solveConfig,
  const Geometry geom,
  const Box& tbx,
  const Box& tby,
  const Box& tbz,
  const Array4<const Real>& z_phys_nd,
  const Array4<Real>& x_momentum_tendency,
  const Array4<Real>& y_momentum_tendency,
  const Array4<Real>& z_momentum_tendency,
  const Array4<const Real>& x_momentum_arr,
  const Array4<const Real>& y_momentum_arr,
  const Array4<const Real>& rho_zface_store,
  const Array4<const Real>& rho_u_ref_state,
  const Array4<const Real>& rho_v_ref_state,
  const Array4<const Real>& rho_w_ref_state,
  const Array4<const Real>& cons_ref_state)

{
    auto dx = geom.CellSizeArray();
    auto DomainHighCoords = geom.ProbHiArray();
    auto domain_origin = geom.ProbLoArray();

    amrex::ignore_unused(rho_w_ref_state);

    const Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0);
    int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1);
    int domhi_y = domain.bigEnd(1) + 1;

    Real forcing_lateral_sponge_length   = solveConfig.forcing_lateral_sponge_length;
    Real packed_input_lateral_absorb_strength = solveConfig.packed_input_lateral_absorb_strength;

    bool packed_input_top_absorb_damping      = solveConfig.packed_input_top_absorb_damping;
    Real forcing_z_high_sponge_length       = solveConfig.forcing_z_high_sponge_length;
    Real packed_input_top_absorb_strength     = solveConfig.packed_input_top_absorb_strength;

    Real xlo_zone_edge   = domain_origin[0] + forcing_lateral_sponge_length;
    Real x_high_sponge_start = DomainHighCoords[0] - forcing_lateral_sponge_length;
    Real ylo_zone_edge   = domain_origin[1] + forcing_lateral_sponge_length;
    Real y_high_sponge_start = DomainHighCoords[1] - forcing_lateral_sponge_length;
    Real z_high_sponge_start = DomainHighCoords[2] - forcing_z_high_sponge_length;

    AMREX_ALWAYS_ASSERT(xlo_zone_edge   > domain_origin[0]);
    AMREX_ALWAYS_ASSERT(x_high_sponge_start < DomainHighCoords[0]);
    AMREX_ALWAYS_ASSERT(ylo_zone_edge   > domain_origin[1]);
    AMREX_ALWAYS_ASSERT(y_high_sponge_start < DomainHighCoords[1]);

    ParallelFor(tbx, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + ii * dx[0];
        Real y = domain_origin[1] + (jj+half_value) * dx[1];

        Real density_on_u_face = half_value * (cons_ref_state(i-1,j,k,0) + cons_ref_state(i,j,k,0));
        Real rho_u_target  = rho_u_ref_state(i,j,k)*density_on_u_face;
            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / forcing_lateral_sponge_length;
                x_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (x_momentum_arr(i, j, k) - rho_u_target);
            }
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / forcing_lateral_sponge_length;
                x_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (x_momentum_arr(i, j, k) - rho_u_target);
            }
            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / forcing_lateral_sponge_length;
                x_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (x_momentum_arr(i, j, k) - rho_u_target);
            }
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / forcing_lateral_sponge_length;
                x_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (x_momentum_arr(i, j, k) - rho_u_target);
            }
    });


    ParallelFor(tby, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        int ii = amrex::min(amrex::max(i, domlo_x), domhi_x);
        int jj = amrex::min(amrex::max(j, domlo_y), domhi_y);

        Real x = domain_origin[0] + (ii+half_value) * dx[0];
        Real y = domain_origin[1] + jj * dx[1];

        Real density_on_v_face = half_value * (cons_ref_state(i,j-1,k,0) + cons_ref_state(i,j,k,0));
        Real rho_v_target  = rho_v_ref_state(i,j,k)*density_on_v_face;

            if (x < xlo_zone_edge) {
                Real xi = (xlo_zone_edge - x) / forcing_lateral_sponge_length;
                y_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (y_momentum_arr(i, j, k) - rho_v_target);
            }
            if (x > x_high_sponge_start) {
                Real xi = (x - x_high_sponge_start) / forcing_lateral_sponge_length;
                y_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (y_momentum_arr(i, j, k) - rho_v_target);
            }

            if (y < ylo_zone_edge) {
                Real xi = (ylo_zone_edge - y) / forcing_lateral_sponge_length;
                y_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (y_momentum_arr(i, j, k) - rho_v_target);
            }
            if (y > y_high_sponge_start) {
                Real xi = (y - y_high_sponge_start) / forcing_lateral_sponge_length;
                y_momentum_tendency(i, j, k) -= packed_input_lateral_absorb_strength * xi * xi * (y_momentum_arr(i, j, k) - rho_v_target);
            }
    });

    ParallelFor(tbz, [=] AMREX_GPU_DEVICE(int i, int j, int k)
    {
        Real z = z_phys_nd(i,j,k);

        if(packed_input_top_absorb_damping){
            if (z > z_high_sponge_start) {
                Real xi = (z - z_high_sponge_start) / forcing_z_high_sponge_length;
                z_momentum_tendency(i, j, k) -= packed_input_top_absorb_strength * xi * xi * (rho_zface_store(i, j, k) - zero);
            }
        }
    });
}
