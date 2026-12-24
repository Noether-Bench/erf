void init_state_disturbance (
    const amrex::Box&  bx,
    amrex::Array4<amrex::Real const> const& state,
    amrex::Array4<amrex::Real      > const& state_disturbance,
    amrex::Array4<amrex::Real      > const& hydrostatic_density,
    amrex::Array4<amrex::Real      > const& hydrostatic_pressure,
    amrex::Array4<amrex::Real const> const& z_node_heights,
    amrex::Array4<amrex::Real const> const& z_cc_field,
    amrex::Array4<amrex::Real const> const& z_surface_node,
    amrex::GeometryData const& geomdata,
    amrex::Array4<amrex::Real const> const& mf_m,
    const SolverSettings& sc,
    const int lev) override;

void init_velocity_disturbance (
    const amrex::Box& xbx,
    const amrex::Box& ybx,
    const amrex::Box& zbx,
    amrex::Array4<amrex::Real      > const& x_vel_disturbance,
    amrex::Array4<amrex::Real      > const& y_vel_disturbance,
    amrex::Array4<amrex::Real      > const& z_vel_disturbance,
    amrex::Array4<amrex::Real const> const& z_node_heights,
    amrex::Array4<amrex::Real const> const& z_surface_node,
    amrex::GeometryData const& geomdata,
    amrex::Array4<amrex::Real const> const& map_factor_u,
    amrex::Array4<amrex::Real const> const& mf_v,
    const SolverSettings& sc,
    const int lev) override;

AMREX_GPU_DEVICE
static
amrex::Real
atmsim_vortex_profile (
  amrex::Real x,  amrex::Real y,
  amrex::Real xc, amrex::Real yc,
  amrex::Real R,  amrex::Real beta,
  amrex::Real sigma)
{
  const amrex::Real r2 = ((x-xc)*(x-xc) + (y-yc)*(y-yc)) / (R*R);
  return beta * std::exp(-r2/(two*sigma*sigma));
}

