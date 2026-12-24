ParmParse problem_parms("prob");
int axis = 0;
Real theta_lower_val = 300.0;
Real theta_upper_val = 301.0;
problem_parms.query("axis", axis);
problem_parms.query("theta_lower_val", theta_lower_val);
problem_parms.query("theta_upper_val", theta_upper_val);
AMREX_ALWAYS_ASSERT_WITH_MESSAGE(axis >= 0 && axis < AMREX_SPACEDIM,
                                 "prob.axis must be 0, 1 or 2");

const Real domain_lo_axis = geomdata.ProbLo(axis);
const Real cell_size_axis     = geomdata.CellSize(axis);
const Real length      = geomdata.ProbHi(axis) - geomdata.ProbLo(axis);

ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
{
    const int index = (axis == 0) ? i : ((axis == 1) ? j : k);
    const Real coordinate = domain_lo_axis + (static_cast<Real>(index) + Real(0.5)) * cell_size_axis;
    const Real pottemp = theta_lower_val + (theta_upper_val - theta_lower_val) * (coordinate - domain_lo_axis) / length;
    const Real rho = state(i,j,k,ConsDensity_comp);
    state_disturbance(i,j,k,RhoPotTemp_comp) = rho * pottemp - state(i,j,k,RhoPotTemp_comp);
});
