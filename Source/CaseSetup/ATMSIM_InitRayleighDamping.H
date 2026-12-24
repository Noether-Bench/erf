#include <AtmSim_ParFunctions.H>
#include <AMReX_ParmParse.H>

void
atmsim_init_rayleigh_damping (amrex::Vector<amrex::Vector<amrex::Real> >& rayleigh_profiles,
                   amrex::Geometry const& geom,
                   std::unique_ptr<amrex::MultiFab>&  ,
                   amrex::Real  ) override
{
    amrex::ParmParse problem_parms("prob");
    amrex::Real U_0 =   zero; problem_parms.query("rayleigh_U_0", U_0);
    amrex::Real V_0 =   zero; problem_parms.query("rayleigh_V_0", V_0);
    amrex::Real W_0 =   zero; problem_parms.query("rayleigh_W_0", W_0);
    amrex::Real T_0 = amrex::Real(300.0); problem_parms.query("rayleigh_T_0", T_0);

    const int khi = geom.Domain().bigEnd()[2];

    for (int k = 0; k <= khi; k++)
    {
        rayleigh_profiles[RelaxComp::xvel_base][k]     = U_0;
        rayleigh_profiles[RelaxComp::yvel_base][k]     = V_0;
        rayleigh_profiles[RelaxComp::w_bar_prof][k]     = W_0;
        rayleigh_profiles[RelaxComp::theta_bar_rayl][k] = T_0;
    }

    amrex::ParmParse pp_atmsim("sim");
    std::string problem_name_raw; pp_atmsim.get("case_tag",problem_name_raw);
    std::string problem_name_lower = amrex::toLower(problem_name_raw);

    if (problem_name_lower == "moving terrain") {
        for (int k = 60; k <= khi; k++)
        {
            rayleigh_profiles[RelaxComp::xvel_base][k]     = two;
            rayleigh_profiles[RelaxComp::yvel_base][k]     = one;
            rayleigh_profiles[RelaxComp::w_bar_prof][k]     = zero;
            rayleigh_profiles[RelaxComp::theta_bar_rayl][k] = T_0;
        }
    }
}
