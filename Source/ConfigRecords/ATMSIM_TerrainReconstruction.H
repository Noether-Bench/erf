#ifndef ATMSIM_TERRAIN_RECONSTRUCTION_H_
#define ATMSIM_TERRAIN_RECONSTRUCTION_H_

#include <string>

#include <AMReX_Enum.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

AMREX_ENUM(NodalTerrainScheme,
    Average, Exact, Limited4
);

inline std::string
read_terrain_scheme (amrex::ParmParse const& pp,
                             NodalTerrainScheme& terrain_scheme)
{
    pp.query_enum_case_insensitive("terrain_scheme", terrain_scheme);

    if (!pp.contains("deprecated_node_average_flag")) { return {}; }

    bool deprecated_node_average_flag = false;
    pp.query("deprecated_node_average_flag", deprecated_node_average_flag);
    amrex::Print() << "WARNING: sim.deprecated_node_average_flag is deprecated; use "
                   << "sim.terrain_scheme = average, exact or limited4" << std::endl;

    bool const terrain_option_given = pp.contains("terrain_scheme");
    if (deprecated_node_average_flag) {
        if (terrain_option_given && terrain_scheme != NodalTerrainScheme::Average) {
            return "sim.deprecated_node_average_flag = true contradicts "
                   "sim.terrain_scheme; set only sim.terrain_scheme";
        }
        terrain_scheme = NodalTerrainScheme::Average;
    } else if (terrain_scheme == NodalTerrainScheme::Average) {
        return "sim.deprecated_node_average_flag = false contradicts "
               "sim.terrain_scheme = average; set only sim.terrain_scheme";
    } else if (!terrain_option_given) {
        amrex::Print() << "WARNING: sim.deprecated_node_average_flag = false now selects the "
                       << "default, sim.terrain_scheme = limited4; set it to exact "
                       << "for the previous behavior" << std::endl;
    }
    return {};
}

#endif
