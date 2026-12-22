#ifndef ATMSIM_OBSRELAXSERIES_H_
#define ATMSIM_OBSRELAXSERIES_H_

#include <AMReX_REAL.H>
#include <AMReX_Vector.H>

#include <array>
#include <istream>
#include <string>

namespace obs_relax {

enum Comp : int { U = 0, V = 1, W = 2, PotTemp = 3, NComp = 4 };

const char* comp_name (int comp);

struct SiteRecord
{
    double time = 0.0;
    std::array<amrex::Vector<amrex::Real>, NComp> mean;
    std::array<amrex::Vector<amrex::Real>, NComp> sigma;
};

struct SiteSeries
{
    amrex::Vector<amrex::Real>    heights;
    amrex::Vector<SiteRecord>  records;
    std::array<bool, NComp>       has = {false, false, false, false};
};

bool parse_site_series (std::istream& is, const std::string& source,
                           amrex::Real no_data_value,
                           SiteSeries& series, std::string& error);

struct Profile
{
    amrex::Vector<amrex::Real> z;
    amrex::Vector<amrex::Real> mean;
    amrex::Vector<amrex::Real> sigma;

    void clear () { z.clear(); mean.clear(); sigma.clear(); }
};

bool column_profiles_at_time (const SiteSeries& series, double t,
                       amrex::Real grid_angle_cos, amrex::Real rot_sin_mf,
                       std::array<Profile, NComp>& profiles);

}

#endif
