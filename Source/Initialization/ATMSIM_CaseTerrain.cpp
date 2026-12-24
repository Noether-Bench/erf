
#include "AMReX_ParmParse.H"
#include "AtmSim_Constants.H"
#include "ATMSIM_TerrainGeometry.H"

using namespace amrex;

void
init_user_terrain ( const Geometry& geom,
                         FArrayBox& terrain_height_fab,
                         const double& t_fill_now)
{
    ParmParse pp("sim");
    bool probe_mapfactor = false;
    pp.queryAdd("probe_mapfactor",probe_mapfactor);

    Real mf_m;
    if (probe_mapfactor) {
        mf_m = half_value;
    } else {
        mf_m = one;
    }

    auto dx = geom.CellSizeArray();
    auto domain_origin = geom.ProbLoArray();
    auto DomainHighCoords = geom.ProbHiArray();

    const amrex::Box& domain = geom.Domain();
    int domlo_x = domain.smallEnd(0); int domhi_x = domain.bigEnd(0) + 1;
    int domlo_y = domain.smallEnd(1); int domhi_y = domain.bigEnd(1) + 1;
    int domlo_z = domain.smallEnd(2);

    Real xcen = half_value * (domain_origin[0] + DomainHighCoords[0]) / mf_m;
    Real ctr_y_val = half_value * (domain_origin[1] + DomainHighCoords[1]) / mf_m;

    int k0 = domlo_z;

    std::string terrain_kind = "None";
    ParmParse problem_parms("prob"); problem_parms.queryAdd("terrain_kind", terrain_kind);

    amrex::Box zbx = terrain_height_fab.box();
    if (zbx.smallEnd(2) <= k0)
    {
        amrex::Array4<Real> const& z_field_view = terrain_height_fab.array();

        if (terrain_kind == "WoA") {

            int dir = 0;  problem_parms.queryAdd("dir", dir);

            Real  L        = Real(100.0); problem_parms.queryAdd("L"        , L);
            Real  height_shift = zero;        problem_parms.queryAdd("height_shift" , height_shift);

            Real  hm       = zero;        problem_parms.queryAdd("hmax" , hm);

            Real  a        = half_value;      problem_parms.queryAdd("a"    , a);
            if (hm == 0) {
                AMREX_ALWAYS_ASSERT_WITH_MESSAGE(a > zero, "prob.a must be > 0 for the WoA user_spec terrain");
            }
            Real  num      = Real(8.) * a * a * a;

            if (dir == 0) {
                ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
                {
                    int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);

                    Real x = (domain_origin[0] + ii * dx[0] - xcen) * mf_m;

                    if (hm==0) {
                        z_field_view(i,j,k0) = num / (x*x + 4 * a * a) + height_shift;
                    } else {
                        Real x_L = x / L;
                        z_field_view(i,j,k0) = hm / (1 + x_L*x_L) + height_shift;
                    }
                });
            } else if (dir == 1) {
                ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
                {
                    int jj = amrex::min(amrex::max(j,domlo_y),domhi_y);

                    Real y = (domain_origin[1] + jj * dx[1] - ctr_y_val) * mf_m;

                    if (hm==0) {
                        z_field_view(i,j,k0) = num / (y*y + Real(4.0) * a * a) + height_shift;
                    } else {
                        Real y_L = y / L;
                        z_field_view(i,j,k0) = hm / (one + y_L*y_L) + height_shift;
                    }
                });
            } else if (dir == 2) {
                ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
                {
                    int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);
                    int jj = amrex::min(amrex::max(j,domlo_y),domhi_y);

                    Real x = (domain_origin[0] + ii * dx[0] - xcen) * mf_m;
                    Real y = (domain_origin[1] + jj * dx[1] - ctr_y_val) * mf_m;
                    Real r = std::sqrt(x*x + y*y);

                    if (hm==0) {
                        z_field_view(i,j,k0) = num / (r*r + Real(4.0) * a * a) + height_shift;
                    } else {
                        Real r_L = r / L;
                        z_field_view(i,j,k0) = hm / (one + r_L*r_L) + height_shift;
                    }
                });
            } else {
                amrex::Abort("Unknown dir in ATMSIM_Prob.cpp");
            }

        } else if (terrain_kind == "wave_hill") {

            Real mountain_half_width  = Real(5000.0); problem_parms.queryAdd("a"     , mountain_half_width);
            Real Hm     = Real(250.0);  problem_parms.queryAdd("hm"    , Hm);
            Real lambda = Real(4000.0); problem_parms.queryAdd("lambda", lambda);
            Real asq    = mountain_half_width * mountain_half_width;

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);

                Real x = (domain_origin[0] + ii * dx[0] - xcen);

                Real cosx = std::cos(PI * x / lambda);

                z_field_view(i,j,k0) = Hm * std::exp(-x*x/asq) * cosx * cosx;
            });

        } else if (terrain_kind == "HalfCylinder") {

            Real asq = half_value * half_value;

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);

                Real x = (domain_origin[0] + ii * dx[0] - xcen);

                Real rsq = x*x;

                if (rsq < asq) {
                    z_field_view(i,j,k0) = std::sqrt(asq - rsq);
                } else {
                    z_field_view(i,j,k0) = zero;
                }
            });

        } else if (terrain_kind == "Hemisphere") {

            Real asq = half_value * half_value;

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);
                int jj = amrex::min(amrex::max(j,domlo_y),domhi_y);

                Real x = (domain_origin[0] + ii * dx[0] - xcen);
                Real y = (domain_origin[1] + jj * dx[1] - ctr_y_val);

                Real rsq = x*x + y*y;

                if (rsq < asq) {
                    z_field_view(i,j,k0) = std::pow(asq-rsq, half_value);
                } else {
                    z_field_view(i,j,k0) = zero;
                }
            });

        } else if (terrain_kind == "MovingSineWave") {

            Real WaveAmplitude        = zero;  problem_parms.queryAdd("WaveAmplitude", WaveAmplitude);
            Real terrain_wave_spacing  = Real(100.); problem_parms.queryAdd("terrain_wave_spacing", terrain_wave_spacing);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(terrain_wave_spacing > zero, "prob.terrain_wave_spacing must be > 0");

            Real kp          = two * PI / terrain_wave_spacing;
            Real g           = GRAVITY_ACCEL;
            Real omega       = std::sqrt(g * kp);

            Real time = static_cast<Real>(t_fill_now);

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);

                Real x = domain_origin[0] + ii * dx[0];

                Real height = WaveAmplitude * std::sin(kp * x - omega * time);

                z_field_view(i,j,k0) = height;
            });

        } else if (terrain_kind == "WindFarmTest") {

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);
                int jj = amrex::min(amrex::max(j,domlo_y),domhi_y);

                Real x = (domain_origin[0] + ii * dx[0] - xcen);
                Real y = (domain_origin[1] + jj * dx[1] - ctr_y_val);

                Real x_L = x/Real(100.0);
                Real y_L = y/Real(100.0);

                z_field_view(i,j,k0) = Real(100.0) / (one + x_L*x_L + y_L*y_L);
            });

        } else if (terrain_kind == "RaisedFlat") {
            Real  height_shift = zero; problem_parms.queryAdd("height_shift" , height_shift);
            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                z_field_view(i,j,k0) = height_shift;
            });
        } else if (terrain_kind == "Cos4Hill") {

            Real hm = zero; problem_parms.queryAdd("hmax", hm);
            Real L  = Real(100.0); problem_parms.queryAdd("L", L);
            Real height_shift = zero; problem_parms.queryAdd("height_shift", height_shift);
            Real supportRadius = four * L;

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {

                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);
                int jj = amrex::min(amrex::max(j,domlo_y),domhi_y);

                Real x = (domain_origin[0] + ii * dx[0] - xcen);
                Real y = (domain_origin[1] + jj * dx[1] - ctr_y_val);
                Real r = std::sqrt(x*x + y*y);

                if (r < supportRadius) {
                    z_field_view(i,j,k0) = height_shift + hm * Real(0.0625) * std::pow(one + std::cos(PI*r/supportRadius), four);
                } else {
                    z_field_view(i,j,k0) = height_shift;
                }
            });

        } else if (terrain_kind == "TriangularRidge") {

            Real half_span = Real(1000.0); problem_parms.queryAdd("ridge_half_width", half_span);
            Real slope      = Real(0.1);    problem_parms.queryAdd("ridge_slope"     , slope);
            Real ridge_center_x   = xcen;         problem_parms.queryAdd("ridge_center_x"        , ridge_center_x);
            Real height_shift   = zero;         problem_parms.queryAdd("height_shift"        , height_shift);

            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                int ii = amrex::min(amrex::max(i,domlo_x),domhi_x);

                Real x = (domain_origin[0] + ii * dx[0]) / mf_m - ridge_center_x;
                z_field_view(i,j,k0) = height_shift + slope * amrex::max(half_span - std::abs(x), Real(0.));

            });

        } else if (terrain_kind == "None") {
            Real z_domain_bottom = domain_origin[2];
            ParallelFor(zbx, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                z_field_view(i,j,k0) = z_domain_bottom;
            });
        } else {
            Abort("Don't know this terrain_kind");
        }
    }
}
