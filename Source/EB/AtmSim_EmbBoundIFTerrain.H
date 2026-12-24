#ifndef ATMSIM_TERRAIN_SDF_H_
#define ATMSIM_TERRAIN_SDF_H_

#include <AMReX_Array.H>
#include <AMReX_EB2_IF_Base.H>

#include <cmath>
#include <algorithm>


class TerrainSdf
    : amrex::GPUable
{
public:

    TerrainSdf (amrex::FArrayBox const& a_terrain_heights, amrex::Geometry const& a_geom,
               amrex::Gpu::DeviceVector<amrex::Real>& a_level_spacing,
               bool a_wrap_horizontal = false,
               bool a_flat_outside_data = false,
               bool a_z_already_mapped = false,
               bool a_ground_is_regular = false)
        : terr_zfield_view(a_terrain_heights.const_array()),
          stretched_dz_ptr(a_level_spacing.data()),
          dx(a_geom.CellSize(0)),
          dy(a_geom.CellSize(1)),
          dz(a_geom.CellSize(2)),
          prob_lo_x(a_geom.ProbLo(0)),
          prob_lo_y(a_geom.ProbLo(1)),
          prob_lo_z(a_geom.ProbLo(2)),
          prob_hi_x(a_geom.ProbHi(0)),
          prob_hi_y(a_geom.ProbHi(1)),
          i_upper(static_cast<int>(std::round((a_geom.ProbHi(0)-a_geom.ProbLo(0))/a_geom.CellSize(0)))),
          j_upper(static_cast<int>(std::round((a_geom.ProbHi(1)-a_geom.ProbLo(1))/a_geom.CellSize(1)))),
          zbox_hi(static_cast<int>(std::round((a_geom.ProbHi(2)-a_geom.ProbLo(2))/a_geom.CellSize(2)))),
          wrap_along_x(a_wrap_horizontal && a_geom.isPeriodic(0)),
          wrap_along_y(a_wrap_horizontal && a_geom.isPeriodic(1)),
          flat_outside_data(a_flat_outside_data),
          z_already_mapped(a_z_already_mapped),
          ground_is_regular(a_ground_is_regular),
          regular_nudge(amrex::Real(1.e-4)*std::min({dx,dy,dz})),
          extent_x_min(prob_lo_x + a_terrain_heights.box().smallEnd(0)*dx),
          extent_x_max(prob_lo_x + a_terrain_heights.box().bigEnd(0)*dx),
          extent_y_min(prob_lo_y + a_terrain_heights.box().smallEnd(1)*dy),
          extent_y_max(prob_lo_y + a_terrain_heights.box().bigEnd(1)*dy)
        {}

    AMREX_GPU_HOST_DEVICE inline
    amrex::Real operator() (AMREX_D_DECL(amrex::Real x, amrex::Real y, amrex::Real z))
        const noexcept
    {
        int i1{};
        int j1{};
        int i2{};
        int j2{};

        amrex::Real x1{};
        amrex::Real x2{};
        amrex::Real y1{};
        amrex::Real y2{};
        amrex::Real w1{};
        amrex::Real w2{};
        amrex::Real terr_height_val{amrex::Real(0.0)};

        auto wrap = [] (amrex::Real a, amrex::Real lo, amrex::Real hi) {
            if (a >= lo && a < hi) { return a; }
            const amrex::Real len = hi - lo;
            amrex::Real r = std::fmod(a - lo, len);
            if (r < amrex::Real(0.0)) { r += len; }
            if (r >= len) { r = amrex::Real(0.0); }
            return lo + r;
        };
        if (wrap_along_x) { x = wrap(x, prob_lo_x, prob_hi_x); }
        if (wrap_along_y) { y = wrap(y, prob_lo_y, prob_hi_y); }

        amrex::Real z_computational = z;
        if (!z_already_mapped) {
            const int k1 = amrex::Clamp(static_cast<int>(std::floor((z-prob_lo_z) / dz)), 0, zbox_hi - 1);
            const amrex::Real z1 = prob_lo_z + k1*dz;
            const amrex::Real frac_cell_z = (z - z1)/dz;
            z_computational = prob_lo_z;
            for (int kk = 0; kk < k1; ++kk) {
                z_computational += stretched_dz_ptr[kk];
            }
            z_computational += frac_cell_z * stretched_dz_ptr[k1];
        }

        if (flat_outside_data &&
            (x < extent_x_min || x >= extent_x_max || y < extent_y_min || y >= extent_y_max)) {
            return -(z_computational - (prob_lo_z-regular_nudge));
        }

        if        (x <= prob_lo_x && y <= prob_lo_y) {
            terr_height_val = terr_zfield_view(0   ,0   ,0);
        } else if (x >= prob_hi_x && y <= prob_lo_y) {
            terr_height_val = terr_zfield_view(i_upper,0   ,0);
        } else if (x >= prob_hi_x && y >= prob_hi_y) {
            terr_height_val = terr_zfield_view(i_upper,j_upper,0);
        } else if (x <= prob_lo_x && y >= prob_hi_y) {
            terr_height_val = terr_zfield_view(0   ,j_upper,0);
        } else if (x > prob_lo_x && x < prob_hi_x && (y <= prob_lo_y || y >= prob_hi_y) ) {
            i1 = static_cast<int>(std::floor((x-prob_lo_x) / dx));
            i2 = i1+1;
            x1 = prob_lo_x + i1*dx;
            x2 = x1 + dx;
            w1 = (x2-x)/dx;
            w2 = (x-x1)/dx;
            if        (y <= prob_lo_y){
                terr_height_val = w1*terr_zfield_view(i1,0   ,0) + w2*terr_zfield_view(i2,0   ,0);
            } else if (y >= prob_hi_y) {
                terr_height_val = w1*terr_zfield_view(i1,j_upper,0) + w2*terr_zfield_view(i2,j_upper,0);
            }
        } else if (y > prob_lo_y && y < prob_hi_y && (x <= prob_lo_x || x >= prob_hi_x) ) {
            j1 = static_cast<int>(std::floor((y-prob_lo_y) / dy));
            j2 = j1+1;
            y1 = prob_lo_y + j1*dy;
            y2 = y1 + dy;
            w1 = (y2-y)/dy;
            w2 = (y-y1)/dy;
            if        (x <= prob_lo_x){
                terr_height_val = w1*terr_zfield_view(0   ,j1,0) + w2*terr_zfield_view(0   ,j2,0);
            } else if (x >= prob_hi_x) {
                terr_height_val = w1*terr_zfield_view(i_upper,j1,0) + w2*terr_zfield_view(i_upper,j2,0);
            }
        } else {
            i1 = static_cast<int>(std::floor((x-prob_lo_x) / dx));
            i2 = i1+1;
            j1 = static_cast<int>(std::floor((y-prob_lo_y) / dy));
            j2 = j1+1;
            x1 = prob_lo_x + i1*dx;
            x2 = x1 + dx;
            y1 = prob_lo_y + j1*dy;
            y2 = y1 + dy;

            const amrex::Real denom = dx*dy;
            const amrex::Real w11 = (x2-x)*(y2-y)/denom;
            const amrex::Real w12 = (x2-x)*(y-y1)/denom;
            const amrex::Real w21 = (x-x1)*(y2-y)/denom;
            const amrex::Real w22 = (x-x1)*(y-y1)/denom;
            terr_height_val = w11*terr_zfield_view(i1,j1,0) + w12*terr_zfield_view(i1,j2,0) + w21*terr_zfield_view(i2,j1,0) + w22*terr_zfield_view(i2,j2,0);
        }
        if (ground_is_regular && terr_height_val <= prob_lo_z) {
            terr_height_val = prob_lo_z-regular_nudge;
        }
        return -(z_computational - terr_height_val);
    }

    AMREX_GPU_HOST_DEVICE
    inline amrex::Real operator() (const amrex::RealArray& p) const noexcept
    {
        return this->operator() (AMREX_D_DECL(p[0], p[1], p[2]));
    }

protected:
    amrex::Array4<amrex::Real const> terr_zfield_view;
    amrex::Real const* stretched_dz_ptr;
    amrex::Real dx, dy, dz;
    amrex::Real prob_lo_x, prob_lo_y, prob_lo_z;
    amrex::Real prob_hi_x, prob_hi_y;
    int i_upper, j_upper;
    int zbox_hi;
    bool wrap_along_x, wrap_along_y;
    bool flat_outside_data;
    bool z_already_mapped;
    bool ground_is_regular;
    amrex::Real regular_nudge;
    amrex::Real extent_x_min, extent_x_max, extent_y_min, extent_y_max;
};

#endif
