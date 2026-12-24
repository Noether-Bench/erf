#ifndef ATMSIM_INTERPOLATE_BILINEAR_H_
#define ATMSIM_INTERPOLATE_BILINEAR_H_

#include "AMReX_GpuPrint.H"
#include "AtmSim_StateData.H"


AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
int flatten_index (int i, int j, int k,
             int nx, int ny)
{

    int si = k*nx*ny + j*nx + i;
    return si;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
int clamp_grid_index (int idx, int npts)
{
    if (npts <= 1) {
        return 0;
    }

    return amrex::max(0, amrex::min(idx, npts - 2));
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
int locate_cell (amrex::Real x, amrex::Real x0, amrex::Real dx, int npts)
{
    if (npts <= 1) {
        return 0;
    }

    return clamp_grid_index(static_cast<int>(std::floor((x - x0) / dx)), npts);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
amrex::Real lerp_fraction (amrex::Real x, amrex::Real xlo, amrex::Real xhi)
{
    return (xhi > xlo) ? (x - xlo) / (xhi - xlo) : amrex::Real(0);
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
void sample_grid_bilerp (const amrex::Real* xvec, const amrex::Real* yvec, const amrex::Real* z_knots,
                const amrex::Real x_step, const amrex::Real y_step,
                const int nx, const int ny, const int nz,
                const amrex::Real x, const amrex::Real y, const amrex::Real z,
                const amrex::Real* field_data,
                amrex::Real& interp_tmp_val)
{

    amrex::Real x_interp_val = x;
    amrex::Real y_interp_val = y;
    amrex::Real z_clamped = z;

    if (x_interp_val < xvec[0]) x_interp_val = xvec[0];
    if (x_interp_val > xvec[nx-1]) x_interp_val = xvec[nx-1];

    if (y_interp_val < yvec[0]) y_interp_val = yvec[0];
    if (y_interp_val > yvec[ny-1]) y_interp_val = yvec[ny-1];

    if (z_clamped < z_knots[0]) z_clamped = z_knots[0];
    if (z_clamped > z_knots[nz-1]) z_clamped = z_knots[nz-1];

    int iloc = locate_cell(x_interp_val, xvec[0], x_step, nx);
    int jloc = locate_cell(y_interp_val, yvec[0], y_step, ny);

    int kloc = 0;
    if (nz > 1) {
        kloc = nz - 2;
        for (int k = 1; k < nz; ++k) {
            if (z_knots[k] >= z_clamped) {
                kloc = k - 1;
                break;
            }
        }
    }

    int ihi = (nx > 1) ? iloc + 1 : iloc;
    int jhi = (ny > 1) ? jloc + 1 : jloc;
    int khi = (nz > 1) ? kloc + 1 : kloc;

    amrex::Real xlo = xvec[iloc];
    amrex::Real ylo = yvec[jloc];
    amrex::Real zlo = z_knots[kloc];

    amrex::Real w_x = lerp_fraction(x_interp_val, xlo, xvec[ihi]);
    amrex::Real w_y = lerp_fraction(y_interp_val, ylo, yvec[jhi]);
    amrex::Real w_z = lerp_fraction(z_clamped, zlo, z_knots[khi]);

    int stencil0 = flatten_index(iloc,jloc,kloc,nx,ny);
    int stencil1 = flatten_index(ihi ,jloc,kloc,nx,ny);
    int stencil2 = flatten_index(ihi ,jhi ,kloc,nx,ny);
    int stencil3 = flatten_index(iloc,jhi ,kloc,nx,ny);
    int stencil4 = flatten_index(iloc,jloc,khi ,nx,ny);
    int stencil5 = flatten_index(ihi ,jloc,khi ,nx,ny);
    int stencil6 = flatten_index(ihi ,jhi ,khi ,nx,ny);
    int stencil7 = flatten_index(iloc,jhi ,khi ,nx,ny);

    interp_tmp_val = (1-w_x)*(1-w_y)*(1-w_z)*field_data[stencil0] + w_x*(1-w_y)*(1-w_z)*field_data[stencil1] +
          w_x*w_y*(1-w_z)*field_data[stencil2] + (1-w_x)*w_y*(1-w_z)*field_data[stencil3] +
          (1-w_x)*(1-w_y)*w_z*field_data[stencil4] + w_x*(1-w_y)*w_z*field_data[stencil5] +
          w_x*w_y*w_z*field_data[stencil6] + (1-w_x)*w_y*w_z*field_data[stencil7];

}

AMREX_GPU_DEVICE
inline
amrex::Real fill_from_coarse (const amrex::Array4<const amrex::Real>& crse,
                       int n,
                       amrex::Real x, amrex::Real y, amrex::Real z,
                       const amrex::Real* coarse_origin,
                       const amrex::Real* coarse_spacing)
{
    amrex::Real cell_pos_x = (x - coarse_origin[0]) / coarse_spacing[0];
    amrex::Real cell_pos_y = (y - coarse_origin[1]) / coarse_spacing[1];
    amrex::Real cell_pos_z = (z - coarse_origin[2]) / coarse_spacing[2];

    int ic = static_cast<int>(amrex::Math::floor(cell_pos_x));
    int jc = static_cast<int>(amrex::Math::floor(cell_pos_y));
    int kc = static_cast<int>(amrex::Math::floor(cell_pos_z));

    amrex::Real dx = cell_pos_x - ic;
    amrex::Real dy = cell_pos_y - jc;
    amrex::Real dz = cell_pos_z - kc;

    amrex::Real v000 = crse(ic,     jc,     kc,     n);
    amrex::Real v100 = crse(ic + 1, jc,     kc,     n);
    amrex::Real corner010 = crse(ic,     jc + 1, kc,     n);
    amrex::Real corner110 = crse(ic + 1, jc + 1, kc,     n);
    amrex::Real v001 = crse(ic,     jc,     kc + 1, n);
    amrex::Real v101 = crse(ic + 1, jc,     kc + 1, n);
    amrex::Real corner011 = crse(ic,     jc + 1, kc + 1, n);
    amrex::Real corner111 = crse(ic + 1, jc + 1, kc + 1, n);

    amrex::Real v = v000 * (1 - dx) * (1 - dy) * (1 - dz) +
            v100 * dx       * (1 - dy) * (1 - dz) +
            corner010 * (1 - dx) * dy       * (1 - dz) +
            corner110 * dx       * dy       * (1 - dz) +
            v001 * (1 - dx) * (1 - dy) * dz       +
            v101 * dx       * (1 - dy) * dz       +
            corner011 * (1 - dx) * dy       * dz       +
            corner111 * dx       * dy       * dz;

    return v;
}

AMREX_FORCE_INLINE
AMREX_GPU_HOST_DEVICE
void bilinear_sample_2d (const amrex::Real* xvec, const amrex::Real* yvec,
                            const amrex::Real x_step, const amrex::Real y_step,
                            const int nx, const int ny,
                            amrex::Real x, amrex::Real y,
                            const amrex::Real* field_data,
                            amrex::Real& interp_tmp_val)
{
        if(x<xvec[0]) {
            x = xvec[0];
        }
        if(x>xvec[nx-1]) {
            x = xvec[nx-1];
        }

        if(y<yvec[0]) {
            y = yvec[0];
        }
        if(y>yvec[ny-1]) {
            y = yvec[ny-1];
        }

        int iloc = locate_cell(x, xvec[0], x_step, nx);
        int jloc = locate_cell(y, yvec[0], y_step, ny);
        int ihi = (nx > 1) ? iloc + 1 : iloc;
        int jhi = (ny > 1) ? jloc + 1 : jloc;

        amrex::Real xlo = xvec[iloc];
        amrex::Real ylo = yvec[jloc];

        amrex::Real w_x = lerp_fraction(x, xlo, xvec[ihi]);
        amrex::Real w_y = lerp_fraction(y, ylo, yvec[jhi]);

        int stencil0 = flatten_index(iloc,jloc,0,nx,ny);
        int stencil1 = flatten_index(ihi ,jloc,0,nx,ny);
        int stencil2 = flatten_index(ihi ,jhi ,0,nx,ny);
        int stencil3 = flatten_index(iloc,jhi ,0,nx,ny);

        interp_tmp_val = (1-w_x)*(1-w_y)*field_data[stencil0] + w_x*(1-w_y)*field_data[stencil1] +
                  w_x*w_y*field_data[stencil2] + (1-w_x)*w_y*field_data[stencil3];

}


#endif
