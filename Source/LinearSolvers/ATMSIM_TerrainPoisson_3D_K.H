#ifndef ATMSIM_TERRAINPOISSON_3D_K_H_
#define ATMSIM_TERRAINPOISSON_3D_K_H_

#include <AMReX_FArrayBox.H>
#include "AtmSim_NumConst.H"

enum TerrainFaceBits : int {
    face_bit_xlo = 1, face_bit_xhi = 2,
    face_bit_ylo = 4, face_bit_yhi = 8,
    face_bit_zlo = 16, face_bit_zhi = 32,
    ext_bit_zlo = 64, ext_bit_zhi = 128
};

template <typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
T terrain_map_sq (amrex::Array4<T const> const& mf, int i, int j) noexcept
{
    if (!mf) { return T(1); }
    const T m = mf(i,j,0);
    return m*m;
}

template <typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
T terrain_flux_x (int i, int j, int k,
                      amrex::Array4<T const> const& sol,
                      amrex::Array4<T const> const& zp,
                      T dxinv,
                      amrex::Dim3 const& dlo = amrex::Dim3{0,0,0},
                      amrex::Dim3 const& dhi = amrex::Dim3{0,0,0},
                      int zf = 0) noexcept
{
    using amrex::Real;

    const int ku = ((zf & ext_bit_zhi) && k == dhi.z) ? k   : k+1;
    const int kl = ((zf & ext_bit_zlo) && k == dlo.z) ? k+1 : k;

    Real h_xi, h_zeta;

    Real dsol_x_lo = (sol(i,j,k) - sol(i-1,j,k)) * dxinv;

    Real dsol_z_lo_avg_hi  = half_value * ( sol(i,j,k+1) + sol(i-1,j,k+1)
                                     -sol(i,j,k  ) - sol(i-1,j,k  ) );
         h_xi         = fourth * ( zp(i+1,j  ,k+1) - zp(i-1,j  ,k+1)
                                      +zp(i+1,j+1,k+1) - zp(i-1,j+1,k+1) ) * dxinv;
         h_zeta       = fourth * ( zp(i,j  ,ku+1) - zp(i  ,j  ,ku-1)
                                      +zp(i,j+1,ku+1) - zp(i  ,j+1,ku-1) );
         dsol_z_lo_avg_hi *= h_xi / h_zeta;

    Real dsol_z_lo_avg_lo  = half_value * ( sol(i,j,k  ) + sol(i-1,j,k  )
                                     -sol(i,j,k-1) - sol(i-1,j,k-1) );

         h_xi         = fourth * ( zp(i+1,j  ,k  ) - zp(i-1,j  ,k  )
                                      +zp(i+1,j+1,k  ) - zp(i-1,j+1,k  ) ) * dxinv;
         h_zeta       = fourth * ( zp(i,j  ,kl+1) - zp(i  ,j  ,kl-1)
                                      +zp(i,j+1,kl+1) - zp(i  ,j+1,kl-1) );
         dsol_z_lo_avg_lo *= h_xi / h_zeta;

    dsol_x_lo -= half_value * ( dsol_z_lo_avg_hi + dsol_z_lo_avg_lo );

    return -dsol_x_lo;
}

template <typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
T terrain_flux_y (int i, int j, int k,
                      amrex::Array4<T const> const& sol,
                      amrex::Array4<T const> const& zp,
                      T dyinv,
                      amrex::Dim3 const& dlo = amrex::Dim3{0,0,0},
                      amrex::Dim3 const& dhi = amrex::Dim3{0,0,0},
                      int zf = 0) noexcept
{
    using amrex::Real;

    const int ku = ((zf & ext_bit_zhi) && k == dhi.z) ? k   : k+1;
    const int kl = ((zf & ext_bit_zlo) && k == dlo.z) ? k+1 : k;

    Real h_eta, h_zeta;

    Real dsol_y_lo = (sol(i,j,k) - sol(i,j-1,k)) * dyinv;

    Real dsol_z_avg_lo_hi  = half_value * ( sol(i,j,k+1) + sol(i,j-1,k+1)
                                     -sol(i,j,k  ) - sol(i,j-1,k  ) );
         h_eta        = fourth * ( zp(i  ,j+1,k+1) - zp(i  ,j-1,k+1)
                                      +zp(i+1,j+1,k+1) - zp(i+1,j-1,k+1) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j,ku+1) - zp(i  ,j  ,ku-1)
                                      +zp(i+1,j,ku+1) - zp(i+1,j  ,ku-1) );
         dsol_z_avg_lo_hi *= h_eta/ h_zeta;

    Real dsol_z_avg_lo_lo  = half_value * ( sol(i,j,k  ) + sol(i,j-1,k  )
                                     -sol(i,j,k-1) - sol(i,j-1,k-1) );

         h_eta        = fourth * ( zp(i  ,j+1,k  ) - zp(i  ,j-1,k  )
                                      +zp(i+1,j+1,k  ) - zp(i+1,j-1,k  ) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j,kl+1) - zp(i  ,j  ,kl-1)
                                      +zp(i+1,j,kl+1) - zp(i+1,j  ,kl-1) );
         dsol_z_avg_lo_lo *= h_eta/ h_zeta;

    dsol_y_lo -= half_value * ( dsol_z_avg_lo_hi + dsol_z_avg_lo_lo );
    return -dsol_y_lo;
}

template <typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
T terrain_flux_z (int i, int j, int k,
                      amrex::Array4<T const> const& sol,
                      amrex::Array4<T const> const& zp,
                      T dxinv, T dyinv,
                      amrex::Array4<T const> const& mapfac_ux = {},
                      amrex::Array4<T const> const& mapfac_vy = {},
                      amrex::Dim3 const& dlo = amrex::Dim3{0,0,0},
                      amrex::Dim3 const& dhi = amrex::Dim3{0,0,0},
                      int zf = 0) noexcept
{
    using amrex::Real;

    Real h_xi, h_eta, h_zeta;

    Real dsol_z_lo = (sol(i,j,k  ) - sol(i,j,k-1));
    Real inv_metric_zeta_zlo = amrex::Real(8.0) / ( (zp(i,j,k+1) + zp(i+1,j,k+1) + zp(i,j+1,k+1) + zp(i+1,j+1,k+1))
                                   -(zp(i,j,k-1) + zp(i+1,j,k-1) + zp(i,j+1,k-1) + zp(i+1,j+1,k-1)) );
    dsol_z_lo *= inv_metric_zeta_zlo;

    Real dsol_x_hi_avg_lo = half_value * ( sol(i+1,j  ,k  ) - sol(i  ,j  ,k  )
                                    +sol(i+1,j  ,k-1) - sol(i  ,j  ,k-1)) * dxinv;
    Real dsol_x_lo_avg_lo = half_value * ( sol(i  ,j  ,k  ) - sol(i-1,j  ,k  )
                                    +sol(i  ,j  ,k-1) - sol(i-1,j  ,k-1)) * dxinv;
    Real dsol_y_hi_avg_lo = half_value * ( sol(i  ,j+1,k  ) - sol(i  ,j  ,k  )
                                    +sol(i  ,j+1,k-1) - sol(i  ,j  ,k-1)) * dyinv;
    Real dsol_y_lo_avg_lo = half_value * ( sol(i  ,j  ,k  ) - sol(i  ,j-1,k  )
                                    +sol(i  ,j  ,k-1) - sol(i  ,j-1,k-1)) * dyinv;

    Real dsol_z_hi_avg_lo  = half_value * ( sol(i+1,j,k  ) + sol(i,j,k  )
                                     -sol(i+1,j,k-1) - sol(i,j,k-1) );
         h_xi         = fourth * ( zp(i+2,j  ,k  ) - zp(i  ,j  ,k  )
                                      +zp(i+2,j+1,k  ) - zp(i  ,j+1,k  ) ) * dxinv;
         h_zeta       = fourth * ( zp(i+1,j  ,k+1) - zp(i+1,j  ,k-1)
                                      +zp(i+1,j+1,k+1) - zp(i+1,j+1,k-1) );
         dsol_z_hi_avg_lo *= h_xi / h_zeta;

    Real dsol_z_lo_avg_lo  = half_value * ( sol(i,j,k  ) + sol(i-1,j,k  )
                                     -sol(i,j,k-1) - sol(i-1,j,k-1) );
         h_xi         = fourth * ( zp(i+1,j  ,k  ) - zp(i-1,j  ,k  )
                                      +zp(i+1,j+1,k  ) - zp(i-1,j+1,k  ) ) * dxinv;
         h_zeta       = fourth * ( zp(i,j  ,k+1) - zp(i  ,j  ,k-1)
                                      +zp(i,j+1,k+1) - zp(i  ,j+1,k-1) );
         dsol_z_lo_avg_lo *= h_xi / h_zeta;

    Real dsol_z_avg_hi_lo  = half_value * ( sol(i,j+1,k  ) + sol(i,j,k  )
                                     -sol(i,j+1,k-1) - sol(i,j,k-1) );
         h_eta        = fourth * ( zp(i  ,j+2,k  ) - zp(i  ,j  ,k  )
                                      +zp(i+1,j+2,k  ) - zp(i+1,j  ,k  ) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j+1,k+1) - zp(i  ,j+1,k-1)
                                      +zp(i+1,j+1,k+1) - zp(i+1,j+1,k-1) );
         dsol_z_avg_hi_lo *= h_eta/ h_zeta;

    Real dsol_z_avg_lo_lo  = half_value * ( sol(i,j,k  ) + sol(i,j-1,k  )
                                     -sol(i,j,k-1) - sol(i,j-1,k-1) );
         h_eta        = fourth * ( zp(i  ,j+1,k  ) - zp(i  ,j-1,k  )
                                      +zp(i+1,j+1,k  ) - zp(i+1,j-1,k  ) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j,k+1) - zp(i  ,j  ,k-1)
                                      +zp(i+1,j,k+1) - zp(i+1,j  ,k-1) );
         dsol_z_avg_lo_lo *= h_eta/ h_zeta;

    Real metric_xi_on_zlo  = half_value * (zp(i+1,j+1,k) + zp(i+1,j,k) - zp(i,j+1,k) - zp(i,j,k)) * dxinv;
    Real metric_eta_on_zlo = half_value * (zp(i+1,j+1,k) + zp(i,j+1,k) - zp(i+1,j,k) - zp(i,j,k)) * dyinv;

    Real map_x_sq_hi = terrain_map_sq(mapfac_ux, i+1, j  );
    Real map_x_sq_lo = terrain_map_sq(mapfac_ux, i  , j  );
    Real map_y_sq_hi = terrain_map_sq(mapfac_vy, i  , j+1);
    Real map_y_sq_lo = terrain_map_sq(mapfac_vy, i  , j  );

    if ((zf & face_bit_xhi) && i == dhi.x) { map_x_sq_hi = zero; }
    if ((zf & face_bit_xlo) && i == dlo.x) { map_x_sq_lo = zero; }
    if ((zf & face_bit_yhi) && j == dhi.y) { map_y_sq_hi = zero; }
    if ((zf & face_bit_ylo) && j == dlo.y) { map_y_sq_lo = zero; }

    dsol_z_lo -= half_value * metric_xi_on_zlo  * ( (map_x_sq_hi * dsol_x_hi_avg_lo + map_x_sq_lo * dsol_x_lo_avg_lo) - (map_x_sq_hi * dsol_z_hi_avg_lo + map_x_sq_lo * dsol_z_lo_avg_lo) );
    dsol_z_lo -= half_value * metric_eta_on_zlo * ( (map_y_sq_hi * dsol_y_hi_avg_lo + map_y_sq_lo * dsol_y_lo_avg_lo) - (map_y_sq_hi * dsol_z_avg_hi_lo + map_y_sq_lo * dsol_z_avg_lo_lo) );

    if (k == 0) dsol_z_lo = zero;

    return -dsol_z_lo;
}

template <typename T>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void terrain_apply_op (int i, int j, int k, amrex::Array4<T> const& y,
                        amrex::Array4<T const> const& x,
                        amrex::Array4<T const> const& ax,
                        amrex::Array4<T const> const& ay,
                        amrex::Array4<T const> const& az,
                        amrex::Array4<T const> const& dJ,
                        amrex::Array4<T const> const& zp,
                        T dxinv, T dyinv, T dzinv,
                        amrex::Dim3 const& dlo = amrex::Dim3{0,0,0},
                        amrex::Dim3 const& dhi = amrex::Dim3{0,0,0},
                        int zf = 0,
                        amrex::Array4<T const> const& mapfac_ux = {},
                        amrex::Array4<T const> const& mapfac_vy = {}) noexcept
{
    using amrex::Real;
    Real h_xi, h_eta, h_zeta;

    const int ku = ((zf & ext_bit_zhi) && k == dhi.z) ? k   : k+1;
    const int kl = ((zf & ext_bit_zlo) && k == dlo.z) ? k+1 : k;

    Real dsol_x_hi = (x(i+1,j,k) - x(i,j,k)) * dxinv;

    Real dsol_z_hi_avg_hi  = half_value  * (  x(i+1,j  ,k+1) +  x(i  ,j  ,k+1)
                                    -x(i+1,j  ,k  ) -  x(i  ,j  ,k  ) );
         h_xi         = fourth * ( zp(i+2,j  ,k+1) - zp(i  ,j  ,k+1)
                                  +zp(i+2,j+1,k+1) - zp(i  ,j+1,k+1) ) * dxinv;
         h_zeta       = fourth * ( zp(i+1,j  ,ku+1) - zp(i+1,j  ,ku-1)
                                  +zp(i+1,j+1,ku+1) - zp(i+1,j+1,ku-1) );
         dsol_z_hi_avg_hi *= h_xi / h_zeta;

    Real dsol_z_hi_avg_lo  = half_value  *  ( x(i+1,j  ,k  ) +  x(i  ,j  ,k  )
                                    -x(i+1,j  ,k-1) -  x(i  ,j  ,k-1) );
         h_xi         = fourth * ( zp(i+2,j  ,k  ) - zp(i  ,j  ,k  )
                                  +zp(i+2,j+1,k  ) - zp(i  ,j+1,k  ) ) * dxinv;
         h_zeta       = fourth * ( zp(i+1,j  ,kl+1) - zp(i+1,j  ,kl-1)
                                  +zp(i+1,j+1,kl+1) - zp(i+1,j+1,kl-1) );
         dsol_z_hi_avg_lo *= h_xi / h_zeta;

    dsol_x_hi -= half_value * ( dsol_z_hi_avg_hi + dsol_z_hi_avg_lo );

    Real dsol_x_lo = (x(i,j,k) - x(i-1,j,k)) * dxinv;

    Real dsol_z_lo_avg_hi  = half_value  * (  x(i,j,k+1) + x(i-1,j,k+1)
                                    -x(i,j,k  ) - x(i-1,j,k  ) );
         h_xi         = fourth * ( zp(i+1,j  ,k+1) - zp(i-1,j  ,k+1)
                                  +zp(i+1,j+1,k+1) - zp(i-1,j+1,k+1) ) * dxinv;
         h_zeta       = fourth * ( zp(i,j  ,ku+1) - zp(i  ,j  ,ku-1)
                                  +zp(i,j+1,ku+1) - zp(i  ,j+1,ku-1) );
         dsol_z_lo_avg_hi *= h_xi / h_zeta;

    Real dsol_z_lo_avg_lo  = half_value  * (  x(i,j,k  ) + x(i-1,j,k  )
                                    -x(i,j,k-1) - x(i-1,j,k-1) );
         h_xi         = fourth * ( zp(i+1,j  ,k  ) - zp(i-1,j  ,k  )
                                  +zp(i+1,j+1,k  ) - zp(i-1,j+1,k  ) ) * dxinv;
         h_zeta       = fourth * ( zp(i,j  ,kl+1) - zp(i  ,j  ,kl-1)
                                  +zp(i,j+1,kl+1) - zp(i  ,j+1,kl-1) );
         dsol_z_lo_avg_lo *= h_xi / h_zeta;

    dsol_x_lo -= half_value * ( dsol_z_lo_avg_hi + dsol_z_lo_avg_lo );

    Real dsol_y_hi = (x(i,j+1,k) - x(i,j,k)) * dyinv;

    Real dsol_z_avg_hi_hi  = half_value  * (  x(i,j+1,k+1) + x(i,j,k+1)
                                       -x(i,j+1,k  ) - x(i,j,k  ) );
         h_eta        = fourth * ( zp(i  ,j+2,k+1) - zp(i  ,j  ,k+1)
                                      +zp(i+1,j+2,k+1) - zp(i+1,j  ,k+1) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j+1,ku+1) - zp(i  ,j+1,ku-1)
                                      +zp(i+1,j+1,ku+1) - zp(i+1,j+1,ku-1) );
         dsol_z_avg_hi_hi *= h_eta/ h_zeta;

    Real dsol_z_avg_hi_lo  = half_value  * (  x(i,j+1,k  ) + x(i,j,k  )
                                       -x(i,j+1,k-1) - x(i,j,k-1) );
         h_eta        = fourth * ( zp(i  ,j+2,k  ) - zp(i  ,j  ,k  )
                                      +zp(i+1,j+2,k  ) - zp(i+1,j  ,k  ) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j+1,kl+1) - zp(i  ,j+1,kl-1)
                                      +zp(i+1,j+1,kl+1) - zp(i+1,j+1,kl-1) );
         dsol_z_avg_hi_lo *= h_eta/ h_zeta;

    dsol_y_hi -= half_value * ( dsol_z_avg_hi_hi + dsol_z_avg_hi_lo );

    Real dsol_y_lo = (x(i,j,k) - x(i,j-1,k)) * dyinv;

    Real dsol_z_avg_lo_hi  = half_value  * (  x(i  ,j,k+1) +  x(i  ,j-1,k+1)
                                       -x(i  ,j,k  ) -  x(i  ,j-1,k  ) );
         h_eta        = fourth * ( zp(i  ,j+1,k+1) - zp(i  ,j-1,k+1)
                                      +zp(i+1,j+1,k+1) - zp(i+1,j-1,k+1) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j,ku+1) - zp(i  ,j  ,ku-1)
                                      +zp(i+1,j,ku+1) - zp(i+1,j  ,ku-1) );
         dsol_z_avg_lo_hi *= h_eta/ h_zeta;

    Real dsol_z_avg_lo_lo  = half_value  * (  x(i  ,j,k  ) +  x(i  ,j-1,k  )
                                       -x(i  ,j,k-1) -  x(i  ,j-1,k-1) );
         h_eta        = fourth * ( zp(i  ,j+1,k  ) - zp(i  ,j-1,k  )
                                      +zp(i+1,j+1,k  ) - zp(i+1,j-1,k  ) ) * dyinv;
         h_zeta       = fourth * ( zp(i  ,j,kl+1) - zp(i  ,j  ,kl-1)
                                      +zp(i+1,j,kl+1) - zp(i+1,j  ,kl-1) );
         dsol_z_avg_lo_lo *= h_eta/ h_zeta;

    dsol_y_lo -= half_value * ( dsol_z_avg_lo_hi + dsol_z_avg_lo_lo );

    Real dsol_z_hi    = x(i,j,k+1) - x(i,j,k  );
    Real inv_metric_zeta_zhi = amrex::Real(8.0) / ( (zp(i,j,k+2) + zp(i+1,j,k+2) + zp(i,j+1,k+2) + zp(i+1,j+1,k+2))
                                   -(zp(i,j,k  ) + zp(i+1,j,k  ) + zp(i,j+1,k  ) + zp(i+1,j+1,k  )) );
    dsol_z_hi *= inv_metric_zeta_zhi;

    Real dsol_x_hi_avg_hi = half_value * ( x(i+1,j,k+1) - x(i  ,j  ,k+1)
                                    +x(i+1,j,k  ) - x(i  ,j  ,k  )) * dxinv;
    Real dsol_x_lo_avg_hi = half_value * ( x(i  ,j,k+1) - x(i-1,j  ,k+1)
                                    +x(i  ,j,k  ) - x(i-1,j  ,k  )) * dxinv;
    Real dsol_y_hi_avg_hi = half_value * ( x(i,j+1,k+1) - x(i  ,j  ,k+1)
                                    +x(i,j+1,k  ) - x(i  ,j  ,k  )) * dyinv;
    Real dsol_y_lo_avg_hi = half_value * ( x(i,j  ,k+1) - x(i  ,j-1,k+1)
                                    +x(i,j  ,k  ) - x(i  ,j-1,k  )) * dyinv;

    Real metric_xi_on_zhi  = half_value * ( zp(i+1,j+1,k+1) + zp(i+1,j,k+1) - zp(i,j+1,k+1) - zp(i,j,k+1) ) * dxinv;
    Real metric_eta_on_zhi = half_value * ( zp(i+1,j+1,k+1) + zp(i,j+1,k+1) - zp(i+1,j,k+1) - zp(i,j,k+1) ) * dyinv;
    Real map_x_sq_hi = terrain_map_sq(mapfac_ux, i+1, j  );
    Real map_x_sq_lo = terrain_map_sq(mapfac_ux, i  , j  );
    Real map_y_sq_hi = terrain_map_sq(mapfac_vy, i  , j+1);
    Real map_y_sq_lo = terrain_map_sq(mapfac_vy, i  , j  );

    if ((zf & face_bit_xhi) && i == dhi.x) { map_x_sq_hi = zero; }
    if ((zf & face_bit_xlo) && i == dlo.x) { map_x_sq_lo = zero; }
    if ((zf & face_bit_yhi) && j == dhi.y) { map_y_sq_hi = zero; }
    if ((zf & face_bit_ylo) && j == dlo.y) { map_y_sq_lo = zero; }

    dsol_z_hi -= half_value * metric_xi_on_zhi  * ( (map_x_sq_hi * dsol_x_hi_avg_hi + map_x_sq_lo * dsol_x_lo_avg_hi) - (map_x_sq_hi * dsol_z_hi_avg_hi + map_x_sq_lo * dsol_z_lo_avg_hi) );
    dsol_z_hi -= half_value * metric_eta_on_zhi * ( (map_y_sq_hi * dsol_y_hi_avg_hi + map_y_sq_lo * dsol_y_lo_avg_hi) - (map_y_sq_hi * dsol_z_avg_hi_hi + map_y_sq_lo * dsol_z_avg_lo_hi) );

    Real dsol_z_lo = x(i,j,k  ) - x(i,j,k-1);
    Real inv_metric_zeta_zlo = amrex::Real(8.0) / ( (zp(i,j,k+1) + zp(i+1,j,k+1) + zp(i,j+1,k+1) + zp(i+1,j+1,k+1))
                                   -(zp(i,j,k-1) + zp(i+1,j,k-1) + zp(i,j+1,k-1) + zp(i+1,j+1,k-1)) );
    dsol_z_lo *= inv_metric_zeta_zlo;

    Real dsol_x_hi_avg_lo = half_value * ( x(i+1,j  ,k  ) - x(i  ,j  ,k  )
                                    +x(i+1,j  ,k-1) - x(i  ,j  ,k-1)) * dxinv;
    Real dsol_x_lo_avg_lo = half_value * ( x(i  ,j  ,k  ) - x(i-1,j  ,k  )
                                    +x(i  ,j  ,k-1) - x(i-1,j  ,k-1)) * dxinv;
    Real dsol_y_hi_avg_lo = half_value * ( x(i  ,j+1,k  ) - x(i  ,j  ,k  )
                                    +x(i  ,j+1,k-1) - x(i  ,j  ,k-1)) * dyinv;
    Real dsol_y_lo_avg_lo = half_value * ( x(i  ,j  ,k  ) - x(i  ,j-1,k  )
                                    +x(i  ,j  ,k-1) - x(i  ,j-1,k-1)) * dyinv;

    Real metric_xi_on_zlo  = half_value * (zp(i+1,j+1,k) + zp(i+1,j,k) - zp(i,j+1,k) - zp(i,j,k)) * dxinv;
    Real metric_eta_on_zlo = half_value * (zp(i+1,j+1,k) + zp(i,j+1,k) - zp(i+1,j,k) - zp(i,j,k)) * dyinv;
    dsol_z_lo -= half_value * metric_xi_on_zlo  * ( (map_x_sq_hi * dsol_x_hi_avg_lo + map_x_sq_lo * dsol_x_lo_avg_lo) - (map_x_sq_hi * dsol_z_hi_avg_lo + map_x_sq_lo * dsol_z_lo_avg_lo) );
    dsol_z_lo -= half_value * metric_eta_on_zlo * ( (map_y_sq_hi * dsol_y_hi_avg_lo + map_y_sq_lo * dsol_y_lo_avg_lo) - (map_y_sq_hi * dsol_z_avg_hi_lo + map_y_sq_lo * dsol_z_avg_lo_lo) );

    if (k == 0) dsol_z_lo = zero;
    if ((zf & face_bit_xlo) && i == dlo.x) dsol_x_lo = zero;
    if ((zf & face_bit_xhi) && i == dhi.x) dsol_x_hi = zero;
    if ((zf & face_bit_ylo) && j == dlo.y) dsol_y_lo = zero;
    if ((zf & face_bit_yhi) && j == dhi.y) dsol_y_hi = zero;
    if ((zf & face_bit_zlo) && k == dlo.z) dsol_z_lo = zero;
    if ((zf & face_bit_zhi) && k == dhi.z) dsol_z_hi = zero;

    y(i,j,k) =  (ax(i+1,j,k)*dsol_x_hi - ax(i,j,k)*dsol_x_lo) * dxinv
               +(ay(i,j+1,k)*dsol_y_hi - ay(i,j,k)*dsol_y_lo) * dyinv
               +(az(i,j,k+1)*dsol_z_hi - az(i,j,k)*dsol_z_lo) * dzinv;
    y(i,j,k) /=  dJ(i,j,k);
}


#endif
