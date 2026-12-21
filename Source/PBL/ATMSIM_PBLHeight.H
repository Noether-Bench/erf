#ifndef ATMSIM_PBL_HEIGHT_H_
#define ATMSIM_PBL_HEIGHT_H_

#include <AMReX_MultiFabUtil.H>
#include "AtmSim_Constants.H"
#include <ATMSIM_HorizontalTiles.H>
#include <AtmSim_MoistUtils.H>

struct PBL_DEPTH_CALC {
    AMREX_GPU_HOST
    AMREX_FORCE_INLINE
    void compute_bl_height (const amrex::Geometry& geom,
                       const amrex::MultiFab* z_phys_center,
                       amrex::MultiFab* bl_height,
                       const amrex::MultiFab& cons,
                       const amrex::iMultiFab* land_flag,
                       const MoistureSlots& humid_indices) const
    {

        auto const& ba = bl_height->boxArray();
        auto const& dm = bl_height->DistributionMap();
        auto const& ng = bl_height->nGrowVect();

        amrex::MultiFab virtual_theta_floor_field(ba,dm,1,ng);
        virtual_theta_floor_field.setVal(sentinel_large_value);

        amrex::MultiFab tke_peak_field(ba,dm,1,ng);
        tke_peak_field.setVal(zero);

        amrex::MultiFab pbl_tke_top(ba,dm,1,ng);
        pbl_tke_top.setVal(zero);

        bl_height->setVal(zero);

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(cons.nGrowVect()[2] >= 1,
            "PBL_DEPTH_CALC::compute_bl_height: the state must carry a ghost cell in z; the scan reads "
            "one cell above the top of every box");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE((z_phys_center == nullptr) || (z_phys_center->nGrowVect()[2] >= 1),
            "PBL_DEPTH_CALC::compute_bl_height: z_phys_center must carry a ghost cell in z; the scan reads "
            "one cell above the top of every box");

        for (amrex::MFIter mfi(cons,TileXYOnly()); mfi.isValid(); ++mfi)
        {
            const amrex::Box& domain = geom.Domain();

            const amrex::Box& vbx = mfi.validbox();
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(vbx.smallEnd(2) == domain.smallEnd(2),
                "PBL_DEPTH_CALC::compute_bl_height: every box must start at the bottom of the domain");
            amrex::Box gtbx = mfi.growntilebox(ng);
            gtbx.setSmall(2,vbx.smallEnd(2));
            gtbx.setBig(2,vbx.bigEnd(2));

            amrex::Box surface_tile_box = gtbx; surface_tile_box.setRange(2,0);
            const int klo = gtbx.smallEnd(2);
            const int khi = gtbx.bigEnd(2);

            auto virtual_theta_floor_arr  = virtual_theta_floor_field.array(mfi);
            auto tke_peak_arr  = tke_peak_field.array(mfi);
            auto pbl_height_arr     = bl_height->array(mfi);
            auto tke_height_arr = pbl_tke_top.array(mfi);

            const auto cell_state_arr  = cons.const_array(mfi);
            const auto land_cell_mask_arr = (land_flag) ? land_flag->const_array(mfi) : amrex::Array4<int> {};

            if (z_phys_center)
            {
                const auto phys_height_arr = z_phys_center->const_array(mfi);

                int imin = lbound(phys_height_arr).x;
                int jmin = lbound(phys_height_arr).y;
                int imax = ubound(phys_height_arr).x;
                int jmax = ubound(phys_height_arr).y;


                ParallelFor(surface_tile_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    int ii = amrex::max(amrex::min(i,imax),imin);
                    int jj = amrex::max(amrex::min(j,jmax),jmin);
                    const amrex::Real z_sfc_val = half_value * (phys_height_arr(ii,jj,klo) + phys_height_arr(ii,jj,klo-1));

                    amrex::Real virtual_theta_floor = virtual_theta_floor_arr(i,j,0);
                    amrex::Real tke_peak  = tke_peak_arr(i,j,0);
                    for (int k(klo); k <= khi; ++k) {
                        if ((k == klo) || (phys_height_arr(ii,jj,k) - z_sfc_val < theta_search_depth)) {
                            amrex::Real thv = CellVirtualTheta(i, j, k, cell_state_arr, humid_indices);
                            virtual_theta_floor = amrex::min(virtual_theta_floor, thv);
                            tke_peak  = amrex::max(tke_peak, cell_state_arr(i,j,k,RhoTurbEnergy_comp) / cell_state_arr(i,j,k,ConsDensity_comp));
                        }
                    }
                    virtual_theta_floor_arr(i,j,0) = virtual_theta_floor;
                    tke_peak_arr(i,j,0) = tke_peak;
                });

                ParallelFor(surface_tile_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    int ii = amrex::max(amrex::min(i,imax),imin);
                    int jj = amrex::max(amrex::min(j,jmax),jmin);
                    const amrex::Real z_sfc_val = half_value * (phys_height_arr(ii,jj,klo) + phys_height_arr(ii,jj,klo-1));

                    const amrex::Real virtual_theta_floor = virtual_theta_floor_arr(i,j,0);
                    const int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,0) : 1;

                    amrex::Real zi     = pbl_height_arr(i,j,0);
                    amrex::Real zi_tke_val = tke_height_arr(i,j,0);

                    const amrex::Real tke_cutoff = tke_cutoff_from_max(tke_peak_arr(i,j,0));

                    for (int k(klo); k <= khi; ++k)
                    {
                        if (zi == 0)
                        {
                            amrex::Real thv  = CellVirtualTheta(i, j, k  , cell_state_arr, humid_indices);
                            amrex::Real virtual_theta_above = CellVirtualTheta(i, j, k+1, cell_state_arr, humid_indices);

                            if (on_land && (virtual_theta_above >= virtual_theta_floor + land_theta_rise)
                                        && (thv  <  virtual_theta_floor + land_theta_rise))
                            {
                                zi = phys_height_arr(ii,jj,k) - z_sfc_val
                                   + (phys_height_arr(ii,jj,k+1)-phys_height_arr(ii,jj,k))/(virtual_theta_above-thv)
                                     * (virtual_theta_floor + land_theta_rise - thv);
                            }
                            else if (!on_land && (virtual_theta_above >= virtual_theta_floor + water_theta_rise)
                                              && (thv  <  virtual_theta_floor + water_theta_rise))
                            {
                                zi = phys_height_arr(ii,jj,k) - z_sfc_val
                                   + (phys_height_arr(ii,jj,k+1)-phys_height_arr(ii,jj,k))/(virtual_theta_above-thv)
                                     * (virtual_theta_floor + water_theta_rise - thv);
                            }
                        }
                        if (zi_tke_val == 0)
                        {
                            amrex::Real tke    = cell_state_arr(i,j,k  ,RhoTurbEnergy_comp) / cell_state_arr(i,j,k  ,ConsDensity_comp);
                            amrex::Real tke_upper_val   = cell_state_arr(i,j,k+1,RhoTurbEnergy_comp) / cell_state_arr(i,j,k+1,ConsDensity_comp);

                            if ((tke_upper_val <= tke_cutoff) && (tke > tke_cutoff))
                            {
                                zi_tke_val = phys_height_arr(ii,jj,k) - z_sfc_val
                                       + (phys_height_arr(ii,jj,k+1)-phys_height_arr(ii,jj,k))/(tke_upper_val-tke)
                                         * (tke_cutoff - tke);
                            }
                        }
                        if ((zi != 0) && (zi_tke_val != 0)) { break; }
                    }

                    pbl_height_arr(i,j,0)     = zi;
                    tke_height_arr(i,j,0) = zi_tke_val;
                });
            }
            else
            {
                const amrex::Real dz_flat = geom.CellSize(2);

                const int kmax = static_cast<int>(std::ceil(theta_search_depth / dz_flat - half_value)) - 1;
                const int k_top_thetamin = amrex::min(amrex::max(kmax, klo), khi);

                ParallelFor(surface_tile_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    amrex::Real virtual_theta_floor = virtual_theta_floor_arr(i,j,0);
                    amrex::Real tke_peak  = tke_peak_arr(i,j,0);
                    for (int k(klo); k <= k_top_thetamin; ++k) {
                        amrex::Real thv = CellVirtualTheta(i, j, k, cell_state_arr, humid_indices);
                        virtual_theta_floor = amrex::min(virtual_theta_floor, thv);
                        tke_peak  = amrex::max(tke_peak, cell_state_arr(i,j,k,RhoTurbEnergy_comp) / cell_state_arr(i,j,k,ConsDensity_comp));
                    }
                    virtual_theta_floor_arr(i,j,0) = virtual_theta_floor;
                    tke_peak_arr(i,j,0) = tke_peak;
                });

                ParallelFor(surface_tile_box, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
                {
                    const amrex::Real virtual_theta_floor = virtual_theta_floor_arr(i,j,0);
                    const int on_land = (land_cell_mask_arr) ? land_cell_mask_arr(i,j,0) : 1;

                    amrex::Real zi     = pbl_height_arr(i,j,0);
                    amrex::Real zi_tke_val = tke_height_arr(i,j,0);

                    const amrex::Real tke_cutoff = tke_cutoff_from_max(tke_peak_arr(i,j,0));

                    for (int k(klo); k <= khi; ++k)
                    {
                        if (zi == 0)
                        {
                            amrex::Real thv  = CellVirtualTheta(i, j, k  , cell_state_arr, humid_indices);
                            amrex::Real virtual_theta_above = CellVirtualTheta(i, j, k+1, cell_state_arr, humid_indices);

                            if (on_land && (virtual_theta_above >= virtual_theta_floor + land_theta_rise)
                                        && (thv  <  virtual_theta_floor + land_theta_rise))
                            {
                                zi = (k+half_value)*dz_flat
                                   + dz_flat/(virtual_theta_above-thv)
                                     * (virtual_theta_floor + land_theta_rise - thv);
                            }
                            else if (!on_land && (virtual_theta_above >= virtual_theta_floor + water_theta_rise)
                                              && (thv  <  virtual_theta_floor + water_theta_rise))
                            {
                                zi = (k+half_value)*dz_flat
                                   + dz_flat/(virtual_theta_above-thv)
                                     * (virtual_theta_floor + water_theta_rise - thv);
                            }
                        }
                        if (zi_tke_val == 0)
                        {
                            amrex::Real tke    = cell_state_arr(i,j,k  ,RhoTurbEnergy_comp) / cell_state_arr(i,j,k  ,ConsDensity_comp);
                            amrex::Real tke_upper_val   = cell_state_arr(i,j,k+1,RhoTurbEnergy_comp) / cell_state_arr(i,j,k+1,ConsDensity_comp);

                            if ((tke_upper_val <= tke_cutoff) && (tke > tke_cutoff))
                            {
                                zi_tke_val = (k+half_value)*dz_flat
                                       + dz_flat/(tke_upper_val-tke) * (tke_cutoff - tke);
                            }
                        }
                        if ((zi != 0) && (zi_tke_val != 0)) { break; }
                    }

                    pbl_height_arr(i,j,0)     = zi;
                    tke_height_arr(i,j,0) = zi_tke_val;
                });
            }
        }

        for (amrex::MFIter mfi(*bl_height); mfi.isValid(); ++mfi)
        {
            const auto cell_state_arr = cons.const_array(mfi);
            auto tke_height_arr = pbl_tke_top.array(mfi);
            auto pbl_height_arr     = bl_height->array(mfi);

            amrex::Box gtbx = mfi.growntilebox();
            ParallelFor(gtbx, [=] AMREX_GPU_DEVICE(int i, int j, int) noexcept
            {
                amrex::Real zi = pbl_height_arr(i,j,0);
                tke_height_arr(i,j,0) = amrex::max(
                    amrex::min(tke_height_arr(i,j,0), zi+amrex::Real(350.)),
                    amrex::max(zi-amrex::Real(350.), amrex::Real(10.)));

                amrex::Real surface_q_squared = two * cell_state_arr(i,j,0  ,RhoTurbEnergy_comp) / cell_state_arr(i,j,0  ,ConsDensity_comp);
                if (surface_q_squared > amrex::Real(0.05)) {
                    amrex::Real wt = half_value*std::tanh((zi - stable_layer_limit)/stable_layer_damp_scale) + half_value;
                    pbl_height_arr(i,j,0) = (one-wt)*tke_height_arr(i,j,0) + wt*pbl_height_arr(i,j,0);
                }
            });
        }
    }

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    static amrex::Real tke_cutoff_from_max (const amrex::Real tke_peak) noexcept
    {
        return amrex::max(amrex::Real(0.05) * tke_peak, amrex::Real(0.02));
    }

    static constexpr amrex::Real theta_search_depth  = amrex::Real(200.0);
    static constexpr amrex::Real land_theta_rise  = amrex::Real(1.25);
    static constexpr amrex::Real water_theta_rise = one;
    static constexpr amrex::Real stable_layer_limit          = amrex::Real(200.0);
    static constexpr amrex::Real stable_layer_damp_scale         = amrex::Real(400.0);
};
#endif
