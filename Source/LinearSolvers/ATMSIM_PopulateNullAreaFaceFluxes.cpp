#include "ATMSIM.H"
#include "ATMSIM_Utils.H"

using namespace amrex;

template <typename T>
void
PopulateNullAreaFaceFluxes (MultiFab& phi, Array<MultiFab,AMREX_SPACEDIM>& fluxes,
                        const Geometry& geom, EBFArrayBoxFactory const& ebfact,
                        T const& embedded_face_factory_u, T const& embedded_face_factory_v, T const& embedded_face_factory_w)
{
    BL_PROFILE("ATMSIM::PopulateNullAreaFaceFluxes()");

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    const Box phi_reach = geom.growPeriodicDomain(phi.nGrowVect());

    for (MFIter mfi(phi,TileXYOnly()); mfi.isValid(); ++mfi)
    {
        const Box& tbx = mfi.tilebox();
        const Box& xbx = mfi.nodaltilebox(0);
        const Box& ybx = mfi.nodaltilebox(1);
        const Box& zbx = mfi.nodaltilebox(2);

        EBCellFlagFab const& cell_flag_fab = (ebfact.getMultiEBCellFlagFab())[mfi];
        Array4<const EBCellFlag> cflag = cell_flag_fab.const_array();

        if (cell_flag_fab.getType(tbx) == FabType::singlevalued)
        {
            Array4<const Real> apx = ebfact.getAreaFrac()[0]->const_array(mfi);
            Array4<const Real> apy = ebfact.getAreaFrac()[1]->const_array(mfi);
            Array4<const Real> apz = ebfact.getAreaFrac()[2]->const_array(mfi);

            Array4<const EBCellFlag> u_cell_flags = embedded_face_factory_u.getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> v_cell_flags = embedded_face_factory_v.getMultiEBCellFlagFab()[mfi].const_array();
            Array4<const EBCellFlag> w_cell_flags = embedded_face_factory_w.getMultiEBCellFlagFab()[mfi].const_array();

            Array4<Real const> const& scalar_view_arr = phi.const_array(mfi);
            Array4<Real> const& fx = fluxes[0].array(mfi);
            Array4<Real> const& fy = fluxes[1].array(mfi);
            Array4<Real> const& fz = fluxes[2].array(mfi);

            const Box rbx = phi[mfi].box() & phi_reach;
            const auto rlo = lbound(rbx);
            const auto rhi = ubound(rbx);

            ParallelFor(xbx, ybx, zbx,
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (apx(i,j,k) == zero) {
                    if (!u_cell_flags(i,j,k).isCovered()) {
                        if (cflag(i,j,k).isCovered() && !cflag(i-1,j,k).isCovered()) {
                            if (i-3 >= rlo.x) {
                                fx(i,j,k) = dxInv[0] * (scalar_view_arr(i-3,j,k) - three*scalar_view_arr(i-2,j,k) + two*scalar_view_arr(i-1,j,k));
                            } else if (i-2 >= rlo.x) {
                                fx(i,j,k) = dxInv[0] * (scalar_view_arr(i-1,j,k) - scalar_view_arr(i-2,j,k));
                            }
                        } else if (cflag(i-1,j,k).isCovered() && !cflag(i,j,k).isCovered()) {
                            if (i+2 <= rhi.x) {
                                fx(i,j,k) = dxInv[0] * (three*scalar_view_arr(i+1,j,k) - scalar_view_arr(i+2,j,k) - two*scalar_view_arr(i,j,k));
                            } else if (i+1 <= rhi.x) {
                                fx(i,j,k) = dxInv[0] * (scalar_view_arr(i+1,j,k) - scalar_view_arr(i,j,k));
                            }
                        }
                    }
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (apy(i,j,k) == zero) {
                    if (!v_cell_flags(i,j,k).isCovered()) {
                        if (cflag(i,j,k).isCovered() && !cflag(i,j-1,k).isCovered()) {
                            if (j-3 >= rlo.y) {
                                fy(i,j,k) = dxInv[1] * (scalar_view_arr(i,j-3,k) - three*scalar_view_arr(i,j-2,k) + two*scalar_view_arr(i,j-1,k));
                            } else if (j-2 >= rlo.y) {
                                fy(i,j,k) = dxInv[1] * (scalar_view_arr(i,j-1,k) - scalar_view_arr(i,j-2,k));
                            }
                        } else if (cflag(i,j-1,k).isCovered() && !cflag(i,j,k).isCovered()) {
                            if (j+2 <= rhi.y) {
                                fy(i,j,k) = dxInv[1] * (three*scalar_view_arr(i,j+1,k) - scalar_view_arr(i,j+2,k) - two*scalar_view_arr(i,j,k));
                            } else if (j+1 <= rhi.y) {
                                fy(i,j,k) = dxInv[1] * (scalar_view_arr(i,j+1,k) - scalar_view_arr(i,j,k));
                            }
                        }
                    }
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (apz(i,j,k) == zero) {
                    if (!w_cell_flags(i,j,k).isCovered()) {
                        if (cflag(i,j,k).isCovered() && !cflag(i,j,k-1).isCovered()) {
                            if (k-3 >= rlo.z) {
                                fz(i,j,k) = dxInv[2] * (scalar_view_arr(i,j,k-3) - three*scalar_view_arr(i,j,k-2) + two*scalar_view_arr(i,j,k-1));
                            } else if (k-2 >= rlo.z) {
                                fz(i,j,k) = dxInv[2] * (scalar_view_arr(i,j,k-1) - scalar_view_arr(i,j,k-2));
                            }
                        } else if (cflag(i,j,k-1).isCovered() && !cflag(i,j,k).isCovered()) {
                            if (k+2 <= rhi.z) {
                                fz(i,j,k) = dxInv[2] * (three*scalar_view_arr(i,j,k+1) - scalar_view_arr(i,j,k+2) - two*scalar_view_arr(i,j,k));
                            } else if (k+1 <= rhi.z) {
                                fz(i,j,k) = dxInv[2] * (scalar_view_arr(i,j,k+1) - scalar_view_arr(i,j,k));
                            }
                        }
                    }
                }
            });
        }
    }
}

template void PopulateNullAreaFaceFluxes (amrex::MultiFab&, amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>&,
                                     const amrex::Geometry&, amrex::EBFArrayBoxFactory const&,
                                     amrex::EBFArrayBoxFactory const&,
                                     amrex::EBFArrayBoxFactory const&,
                                     amrex::EBFArrayBoxFactory const&);
template void PopulateNullAreaFaceFluxes (amrex::MultiFab&, amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>&,
                                     const amrex::Geometry&, amrex::EBFArrayBoxFactory const&,
                                     cutcell_data_ const&,
                                     cutcell_data_ const&,
                                     cutcell_data_ const&);
