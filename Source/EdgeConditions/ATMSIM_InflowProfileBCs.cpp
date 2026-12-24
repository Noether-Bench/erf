#include "AtmSim_PhysBCFunctor.H"

using namespace amrex;

namespace {

int
profile_bc_kind (const Array<InflowTable,2*AMREX_SPACEDIM>* profiles,
                 const Vector<BCRec>& bcs, const int bccomp, const Orientation ori)
{
    if (profiles == nullptr || !(*profiles)[ori].active) { return -1; }
    const int dir = ori.coordDir();
    const int t = (!(ori.isLow()) ? (bcs[bccomp].hi(dir)) : (bcs[bccomp].lo(dir)));
    if ((t == AtmSimBCType::ext_dir || t == AtmSimBCType::ext_dir_flow_aware)) { return t; } else { return -1; };
}

}

void
AtmSimBoundaryFiller_u::apply_inflow_profile_xvel (const Array4<Real>& dest_arr,
                                             const Array4<Real const>& wind_u_arr,
                                             const Array4<Real const>& wind_v_arr,
                                             const Array4<Real const>& z_node_heights,
                                             const Box& bx, const Box& domain,
                                             const int bccomp)
{
    if (m_inlet_profiles == nullptr) { return; }
    BL_PROFILE("apply_inflow_profile_xvel()");

    const auto dom_lo  = lbound(domain);
    const auto dom_hi  = ubound(domain);
    const bool terrain = static_cast<bool>(z_node_heights);
    const Real dz      = m_geom.CellSize(2);

    for (int dir = 0; dir < 2; ++dir) {
        if (m_geom.isPeriodic(dir)) { continue; }
        for (const auto side : {Orientation::low, Orientation::high}) {
            const Orientation ori(dir, side);
            const int bct = profile_bc_kind(m_inlet_profiles, m_domain_bc_records, bccomp, ori);
            if (bct < 0) { continue; }

            const auto& prof  = (*m_inlet_profiles)[ori];
            const int   nt    = static_cast<int>(prof.z_d.size());
            const Table1D<const Real> zt(prof.z_d.data(), 0, nt);
            const Table1D<const Real> ft(prof.u_d.data(), 0, nt);
            const bool upwind = (bct == AtmSimBCType::ext_dir_flow_aware);
            const bool low    = ori.isLow();

            Box b(bx);
            if (dir == 0) {
                if (low) { b.setBig(0, dom_lo.x); } else { b.setSmall(0, dom_hi.x+1); }
            } else {
                if (low) { b.setBig(1, dom_lo.y-1); } else { b.setSmall(1, dom_hi.y+1); }
            }
            if (!b.ok()) { continue; }

            const int iface = low ? dom_lo.x : dom_hi.x+1;
            const int j_column_index  = low ? dom_lo.y : dom_hi.y;
            const int j_face_index = low ? dom_lo.y : dom_hi.y+1;

            const auto ulo = lbound(wind_u_arr), uhi = ubound(wind_u_arr);
            const auto vlo = lbound(wind_v_arr), vhi = ubound(wind_v_arr);

            ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int kk = amrex::max(dom_lo.z, amrex::min(k, dom_hi.z));
                if (upwind) {
                    const Real un = (dir == 0) ? wind_u_arr(iface, amrex::Clamp(j,ulo.y,uhi.y), amrex::Clamp(kk,ulo.z,uhi.z))
                                               : wind_v_arr(amrex::Clamp(i,vlo.x,vhi.x), j_face_index, amrex::Clamp(kk,vlo.z,vhi.z));
                    if (low ? (un < Real(0.0)) : (un > Real(0.0))) { return; }
                }
                Real zq;
                if (dir == 0) {
                    const int jj = amrex::max(dom_lo.y, amrex::min(j, dom_hi.y));
                    zq = (terrain) ? terrain_relative_height(kk, dom_lo.z, z_node_heights, iface, iface, jj, jj+1)
                                   : (static_cast<Real>(kk - dom_lo.z) + Real(0.5)) * dz;
                } else {
                    const int ii = amrex::max(dom_lo.x, amrex::min(i, dom_hi.x+1));
                    zq = (terrain) ? terrain_relative_height(kk, dom_lo.z, z_node_heights, ii, ii, j_column_index, j_column_index+1)
                                   : (static_cast<Real>(kk - dom_lo.z) + Real(0.5)) * dz;
                }
                dest_arr(i,j,k) = lerp_profile_value(zq, zt, ft);
            });
        }
    }
}

void
AtmSimBoundaryFiller_v::apply_inflow_profile_yvel (const Array4<Real>& dest_arr,
                                             const Array4<Real const>& wind_u_arr,
                                             const Array4<Real const>& wind_v_arr,
                                             const Array4<Real const>& z_node_heights,
                                             const Box& bx, const Box& domain,
                                             const int bccomp)
{
    if (m_inlet_profiles == nullptr) { return; }
    BL_PROFILE("apply_inflow_profile_yvel()");

    const auto dom_lo  = lbound(domain);
    const auto dom_hi  = ubound(domain);
    const bool terrain = static_cast<bool>(z_node_heights);
    const Real dz      = m_geom.CellSize(2);

    for (int dir = 0; dir < 2; ++dir) {
        if (m_geom.isPeriodic(dir)) { continue; }
        for (const auto side : {Orientation::low, Orientation::high}) {
            const Orientation ori(dir, side);
            const int bct = profile_bc_kind(m_inlet_profiles, m_domain_bc_records, bccomp, ori);
            if (bct < 0) { continue; }

            const auto& prof  = (*m_inlet_profiles)[ori];
            const int   nt    = static_cast<int>(prof.z_d.size());
            const Table1D<const Real> zt(prof.z_d.data(), 0, nt);
            const Table1D<const Real> ft(prof.v_d.data(), 0, nt);
            const bool upwind = (bct == AtmSimBCType::ext_dir_flow_aware);
            const bool low    = ori.isLow();

            Box b(bx);
            if (dir == 0) {
                if (low) { b.setBig(0, dom_lo.x-1); } else { b.setSmall(0, dom_hi.x+1); }
            } else {
                if (low) { b.setBig(1, dom_lo.y); } else { b.setSmall(1, dom_hi.y+1); }
            }
            if (!b.ok()) { continue; }

            const int icol  = low ? dom_lo.x : dom_hi.x;
            const int iface = low ? dom_lo.x : dom_hi.x+1;
            const int j_face_index = low ? dom_lo.y : dom_hi.y+1;

            const auto ulo = lbound(wind_u_arr), uhi = ubound(wind_u_arr);
            const auto vlo = lbound(wind_v_arr), vhi = ubound(wind_v_arr);

            ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                const int kk = amrex::max(dom_lo.z, amrex::min(k, dom_hi.z));
                if (upwind) {
                    const Real un = (dir == 0) ? wind_u_arr(iface, amrex::Clamp(j,ulo.y,uhi.y), amrex::Clamp(kk,ulo.z,uhi.z))
                                               : wind_v_arr(amrex::Clamp(i,vlo.x,vhi.x), j_face_index, amrex::Clamp(kk,vlo.z,vhi.z));
                    if (low ? (un < Real(0.0)) : (un > Real(0.0))) { return; }
                }
                Real zq;
                if (dir == 0) {
                    const int jj = amrex::max(dom_lo.y, amrex::min(j, dom_hi.y+1));
                    zq = (terrain) ? terrain_relative_height(kk, dom_lo.z, z_node_heights, icol, icol+1, jj, jj)
                                   : (static_cast<Real>(kk - dom_lo.z) + Real(0.5)) * dz;
                } else {
                    const int ii = amrex::max(dom_lo.x, amrex::min(i, dom_hi.x));
                    zq = (terrain) ? terrain_relative_height(kk, dom_lo.z, z_node_heights, ii, ii+1, j_face_index, j_face_index)
                                   : (static_cast<Real>(kk - dom_lo.z) + Real(0.5)) * dz;
                }
                dest_arr(i,j,k) = lerp_profile_value(zq, zt, ft);
            });
        }
    }
}

void
AtmSimBoundaryFiller_cons::apply_inflow_profile_cons (const Array4<Real>& dest_arr,
                                               const Array4<Real const>& wind_u_arr,
                                               const Array4<Real const>& wind_v_arr,
                                               const Array4<Real const>& z_node_heights,
                                               const Box& bx, const Box& domain,
                                               const int icomp, const int ncomp)
{
    if (m_inlet_profiles == nullptr) { return; }
    BL_PROFILE("apply_inflow_profile_cons()");

    const auto dom_lo  = lbound(domain);
    const auto dom_hi  = ubound(domain);
    const bool terrain = static_cast<bool>(z_node_heights);
    const Real dz      = m_geom.CellSize(2);

    for (int dir = 0; dir < 2; ++dir) {
        if (m_geom.isPeriodic(dir)) { continue; }
        for (const auto side : {Orientation::low, Orientation::high}) {
            const Orientation ori(dir, side);
            const auto& prof = (*m_inlet_profiles)[ori];
            if (!prof.active) { continue; }

            const bool density_is_dirichlet = face_rho_is_fixed_value(ori);
            const Real density_bc_val       = m_bc_fixed_vals[BoundaryFieldIds::ConsDensity_bc_comp][ori];
            for (const int comp : {RhoPotTemp_comp, RhoTurbEnergy_comp}) {
                if (comp < icomp || comp >= icomp + ncomp) { continue; }
                const bool is_turb_energy = (comp == RhoTurbEnergy_comp);
                if (is_turb_energy ? !prof.has_turb_kinetic : !prof.has_potential_temp) { continue; }
                const int bc_var_index = is_turb_energy ? BoundaryFieldIds::RhoTurbEnergy_bc_comp : BoundaryFieldIds::RhoPotTemp_bc_comp;
                const int bct = profile_bc_kind(m_inlet_profiles, m_domain_bc_records, bc_var_index, ori);
                if (bct < 0) { continue; }

                const int   nt    = static_cast<int>(prof.z_d.size());
                const Table1D<const Real> zt(prof.z_d.data(), 0, nt);
                const Table1D<const Real> ft(is_turb_energy ? prof.turb_energy_d.data() : prof.pot_temp_prof_d.data(), 0, nt);
                const bool upwind = (bct == AtmSimBCType::ext_dir_flow_aware);
                const bool low    = ori.isLow();

                Box b(bx);
                if (dir == 0) {
                    if (low) { b.setBig(0, dom_lo.x-1); } else { b.setSmall(0, dom_hi.x+1); }
                } else {
                    if (low) { b.setBig(1, dom_lo.y-1); } else { b.setSmall(1, dom_hi.y+1); }
                }
                if (!b.ok()) { continue; }

                const int icol  = low ? dom_lo.x : dom_hi.x;
                const int iface = low ? dom_lo.x : dom_hi.x+1;
                const int j_column_index  = low ? dom_lo.y : dom_hi.y;
                const int j_face_index = low ? dom_lo.y : dom_hi.y+1;
                const auto ulo = lbound(wind_u_arr), uhi = ubound(wind_u_arr);
                const auto vlo = lbound(wind_v_arr), vhi = ubound(wind_v_arr);

                ParallelFor(b, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
                {
                    const int kk = amrex::max(dom_lo.z, amrex::min(k, dom_hi.z));
                    const int ii = (dir == 0) ? icol : amrex::max(dom_lo.x, amrex::min(i, dom_hi.x));
                    const int jj = (dir == 1) ? j_column_index : amrex::max(dom_lo.y, amrex::min(j, dom_hi.y));
                    if (upwind) {
                        const Real un = (dir == 0) ? wind_u_arr(iface, amrex::Clamp(jj,ulo.y,uhi.y), amrex::Clamp(kk,ulo.z,uhi.z))
                                                   : wind_v_arr(amrex::Clamp(ii,vlo.x,vhi.x), j_face_index, amrex::Clamp(kk,vlo.z,vhi.z));
                        if (low ? (un < Real(0.0)) : (un > Real(0.0))) { return; }
                    }
                    const Real zq = (!terrain) ? (static_cast<Real>(kk - dom_lo.z) + Real(0.5)) * dz
                                  : (dir == 0) ? terrain_relative_height(kk, dom_lo.z, z_node_heights, iface, iface, jj, jj+1)
                                               : terrain_relative_height(kk, dom_lo.z, z_node_heights, ii, ii+1, j_face_index, j_face_index);
                    const Real rho = density_is_dirichlet ? density_bc_val : dest_arr(ii,jj,kk,ConsDensity_comp);
                    dest_arr(i,j,k,comp) = rho * lerp_profile_value(zq, zt, ft);
                });
            }
        }
    }
}
