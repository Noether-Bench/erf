#ifndef ATMSIM_UTILS_H_
#define ATMSIM_UTILS_H_

#include <utility>

#include "AMReX.H"
#include "AMReX_MultiFab.H"
#include "AMReX_BCRec.H"
#include "AtmSim_NumConst.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_StateData.H"
#include "AtmSim_IndexMap.H"
#include "AtmSim_SurfaceFluxLayer.H"
#include "AtmSim_FillPatcher.H"
#include "ATMSIM_ImmersedWallCell.H"
#include "AtmSim_BoundaryPlaneReader.H"

struct BdyConsIndexMaps
{
    amrex::Vector<int> read;
    amrex::Vector<int> map;
    amrex::Vector<int> bnd;
};

inline BdyConsIndexMaps
make_bdy_cons_maps (const bool load_density)
{
    BdyConsIndexMaps m;
    m.read.assign(NCOMP_max, 0);
    m.map.resize(NCOMP_max);
    m.bnd.resize(NCOMP_max);
    for (int comp = 0; comp < NCOMP_max; ++comp) {
        m.map[comp] = comp;
        m.bnd[comp] = conserved_to_bc_comp(comp);
    }
    m.read[ConsDensity_comp]      = load_density ? 1 : 0;
    m.map [ConsDensity_comp]      = load_density ? InputBdyVars::R : ConsDensity_comp;
    m.read[RhoPotTemp_comp] = 1;
    m.map [RhoPotTemp_comp] = InputBdyVars::T;
    m.read[RhoMoist1_comp]    = 1;
    m.map [RhoMoist1_comp]    = InputBdyVars::QV;
    return m;
}

void
adjust_columns_to_heights (amrex::MultiFab& rho,
                   amrex::MultiFab& pottemp,
                   const amrex::MultiFab& qt,
                   const amrex::MultiFab& qv,
                   const amrex::MultiFab* z_phys_mf,
                   const amrex::Geometry& geom,
                   const bool& preserve_theta,
                   bool use_curve_order = false);

void
refresh_hse_pressure_exner (amrex::MultiFab& reference_state_mf, amrex::Real rd_cp_ratio);

void SplitBoxes2D (amrex::BoxArray& ba, const amrex::Box& domain, int target_size);

amrex::BoxArray
AtmSimPostProcessBaseGrids (const amrex::Box& domain, bool split_in_z);

void
conserved_to_primitive (const amrex::MultiFab& q_cell_state, amrex::MultiFab& primitive_state, int ng);

void
fill_wall_dist_border (amrex::MultiFab& wall_dist, const amrex::Geometry& geom);

void
make_total_water (const amrex::MultiFab& q_cell_state, amrex::MultiFab& qt, int n_moist_total_comps);

void
average_down_faces_map_factor (const amrex::MultiFab& fine, amrex::MultiFab& crse, const amrex::IntVect& rr,
                           const amrex::Periodicity& coarse_domain_periodicity,
                           const amrex::MultiFab& mf_f, const amrex::MultiFab& mf_c,
                           const amrex::MultiFab* second_mf_f, const amrex::MultiFab* second_mf_c,
                           const amrex::MultiFab* area_fine, const amrex::MultiFab* area_coarse);

void
immersed_average_down (const amrex::MultiFab& S_fine, amrex::MultiFab& S_crse,
                 const amrex::MultiFab& fine_weight_mf, const amrex::MultiFab& coarse_weight_mf,
                 const amrex::MultiFab& vol_fine,
                 int scomp, int ncomp, const amrex::IntVect& ratio);

void
ib_wall_dist (amrex::MultiFab& wall_dist,
                    const amrex::MultiFab& terrain_mask_mf,
                    const amrex::MultiFab& z_phys_nd,
                    const amrex::MultiFab& z_phys_center,
                    const amrex::Box& domain,
                    amrex::Real small_volfrac,
                    amrex::MultiFab* fine_wall_height = nullptr,
                    const amrex::MultiFab* coarse_wall_height = nullptr);

void
mark_ib_wall_faces (const amrex::MultiFab& terrain_mask_mf,
                         amrex::MultiFab& ib_face_mask_x,
                         amrex::MultiFab& ib_face_mask_y,
                         amrex::MultiFab& ib_face_mask_z,
                         const amrex::Box& domain,
                         amrex::Real small_volfrac,
                         int spacing = 0,
                         amrex::Real dz = amrex::Real(1.0),
                         amrex::Real z0 = amrex::Real(0.1));

std::pair<int, amrex::Real>
scan_cf_surface_offsets (const amrex::MultiFab& fine_blank_mf,
                        const amrex::BoxArray& fine_grids,
                        const amrex::BoxArray& coarse_grids,
                        const amrex::DistributionMapping& coarse_dist_map,
                        const amrex::Geometry& crse_geom,
                        const amrex::IntVect& ratio,
                        amrex::Real warn);


void build_jacobian (const amrex::Geometry& geom,
             amrex::MultiFab& z_phys_nd,
             amrex::MultiFab& jacobian_cc);

void build_face_areas (const amrex::Geometry& geom,
                 amrex::MultiFab& z_phys_nd,
                 amrex::MultiFab& ax,
                 amrex::MultiFab& ay,
                 amrex::MultiFab& az);

void build_cell_z (const amrex::Geometry& geom,
               amrex::MultiFab& z_phys_nd,
               amrex::MultiFab& z_phys_center);

void build_surface_z_nodes (const amrex::Geometry& geom,
                   const amrex::MultiFab& z_phys_nd,
                   amrex::MultiFab& z_surface_node,
                   const amrex::MultiFab* coarse_surface_mf = nullptr,
                   const amrex::IntVect& ref_ratio = amrex::IntVect(1));

void VelocityFromMomentum (amrex::MultiFab& x_velocity_out,
                         amrex::MultiFab& y_velocity_out,
                         amrex::MultiFab& z_velocity_out,
                         const amrex::MultiFab& state_working,
                         const amrex::MultiFab& x_momentum_in,
                         const amrex::MultiFab& y_momentum_in,
                         const amrex::MultiFab& z_momentum_in,
                         const amrex::Box& domain,
                         const amrex::Vector<amrex::BCRec>& domain_bc_list_h,
                         const amrex::MultiFab* cell_vol_frac = nullptr,
                         const std::array<const amrex::MultiFab*,2>& cut_face_sides = {nullptr, nullptr}
                         );

void ComposeMomentumComps (const amrex::MultiFab& u_lsm_in,
                         const amrex::IntVect & x_vel_grow,
                         const amrex::MultiFab& yvel_lsm_in,
                         const amrex::IntVect & y_vel_grow,
                         const amrex::MultiFab& z_velocity_in,
                         const amrex::IntVect & z_vel_grow,
                         const amrex::MultiFab& state_working,
                         amrex::MultiFab& x_momentum_out,
                         amrex::MultiFab& y_momentum_out,
                         amrex::MultiFab& z_momentum_out,
                         const amrex::Box& domain,
                         const amrex::Vector<amrex::BCRec>& domain_bc_list_h,
                         const amrex::MultiFab* cell_vol_frac = nullptr,
                         const std::array<const amrex::MultiFab*,2>& cut_face_sides = {nullptr, nullptr}
                         );

void
BuildProjectionFields (const amrex::MultiFab& rho_denom, const amrex::MultiFab& rho_numer,
                      amrex::MultiFab& xmom, amrex::MultiFab& ymom, amrex::MultiFab& zmom,
                      const amrex::Box& domain, const amrex::Vector<amrex::BCRec>& domain_bc_list_h);

void
ComputeFaceWeights (const amrex::MultiFab& rho_denom, const amrex::MultiFab& rho_numer,
                       const amrex::MultiFab& xmom, const amrex::MultiFab& ymom, const amrex::MultiFab& zmom,
                       amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& beta,
                       const amrex::Box& domain, const amrex::Vector<amrex::BCRec>& domain_bc_list_h);

void
ComputeAdvectiveFaceWeights (const amrex::MultiFab& rho_denom, const amrex::MultiFab& rho_numer,
                                const amrex::MultiFab& xmom, const amrex::MultiFab& ymom, const amrex::MultiFab& zmom,
                                amrex::Array<amrex::MultiFab,AMREX_SPACEDIM>& beta,
                                const AdvectionMethod horiz_transport_kind, const AdvectionMethod vert_transport_kind,
                                const amrex::Real horiz_upwind_frac, const amrex::Real vert_upwind_frac,
                                const amrex::Periodicity& period);

void
tally_bdy_fluxes (amrex::FArrayBox& face_data_xlo, amrex::FArrayBox& face_data_xhi,
                            amrex::FArrayBox& face_data_ylo, amrex::FArrayBox& face_data_yhi,
                            amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& face_areas,
                            const amrex::iMultiFab& face_mask_x, const amrex::iMultiFab& face_mask_y,
                            const amrex::Geometry& geom,
                            amrex::Real& boundary_mass_in, amrex::Real& outflow_total,
                            const int n);

void balanceInOutFlux_bdy (const amrex::MultiFab& rho0,
                                  amrex::FArrayBox& face_data_xlo,
                                  amrex::FArrayBox& face_data_xhi,
                                  amrex::FArrayBox& face_data_ylo,
                                  amrex::FArrayBox& face_data_yhi,
                                  amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& face_areas,
                                  const amrex::Geometry& geom,
                                  const amrex::Vector<amrex::BCRec>& domain_bc_list_h);

void balanceInOutFlux (int lev,
                              amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& face_velocities,
                              amrex::Array<amrex::MultiFab*, AMREX_SPACEDIM>& face_areas,
                              const amrex::Geometry& geom);

void bdy_interior_boxes_xy (const amrex::Box& bx,
                              const amrex::Box& domain,
                              const int& width,
                              amrex::Box& box_xlo,
                              amrex::Box& box_xhi,
                              amrex::Box& box_ylo,
                              amrex::Box& box_yhi,
                              const amrex::IntVect& ng_vect=amrex::IntVect(0,0,0),
                              const bool with_interior_ghosts=false);

void bdy_bc_boxes_xy (const amrex::Box& bx,
                        const amrex::Box& domain,
                        const int& fixed_width,
                        amrex::Box& box_xlo,
                        amrex::Box& box_xhi,
                        amrex::Box& box_ylo,
                        amrex::Box& box_yhi,
                        const amrex::IntVect& ng_vect=amrex::IntVect(0,0,0));

struct BdyInterpWeights {
    int lo_step;
    int hi_step;
    amrex::Real alpha;
};

AMREX_FORCE_INLINE
BdyInterpWeights
bdy_interp_weights (const double time_offset, const double data_duration, const double dT)
{
    BdyInterpWeights w;
    if (time_offset >= data_duration) {
        w.lo_step  = static_cast<int>(data_duration / dT);
        w.hi_step  = w.lo_step;
        w.alpha = zero;
    } else {
        w.lo_step  = static_cast<int>(time_offset / dT);
        w.hi_step  = w.lo_step + 1;
        w.alpha = static_cast<amrex::Real>((time_offset - w.lo_step * dT) / dT);
    }
    AMREX_ALWAYS_ASSERT(w.alpha >= zero && w.alpha <= one);
    return w;
}

void bdy_interior_ghost_rhs (const double& time_from_origin,
                                         const double& start_time,
                                         const double& nudge_timestep,
                                         const double& boundary_start_time,
                                         const double& final_lateral_time,
                                         const double& lateral_time_interval,
                                         const amrex::Real& coupling_rate,
                                         int width,
                                         const amrex::Geometry& geom,
                                         amrex::Vector<amrex::MultiFab>& S_rhs,
                                         amrex::Vector<amrex::MultiFab>& Current_data_vec,
                                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_xlo,
                                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_xhi,
                                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_ylo,
                                         amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_yhi,
                                         std::unique_ptr<BoundaryPlaneReader>& m_plane_reader,
                                         const amrex::Real& c_p,
                                         const amrex::Real& rdOverCp,
                                         const bool use_meso_bdy_density,
                                         const amrex::Real& boundary_density_nudge_weight);

void
fine_ghost_rhs_fill (const double& time,
                                 const double& nudge_timestep,
                                 const int& width,
                                 const int& fixed_width,
                                 const amrex::Geometry& geom,
                                 AtmSimGhostFiller* CellPatchers,
                                 AtmSimGhostFiller* XFacePatchers,
                                 AtmSimGhostFiller* YFacePatchers,
                                 AtmSimGhostFiller* ZFacePatchers,
                                 amrex::Vector<amrex::BCRec>& domain_bc_records,
                                 amrex::Vector<amrex::MultiFab>& Fine_rhs_vec,
                                 amrex::Vector<amrex::MultiFab>& Fine_data_vec);

void
Mean_Vel_atCC (double dt,
                   double& t_avg_count,
                   amrex::MultiFab* vel_time_mean,
                   amrex::MultiFab& xvel,
                   amrex::MultiFab& yvel,
                   amrex::MultiFab& zvel);

void
Accumulate_Window_Means (double dt,
                           double& t_mean_count,
                           amrex::MultiFab* interval_averages,
                           amrex::MultiFab& xvel,
                           amrex::MultiFab& yvel,
                           amrex::MultiFab& zvel,
                           amrex::MultiFab& cons);

AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
lateral_bdy_relax (const int& icomp,
                            const int& var_comp_total,
                            const int& width,
                            const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& dx,
                            const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& ProbLo,
                            const amrex::GpuArray<amrex::Real,AMREX_SPACEDIM>& ProbHi,
                            const amrex::Real& F1,
                            const amrex::Box& box_xlo,
                            const amrex::Box& box_xhi,
                            const amrex::Box& box_ylo,
                            const amrex::Box& box_yhi,
                            const amrex::Array4<const amrex::Real>& ghost_arr_xlo,
                            const amrex::Array4<const amrex::Real>& ghost_arr_xhi,
                            const amrex::Array4<const amrex::Real>& ghost_arr_ylo,
                            const amrex::Array4<const amrex::Real>& ghost_arr_yhi,
                            const amrex::Array4<const amrex::Real>& data_arr,
                            const amrex::Array4<amrex::Real>& rhs_arr,
                            const amrex::Real& c_p,
                            const amrex::Real& rdOverCp,
                            const int boundary_moisture_nudge_kind=0)
{
    amrex::IntVect iv = box_xlo.type();
    amrex::Real ioff  = (iv[0]==1) ? zero : half_value;
    amrex::Real joff  = (iv[1]==1) ? zero : half_value;

    amrex::Real rd_cp_ratio  = rdOverCp;
    amrex::Real condense_heat_ratio = latent_cond / c_p;
    amrex::Real  sublim_heat_ratio = latent_sublim  / c_p;

    int nq = var_comp_total;

    amrex::ParallelFor( box_xlo, box_xhi,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real x = ProbLo[0] + (i + ioff) * dx[0];
        amrex::Real y = ProbLo[1] + (j + joff) * dx[1];
        amrex::Real x_end_edge  = ProbLo[0] + width * dx[0];
        amrex::Real y_end_edge  = ProbLo[1] + width * dx[1];
        amrex::Real y_strt_edge = ProbHi[1] - width * dx[1];
        amrex::Real xi     = (x_end_edge - x) / (x_end_edge - ProbLo[0]);
        amrex::Real lo_sponge_frac = (y < y_end_edge ) ? (y_end_edge  - y) / (y_end_edge  - ProbLo[1]) : zero;
        amrex::Real hi_sponge_frac = (y > y_strt_edge) ? (y - y_strt_edge) / (ProbHi[1] - y_strt_edge) : zero;
        amrex::Real eta    = std::max(lo_sponge_frac,hi_sponge_frac);
        amrex::Real Factor = std::max(xi*xi,eta*eta) * F1;

        if (icomp == RhoMoist1_comp)
        {
            amrex::Real exner_factor = getExnerFromRhoTheta(data_arr(i,j,k,RhoPotTemp_comp),rd_cp_ratio,
                                                    data_arr(i,j,k,RhoMoist1_comp)/data_arr(i,j,k,ConsDensity_comp));

            amrex::Real delta = ghost_arr_xlo(i,j,k,0) - data_arr(i,j,k,icomp);
            rhs_arr(i,j,k,icomp) += Factor*delta;

            if (boundary_moisture_nudge_kind==2) {

                delta = -data_arr(i,j,k,RhoMoist2_comp);
                rhs_arr(i,j,k,RhoMoist2_comp   ) += Factor * delta;
                rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * condense_heat_ratio / exner_factor;

                if (nq > 3) {
                    delta = -data_arr(i,j,k,RhoMoist3_comp);
                    rhs_arr(i,j,k,RhoMoist3_comp   ) += Factor * delta;
                    rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * sublim_heat_ratio / exner_factor;
                }
            }
        } else {
            for (int n = 0; n < nq; n++) {
                amrex::Real delta = ghost_arr_xlo(i,j,k,n) - data_arr(i,j,k,n+icomp);
                rhs_arr(i,j,k,n+icomp) += Factor*delta;
            }
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real x = ProbLo[0] + (i + ioff) * dx[0];
        amrex::Real y = ProbLo[1] + (j + joff) * dx[1];
        amrex::Real x_strt_edge = ProbHi[0] - width * dx[0];
        amrex::Real y_strt_edge = ProbHi[1] - width * dx[1];
        amrex::Real y_end_edge  = ProbLo[1] + width * dx[1];
        amrex::Real xi     = (x - x_strt_edge) / (ProbHi[0] - x_strt_edge);
        amrex::Real lo_sponge_frac = (y < y_end_edge ) ? (y_end_edge  - y) / (y_end_edge  - ProbLo[1]) : zero;
        amrex::Real hi_sponge_frac = (y > y_strt_edge) ? (y - y_strt_edge) / (ProbHi[1] - y_strt_edge) : zero;
        amrex::Real eta    = std::max(lo_sponge_frac,hi_sponge_frac);
        amrex::Real Factor = std::max(xi*xi,eta*eta) * F1;

        if (icomp == RhoMoist1_comp)
        {
            amrex::Real exner_factor = getExnerFromRhoTheta(data_arr(i,j,k,RhoPotTemp_comp),rd_cp_ratio,
                                                    data_arr(i,j,k,RhoMoist1_comp)/data_arr(i,j,k,ConsDensity_comp));

            amrex::Real delta = ghost_arr_xhi(i,j,k,0) - data_arr(i,j,k,icomp);
            rhs_arr(i,j,k,icomp) += Factor*delta;

            if (boundary_moisture_nudge_kind==2) {

                delta = -data_arr(i,j,k,RhoMoist2_comp);
                rhs_arr(i,j,k,RhoMoist2_comp   ) += Factor*delta;
                rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * condense_heat_ratio / exner_factor;

                if (nq > 3) {
                    delta = -data_arr(i,j,k,RhoMoist3_comp);
                    rhs_arr(i,j,k,RhoMoist3_comp   ) += Factor * delta;
                    rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * sublim_heat_ratio / exner_factor;
                }
            }
        } else {
            for (int n = 0; n < nq; n++) {
                amrex::Real delta = ghost_arr_xhi(i,j,k,n) - data_arr(i,j,k,n+icomp);
                rhs_arr(i,j,k,n+icomp) += Factor*delta;
            }
        }
    });

    amrex::ParallelFor( box_ylo, box_yhi,
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real y      = ProbLo[1] + (j + joff) * dx[1];
        amrex::Real y_end_edge  = ProbLo[1] + width * dx[1];
        amrex::Real eta    = (y_end_edge - y) / (y_end_edge - ProbLo[1]);
        amrex::Real Factor = eta*eta * F1;

        if (icomp == RhoMoist1_comp)
        {
            amrex::Real exner_factor = getExnerFromRhoTheta(data_arr(i,j,k,RhoPotTemp_comp),rd_cp_ratio,
                                                    data_arr(i,j,k,RhoMoist1_comp)/data_arr(i,j,k,ConsDensity_comp));
            amrex::Real delta = ghost_arr_ylo(i,j,k,0) - data_arr(i,j,k,icomp);
            rhs_arr(i,j,k,icomp) += Factor*delta;

            if (boundary_moisture_nudge_kind==2) {

                delta = -data_arr(i,j,k,RhoMoist2_comp);
                rhs_arr(i,j,k,RhoMoist2_comp   ) += Factor*delta;
                rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * condense_heat_ratio / exner_factor;

                if (nq > 3) {
                    delta = -data_arr(i,j,k,RhoMoist3_comp);
                    rhs_arr(i,j,k,RhoMoist3_comp   ) += Factor * delta;
                    rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * sublim_heat_ratio / exner_factor;
                }
            }
        } else {
            for (int n = 0; n < nq; n++) {
                amrex::Real delta = ghost_arr_ylo(i,j,k,n) - data_arr(i,j,k,n+icomp);
                rhs_arr(i,j,k,n+icomp) += Factor*delta;
            }
        }
    },
    [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
    {
        amrex::Real y      = ProbLo[1] + (j + joff) * dx[1];
        amrex::Real y_strt_edge = ProbHi[1] - width * dx[1];
        amrex::Real eta    = (y - y_strt_edge) / (ProbHi[1] - y_strt_edge);
        amrex::Real Factor = eta*eta * F1;

        if (icomp == RhoMoist1_comp)
        {
            amrex::Real exner_factor = getExnerFromRhoTheta(data_arr(i,j,k,RhoPotTemp_comp),rd_cp_ratio,
                                                    data_arr(i,j,k,RhoMoist1_comp)/data_arr(i,j,k,ConsDensity_comp));
            amrex::Real delta = ghost_arr_yhi(i,j,k,0) - data_arr(i,j,k,icomp);
            rhs_arr(i,j,k,icomp) += Factor*delta;

            if (boundary_moisture_nudge_kind==2) {

                delta = -data_arr(i,j,k,RhoMoist2_comp);
                rhs_arr(i,j,k,RhoMoist2_comp   ) += Factor * delta;
                rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * condense_heat_ratio / exner_factor;

                if (nq > 3) {
                    delta = -data_arr(i,j,k,RhoMoist3_comp);
                    rhs_arr(i,j,k,RhoMoist3_comp   ) += Factor * delta;
                    rhs_arr(i,j,k,RhoPotTemp_comp) += Factor * delta * sublim_heat_ratio / exner_factor;
                }
            }
        } else {
            for (int n = 0; n < nq; n++) {
                amrex::Real delta = ghost_arr_yhi(i,j,k,n) - data_arr(i,j,k,n+icomp);
                rhs_arr(i,j,k,n+icomp) += Factor*delta;
            }
        }
    });
}

AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
MultiplyByMask (amrex::MultiFab& dst,
           const amrex::iMultiFab& imask,
           const int nghost = 0)
{
    for (amrex::MFIter mfi(dst,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.growntilebox(nghost);
        if (bx.ok())
        {
            auto        dstFab = dst.array(mfi);
            const auto mask_view = imask.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                dstFab(i,j,k) *= mask_view(i,j,k);
            });
        }
    }
}

AMREX_GPU_HOST
AMREX_FORCE_INLINE
void
ApplyComplementMask (amrex::MultiFab& dst,
                   const amrex::iMultiFab& imask,
                   const int nghost = 0)
{
    for (amrex::MFIter mfi(dst,amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const amrex::Box& bx = mfi.growntilebox(nghost);
        if (bx.ok())
        {
            auto        dstFab = dst.array(mfi);
            const auto mask_view = imask.const_array(mfi);
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                dstFab(i,j,k) *= (1-mask_view(i,j,k));
            });
        }
    }
}

void
thin_sheet_wall_dist (std::unique_ptr<amrex::MultiFab>& wall_dist,
                    amrex::Vector<amrex::IntVect>& xfaces,
                    amrex::Vector<amrex::IntVect>& yfaces,
                    amrex::Vector<amrex::IntVect>& z_face_list,
                    const amrex::Geometry& geomdata,
                    std::unique_ptr<amrex::MultiFab>& z_phys_center);


void InterpForcingFields (const double time);

enum struct TimeSourceKind { Old, New, Interp };

inline TimeSourceKind
pick_time_level (double time, double t_old, double t_new)
{
    const double time_abs_max = std::max({std::abs(time), std::abs(t_old), std::abs(t_new)});
    const double tol   = std::max(1.e-8 * std::abs(t_new - t_old),
                                  16.0 * std::numeric_limits<double>::epsilon() * time_abs_max);

    if (time <= t_old + tol) { return TimeSourceKind::Old; }
    if (time >= t_new - tol) { return TimeSourceKind::New; }
    return TimeSourceKind::Interp;
}

inline amrex::Vector<amrex::MultiFab*>
pick_time_slices (TimeSourceKind sel, amrex::MultiFab& old_field, amrex::MultiFab& new_mf)
{
    if (sel == TimeSourceKind::Old) { return {&old_field, &old_field}; }
    if (sel == TimeSourceKind::New) { return {&new_mf, &new_mf}; }
    return {&old_field, &new_mf};
}

#endif
