#ifndef ATMSIM_CLOSURE_COLUMN_DATA_H_
#define ATMSIM_CLOSURE_COLUMN_DATA_H_

#include "ATMSIM_ShocTypes.H"
#include "ATMSIM_ShocGpuUtils.H"

#include <AMReX_Arena.H>
#include <AMReX_Box.H>

inline ShocColumnGrid
make_closure_layout (const amrex::Box& bx, const amrex::Geometry& geom)
{
    ShocColumnGrid layout;
    layout.nx = bx.length(0);
    layout.ny = bx.length(1);
    layout.ncell = layout.nx * layout.ny;
    layout.nlev = geom.Domain().length(2);
    layout.imin = bx.smallEnd(0);
    layout.jmin = bx.smallEnd(1);
    layout.kmin = geom.Domain().smallEnd(2);
    layout.kmax = geom.Domain().bigEnd(2);
    return layout;
}

template <typename F>
inline void
for_each_closure_fab (ShocColumnFields& col, F&& f)
{
    for (amrex::FArrayBox* fab : {&col.zt,&col.zi,&col.dz,&col.mid_pressure,&col.p_int,&col.rho,&col.pottemp,
                                  &col.pressure_ratio_pow,&col.theta_virtual,&col.liq_pot_temp,&col.qv,&col.qc,&col.qi,&col.qw,&col.tabs,&col.tke,
                                  &col.u,&col.v,&col.w,&col.dry_static_energy,&col.bl_height,&col.mo_length,&col.ustar,
                                  &col.shoc_mixing_len,&col.stability_freq,&col.isotropy_ratio,&col.tk,&col.tkh,&col.shear_production,&col.buoyancy_production,&col.tkin_dissipation,&col.w_virt_pot_temp_moment,
                                  &col.shoc_cloud_frac,&col.shoc_condensate,&col.shoc_condensate_var,&col.w_condensate_moment,&col.shoc_condensation,&col.condensate_evap,
                                  &col.liq_pot_temp_moment,&col.qtot_moment,&col.qtot_liq_pot_temp_moment,&col.w_liq_pot_temp_moment,
                                  &col.w_qtot_moment,&col.uw_cov,&col.vw_cov,&col.tke_transport_cov,&col.w3,&col.w_moment,
                                  &col.theta_liq_base,&col.pot_temp_base,&col.vapor_base,&col.liq_base,&col.ice_base,
                                  &col.wind_u_base,&col.wind_v_base,&col.tke_reference_fab,
                                  &col.pot_temp_tendency,&col.vapor_tendency,&col.cloud_water_tendency,&col.cloud_ice_tendency,&col.wind_u_tend,&col.wind_v_tend,&col.tkin_tendency,
                                  &col.surf_sensible_flux,&col.surf_latent_flux,&col.surf_stress_u,&col.surf_stress_v}) {
        f(*fab);
    }
}

inline void
reset_closure_column_data (ShocColumnFields& col,
                        sgs_pbl::InitLocation init_location = sgs_pbl::preferred_init_location())
{
    for_each_closure_fab(col, [&] (amrex::FArrayBox& fab) {
        sgs_pbl::fill_fab_value(fab, amrex::Real(0.0), init_location);
    });
}

inline void
define_closure_column_data (ShocColumnFields& col,
                         const ShocColumnGrid& layout,
                         amrex::Arena* arena = amrex::The_Async_Arena(),
                         sgs_pbl::InitLocation init_location = sgs_pbl::preferred_init_location())
{
    col.layout = layout;

    const amrex::Box cell_box(amrex::IntVect(0,0,0),
                              amrex::IntVect(layout.ncell-1, layout.nlev-1, 0));
    const amrex::Box level_edge_box(amrex::IntVect(0,0,0),
                               amrex::IntVect(layout.ncell-1, layout.nlev, 0));
    const amrex::Box surface_level_box(amrex::IntVect(0,0,0),
                              amrex::IntVect(layout.ncell-1, 0, 0));

    auto alloc_cell_fab = [&] (amrex::FArrayBox& fab) { fab.resize(cell_box, 1, arena); };
    auto alloc_edge_fab = [&] (amrex::FArrayBox& fab) { fab.resize(level_edge_box, 1, arena); };
    auto alloc_scalar_fab = [&] (amrex::FArrayBox& fab) { fab.resize(surface_level_box, 1, arena); };

    alloc_cell_fab(col.zt); alloc_edge_fab(col.zi); alloc_cell_fab(col.dz); alloc_cell_fab(col.mid_pressure); alloc_edge_fab(col.p_int);
    alloc_cell_fab(col.rho); alloc_cell_fab(col.pottemp); alloc_cell_fab(col.pressure_ratio_pow); alloc_cell_fab(col.theta_virtual); alloc_cell_fab(col.liq_pot_temp);
    alloc_cell_fab(col.qv); alloc_cell_fab(col.qc); alloc_cell_fab(col.qi); alloc_cell_fab(col.qw); alloc_cell_fab(col.tabs); alloc_cell_fab(col.tke);
    alloc_cell_fab(col.u); alloc_cell_fab(col.v); alloc_cell_fab(col.w); alloc_cell_fab(col.dry_static_energy);
    alloc_scalar_fab(col.bl_height); alloc_scalar_fab(col.mo_length); alloc_scalar_fab(col.ustar);
    alloc_cell_fab(col.shoc_mixing_len); alloc_cell_fab(col.stability_freq); alloc_cell_fab(col.isotropy_ratio); alloc_cell_fab(col.tk); alloc_cell_fab(col.tkh);
    alloc_cell_fab(col.shear_production); alloc_cell_fab(col.buoyancy_production); alloc_cell_fab(col.tkin_dissipation);
    alloc_cell_fab(col.w_virt_pot_temp_moment); alloc_cell_fab(col.shoc_cloud_frac); alloc_cell_fab(col.shoc_condensate); alloc_cell_fab(col.shoc_condensate_var);
    alloc_cell_fab(col.w_condensate_moment); alloc_cell_fab(col.shoc_condensation); alloc_cell_fab(col.condensate_evap); alloc_edge_fab(col.liq_pot_temp_moment); alloc_edge_fab(col.qtot_moment);
    alloc_edge_fab(col.qtot_liq_pot_temp_moment); alloc_edge_fab(col.w_liq_pot_temp_moment); alloc_edge_fab(col.w_qtot_moment); alloc_edge_fab(col.uw_cov);
    alloc_edge_fab(col.vw_cov); alloc_edge_fab(col.tke_transport_cov); alloc_edge_fab(col.w3); alloc_cell_fab(col.w_moment);
    alloc_cell_fab(col.theta_liq_base); alloc_cell_fab(col.pot_temp_base); alloc_cell_fab(col.vapor_base); alloc_cell_fab(col.liq_base); alloc_cell_fab(col.ice_base);
    alloc_cell_fab(col.wind_u_base); alloc_cell_fab(col.wind_v_base); alloc_cell_fab(col.tke_reference_fab);
    alloc_cell_fab(col.pot_temp_tendency); alloc_cell_fab(col.vapor_tendency); alloc_cell_fab(col.cloud_water_tendency); alloc_cell_fab(col.cloud_ice_tendency); alloc_cell_fab(col.wind_u_tend);
    alloc_cell_fab(col.wind_v_tend); alloc_cell_fab(col.tkin_tendency);
    alloc_scalar_fab(col.surf_sensible_flux); alloc_scalar_fab(col.surf_latent_flux); alloc_scalar_fab(col.surf_stress_u); alloc_scalar_fab(col.surf_stress_v);
    alloc_scalar_fab(col.map_factor_area);

    reset_closure_column_data(col, init_location);
    sgs_pbl::fill_fab_value(col.map_factor_area, amrex::Real(1.0), init_location);
}

inline bool
closure_layout_fits (const ShocColumnGrid& active,
                  const ShocColumnGrid& capacity)
{
    return capacity.ncell >= active.ncell &&
           capacity.nlev >= active.nlev &&
           capacity.kmin == active.kmin &&
           capacity.kmax == active.kmax;
}

class ClosureColumnWorkspace
{
public:
    ShocColumnFields col;

    void reserve_column_capacity (const ShocColumnGrid& layout,
                          amrex::Arena* arena = amrex::The_Async_Arena(),
                          sgs_pbl::InitLocation init_location = sgs_pbl::preferred_init_location())
    {
        if (!m_defined || arena != m_arena || !closure_layout_fits(layout, m_allocated_layout)) {
            m_allocated_layout = layout;
            define_closure_column_data(col, m_allocated_layout, arena, init_location);
            m_defined = true;
            m_arena = arena;
        } else {
            col.layout = layout;
            reset_closure_column_data(col, init_location);
        }
    }

private:
    ShocColumnGrid m_allocated_layout{};
    amrex::Arena* m_arena = nullptr;
    bool m_defined = false;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int
closure_column_index (const ShocColumnGrid& layout, int i, int j)
{
    return (j - layout.jmin) * layout.nx + (i - layout.imin);
}

#endif
