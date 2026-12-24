    void refresh_thermal_sources (
        const double&  ,
        amrex::MultiFab* src,
        const amrex::Geometry& geom,
        std::unique_ptr<amrex::MultiFab>& z_phys_center,
        const amrex::Vector<amrex::Real>& level_heights_stag) override;

    void refresh_moisture_sources (
        const double&  ,
        amrex::MultiFab* moist_tend_mf,
        const amrex::Geometry& geom,
        std::unique_ptr<amrex::MultiFab>& z_phys_center,
        const amrex::Vector<amrex::Real>& level_heights_stag) override;

    void add_scalar_forcing (
        int level,
        const double& time,
        const amrex::MultiFab& q_cell_state,
        amrex::MultiFab& center_source,
        const amrex::Geometry& geom) override;

    void add_momentum_forcing (
        int level,
        const double& time,
        const amrex::MultiFab& q_cell_state,
        const amrex::MultiFab& xvel,
        const amrex::MultiFab& yvel,
        const amrex::MultiFab& zvel,
        amrex::MultiFab& xmom_forcing,
        amrex::MultiFab& ymom_forcing,
        amrex::MultiFab& zmom_forcing,
        const amrex::Geometry& geom) override;

    void refresh_subsidence_velocity (
        const double&  ,
        amrex::Vector<amrex::Real>& w_bar_prof,
        amrex::Gpu::DeviceVector<amrex::Real>& dev_subsidence_w,
        const amrex::MultiFab& state,
        const amrex::Geometry& geom,
        std::unique_ptr<amrex::MultiFab>& z_phys_nd,
        const amrex::Vector<amrex::Real>& level_heights_stag) override;

    void refresh_geostrophic_wind (
        const double&  ,
        amrex::Vector<amrex::Real>& geo_wind_u,
        amrex::Gpu::DeviceVector<amrex::Real>& dev_geo_wind_u,
        amrex::Vector<amrex::Real>& geo_wind_v,
        amrex::Gpu::DeviceVector<amrex::Real>& dev_geo_wind_v,
        const amrex::Geometry& geom,
        std::unique_ptr<amrex::MultiFab>& z_phys_center,
        const amrex::Vector<amrex::Real>& level_heights_stag) override;
