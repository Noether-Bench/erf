#ifndef ATMSIM_PC_H_
#define ATMSIM_PC_H_


#include <string>
#include <AMReX_Particles.H>
#include <AMReX_ParticleUtil.H>
#include <AtmSim_NumConst.H>

struct GetParticleBinAtmSim
{
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> plo;
    amrex::GpuArray<amrex::Real,AMREX_SPACEDIM> dxi;
    amrex::Box                                   domain;
    amrex::IntVect                               bin_size;
    amrex::Box                                   box;
    template <typename P>
    AMREX_GPU_HOST_DEVICE
    unsigned int operator() (const P& p) const noexcept
    {
        amrex::Box tbx;
        auto iv  = amrex::getParticleCell(p, plo, dxi, domain);
        auto tid = amrex::getTileIndex(iv, box, true, bin_size, tbx);
        return static_cast<unsigned int>(tid);
    }
};

struct AtmSimParticlesIntIdx
{
    enum {
        ncomps = 0
    };
};

struct AtmSimParticlesRealIdx
{
    enum {
        vx = 0,
        vy,
        vz,
        mass,
        temperature,
        ncomps
    };
};

namespace AtmSimParticleGeometry
{
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real cell_z_extent (amrex::Array4<amrex::Real const> const& z_node_heights, int i, int j, int k) noexcept
    {
        return amrex::Real(0.25) * (  z_node_heights(i  , j  , k+1) - z_node_heights(i  , j  , k)
                                    + z_node_heights(i+1, j  , k+1) - z_node_heights(i+1, j  , k)
                                    + z_node_heights(i  , j+1, k+1) - z_node_heights(i  , j+1, k)
                                    + z_node_heights(i+1, j+1, k+1) - z_node_heights(i+1, j+1, k) );
    }
}

namespace AtmSimParticleInitializations
{
    const std::string fill_region_uniform  = "box";
}

namespace AtmSimParticleNames
{
    const std::string tracers = "tracer_particles";
}

struct AtmSimPCOptions
{
    bool use_init_inputs = true;

    bool gravity_transport_enabled = false;
};

class ATMSIMPC : public amrex::ParticleContainer<  0,
                                                0,
                                                AtmSimParticlesRealIdx::ncomps,
                                                AtmSimParticlesIntIdx::ncomps,
                                                amrex::DefaultAllocator >
{
    public:

        ATMSIMPC ( amrex::ParGDBBase* a_gdb,
                const std::string& a_name = "particles",
                  const AtmSimPCOptions& a_options = AtmSimPCOptions() )
            : amrex::ParticleContainer< 0,
                                        0,
                                        AtmSimParticlesRealIdx::ncomps,
                                        AtmSimParticlesIntIdx::ncomps,
                                        amrex::DefaultAllocator> (a_gdb)
        {
            BL_PROFILE("ATMSIMPCPC::ATMSIMPC()");
            m_name = a_name;
            m_run_options = a_options;
            loadParams();
        }

        ATMSIMPC ( const amrex::Geometry&            a_geom,
                const amrex::DistributionMapping& a_dmap,
                const amrex::BoxArray&            a_ba,
                const std::string&                a_name = "particles",
                  const AtmSimPCOptions&               a_options = AtmSimPCOptions() )
            : amrex::ParticleContainer< 0,
                                        0,
                                        AtmSimParticlesRealIdx::ncomps,
                                        AtmSimParticlesIntIdx::ncomps,
                                        amrex::DefaultAllocator> ( a_geom, a_dmap, a_ba )
        {
            BL_PROFILE("ATMSIMPCPC::ATMSIMPC()");
            m_name = a_name;
            m_run_options = a_options;
            loadParams();
        }

        virtual void SeedParticles (const double time, const std::unique_ptr<amrex::MultiFab>& a_ptr = nullptr);

        virtual void StepParticles (int                                                    a_lev,
                                      double                                                 a_lev_timestep,
                                      amrex::Vector<amrex::Vector<amrex::MultiFab>>&         a_flow_fields,
                                      const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_nodal_z_coords );

        virtual amrex::Vector<std::string> varNames () const
        {
            BL_PROFILE("ATMSIMPCPC::varNames()");
            return {AMREX_D_DECL("xvel","yvel","zvel"),"mass","temperature"};
        }

        virtual amrex::Vector<std::string> meshFieldLabels () const
        {
            BL_PROFILE("ATMSIMPCPC::varNames()");
            return {"mass_density"};
        }

        virtual void TransportByFlow (amrex::MultiFab*                        a_mac_velocity,
                                     int                                     a_lev,
                                     double                                  a_step_size,
                                     const std::unique_ptr<amrex::MultiFab>& a_height_field);

        virtual void TransportByGravity (int                                     a_lev,
                                        double                                  a_step_size,
                                        const std::unique_ptr<amrex::MultiFab>& a_height_field);

        virtual void SampleParticleTemperature (const amrex::MultiFab&                  a_cons_state,
                                         int                                     a_lev,
                                         double                                 ,
                                         const std::unique_ptr<amrex::MultiFab>& a_height_field);

        virtual void particleMassDensity ( amrex::MultiFab&,
                                   const amrex::MultiFab& a_nodal_z_coords,
                                   const int&, const int& a_comp = 0) const;

        virtual void computeMeshField (    const std::string&      a_field_name,
                                        amrex::MultiFab&        a_mf,
                                        const amrex::MultiFab&  a_nodal_z_coords,
                                        const int               a_lev) const
        {
            if (!(a_field_name == "mass_density")) {
                a_mf.setVal(0.0);
            } else {
                particleMassDensity( a_mf, a_nodal_z_coords, a_lev );
            }
        }

        inline void setTransportByFlow (bool a_cell_flag)
        {
            BL_PROFILE("ATMSIMPCPC::setTransportByFlow()");
            m_transport_by_flow = a_cell_flag;
        }
        inline void setTransportByGravity (bool a_cell_flag)
        {
            BL_PROFILE("ATMSIMPCPC::setTransportByGravity()");
            m_transport_by_gravity = a_cell_flag;
        }


        template<typename DepositValueFunctor>
        void AtmSimPCParticleToMesh (amrex::MultiFab& a_mf,
                                  const amrex::MultiFab& a_nodal_z_coords,
                                  int a_lev, int a_comp,
                                  DepositValueFunctor&& deposit_value_fn,
                                  bool composite = false) const;

        void seedUniformInRegion (const std::unique_ptr<amrex::MultiFab>& a_ptr,
                                                          const amrex::RealBox& seed_region);

        void ConvertCoordToHeight (const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_nodal_z_coords);

        void ConvertHeightToCoord (const amrex::Vector<std::unique_ptr<amrex::MultiFab>>& a_nodal_z_coords);

        void RelocateOutOfRangeParticles ( int a_lev );

        void CountPerLevelAndBorder ( int a_highest_lev );

        virtual void SplitParticlesAtFinerLevel ( int   ) {}

        virtual void AdjustParticlesAtLevelBoundary () {}

        virtual void MergeParticlesAtCoarserLevel ( int  ,
                                                    const amrex::BoxArray&  ,
                                                    const amrex::IntVect&   ) {}

    protected:

        bool m_transport_by_flow;
        bool m_transport_by_gravity;

        amrex::RealBox m_seed_region;

        std::string m_name;

        AtmSimPCOptions m_run_options;

        std::string m_seeding_kind;
        int m_seed_per_cell;

        double m_release_start_time;

        bool m_initialized = false;

        bool m_stable_redistribute;

        virtual void loadParams ();

    private:

        bool jitter_in_cell;
};

#endif
