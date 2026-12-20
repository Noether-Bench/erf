#ifndef CLOUDDROP_PC_H_
#define CLOUDDROP_PC_H_


#include <random>
#include "AtmSim_NumConst.H"
#include "ATMSIM_SubstanceMaterial.H"
#include "ATMSIM_DropMacInterpolate.H"
#include "ATMSIM_DropPCDefinitions.H"
#include "AtmSim_SuperDropletPCProcess.H"
#include <AMReX_StructOfArrays.H>

enum class IceClass { Ice, Flake, Rimed, Total };

class CloudDropPC : public ATMSIMPC
{
    using UniqueFabPtr = std::unique_ptr<amrex::MultiFab>;
    using FaceBoundaryArr = amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>;

    public:

        CloudDropPC (  amrex::ParGDBBase* a_gdb,
                          const std::vector<Substance::Name>& a_species_props,
                          const std::vector<Substance::Name>& a_aerosol_material,
                          const double a_step_size,
                          const std::string& a_name = "super_droplets" )
                      : ATMSIMPC (a_gdb, a_name, AtmSimPCOptions{  false,  true })
        {
            define( a_species_props,
                    a_aerosol_material,
                    a_gdb->ParticleBoxArray(0),
                    a_gdb->ParticleDistributionMap(0),
                    a_step_size );
        }

        CloudDropPC (  const amrex::Geometry& a_geom,
                          const amrex::DistributionMapping& a_dmap,
                          const amrex::BoxArray& a_ba,
                          const std::vector<Substance::Name>& a_species_props,
                          const std::vector<Substance::Name>& a_aerosol_material,
                          const double a_step_size,
                          const std::string& a_name = "super_droplets" )
                      : ATMSIMPC (a_geom, a_dmap, a_ba, a_name, AtmSimPCOptions{  false,  true })
        {
            define(a_species_props, a_aerosol_material, a_ba, a_dmap, a_step_size);
        }

        AMREX_FORCE_INLINE
        virtual void registerSpeciesMaterial ( const Substance::Name& a_name )
        {
            if (a_name == Substance::Name::H2O) { m_water_slot = m_species_material.size(); }
            if (a_name == Substance::Name::ice) { m_ice_slot = m_species_material.size(); }
            m_species_material.push_back(std::make_unique<SubstanceMaterial>(a_name));
            m_device_props_ready = false;
        }

        AMREX_FORCE_INLINE
        virtual void registerSpeciesMaterial ( const std::vector<Substance::Name>& a_names )
        {
            for (auto& name : a_names) { registerSpeciesMaterial(name); }
        }

        AMREX_FORCE_INLINE
        virtual const SubstanceMaterial& lookupSpeciesMaterial (const Substance::Name& a_name) const
        {
            for (auto& species : m_species_material) {
                if (species->m_name == a_name) { return *species; }
            }
            amrex::Abort("CloudDropPC::lookupSpeciesMaterial() - species not found");
            return *m_species_material[0];
        }


        AMREX_FORCE_INLINE
        virtual void addAerosolMaterial ( const Substance::Name& a_name )
        {
            m_aerosol_material.push_back(std::make_unique<SubstanceMaterial>(a_name));
            m_device_props_ready = false;
        }

        AMREX_FORCE_INLINE
        virtual void addAerosolMaterial ( const std::vector<Substance::Name>& a_names )
        {
            for (auto& name : a_names) { addAerosolMaterial(name); }
        }

        void refreshDeviceProperties ();

        template<typename ParticleFieldContainer>
        void bindMassPointers (ParticleFieldContainer& soa, CloudDropPCDefn::DropSpeciesMassPtrs& species_mass_ptrs,
                                CloudDropPCDefn::DropAerosolMassPtrs& aerosol_mass_ptrs) const
        {
            for (int i = 0; i < m_num_kinds; i++) {
                species_mass_ptrs[i] = soa.GetRealData(full_species_idx(i, m_num_aerosol_kinds, m_num_kinds)).data();
            }
            for (int i = 0; i < m_num_aerosol_kinds; i++) {
                aerosol_mass_ptrs[i] = soa.GetRealData(full_aerosol_idx(i, m_num_aerosol_kinds, m_num_kinds)).data();
            }
        }

        AMREX_GPU_DEVICE AMREX_FORCE_INLINE
        static void refreshDropAttributes (
            int drop_index,
            amrex::ParticleReal* radius_field_ptr,
            amrex::ParticleReal* particle_mass_ptr,
            int water_index,
            amrex::ParticleReal rho_zface_store,
            int species_total, int aerosol_total,
            const int* species_solubility_arr,
            const int* aerosol_solubility_arr,
            const CloudDropPCDefn::DropSpeciesMassPtrs species_mass_ptrs,
            const CloudDropPCDefn::DropAerosolMassPtrs aerosol_mass_ptrs,
            const amrex::ParticleReal* species_density_arr,
            const amrex::ParticleReal* aerosol_density_arr)
        {
            radius_field_ptr[drop_index] = drop_eff_radius(
                drop_index, water_index, rho_zface_store,
                species_total, aerosol_total,
                species_solubility_arr, aerosol_solubility_arr,
                species_mass_ptrs, aerosol_mass_ptrs,
                species_density_arr, aerosol_density_arr);

            particle_mass_ptr[drop_index] = drop_total_mass(
                drop_index, species_total, aerosol_total,
                species_mass_ptrs, aerosol_mass_ptrs);
        }

        [[nodiscard]] virtual amrex::Vector<std::string> varNames () const override;

        [[nodiscard]] virtual amrex::Vector<std::string> meshFieldLabels () const override;

        virtual void computeMeshField ( const std::string&,
                                     amrex::MultiFab&,
                                     const amrex::MultiFab&,
                                     const int ) const override;

        void SeedParticles (const int a_lev, const double a_t, const UniqueFabPtr& a_ptr);

        using ATMSIMPC::SeedParticles;

        virtual void SpawnParticles (const double, const UniqueFabPtr& a_ptr, const double);

        void addParticles ( int a_lev, const UniqueFabPtr&, const DropInitProperties&,
                            bool fill_on_composite = false );

        void setDropletCountInBox ( int a_lev,
                                      amrex::iMultiFab&,
                                      const int,
                                      const UniqueFabPtr&,
                                      const amrex::RealBox&,
                                      const bool );

        void setDropletCountPerBox ( int a_lev,
                             amrex::iMultiFab&,
                             const int,
                             const amrex::RealBox&,
                             const unsigned int,
                             const UniqueFabPtr& );

        void setDropletCountInZone ( int a_lev,
                                      amrex::iMultiFab&,
                                      const int,
                                      const UniqueFabPtr&,
                                      const amrex::RealBox&,
                                      const bool );

        virtual void ScaleMultiplicityByDensity ( const amrex::MultiFab& a_mf, int a_lev = 0 );

        virtual void StepParticles ( int,
                                       double,
                                       amrex::Vector<amrex::Vector<amrex::MultiFab>>&,
                                       const amrex::Vector<UniqueFabPtr>& ) override
        {
            amrex::Abort("CloudDropPC::StepParticles() is intentionally disabled.");
        }

        virtual void TransportDroplets (   int a_lev,
                                         double a_sim_time,
                                         double a_step_size,
                                         const amrex::MultiFab* const a_fluid_velocity,
                                         const amrex::MultiFab& a_fluid_density,
                                         const amrex::MultiFab& a_press_mf,
                                         const amrex::MultiFab& a_temp_mf,
                                         const amrex::Vector<UniqueFabPtr>& a_nodal_z_coords,
                                         const FaceBoundaryArr& a_face_bc_kinds,
                                         const bool a_replenish);

        virtual void PhaseExchange_LV (int,
                                    double,
                                    const Substance::Name&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::Vector<UniqueFabPtr>&,
                                    const bool );

        virtual void PhaseExchange_SL (int,
                                    double,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::Vector<UniqueFabPtr>& );

        virtual void PhaseExchange_SV (int,
                                    double,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::Vector<UniqueFabPtr>& );

        virtual void ApplyCollisions (  int,
                                    double,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::MultiFab&,
                                    const amrex::Vector<UniqueFabPtr>& );

        virtual void replenish ( const int a_lev,
                               const amrex::Vector<UniqueFabPtr>& a_nodal_z_coords,
                               const int a_iteration,
                               const double a_step_size,
                               const bool a_replenish);

        void placeReplenishedParticles ( const amrex::Vector<UniqueFabPtr>& a_nodal_z_coords );

        void setInflowWeight ( const amrex::Vector<UniqueFabPtr>& a_nodal_z_coords );

        amrex::Long processEdgeCrossings ( int, const FaceBoundaryArr&, const bool );

        void setStretchedSpacing ( const bool a_stretched_dz )
        {
            if (a_stretched_dz && !m_nonuniform_dz &&
                m_wall_normal_scheme == DropNormalScheme::solenoidal_consistent) {
                amrex::Warning("CloudDropPC::setStretchedSpacing() - wall_normal_interp = solenoidal_consistent "
                               "is formulated in uniform index space; exact pointwise nabla . v = 0 "
                               "does not hold on stretched-dz or terrain-fitted grids.");
            }
            m_nonuniform_dz = a_stretched_dz;
            for (auto& inj : m_injection_sources) { inj->m_nonuniform_dz = a_stretched_dz; }
        }

        [[nodiscard]] inline virtual amrex::Long NumDroplets ()
        {
            return ATMSIMPC::TotalNumberOfParticles();
        }

        [[nodiscard]] virtual amrex::Real TotalNumberOfParticles ();

        [[nodiscard]] virtual amrex::Long DeactivatedDropletCount ();

        virtual void WriteStepOutputs (int, int, double, bool, const amrex::MultiFab& a_nodal_z_coords, int);
        virtual void WriteSizeDistributions (  int, int,
                                             amrex::ParticleReal,
                                             amrex::ParticleReal,
                                             const amrex::MultiFab& a_nodal_z_coords, int );

        [[nodiscard]] amrex::Real typicalCellVolume ( int a_lev, const amrex::MultiFab& a_nodal_z_coords ) const;

        [[nodiscard]] amrex::Vector<DropCellCounts> gatherCellCountsHost () const
        {
            amrex::Vector<DropCellCounts> cell_counts_host(m_initial_populations.size());
            for (size_t i = 0; i < m_initial_populations.size(); i++) {
                cell_counts_host[i] = m_initial_populations[i]->countsPerCell();
            }
            return cell_counts_host;
        }

        [[nodiscard]] amrex::Gpu::DeviceVector<DropCellCounts> uploadCellCounts () const
        {
            const auto cell_counts_host = gatherCellCountsHost();
            amrex::Gpu::DeviceVector<DropCellCounts> cell_counts_device(cell_counts_host.size());
            amrex::Gpu::copy(amrex::Gpu::hostToDevice, cell_counts_host.begin(), cell_counts_host.end(), cell_counts_device.begin());
            return cell_counts_device;
        }

        virtual void SuperDropletCountDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int a_comp=0 ) const;
        virtual void dropletConcentration ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int a_comp=0 ) const;
        virtual void particleMassDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, const int& a_lev, const int& a_comp=0 ) const override;
        virtual void massTransport ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int, const int a_comp=0 ) const;

        virtual void speciesPartialDensity ( amrex::MultiFab&,
                                          const amrex::MultiFab& a_nodal_z_coords,
                                          int a_lev,
                                          int,
                                          const int a_comp = 0) const;

        virtual void radiusBandDensity ( amrex::MultiFab&,
                                        const amrex::MultiFab& a_nodal_z_coords,
                                        int a_lev,
                                        amrex::Real,
                                        amrex::Real,
                                        const int a_comp = 0) const;

        virtual void iceClassDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords,
                                          int a_lev, IceClass, amrex::Real,
                                          const int a_comp = 0) const;

        virtual void pristineIceDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords,
                                  int a_lev, amrex::Real, const int a_comp = 0) const;

        virtual void aggregateIceDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords,
                                   int a_lev, amrex::Real, const int a_comp = 0) const;

        virtual void heavilyRimedIceDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords,
                                      int a_lev, amrex::Real, const int a_comp = 0) const;

        virtual void combinedIceDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords,
                                       int a_lev, const int a_comp = 0) const;

        virtual void speciesPartialFlux ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int, const int, const int a_comp=0 ) const;

        virtual void aerosolPartialDensity ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int, const int a_comp=0 ) const;
        virtual void aerosolPartialFlux ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int, const int, const int a_comp=0 ) const;

        virtual void meanRadius ( amrex::MultiFab&, const amrex::MultiFab& a_nodal_z_coords, int a_lev, const int a_comp=0 ) const;

        virtual void applyEdgeRules ( int, const amrex::Vector<UniqueFabPtr>&, const FaceBoundaryArr&, const bool );

        void SplitParticlesAtFinerLevel ( int a_highest_lev ) override;

        void AdjustParticlesAtLevelBoundary () override;

        void MergeParticlesAtCoarserLevel ( int a_lev,
                                            const amrex::BoxArray& a_previous_fine_grids,
                                            const amrex::IntVect& a_ref_ratio ) override;

        bool splitMergeOnRegrid () const { return m_split_merge_on_regrid; }

        DropNormalScheme wallNormalScheme () const { return m_wall_normal_scheme; }

        DropTangentialScheme wallTangentialScheme () const { return m_wall_tangential_scheme; }

        DropTimeStepper advectionScheme () const { return m_advection_scheme; }

    protected:

        DropMergeKernelKind m_collision_kernel;
        amrex::Real m_ice_aggregation_efficiency;
        bool m_brownian_collision_enabled;
        CloudDropRelativeVelocityType m_relative_velocity_mode;

        CloudDropTerminalVelocityType m_terminal_velocity_water;
        CloudDropTerminalVelocityType m_terminal_velocity_ice;

        int m_num_cloud_drops_per_cell;
        bool m_scale_with_density;
        bool m_nucleation_enabled;
        bool m_use_imposed_velocity;
        amrex::Real m_imposed_vertical_velocity = 0.0;
        DropNormalScheme m_wall_normal_scheme = DropNormalScheme::linear;
        DropTangentialScheme m_wall_tangential_scheme = DropTangentialScheme::ext_dir;
        DropTimeStepper m_advection_scheme = DropTimeStepper::explicit_euler;
        bool m_split_merge_on_regrid = false;
        bool m_nonuniform_dz = false;

        int m_num_kinds;
        std::vector<std::unique_ptr<SubstanceMaterial>> m_species_material;
        int m_num_aerosol_kinds;
        std::vector<std::unique_ptr<SubstanceMaterial>> m_aerosol_material;

        amrex::Real m_newton_relative_tolerance;
        amrex::Real m_newton_absolute_tolerance;
        amrex::Real m_newton_step_tolerance;
        int m_newton_max_iterations;

        struct LogFileCloser {
            void operator() (FILE* a_file) const { fclose(a_file); }
        };

        bool m_report_unconverged;
        std::unique_ptr<FILE, LogFileCloser> m_mass_change_output_file;
        std::string m_mass_change_output_path;

        amrex::Real m_mass_change_courant_limit;
        DropMassStepScheme m_mass_change_integrator;
        long m_num_nonconverged_drops;

        bool m_ventilation_enabled;
        amrex::Real m_ventilation_alpha1;
        amrex::Real m_ventilation_beta1;
        amrex::Real m_ventilation_alpha2;
        amrex::Real m_ventilation_beta2;
        amrex::Real m_ventilation_cap;

        amrex::IntVect m_coalescence_block_extent;

        int m_distribution_bin_count;

        amrex::MultiFab m_inactive_output_field;


        amrex::Real m_last_coalescence_time;

        int m_num_populations = 1;
        std::vector< std::unique_ptr<DropInitialization> > m_initial_populations;

        int m_num_injection_sources = 0;
        std::vector< std::unique_ptr<DropInjection> > m_injection_sources;

        amrex::Real m_smoothing_width_base;

        bool m_random_cell_placement;

        std::mt19937 m_random_engine;

        int m_water_slot = -1;

        int m_ice_slot = -1;

        amrex::Real m_deactivation_threshold;

        bool m_keep_inactive_drops;

        amrex::Gpu::DeviceVector<amrex::ParticleReal> m_species_density;
        amrex::Gpu::DeviceVector<int> m_species_solubility;
        amrex::Gpu::DeviceVector<amrex::ParticleReal> m_species_ionization;
        amrex::Gpu::DeviceVector<amrex::ParticleReal> m_species_mol_weight;
        amrex::Gpu::DeviceVector<int> m_species_is_INP;

        amrex::Gpu::DeviceVector<amrex::ParticleReal> m_aerosol_density;
        amrex::Gpu::DeviceVector<int> m_aerosol_solubility;
        amrex::Gpu::DeviceVector<amrex::ParticleReal> m_aerosol_ionization;
        amrex::Gpu::DeviceVector<amrex::ParticleReal> m_aerosol_mol_weight;
        amrex::Gpu::DeviceVector<int> m_aerosol_is_INP;

        bool m_device_props_ready = false;

        amrex::Real m_replenish_xmin;
        amrex::Real m_replenish_xmax;
        amrex::Real m_replenish_ymin;
        amrex::Real m_replenish_ymax;
        amrex::Real m_replenish_zmin;
        amrex::Real m_replenish_zmax;

        void setupDeviceProperties ();

        DropletProcess::ProcessSetup assembleProcessContext (int a_lev) const
        {
            DropletProcess::ProcessSetup ctx;
            const amrex::Geometry& geom = m_gdb->Geom(a_lev);
            ctx.plo = geom.ProbLoArray();
            ctx.phi = geom.ProbHiArray();
            ctx.dxi = geom.InvCellSizeArray();
            ctx.dx = geom.CellSizeArray();
            ctx.domain = geom.Domain();
            for (int d = 0; d < AMREX_SPACEDIM; d++) {
                ctx.is_periodic[d] = geom.isPeriodic(d) ? 1 : 0;
            }
            const auto cell_size = geom.CellSize();
            ctx.cell_volume = AMREX_D_TERM(cell_size[0], *cell_size[1], *cell_size[2]);
            ctx.n_species = m_num_kinds;
            ctx.num_aerosol_kinds = m_num_aerosol_kinds;
            ctx.water_idx = m_water_slot;
            ctx.ice_idx = m_ice_slot;
            ctx.liquid_rho_val = m_species_material[m_water_slot]->m_mass_density;
            if (m_ice_slot >= 0) {
                ctx.ice_sp_density = m_species_material[m_ice_slot]->m_mass_density;
            }
            return ctx;
        }

        template<typename ParticleFieldContainer, typename ParticleRecordContainer>
        void bindParticlePointers (
            ParticleFieldContainer& soa,
            ParticleRecordContainer& aos,
            DropletProcess::ParticleFieldPtrs& ptrs) const
        {
            using namespace CloudDropPCDefn;

            constexpr int int_slot_offset = DropIntFields::ncomps;
            constexpr int real_slot_offset = DropRealFields::ncomps;

            ptrs.num_particles = aos.numParticles();
            ptrs.particle_mass_ptr = soa.GetRealData(DropRealFields::mass).data();
            ptrs.radius_field_ptr = soa.GetRealData(real_slot_offset + DropRealSoA_RT::radius).data();
            ptrs.live_tag_ptr = soa.GetIntData(int_slot_offset + DropIntSoA_RT::active).data();
            ptrs.vel_comp_ptrs[0] = soa.GetRealData(DropRealFields::vx).data();
            ptrs.vel_comp_ptrs[1] = soa.GetRealData(DropRealFields::vy).data();
            ptrs.vel_comp_ptrs[2] = soa.GetRealData(DropRealFields::vz).data();
            ptrs.fall_speed_ptr = soa.GetRealData(real_slot_offset + DropRealSoA_RT::fall_speed_model).data();
            ptrs.weight_ptr = soa.GetRealData(real_slot_offset + DropRealSoA_RT::droplet_weight).data();
            ptrs.freezing_temp_ptr = soa.GetRealData(full_ice_freeze_temp_idx(m_num_aerosol_kinds, m_num_kinds)).data();
            ptrs.a_ptr = soa.GetRealData(full_ice_a_axis_idx(m_num_aerosol_kinds, m_num_kinds)).data();
            ptrs.c_ptr = soa.GetRealData(full_ice_c_axis_idx(m_num_aerosol_kinds, m_num_kinds)).data();
            ptrs.rime_mass_ptr = soa.GetRealData(full_ice_rime_mass_idx(m_num_aerosol_kinds, m_num_kinds)).data();
            ptrs.monomer_count_ptr = soa.GetRealData(full_ice_monomer_count_idx(m_num_aerosol_kinds, m_num_kinds)).data();
            bindMassPointers(soa, ptrs.species_mass_ptrs, ptrs.aerosol_mass_ptrs);
            if (!m_device_props_ready) {
                const_cast<CloudDropPC*>(this)->setupDeviceProperties();
            }
            ptrs.species_density_arr = m_species_density.data();
            ptrs.species_solubility_arr = m_species_solubility.data();
            ptrs.species_ion_arr = m_species_ionization.data();
            ptrs.species_mw_arr = m_species_mol_weight.data();
            ptrs.species_ice_nuc_arr = m_species_is_INP.data();
            ptrs.aerosol_density_arr = m_aerosol_density.data();
            ptrs.aerosol_solubility_arr = m_aerosol_solubility.data();
            ptrs.aerosol_ion_arr = m_aerosol_ionization.data();
            ptrs.aerosol_mw_arr = m_aerosol_mol_weight.data();
            ptrs.aero_ice_nuc_arr = m_aerosol_is_INP.data();
        }

        template<typename PerTileCallable>
        void visitParticleTileBody (
            ParIterType& pti, int a_lev,
            const DropletProcess::ProcessSetup& ctx,
            PerTileCallable&& func)
        {
            int grid = pti.index();
            auto& ptile = ParticlesAt(a_lev, pti);
            auto& aos = ptile.GetArrayOfStructs();
            auto& soa = ptile.GetStructOfArrays();
            if (aos.numParticles() == 0) { return; }
            auto* p_pbox = aos().data();
            DropletProcess::ParticleFieldPtrs ptrs;
            bindParticlePointers(soa, aos, ptrs);
            func(pti, grid, p_pbox, ptrs, ctx);
        }

        template<typename PerTileCallable>
        AMREX_FORCE_INLINE
        void visitParticleTiles (
            int a_lev,
            const DropletProcess::ProcessSetup& ctx,
            PerTileCallable&& func)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti) {
                visitParticleTileBody(pti, a_lev, ctx, std::forward<PerTileCallable>(func));
            }
        }

        template<typename PerTileCallable>
        AMREX_FORCE_INLINE
        void visitParticleTilesSerial (int a_lev, const DropletProcess::ProcessSetup& ctx, PerTileCallable&& func)
        {
            for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti) {
                visitParticleTileBody(pti, a_lev, ctx, std::forward<PerTileCallable>(func));
            }
        }

        template<typename PerTileCallable>
        void visitParticleTiles (int a_lev, PerTileCallable&& func)
        {
#ifdef AMREX_USE_OMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for (ParIterType pti(*this, a_lev); pti.isValid(); ++pti) {
                int grid = pti.index();
                auto& ptile = ParticlesAt(a_lev, pti);
                auto& aos = ptile.GetArrayOfStructs();
                auto& soa = ptile.GetStructOfArrays();
                const int num_particles = aos.numParticles();
                if (num_particles == 0) { continue; }
                auto* p_pbox = aos().data();
                DropletProcess::ParticleFieldPtrs ptrs;
                bindParticlePointers(soa, aos, ptrs);
                func(pti, grid, p_pbox, ptrs, num_particles);
            }
        }

        virtual void loadParams () override
        {
            amrex::Abort("CloudDropPC::loadParams(): Do not use this interface.");
        }

        virtual void loadParams (const double);

        void noopParticleInit (const UniqueFabPtr&) { }

    private:

        void define ( const std::vector<Substance::Name>&,
                      const std::vector<Substance::Name>&,
                      const amrex::BoxArray&,
                      const amrex::DistributionMapping&,
                      const double );

        void register_droplet_fields ();

};

#endif
