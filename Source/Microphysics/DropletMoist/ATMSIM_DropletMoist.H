#ifndef DROPLETMOIST_H
#define DROPLETMOIST_H


#include <fstream>
#include <limits>
#include <string>
#include <AMReX_Enum.H>
#include <AMReX_Geometry.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_MultiFabUtil.H>
#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_NoMoistParticles.H"
#include "ATMSIM_CloudDropPC.H"

namespace MicVar_Droplet {
    enum {
        rho = 0,
        pottemp,
        temperature,
        pressure,
        q_t,
        q_v,
        q_c,
        q_i,
        q_r,
        q_s,
        q_g,
        cloud_rate,
        water_sat,
        ice_sat,
        rain_precip_sum,
        graupel_precip_sum,
        snow_precip_sum,
        total_precip_sum,
        VarCount
    };
}

namespace MicVar_Droplet_Species {
    enum {
        q_t = 0,
        q_v,
        q_c,
        sr,
        accum,
        VarCount
    };
}

namespace MicVar_Droplet_Aerosols {
    enum {
        accum = 0,
        VarCount
    };
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real droplet_theta_per_temperature (amrex::Real pottemp, amrex::Real temperature,
                                      amrex::Real pressure, amrex::Real rdOverCp,
                                      bool anelastic_ref) noexcept
{
    return anelastic_ref ? getThetaFromTempPressure(amrex::Real(1), pressure, rdOverCp)
                    : pottemp / temperature;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int s_total_slot (const int a_i,
                     const int a_kind   )
{
    AMREX_ALWAYS_ASSERT(a_i >= a_kind);
    return      MicVar_Droplet::VarCount
            +   (a_i-a_kind)*MicVar_Droplet_Species::VarCount
            +   MicVar_Droplet_Species::q_t;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int s_vapor_slot (const int a_i,
                     const int a_kind   )
{
    AMREX_ALWAYS_ASSERT(a_i >= a_kind);
    return      MicVar_Droplet::VarCount
            +   (a_i-a_kind)*MicVar_Droplet_Species::VarCount
            +   MicVar_Droplet_Species::q_v;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int s_cloud_slot (const int a_i,
                     const int a_kind   )
{
    AMREX_ALWAYS_ASSERT(a_i >= a_kind);
    return      MicVar_Droplet::VarCount
            +   (a_i-a_kind)*MicVar_Droplet_Species::VarCount
            +   MicVar_Droplet_Species::q_c;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int s_sat_slot (const int a_i,
                     const int a_kind   )
{
    AMREX_ALWAYS_ASSERT(a_i >= a_kind);
    return      MicVar_Droplet::VarCount
            +   (a_i-a_kind)*MicVar_Droplet_Species::VarCount
            +   MicVar_Droplet_Species::sr;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int s_accum_slot (const int a_i,
                     const int a_kind   )
{
    AMREX_ALWAYS_ASSERT(a_i >= a_kind);
    return      MicVar_Droplet::VarCount
            +   (a_i-a_kind)*MicVar_Droplet_Species::VarCount
            +   MicVar_Droplet_Species::accum;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static int aerosol_accum_slot (const int a_num_kinds,
                        const int a_i   )
{
    AMREX_ALWAYS_ASSERT(a_i >= 0);
    return      MicVar_Droplet::VarCount
            +   a_num_kinds * MicVar_Droplet_Species::VarCount
            +   a_i * MicVar_Droplet_Aerosols::VarCount
            +   MicVar_Droplet_Aerosols::accum;
}

AMREX_ENUM(DropletSimulationDim,
    column_z, slab_xz, slab_yz, volume_3d
);

class DropletMoist : public NoMoistParticles {

    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;
    using UniqueFabPtr = std::unique_ptr<amrex::MultiFab>;
    using FaceBoundaryArr = amrex::GpuArray<ATMSIM_BC, AMREX_SPACEDIM*2>;

    public:

        DropletMoist ()
        {
            m_moist_field_count = 12;
            m_moist_state_count = 6;
            m_nonmoist_state_count = -1;
            m_name = "super_droplets_moisture";
            m_water_slot = -1;
            m_ice_slot = -1;
            m_droplet_container = nullptr;
            m_num_kinds = 0;
            m_num_aerosol_kinds = 0;
            loadParams();
        }

        virtual ~DropletMoist () = default;

        virtual void Define (SolverSettings&) override;

        virtual void Init ( const amrex::MultiFab&,
                            const amrex::BoxArray&,
                            const amrex::Geometry&,
                            const amrex::Real&,
                            UniqueFabPtr&,
                            UniqueFabPtr& ) override;

        virtual void InitParticles ( const int, UniqueFabPtr& ) override;

        virtual void ReloadParticles ( amrex::ParGDBBase*, const std::string& ) override;

        virtual void FinishSetup (const int&,
                                 amrex::MultiFab&,
                                 const amrex::Vector<UniqueFabPtr>&) override;

        virtual void WriteStepOutputs (const int&,
                                  const amrex::Real&,
                                  const amrex::Vector<UniqueFabPtr>&,
                                  const int) override;

        void recordDsdProbes (int step, amrex::Real time, const amrex::Vector<UniqueFabPtr>& z_node_heights);

        void Advance ( const amrex::Real&, const SolverSettings& ) override
        {
            amrex::Abort("Do not use this advance() for Lagrangian microphysics.");
        }

        void SetActiveLevel (const int& a_lev) override
        {
            NoMoistModel::SetActiveLevel(a_lev);
            m_active_level = a_lev;
        }

        int diagnosticsPeriod () const override { return m_diagnostics_interval; }

        void AllocateMicFields (const int a_lev, const amrex::MultiFab& a_conserved);

        amrex::iMultiFab fineCoverMask (const int a_lev) const;

        void PrepareMoistLevel (const int a_lev, const amrex::MultiFab& a_conserved) override;

        void ClearLevel (const int a_lev) override;

        virtual void Advance (const amrex::Real& dt,
                              const int& iteration,
                              const amrex::Real& time,
                              amrex::Vector<amrex::Vector<amrex::MultiFab>>& state_levels,
                              const amrex::Vector<UniqueFabPtr>& mf_array,
                              const FaceBoundaryArr& boundary_data_arr) override;

        using NoMoistModel::Refresh_Micro_Vars;

        virtual void Refresh_Micro_Vars (amrex::MultiFab& a_conserved) override;

        void Refresh_Micro_Vars (amrex::MultiFab& a_conserved,
                               const amrex::MultiFab* background_state) override;

        virtual void Refresh_Cons_Fields (amrex::MultiFab& a_conserved,
                                        const amrex::MultiFab& a_nodal_z_coords) override;

        virtual void CoarsenMicroFields (const int finest_level) override;

        virtual void Import_State_to_Micro (const amrex::MultiFab& a_state_fab) override;

        void Import_State_to_Micro (const amrex::MultiFab& a_state_fab,
                                  const amrex::MultiFab* background_state);

        virtual void Transfer_Micro_to_State (amrex::MultiFab& a_state_fab) override;

        inline virtual amrex::MultiFab* MoistVar_Ptr (const int& a_field_indices) override
        {
            AMREX_ALWAYS_ASSERT( a_field_indices < m_moist_field_count );
            const int lev = m_active_level;
            if (lev < 0 || lev >= static_cast<int>(m_mic_fabs.size()) ||
                m_mic_slot_map[a_field_indices] < 0 || m_mic_slot_map[a_field_indices] >= static_cast<int>(m_mic_fabs[lev].size())) {
                return nullptr;
            }
            return m_mic_fabs[lev][m_mic_slot_map[a_field_indices]].get();
        }

        inline virtual int MoistVar_Size () override
        {
            return m_moist_field_count;
        }

        SfcPrecipAccumFields
        Get_SurfPrecipTallyPtrs (const int& a_lev) const override
        {
            SfcPrecipAccumFields sources;
            if (a_lev >= 0 && a_lev < static_cast<int>(m_mic_fabs.size()) && !m_mic_fabs[a_lev].empty()) {
                sources.rainfall_src = { m_mic_fabs[a_lev][MicVar_Droplet::rain_precip_sum].get(),
                                 amrex::Real(1.0) };
            }
            return sources;
        }

        void MoistVar_Restart_Vars (const SolverSettings& a_solver_config,
                                  std::vector<int>& a_field_indices,
                                  std::vector<std::string>& a_names) const override
        {
            const auto& mi = a_solver_config.humid_indices;
            a_field_indices   = {mi.rain_precip_sum, mi.snow_precip_sum, mi.total_precip_sum};
            a_names = {"RainAccum", "SnowAccum", "PrecipAccum"};
        }

        inline virtual int StateVar_Moist_Size () override
        {
            return m_moist_state_count;
        }

        inline virtual int StateVar_Moist_NumConc_Size () override
        {
            return m_moist_numconc_count;
        }

        inline virtual int StateVar_NonMoist_Size () override
        {
            AMREX_ALWAYS_ASSERT(m_nonmoist_state_count >= 0);
            return m_nonmoist_state_count;
        }

        bool Field_Is_Diagnostic (int q) const override
        {
            return q >= m_moist_state_count && (q - m_moist_state_count) % 2 == 1;
        }

        void Refresh_Diagnostic_Fields (amrex::MultiFab&, const amrex::MultiFab&) override;

        inline virtual ATMSIMPC* getParticleStore () override
        {
            return m_droplet_container;
        }

        inline virtual const std::string& getName () const override
        {
            return m_name;
        }

        virtual void fillCloudRainWater (const amrex::MultiFab& a_nodal_z_coords);

        virtual void fillFrozenWater (const amrex::MultiFab& a_nodal_z_coords);

        virtual void fillCloudSpecies (const amrex::MultiFab& a_nodal_z_coords)
        {
            for (int is = m_kind_start; is < m_num_kinds; is++) { fillCloudSpecies(is, a_nodal_z_coords); }
        }

        virtual void fillCloudSpecies (const int a_i, const amrex::MultiFab& a_nodal_z_coords);

        virtual void computeCloudMix (const int a_i, const amrex::MultiFab& a_nodal_z_coords)
        {
            if      (a_i == m_water_slot) { fillCloudRainWater(a_nodal_z_coords); }
            else if (a_i == m_ice_slot) { fillFrozenWater(a_nodal_z_coords); }
            else                     { fillCloudSpecies(a_i, a_nodal_z_coords); }
        }

        virtual void fillTotalWater ();

        virtual void fillTotalSpecies ()
        {
            for (int is = m_kind_start; is < m_num_kinds; is++) { fillTotalSpecies(is); }
        }

        virtual void fillTotalSpecies (const  int a_i);

        virtual void accumulateRainfall (const amrex::MultiFab& a_nodal_z_coords);

        virtual void accumulateSnowfall (const amrex::MultiFab& a_nodal_z_coords);

        virtual void accumulateSpecies (const amrex::MultiFab& a_nodal_z_coords);

        virtual void accrueAerosolMass (const amrex::MultiFab& a_nodal_z_coords);

        void toMixingRatio ( amrex::MultiFab&, const int a_comp = 0 );
        void scaleByDensity ( amrex::MultiFab&, const int a_comp = 0 );

        virtual void phaseTransfer (  const amrex::Real& a_step_size,
                                    const amrex::Vector<UniqueFabPtr>& a_z,
                                    const int a_lev);

        virtual void phaseTransfer_condense_water (const amrex::Real&, const amrex::Vector<UniqueFabPtr>&, const int,
                                       const amrex::iMultiFab&);

        virtual void phaseTransfer_condense_species (const int, const amrex::Real&, const amrex::Vector<UniqueFabPtr>&, const int,
                                       const amrex::iMultiFab&);

        virtual void phaseTransfer_fusion_water (const amrex::Real&, const amrex::Vector<UniqueFabPtr>&, const int,
                                       const amrex::iMultiFab&);

        virtual void phaseTransfer_deposit_ice (const amrex::Real&, const amrex::Vector<UniqueFabPtr>&, const int,
                                       const amrex::iMultiFab&);

        virtual void ListPlotVarNames (amrex::Vector<std::string>& a_names) const override
        {
            for (int v = m_kind_start; v < m_num_kinds; v++) {
                a_names.push_back("qv_"+amrex::getEnumNameString(m_kinds[v]));
                a_names.push_back("qc_"+amrex::getEnumNameString(m_kinds[v]));
                a_names.push_back("qt_"+amrex::getEnumNameString(m_kinds[v]));
                a_names.push_back("sat_ratio_"+amrex::getEnumNameString(m_kinds[v]));
                a_names.push_back("accum_"+amrex::getEnumNameString(m_kinds[v]));
            }
            for (int v = 0; v < m_num_aerosol_kinds; v++) {
                a_names.push_back("accum_"+amrex::getEnumNameString(m_aerosol_kinds[v]));
            }
        }

        virtual void FillPlotVar (const std::string&  ,
                                 amrex::MultiFab&  ) const override
        {
            amrex::Abort("DropletMoist::FillPlotVar() requires a level argument");
        }

        virtual void FillPlotVar (const std::string& a_name,
                                 amrex::MultiFab& a_mf,
                                 const int a_lev) const override
        {
            a_mf.setVal(0.0);
            AMREX_ASSERT(a_mf.nComp() >= 1);

            const int lev = a_lev;
            if (lev < 0 || lev >= static_cast<int>(m_mic_fabs.size()) ||
                m_mic_fabs[lev].empty()) {
                return;
            }

            const auto& level_fabs = m_mic_fabs[lev];

            auto copy_named_field = [&](const std::string& prefix, int idx) -> bool {
                if (a_name == prefix) {
                    if (idx >= 0 && idx < static_cast<int>(level_fabs.size()) && level_fabs[idx] &&
                        level_fabs[idx]->boxArray() == a_mf.boxArray() &&
                        level_fabs[idx]->DistributionMap() == a_mf.DistributionMap()) {
                        amrex::MultiFab::Copy(a_mf, *level_fabs[idx],
                                              0, 0, 1, amrex::IntVect::TheZeroVector());
                    }
                    return true;
                }
                return false;
            };

            for (int v = m_kind_start; v < m_num_kinds; v++) {
                std::string kind_name = amrex::getEnumNameString(m_kinds[v]);
                if (copy_named_field("qv_" + kind_name, s_vapor_slot(v, m_kind_start)) ||
                    copy_named_field("qc_" + kind_name, s_cloud_slot(v, m_kind_start)) ||
                    copy_named_field("qt_" + kind_name, s_total_slot(v, m_kind_start)) ||
                    copy_named_field("sat_ratio_" + kind_name, s_sat_slot(v, m_kind_start)) ||
                    copy_named_field("accum_" + kind_name, s_accum_slot(v, m_kind_start))) {
                    return;
                }
            }

            for (int v = 0; v < m_num_aerosol_kinds; v++) {
                std::string aerosol_name = amrex::getEnumNameString(m_aerosol_kinds[v]);
                if (copy_named_field("accum_" + aerosol_name, aerosol_accum_slot(m_num_nonmoist_kinds, v))) { return; }
            }

            amrex::Abort("DropletMoist::FillPlotVar() called with invalid name");
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        int q_vapor_slot (const int a_i,
                      const int a_kind   )
        {
            AMREX_ALWAYS_ASSERT(a_i >= a_kind);
            return RhoMoist1_comp + m_moist_state_count + 2*(a_i-a_kind) + 0;
        }

        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        int q_cloud_slot (const int a_i,
                      const int a_kind   )
        {
            AMREX_ALWAYS_ASSERT(a_i >= a_kind);
            return RhoMoist1_comp + m_moist_state_count + 2*(a_i-a_kind) + 1;
        }

    protected:

        bool level_is_anelastic (int lev) const
        {
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                lev >= 0 && lev < static_cast<int>(m_compress_model.size()),
                "SDM thermodynamics requires a configured AMR level");
            return m_compress_model[lev] != CompressionMode::DensityEvolving;
        }

        bool m_flag_phase_shift;
        bool m_flag_particle_motion;
        bool m_flag_droplet_merge;

        amrex::Real m_heat_cap;
        amrex::Real m_rdOverCp;
        amrex::Vector<CompressionMode> m_compress_model;
        bool m_nonuniform_dz = false;
        amrex::Real m_rain_radius;
        amrex::Real m_rime_mass_ratio;

        bool m_init_relaxation;
        bool m_from_restart = false;
        amrex::Real m_init_relaxation_time;

        int m_diagnostics_interval;

        struct SizeHistProbe {
            std::string name;
            bool by_index = false;
            amrex::IntVect cell{0};
            amrex::GpuArray<amrex::Real,3> lo{}, hi{};
            amrex::Vector<double> edges;
            bool emit_mass_weighted = false;
            amrex::Gpu::DeviceVector<double> device_bin_edges, histogram;
            amrex::Vector<double> sums;
            std::ofstream output;
        };
        amrex::Vector<SizeHistProbe> m_size_hist_probes;
        int m_size_probe_interval = 1;
        void loadDsdProbeConfig ();

        std::string m_name;
        amrex::Geometry m_geom;
        int m_moist_field_count;
        int m_moist_state_count;

        int m_moist_numconc_count = 0;

        int m_nonmoist_state_count;

        amrex::Real m_time_step;
        amrex::Vector<int> m_mic_slot_map;

        amrex::Vector<amrex::Vector<SharedFabHandle>> m_mic_fabs;

        mutable int m_active_level = 0;

        std::vector<Substance::Name> m_kinds;
        int m_num_kinds;

        std::vector<Substance::Name> m_aerosol_kinds;
        int m_num_aerosol_kinds;

        int m_num_substeps_phase_shift;

        bool m_no_feedback;

        DropletSimulationDim m_sim_dim;

        bool m_reuse_particles;

        int m_water_slot;

        int m_ice_slot;

        int m_kind_start;

        int m_num_nonmoist_kinds;

        bool m_with_cold_phase;

        CloudDropPC* m_droplet_container;

        virtual void loadParams ();

    private:

        int bottomK (const int a_lev) const;

        amrex::IntVect refRatioUnder (const int a_lev) const;

        std::vector<int> bottomMassAccumIdx () const;
};

#endif
