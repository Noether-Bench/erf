#ifndef ATMSIM_NOMOISTMODEL_H
#define ATMSIM_NOMOISTMODEL_H

#include <AMReX_MultiFabUtil.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Geometry.H>
#include <AtmSim_StateData.H>
#include "ATMSIM_SurfaceRainfall.H"
#include "ATMSIM_SettlingFlux.H"

class NoMoistModel {

public:
    NoMoistModel () {}

    virtual ~NoMoistModel () = default;

    virtual
    void
    Define (SolverSettings&  ) { }

    virtual
    void Init (const amrex::MultiFab&  ,
               const amrex::BoxArray&  ,
               const amrex::Geometry&  ,
               const amrex::Real&  ,
               std::unique_ptr<amrex::MultiFab>&  ,
               std::unique_ptr<amrex::MultiFab>&  ) { }

    virtual
    void
    Advance (const amrex::Real&  ,
             const SolverSettings&  ) { }

    virtual
    void
    Refresh_Micro_Vars (amrex::MultiFab&  ) { }

    virtual
    void
    Refresh_Micro_Vars (amrex::MultiFab& state_working,
                       const amrex::MultiFab*  ) {
        Refresh_Micro_Vars(state_working);
    }

    virtual
    void
    Refresh_Cons_Fields (amrex::MultiFab&  ,
                       const amrex::MultiFab&  ) { }

    virtual
    void
    Import_State_to_Micro (const amrex::MultiFab&  ) { }

    virtual
    void
    Transfer_Micro_to_State (amrex::MultiFab&  ) { }

    virtual
    amrex::MultiFab*
    MoistVar_Ptr (const int&   ) { return nullptr; }

    virtual
    int
    MoistVar_Size () { return NoMoistModel::m_moist_field_count; }

    virtual
    int
    StateVar_Moist_Size () { return NoMoistModel::m_moist_state_count; }

    virtual
    int
    StateVar_Moist_NumConc_Size () { return NoMoistModel::m_moist_numconc_count; }

    virtual
    int
    StateVar_NonMoist_Size () { return NoMoistModel::m_nonmoist_state_count; }

    virtual
    void
    MoistVar_Restart_Vars ( const SolverSettings&, std::vector<int>& a_field_indices, std::vector<std::string>& a_names) const
    {
        a_field_indices.clear();
        a_names.clear();
    }

    virtual
    void
    ListPlotVarNames (amrex::Vector<std::string>& a_name_list) const
    {
        a_name_list.resize(0);
    }

    virtual
    void
    FillPlotVar (const std::string&  ,
                amrex::MultiFab&   ) const
    {
        amrex::Abort("NoMoistModel::FillPlotVar() should never be called.");
    }

    virtual
    void
    FillPlotVar (const std::string& a_name,
                amrex::MultiFab& a_mf,
                const int  ) const
    {
        FillPlotVar(a_name, a_mf);
    }

    virtual
    void
    SetActiveLevel (const int& lev)
    {
        AMREX_ALWAYS_ASSERT(lev >= 0);
        m_level = lev;
    }

    virtual
    void
    PrepareMoistLevel (const int, const amrex::MultiFab&) {}

    virtual
    int
    diagnosticsPeriod () const { return 0; }

    virtual
    void
    Set_min_spacing (const amrex::Real  ) { }

    virtual
    void
    Set_Cell_Mask (amrex::iMultiFab*  ) { }

    virtual
    SfcPrecipAccumFields
    Get_SurfPrecipTallyPtrs (const int&) const
    {
        return {};
    }

    virtual
    const SettlingFlux*
    Settling_Flux () const { return nullptr; }

    virtual
    void
    Set_Settling_Inflow (const amrex::MultiFab* inflow) { m_sedimentation_inflow = inflow; }

    virtual
    void
    Set_BoundaryZoneWidth (const int  ) { }

protected:
    const amrex::MultiFab* m_sedimentation_inflow = nullptr;

    void
    set_anelastic_p0_mode (const SolverSettings& sc)
    {
        if (sc.compressibility_mode.empty()) {
            m_anelastic_pressure_mode = false;
        } else {
            AMREX_ALWAYS_ASSERT(
                m_level < static_cast<int>(sc.compressibility_mode.size()));
            m_anelastic_pressure_mode = (sc.compressibility_mode[m_level] != CompressionMode::DensityEvolving);
        }
    }

    void
    check_base_state_present (const amrex::MultiFab* background_state) const
    {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !m_anelastic_pressure_mode || background_state != nullptr,
            "BaseDensityWeighted microphysics requires the hydrostatic base state at copy-in");
    }

    int m_level{0};
    bool m_anelastic_pressure_mode{false};

private:
    int m_moist_field_count = 0;
    int m_moist_state_count = 0;
    int m_moist_numconc_count = 0;
    int m_nonmoist_state_count = 0;
};

#endif
