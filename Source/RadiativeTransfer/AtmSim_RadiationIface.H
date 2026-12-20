#ifndef ATMSIM_RADIATION_IFACE_H
#define ATMSIM_RADIATION_IFACE_H

#include <memory>
#include <iostream>

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

inline bool
rad_boxes_cover_column (const amrex::BoxArray& ba, const amrex::Box& dom)
{
    for (int ib = 0; ib < ba.size(); ++ib) {
        if (ba[ib].smallEnd(2) != dom.smallEnd(2) || ba[ib].bigEnd(2) != dom.bigEnd(2)) {
            return false;
        }
    }
    return true;
}

inline bool
rad_boxes_at_sfc (const amrex::BoxArray& ba, const amrex::Box& dom)
{
    for (int ib = 0; ib < ba.size(); ++ib) {
        if (ba[ib].smallEnd(2) != dom.smallEnd(2)) {
            return false;
        }
    }
    return true;
}

struct CloudFieldRef
{
    const amrex::MultiFab* mf = nullptr;
    int cloud_frac_comp = -1;
    int cloud_water_comp = -1;
    int ice_idx_slot = -1;

    [[nodiscard]] bool active () const { return mf != nullptr; }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool merge_cloud_condensate (amrex::Real qv, amrex::Real& qc, amrex::Real& qi,
                          amrex::Real pbl_cloud_cover, amrex::Real bl_cloud_qc, amrex::Real bl_cloud_qi) noexcept
{
    if (pbl_cloud_cover <= amrex::Real(0.001)) { return false; }
    const amrex::Real sqv   = qv/(amrex::Real(1.) + qv);
    const amrex::Real mix_ratio_factor = amrex::Real(1.)/(amrex::Real(1.) - sqv);
    if (qc < amrex::Real(1.e-6)) { qc += amrex::max(bl_cloud_qc, amrex::Real(0.))*mix_ratio_factor; }
    if (qi < amrex::Real(1.e-8)) { qi += amrex::max(bl_cloud_qi, amrex::Real(0.))*mix_ratio_factor; }
    return true;
}

class IRadModel
{
public:
    virtual ~IRadModel () = default;

    virtual
    void
    Init (const amrex::Geometry& geom,
          const amrex::BoxArray& ba,
          amrex::MultiFab* state_working) = 0;

    virtual
    void
    Run (int& level,
         int& step,
         double& time,
         const double& dt,
         const amrex::BoxArray& ba,
         amrex::Geometry& geom,
         amrex::MultiFab* state_working,
         amrex::iMultiFab* land_flag,
         amrex::MultiFab*  temp_surf,
         const amrex::Vector<const amrex::MultiFab*>& land_input_ptrs,
         const amrex::Vector<amrex::MultiFab*>& land_output_ptrs,
         amrex::MultiFab* heat_rate_mf,
         amrex::MultiFab* rad_flux_mf,
         amrex::MultiFab* z_phys_mf,
         amrex::MultiFab* z_sfc_val,
         amrex::MultiFab* lat,
         amrex::MultiFab* lon,
         const bool refresh_forced,
         amrex::Real& solar_declination_angle,
         amrex::Real& frac_day) = 0;

    virtual void set_cloud_refs (const CloudFieldRef& cloud_fields) { m_cloud_ref = cloud_fields; }

    virtual bool rad_just_updated () const { return true; }

    virtual void set_cloud_frac_field (const amrex::MultiFab*  ) {}

    virtual
    void
    WriteHistory (const double& time) = 0;

    virtual
    amrex::Vector<std::string>
    get_land_input_varnames ()
    {
        amrex::Vector<std::string> empty = {" "};
        return empty;
    }

    virtual
    amrex::Vector<std::string>
    get_land_output_varnames ()
    {
        amrex::Vector<std::string> empty = {" "};
        return empty;
    }

    void
    openDataLog ()
    {
        amrex::ParmParse pp("sim.rad");
        if (pp.contains("datalog")) {
            pp.queryAdd("datalog", datalogname);

            setRecordDataInfo(datalogname);
        }
    }

    void
    setDiagnosticPeriod (const int nstep) {
        datalog_int = nstep;
    }

    bool
    hasLogOpen () { return (datalog != nullptr && datalog->good()); }

protected:
    std::unique_ptr<std::fstream> datalog = nullptr;
    std::string datalogname;

    int datalog_int = -1;

    CloudFieldRef m_cloud_ref;

    static constexpr int datalog_field_width          = 14;
    static constexpr int datalog_digits      = 9;
    static constexpr int datalog_time_digits = 13;

private:
    void
    setRecordDataInfo (const std::string& filename)
    {
        datalog = std::make_unique<std::fstream>();
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            datalog->open(filename.c_str(),std::ios::out|std::ios::app);
            if (!datalog->good()) {
                amrex::FileOpenFailed(filename);
            }
            datalogname = filename;
        }
        amrex::ParallelDescriptor::Barrier("ATMSIM::RadiativeTransfer::setRecordDataInfo");
    }
};

#endif
