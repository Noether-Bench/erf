#ifndef ATMSIM_EBAL_TYPE_MAPS_H_
#define ATMSIM_EBAL_TYPE_MAPS_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_INT.H>
#include <AMReX_REAL.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

#include <array>

#include "AtmSim_LsmSoilTable.H"
#include "AtmSim_LsmVegetationTable.H"


struct EBALSoilColumnParams
{
    amrex::Real wilt_mois_ref = 0;
    amrex::Real fc = 0;
    amrex::Real max_soil_water = 0;
    amrex::Real bb = 0;
    amrex::Real sat_matric_pot = 0;
    amrex::Real quartz_frac = 0;
    amrex::Real storage_at_sat = 0;
    int usable = 0;
};

struct EBALVegetationColumnParams
{
    amrex::Real stoma_res_min = 0;
    amrex::Real stoma_res_max = 0;
    amrex::Real rgl = 0;
    amrex::Real opt_temp = 0;
    amrex::Real hs = 0;
    amrex::Real z0 = 0;
    int valid = 0;
    int canopy_present = 0;
};

struct EBALTypeTables
{
    static constexpr int soil_row_count = land_soil_category_count + 1;
    static constexpr int veg_row_count = land_veg_category_count + 1;
    EBALSoilColumnParams soil[soil_row_count];
    EBALVegetationColumnParams veg[veg_row_count];

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    const EBALSoilColumnParams& soil_row_for (int c) const noexcept
    {
        return (c >= 1 && c < soil_row_count) ? soil[c] : soil[0];
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    const EBALVegetationColumnParams& veg_row_for (int c) const noexcept
    {
        return (c >= 1 && c < veg_row_count) ? veg[c] : veg[0];
    }
};

[[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real ebal_column_roughness (const EBALVegetationColumnParams& v, amrex::Real vegetated_area_fraction,
                                  amrex::Real soil_roughness_length) noexcept
{
    if (!v.valid) { return amrex::Real(0.0); }
    if (v.canopy_present) { return vegetated_area_fraction * v.z0 + (amrex::Real(1.0) - vegetated_area_fraction) * soil_roughness_length; }
    return (v.z0 > amrex::Real(0.0)) ? v.z0 : soil_roughness_length;
}

[[nodiscard]] EBALTypeTables make_ebal_type_tables ();

class EBALTypeTablesOnDevice
{
public:
    EBALTypeTablesOnDevice ();
    [[nodiscard]] const EBALTypeTables* data () const noexcept { return m_table_records.data(); }
private:
    amrex::Gpu::DeviceVector<EBALTypeTables> m_table_records;
};

struct EBALTypeMaps
{
    const amrex::iMultiFab* soil = nullptr;
    const amrex::iMultiFab* veg_type_map = nullptr;
    const amrex::iMultiFab* land_flag_map = nullptr;
};

struct EBALTypeCounts
{
    std::array<amrex::Long, EBALTypeTables::soil_row_count> soil{};
    std::array<amrex::Long, EBALTypeTables::veg_row_count> veg{};
};

[[nodiscard]] EBALTypeCounts ebal_type_counts (const amrex::iMultiFab* soil,
                                             const amrex::iMultiFab* veg_type_map,
                                             const amrex::iMultiFab& land_flag_map);

struct EBALAbovePorosity
{
    amrex::Long map_col_total = 0;
    amrex::Real peak_excess = 0;
};
[[nodiscard]] EBALAbovePorosity ebal_above_porosity (const amrex::MultiFab& q,
                                                   const amrex::iMultiFab& soil,
                                                   const amrex::iMultiFab* land_flag_map);

[[nodiscard]] amrex::MultiFab ebal_rough_map (const amrex::iMultiFab& veg_type_map,
                                                 const amrex::iMultiFab& land_flag_map,
                                                 amrex::Real vegetated_area_fraction);

#endif
