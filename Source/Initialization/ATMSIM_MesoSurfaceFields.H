#ifndef ATMSIM_MESO_SURFACE_FIELDS_H_
#define ATMSIM_MESO_SURFACE_FIELDS_H_


#include <array>
#include <iosfwd>
#include <limits>
#include <memory>
#include <string>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_Vector.H>

class MesoSurfaceFields
{
public:
    enum class Field : int {
        LAI = 0,
        VEG_FRACTION,
        TMN,
        ZNT,
        SHORTWAVE_REFL,
        BARE_REFLECT,
        EMISSIVITY,
        ICE_COVER,
        WATER_EQUIV,
        PACK_DEPTH,
        ObstacleHeights,
        SOIL_TEMP,
        SOIL_MOIST,
        ZS,
        DZS,
        FieldTotal
    };

    static constexpr int field_total = static_cast<int>(Field::FieldTotal);

    enum class Kind : int {
        Surface,
        SoilLayered,
        ColumnProfile
    };

    struct Descriptor {
        Field       id;
        const char* file_var_name;
        Kind        kind;
        const char* units;
        amrex::Real lo;
        amrex::Real hi;
    };

    [[nodiscard]] static const std::array<Descriptor, field_total>& catalog ();

    [[nodiscard]] static const Descriptor* find (const std::string& file_var_name);

    [[nodiscard]] static bool is_layered_field (const std::string& file_var_name)
    {
        const Descriptor* d = find(file_var_name);
        return d != nullptr && d->kind != Kind::Surface;
    }

    void resize (int nlevs);

    [[nodiscard]] int num_levels () const { return static_cast<int>(m_input_fields.size()); }

    [[nodiscard]] bool has_any_field (int lev) const;

    void clear (int lev);

    [[nodiscard]] const amrex::MultiFab* get (int lev, Field id) const
    {
        if (lev < 0 || lev >= num_levels()) { return nullptr; }
        return m_input_fields[lev][static_cast<int>(id)].get();
    }

    [[nodiscard]] bool has (int lev, Field id) const { return get(lev, id) != nullptr; }

    [[nodiscard]] const amrex::Vector<amrex::Real>& soil_total_depth (int lev) const
    {
        AMREX_ALWAYS_ASSERT(lev >= 0 && lev < num_levels());
        return m_layer_depth[lev];
    }

    [[nodiscard]] const amrex::Vector<amrex::Real>& layer_width (int lev) const
    {
        AMREX_ALWAYS_ASSERT(lev >= 0 && lev < num_levels());
        return m_layer_width[lev];
    }

    void store_layer_values (int lev, Field id, const amrex::FArrayBox& src);

    void fill (int lev, Field id,
               const amrex::BoxArray& ba2d,
               const amrex::DistributionMapping& dm,
               const amrex::IntVect& ng,
               int layer_count,
               const amrex::FArrayBox& src,
               const amrex::Box& native_box);

    void seal_level (int lev, const amrex::Periodicity& period);

    void regrid_level (int lev,
                 const amrex::BoxArray& new_boxes2d,
                 const amrex::DistributionMapping& new_dm,
                 const amrex::Periodicity& period,
                 const amrex::IntVect& ratio,
                 bool use_coarse_fill,
                 int verbose = 0);

    static constexpr const char* ckpt_header_file = "MESOSurfaceFieldsHeader";

    void dump_checkpoint (const std::string& ckpt_folder, int nlevels) const;

    bool restore_surface_fields (const std::string& ckpt_folder, int nlevels,
                          const amrex::Vector<amrex::BoxArray>& ba2d,
                          const amrex::Vector<amrex::DistributionMapping>& dm,
                          const amrex::IntVect& ng,
                          const amrex::Vector<amrex::Periodicity>& period,
                          const amrex::Vector<amrex::IntVect>& ratio);

    void write_header (std::ostream& os, int nlevels) const;
    struct LevelHeader {
        std::array<int, field_total> ncomp{};
        amrex::Vector<amrex::Real> soil_total_depth;
        amrex::Vector<amrex::Real> layer_width;
    };
    [[nodiscard]] static bool read_header_block (std::istream& is, amrex::Vector<LevelHeader>& out);

    static void periodic_ghost_fill (amrex::MultiFab& mf, const amrex::Periodicity& period);

private:
    struct FieldTally {
        amrex::Long n_filled     = 0;
        amrex::Long outside_count    = 0;
        amrex::Long n_nan_values = 0;
        amrex::Long n_unmatched  = 0;
        bool        read         = false;
        bool        conflict     = false;
        amrex::Real vmin =  std::numeric_limits<amrex::Real>::max();
        amrex::Real vmax = -std::numeric_limits<amrex::Real>::max();
    };

    void drop (int lev, Field id);

    [[nodiscard]] std::unique_ptr<amrex::MultiFab>
    remap_to_grids (int lev, Field id, const amrex::MultiFab* src,
              const amrex::BoxArray& ba2d, const amrex::DistributionMapping& dm,
              const amrex::IntVect& ng, const amrex::Periodicity& period,
              const amrex::IntVect& ratio) const;

    amrex::Vector<std::array<std::unique_ptr<amrex::MultiFab>, field_total>> m_input_fields;
    amrex::Vector<std::array<FieldTally, field_total>> m_field_tally;
    amrex::Vector<amrex::Vector<amrex::Real>> m_layer_depth;
    amrex::Vector<amrex::Vector<amrex::Real>> m_layer_width;
};

#endif
