#ifndef DROPINIT_H_
#define DROPINIT_H_

#include <string>
#include <vector>
#include <random>

#include <AMReX_ParmParse.H>
#include <AMReX_Enum.H>
#include <AMReX_REAL.H>
#include <AMReX_RealBox.H>
#include <AMReX_Geometry.H>
#include <AMReX_Random.H>
#include <AMReX_GpuContainers.H>

#include <limits>
#include <cmath>
#include "AtmSim_NumConst.H"
#include "ATMSIM_SubstanceMaterial.H"

AMREX_ENUM(DropInitShape,
    uniform,
    risingblob,
    null
);

AMREX_ENUM(DropDistributionType,
    mass_fixed,
    mass_decay,
    radius_lognorm,
    radius_auto_range
);

namespace DropInitLimits
{
    const int max_species_count = 10;

    const int max_aerosol_count = 8;
}

AMREX_ENUM(DropMultiplicityType,
    constant, sampled
);

struct DropInputs
{
    DropInputs (const std::string& a_shared_prefix, const std::string& a_block)
        : m_shared_parms(a_shared_prefix), m_block(a_block),
          m_shared_prefix(a_shared_prefix), m_block_label(a_block) {}

    template <typename T>
    bool query (const std::string& a_param_name, T& a_val, const bool a_store_default = true)
    {
        bool create_from_params = m_block.query(a_param_name.c_str(), a_val);
        if (!create_from_params) { create_from_params = m_shared_parms.query(a_param_name.c_str(), a_val); }
        if (!create_from_params && a_store_default) { m_block.add(a_param_name.c_str(), a_val); }
        return create_from_params;
    }

    template <typename T>
    bool queryarr (const std::string& a_param_name, std::vector<T>& a_val)
    {
        bool create_from_params = m_block.queryarr(a_param_name.c_str(), a_val);
        if (!create_from_params) { create_from_params = m_shared_parms.queryarr(a_param_name.c_str(), a_val); }
        if (!create_from_params) { m_block.addarr(a_param_name.c_str(), a_val); }
        return create_from_params;
    }

    template <typename T>
    void record (const std::string& a_param_name, T& a_val) { m_block.add(a_param_name.c_str(), a_val); }

    template <typename T>
    bool queryarr (const std::string& a_param_name, std::vector<T>& a_val, const int a_num)
    {
        bool create_from_params = m_block.queryarr(a_param_name.c_str(), a_val, 0, a_num);
        if (!create_from_params) { create_from_params = m_shared_parms.queryarr(a_param_name.c_str(), a_val, 0, a_num); }
        if (!create_from_params) { m_block.addarr(a_param_name.c_str(), a_val); }
        return create_from_params;
    }

    amrex::ParmParse m_shared_parms;
    amrex::ParmParse m_block;
    std::string      m_shared_prefix;
    std::string      m_block_label;
};

struct DropDistributionParams {
    DropDistributionType dist_kind;
    amrex::Real mass_lo;
    amrex::Real mass_hi;
    amrex::Real mass_average;
    amrex::Real radius_lo;
    amrex::Real radius_hi;
    amrex::Real radius_average;
    amrex::Real radius_geo_stdev;
    amrex::Real density;
    amrex::Real count_density;
    amrex::Real cell_volume;
    amrex::Real cdf_lo;
    amrex::Real cdf_hi;
    amrex::Real sigma;
    amrex::Real log_mass_span;
    amrex::Real log_lo;
    amrex::Real delta;
    int is_sampled;
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real DROP_inverrfn_gpu (const amrex::Real x) {
    amrex::Real a = amrex::Real(0.147);
    amrex::Real eps = std::numeric_limits<amrex::Real>::epsilon();
    amrex::Real term = std::log(amrex::Real(1) - x * x + eps);
    amrex::Real p1 = amrex::Real(2) / (PI * a) + term / amrex::Real(2);
    amrex::Real p2 = term / a;
    amrex::Real sign = (x >= 0) ? amrex::Real(1) : amrex::Real(-1);
    return sign * std::sqrt(std::sqrt(p1 * p1 - p2) - p1);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real DROP_sample_mass_gpu (const DropDistributionParams& params,
                                const amrex::RandomEngine& engine,
                                amrex::Real& multiplicity_share)
{
    using amrex::Random;
    amrex::Real mass = 0.0;
    amrex::Real u = Random(engine);

    switch (params.dist_kind) {
        case DropDistributionType::mass_fixed:
            mass = params.mass_average;
            multiplicity_share = u;
            break;

        case DropDistributionType::mass_decay: {
            if (params.is_sampled) {
                amrex::Real log_draw = params.log_lo + u * params.log_mass_span;
                mass = std::exp(log_draw);
                multiplicity_share = (params.count_density * params.cell_volume) * (mass / params.delta)
                                  * std::exp(-(mass - params.mass_lo) / params.delta);
            } else {
                mass = -params.delta * std::log(u) + params.mass_lo;
                multiplicity_share = 0.0;
            }
            break;
        }

        case DropDistributionType::radius_lognorm:
        case DropDistributionType::radius_auto_range: {
            amrex::Real dry_radius;
            if (params.is_sampled) {
                amrex::Real log_draw = params.log_lo + u * params.log_mass_span;
                dry_radius = std::exp(log_draw);
                amrex::Real term = std::exp(-std::log(dry_radius/params.radius_average)*std::log(dry_radius/params.radius_average)
                                            /(amrex::Real(2)*params.sigma*params.sigma));
                multiplicity_share = (params.count_density * params.cell_volume) / (params.sigma * std::sqrt(amrex::Real(2)*PI)) * term;
            } else {
                amrex::Real u_clipped = params.cdf_lo + u * (params.cdf_hi - params.cdf_lo);
                amrex::Real z = DROP_inverrfn_gpu(amrex::Real(2) * u_clipped - amrex::Real(1)) * std::sqrt(amrex::Real(2));
                dry_radius = params.radius_average * std::exp(params.sigma * z);
                multiplicity_share = 0.0;
            }
            mass = sphere_volume_factor * dry_radius * dry_radius * dry_radius * params.density;
            break;
        }
    }
    return mass;
}

struct DropSampledWeight
{
    amrex::Real var = zero;
    amrex::Real cst = zero;
    int nvar = 0;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void add (const DropDistributionType a_type, const amrex::Real a_w, const amrex::Real a_particle_count) noexcept
    {
        if (a_type == DropDistributionType::mass_fixed) {
            cst += a_w;
        } else if (nvar == 0) {
            var = a_w;
            ++nvar;
        } else {
            var *= (a_particle_count != zero) ? a_w / a_particle_count : zero;
            ++nvar;
        }
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real value () const noexcept { return (nvar > 0) ? var : cst; }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool DROP_sampled_scale (const amrex::Real a_total, const amrex::Real a_num, amrex::Real& a_ratio_out) noexcept
{
    if (std::abs(a_total) > a_num / std::numeric_limits<amrex::Real>::max()) {
        a_ratio_out = a_num / a_total;
        return true;
    }
    return false;
}

struct DropCellCounts
{
    bool inject = false;
    amrex::Real drop_density = -1;
    int ppc = 1;
    amrex::Real physical_density = -1;
    double physical_total = 0;
    double physical_total_old = 0;
    amrex::Real frac_tolerance = 0;

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool usesDensity () const noexcept { return inject ? (drop_density > 0) : (drop_density >= 0); }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int dropCount (const amrex::Real a_vol_cell) const noexcept
    {
        if (!inject) {
            if (numParticles(a_vol_cell) <= 0) { return 0; }
            return usesDensity() ? static_cast<int>(std::ceil(drop_density*a_vol_cell)) : ppc;
        }
        const amrex::Real physical_count = numParticles(a_vol_cell);
        const int drop_count = usesDensity() ? amrex::max(static_cast<int>(std::round(drop_density*a_vol_cell)), 1)
                                         : amrex::max(ppc, 1);
        return static_cast<int>(amrex::min(amrex::Real(drop_count), physical_count));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real numParticles (const amrex::Real a_vol_cell) const noexcept
    {
        if (!inject) {
            return (physical_density >= 0) ? std::ceil(physical_density*a_vol_cell) : amrex::Real(1);
        }
        return static_cast<amrex::Real>(std::floor(physical_total     * double(a_vol_cell) + double(frac_tolerance))
                                      - std::floor(physical_total_old * double(a_vol_cell) + double(frac_tolerance)));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int cellDropCount (const amrex::Real a_vol_cell) const noexcept
    {
        return static_cast<int>(amrex::min(amrex::Real(dropCount(a_vol_cell)), numParticles(a_vol_cell)));
    }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real DROP_init_multiplicity (const DropCellCounts* a_count_list, const int a_num, const amrex::Real a_vol_cell) noexcept
{
    int drop_count = 0;
    amrex::Real physical_count = 0;
    for (int n = 0; n < a_num; n++) {
        drop_count  += a_count_list[n].cellDropCount(a_vol_cell);
        physical_count += a_count_list[n].numParticles(a_vol_cell);
    }
    return (drop_count > 0) ? physical_count / drop_count : amrex::Real(0);
}

class DropInitProperties
{
    public:

        virtual ~DropInitProperties () = default;

        using MaterialPtrVec = std::vector<std::unique_ptr<SubstanceMaterial>>;

        int m_par_per_cell = 1;
        bool m_par_from_inputs = false;

        DropInitShape m_type = DropInitShape::uniform;

        amrex::Real m_number_density = -1;
        amrex::Real m_multiplicity_ceiling = 1000000;
        amrex::Real m_ice_apparent_density = -1;

        std::vector<amrex::Real> m_mass_species_lo;
        std::vector<amrex::Real> m_mass_species_hi;
        std::vector<amrex::Real> m_mass_species_average;
        std::vector<amrex::Real> m_radius_species_lo;
        std::vector<amrex::Real> m_radius_species_hi;
        std::vector<amrex::Real> m_radius_species_average;
        std::vector<amrex::Real> m_radius_species_geo_stdev;
        std::vector<DropDistributionType> m_species_init_kind;

        std::vector<amrex::Real> m_mass_aerosol_lo;
        std::vector<amrex::Real> m_mass_aerosol_hi;
        std::vector<amrex::Real> m_mass_aerosol_average;
        std::vector<amrex::Real> m_radius_aerosol_lo;
        std::vector<amrex::Real> m_radius_aerosol_hi;
        std::vector<amrex::Real> m_radius_aerosol_average;
        std::vector<amrex::Real> m_radius_aerosol_geo_stdev;
        std::vector<DropDistributionType> m_aerosol_init_kind;

        int m_num_kinds = 0;
        int m_num_aerosol_kinds = 0;

        amrex::RealBox m_particle_region;
        amrex::Vector<amrex::Real> m_init_particle_lo;
        amrex::Vector<amrex::Real> m_init_particle_hi;

        DropMultiplicityType m_multiplicity_kind;

        virtual void applyDefaults ( const amrex::Geometry& a_geom,
                                   const MaterialPtrVec& a_species_props,
                                   const MaterialPtrVec& a_aerosol_material );

        virtual void loadParams ( DropInputs& a_in,
                                  const std::string& a_param_name,
                                  const amrex::Geometry& a_geom,
                                  const MaterialPtrVec& a_species_props,
                                  const MaterialPtrVec& a_aerosol_material );

        virtual void reportSettings ( const MaterialPtrVec& a_species_props,
                                       const MaterialPtrVec& a_aerosol_material ) const;

        void fillSizeDistribution ( amrex::Vector<amrex::Real>& a_drop_masses,
                              int a_drop_count,
                              amrex::Real a_fluid_density,
                              DropDistributionType a_init_kind,
                              amrex::Real a_mass_lo,
                              amrex::Real a_mass_hi,
                              amrex::Real a_mass_average,
                              amrex::Real a_radius_lower,
                              amrex::Real a_radius_upper,
                              amrex::Real a_radius_average,
                              amrex::Real a_radius_geo_stdev,
                              std::mt19937& a_mt_engine ) const;

        void fillSizeDistribution ( amrex::Vector<amrex::Real>& a_drop_masses,
                              amrex::Vector<amrex::Real>& a_multiplicity,
                              amrex::Real a_cell_vol,
                              int a_drop_count,
                              amrex::Real a_fluid_density,
                              DropDistributionType a_init_kind,
                              amrex::Real a_mass_lo,
                              amrex::Real a_mass_hi,
                              amrex::Real a_mass_average,
                              amrex::Real a_radius_lower,
                              amrex::Real a_radius_upper,
                              amrex::Real a_radius_average,
                              amrex::Real a_radius_geo_stdev,
                              std::mt19937& a_mt_engine ) const;

        void fillAerosolSamples ( amrex::Vector<amrex::Real>& a_drop_masses,
                                      const int a_field_indices,
                                      const int a_drop_count,
                                      const amrex::Real a_fluid_density,
                                      std::mt19937& a_mt_engine ) const
        {
            fillSizeDistribution( a_drop_masses,
                             a_drop_count,
                             a_fluid_density,
                             m_aerosol_init_kind[a_field_indices],
                             m_mass_aerosol_lo[a_field_indices],
                             m_mass_aerosol_hi[a_field_indices],
                             m_mass_aerosol_average[a_field_indices],
                             m_radius_aerosol_lo[a_field_indices],
                             m_radius_aerosol_hi[a_field_indices],
                             m_radius_aerosol_average[a_field_indices],
                             m_radius_aerosol_geo_stdev[a_field_indices],
                             a_mt_engine);
        }

        void fillAerosolSamples ( amrex::Vector<amrex::Real>& a_drop_masses,
                                      amrex::Vector<amrex::Real>& a_multiplicity,
                                      amrex::Real a_cell_vol,
                                      int a_field_indices,
                                      int a_drop_count,
                                      amrex::Real a_fluid_density,
                                      std::mt19937& a_mt_engine ) const
        {
            fillSizeDistribution( a_drop_masses,
                             a_multiplicity,
                             a_cell_vol,
                             a_drop_count,
                             a_fluid_density,
                             m_aerosol_init_kind[a_field_indices],
                             m_mass_aerosol_lo[a_field_indices],
                             m_mass_aerosol_hi[a_field_indices],
                             m_mass_aerosol_average[a_field_indices],
                             m_radius_aerosol_lo[a_field_indices],
                             m_radius_aerosol_hi[a_field_indices],
                             m_radius_aerosol_average[a_field_indices],
                             m_radius_aerosol_geo_stdev[a_field_indices],
                             a_mt_engine);
        }

        void fillSpeciesSamples ( amrex::Vector<amrex::Real>& a_drop_masses,
                                      const int a_field_indices,
                                      const int a_drop_count,
                                      const amrex::Real a_fluid_density,
                                      std::mt19937& a_mt_engine ) const
        {
            fillSizeDistribution( a_drop_masses,
                             a_drop_count,
                             a_fluid_density,
                             m_species_init_kind[a_field_indices],
                             m_mass_species_lo[a_field_indices],
                             m_mass_species_hi[a_field_indices],
                             m_mass_species_average[a_field_indices],
                             m_radius_species_lo[a_field_indices],
                             m_radius_species_hi[a_field_indices],
                             m_radius_species_average[a_field_indices],
                             m_radius_species_geo_stdev[a_field_indices],
                             a_mt_engine);
        }

        void fillSpeciesSamples ( amrex::Vector<amrex::Real>& a_drop_masses,
                                      amrex::Vector<amrex::Real>& a_multiplicity,
                                      amrex::Real a_cell_vol,
                                      int a_field_indices,
                                      int a_drop_count,
                                      amrex::Real a_fluid_density,
                                      std::mt19937& a_mt_engine ) const
        {
            fillSizeDistribution( a_drop_masses,
                             a_multiplicity,
                             a_cell_vol,
                             a_drop_count,
                             a_fluid_density,
                             m_species_init_kind[a_field_indices],
                             m_mass_species_lo[a_field_indices],
                             m_mass_species_hi[a_field_indices],
                             m_mass_species_average[a_field_indices],
                             m_radius_species_lo[a_field_indices],
                             m_radius_species_hi[a_field_indices],
                             m_radius_species_average[a_field_indices],
                             m_radius_species_geo_stdev[a_field_indices],
                             a_mt_engine);
        }

        [[nodiscard]] DropDistributionParams speciesParamsAt (
            int a_field_indices,
            amrex::Real a_fluid_density,
            amrex::Real a_zone_volume,
            bool a_sampled_multiplicity) const
        {
            return buildDistributionParams(
                m_species_init_kind[a_field_indices],
                m_mass_species_lo[a_field_indices],
                m_mass_species_hi[a_field_indices],
                m_mass_species_average[a_field_indices],
                m_radius_species_lo[a_field_indices],
                m_radius_species_hi[a_field_indices],
                m_radius_species_average[a_field_indices],
                m_radius_species_geo_stdev[a_field_indices],
                a_fluid_density,
                a_zone_volume,
                a_sampled_multiplicity);
        }

        [[nodiscard]] DropDistributionParams aerosolParamsAt (
            int a_field_indices,
            amrex::Real a_fluid_density,
            amrex::Real a_zone_volume,
            bool a_sampled_multiplicity) const
        {
            return buildDistributionParams(
                m_aerosol_init_kind[a_field_indices],
                m_mass_aerosol_lo[a_field_indices],
                m_mass_aerosol_hi[a_field_indices],
                m_mass_aerosol_average[a_field_indices],
                m_radius_aerosol_lo[a_field_indices],
                m_radius_aerosol_hi[a_field_indices],
                m_radius_aerosol_average[a_field_indices],
                m_radius_aerosol_geo_stdev[a_field_indices],
                a_fluid_density,
                a_zone_volume,
                a_sampled_multiplicity);
        }

        [[nodiscard]] DropDistributionParams buildDistributionParams (
            DropDistributionType a_init_kind,
            amrex::Real a_mass_lo,
            amrex::Real a_mass_hi,
            amrex::Real a_mass_average,
            amrex::Real a_radius_lower,
            amrex::Real a_radius_upper,
            amrex::Real a_radius_average,
            amrex::Real a_radius_geo_stdev,
            amrex::Real a_fluid_density,
            amrex::Real a_zone_volume,
            bool a_sampled_multiplicity) const;

        [[nodiscard]] inline bool isSampled () const
        {
            return (m_multiplicity_kind == DropMultiplicityType::sampled);
        }

        [[nodiscard]] inline amrex::Real volume () const
        {
            amrex::Real vol = zero;
            if (m_type == DropInitShape::uniform) {
                vol = m_particle_region.volume();
            } else if (m_type == DropInitShape::risingblob) {
                const auto& radius = m_particle_region.hi();
                vol = sphere_volume_factor*radius[0]*radius[1]*radius[2];
            }
            return vol;
        }

        virtual int dropsPerCell (const amrex::Real) const = 0;
        virtual amrex::Real physicalCountPerCell (const amrex::Real) const = 0;

        [[nodiscard]] virtual DropCellCounts countsPerCell () const = 0;

        [[nodiscard]] virtual bool isPerBox () const { return false; }
        [[nodiscard]] virtual int perBoxDropCount () const { return 0; }
        [[nodiscard]] virtual amrex::Real injectedMultiplicity () const { return zero; }
        [[nodiscard]] virtual unsigned int sampleSeed () const { return 0; }
};

class DropInjection : public DropInitProperties
{
    public:

        virtual ~DropInjection () = default;

        amrex::Real m_injection_rate = 0;
        amrex::Real m_drop_injection_rate = 0;

        amrex::Real m_drop_density = -1;

        amrex::Vector<amrex::Real> m_frame_drift = {zero,zero,zero};

        amrex::Real m_start_time = zero;

        amrex::Real m_stop_time = amrex::Real(1.0e17);

        amrex::Real m_number_accum = zero;
        amrex::Real m_zone_volume = -1;
        int m_step_drop_count = 0;
        amrex::Real m_step_multiplicity = zero;
        amrex::Real m_frac_tolerance = amrex::Real(1.0e-3);

        amrex::Real m_multiplicity_floor = 100;
        bool m_per_box = false;
        bool m_both_set = false;
        bool m_par_set = false;
        bool m_drop_set  = false;
        bool m_floor_set  = false;
        amrex::Real m_eff_drop_rate = -1;
        amrex::Real m_box_vol = -1;
        amrex::Real m_drop_accum = zero;
        unsigned int m_sample_counter = 0;
        unsigned int m_sample_seed = 0;
        std::string m_prefix;
        bool m_nonuniform_dz = false;
        amrex::Real m_time_step = zero;
        double m_number_total = 0;
        double m_number_total_old = 0;

        inline void advanceStep (const double a_step_size, const bool a_injecting)
        {
            using amrex::Real;

            if (m_per_box) {
                if (a_injecting) {
                    m_drop_accum      += m_eff_drop_rate * a_step_size * m_box_vol;
                    m_number_accum += m_injection_rate    * a_step_size * m_box_vol;
                }
                if (a_injecting && m_drop_accum >= one - m_frac_tolerance) {
                    const int N = std::max(static_cast<int>(std::floor(m_drop_accum + m_frac_tolerance)), 1);
                    m_step_multiplicity   = std::max(std::round(m_number_accum / N), one);
                    m_step_drop_count = N;
                    m_drop_accum      -= N;
                    m_number_accum -= N * m_step_multiplicity;
                    m_sample_seed   = m_sample_counter++;
                } else {
                    m_step_drop_count = 0;
                    m_step_multiplicity   = zero;
                }
            } else if (m_nonuniform_dz) {
                m_time_step = static_cast<Real>(a_step_size);
                m_number_total_old = m_number_total;
                if (a_injecting) { m_number_total += double(m_injection_rate) * a_step_size; }
            } else {

            Real drop_count;
            if (!(m_drop_injection_rate > 0)) {
                drop_count = std::max(Real(m_par_per_cell), one);
            } else {
                drop_count = std::max(Real(std::round(m_drop_injection_rate * a_step_size * m_zone_volume)), one);
            }

            const Real physical_step  = m_injection_rate * a_step_size * m_zone_volume;
            const Real multiplicity_step = physical_step / drop_count;

            if (!a_injecting) {
                m_step_drop_count = 0;
                m_step_multiplicity   = zero;
            } else if (!(multiplicity_step >= one)) {
                m_number_accum += m_injection_rate * a_step_size;
                const Real physical_count = m_number_accum * m_zone_volume;
                const Real mult    = physical_count / drop_count;
                if (mult >= one - m_frac_tolerance) {
                    m_step_multiplicity   = std::max(std::round(mult), one);
                    m_step_drop_count = static_cast<int>(drop_count);
                    m_number_accum -= (drop_count * m_step_multiplicity) / m_zone_volume;
                } else {
                    m_step_drop_count = 0;
                    m_step_multiplicity   = zero;
                }
            } else {
                m_step_drop_count = static_cast<int>(drop_count);
                m_step_multiplicity   = std::max(std::round(multiplicity_step), one);
                m_number_accum = zero;
            }

            }

            if (this->m_type == DropInitShape::uniform) {
                amrex::Vector<amrex::Real> lo = {zero, zero, zero};
                amrex::Vector<amrex::Real> hi = {zero, zero, zero};
                for (int dir = 0; dir < AMREX_SPACEDIM; dir++) {
                    lo[dir] = this->m_particle_region.lo(dir) + m_frame_drift[dir] * a_step_size;
                    hi[dir] = this->m_particle_region.hi(dir) + m_frame_drift[dir] * a_step_size;
                }
                this->m_particle_region.setLo(lo);
                this->m_particle_region.setHi(hi);
            } else if (m_type == DropInitShape::risingblob) {
                amrex::Vector<amrex::Real> center = {zero, zero, zero};
                for (int dir = 0; dir < AMREX_SPACEDIM; dir++) {
                    center[dir] = this->m_particle_region.lo(dir) + m_frame_drift[dir] * a_step_size;
                }
                this->m_particle_region.setLo(center);
            }
        }

        void loadParams ( DropInputs&,
                          const std::string&,
                          const amrex::Geometry&,
                          const MaterialPtrVec&,
                          const MaterialPtrVec& ) override
        {
            amrex::Abort("DropInjection::loadParams(): Do not use this interface");
        }

        void loadParams ( DropInputs& a_in,
                          const amrex::Geometry& a_geom,
                          const MaterialPtrVec& a_species_props,
                          const MaterialPtrVec& a_aerosol_material,
                          const double a_step_size );

        void reportSettings ( const MaterialPtrVec&, const MaterialPtrVec& ) const override;

        [[nodiscard]] inline int dropsPerCell (const amrex::Real  ) const override
        {
            return m_step_drop_count;
        }

        [[nodiscard]] inline amrex::Real physicalCountPerCell (const amrex::Real  ) const override
        {
            return amrex::Real(m_step_drop_count) * m_step_multiplicity;
        }

        [[nodiscard]] inline DropCellCounts countsPerCell () const override
        {
            DropCellCounts counts;
            counts.inject        = true;
            counts.drop_density    = m_drop_injection_rate * m_time_step;
            counts.ppc           = this->m_par_per_cell;
            counts.physical_total     = m_number_total;
            counts.physical_total_old = m_number_total_old;
            counts.frac_tolerance      = m_frac_tolerance;
            return counts;
        }

        [[nodiscard]] inline bool isPerBox () const override { return m_per_box; }
        [[nodiscard]] inline int perBoxDropCount () const override { return m_step_drop_count; }
        [[nodiscard]] inline amrex::Real injectedMultiplicity () const override { return m_step_multiplicity; }
        [[nodiscard]] inline unsigned int sampleSeed () const override { return m_sample_seed; }

};

class DropInitialization : public DropInitProperties
{
    public:

        virtual ~DropInitialization () = default;

        amrex::Real m_init_drop_density = -1;

        void loadParams ( DropInputs&,
                          const std::string&,
                          const amrex::Geometry&,
                          const MaterialPtrVec&,
                          const MaterialPtrVec& ) override
        {
            amrex::Abort("DropInjection::loadParams(): Do not use this interface");
        }

        void loadParams ( DropInputs& a_in,
                          const amrex::Geometry& a_geom,
                          const MaterialPtrVec& a_species_props,
                          const MaterialPtrVec& a_aerosol_material );

        void reportSettings ( const MaterialPtrVec&, const MaterialPtrVec& ) const override;

        [[nodiscard]] inline int dropsPerCell (const amrex::Real a_vol_cell) const override
        {
            return countsPerCell().dropCount(a_vol_cell);
        }

        [[nodiscard]] inline amrex::Real physicalCountPerCell (const amrex::Real a_vol_cell) const override
        {
            return countsPerCell().numParticles(a_vol_cell);
        }

        [[nodiscard]] inline DropCellCounts countsPerCell () const override
        {
            DropCellCounts counts;
            counts.drop_density  = m_init_drop_density;
            counts.ppc         = this->m_par_per_cell;
            counts.physical_density = this->m_number_density;
            return counts;
        }

};

#endif
