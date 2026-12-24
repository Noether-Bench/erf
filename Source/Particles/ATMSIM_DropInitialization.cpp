#include <algorithm>
#include <cmath>
#include "ATMSIM_DropInitialization.H"

using MaterialPtrVec = std::vector<std::unique_ptr<SubstanceMaterial>>;

void DropInitProperties::applyDefaults ( const amrex::Geometry& a_geom,
                                     const MaterialPtrVec& a_species_props,
                                     const MaterialPtrVec& a_aerosol_material )
{
    BL_PROFILE("DropInitProperties::applyDefaults");

    m_init_particle_lo.resize(AMREX_SPACEDIM);
    m_init_particle_hi.resize(AMREX_SPACEDIM);
    for (int i = 0; i < AMREX_SPACEDIM; i++) {
        m_init_particle_lo[i] = a_geom.ProbLo(i);
        m_init_particle_hi[i] = a_geom.ProbHi(i);
    }

    m_num_kinds = static_cast<int>(a_species_props.size());
    m_mass_species_lo.resize(m_num_kinds);
    m_mass_species_hi.resize(m_num_kinds);
    m_mass_species_average.resize(m_num_kinds);
    m_radius_species_lo.resize(m_num_kinds);
    m_radius_species_hi.resize(m_num_kinds);
    m_radius_species_average.resize(m_num_kinds);
    m_radius_species_geo_stdev.resize(m_num_kinds);
    m_species_init_kind.resize(m_num_kinds);

    for (int i = 0; i < m_num_kinds; i++) {
        m_species_init_kind[i] = DropDistributionType::mass_fixed;
        if (a_species_props[i]->m_is_aqueous) {
            m_mass_species_lo[i]   = amrex::Real(4.1887902e-42);
            m_mass_species_hi[i]   = amrex::Real(4.1887902e-42);
            m_mass_species_average[i]  = amrex::Real(4.1887902e-42);
            m_radius_species_lo[i] = amrex::Real(1.0e-15);
            m_radius_species_hi[i] = amrex::Real(1.0e-15);
            m_radius_species_average[i] = amrex::Real(1.0e-15);
        } else {
            m_mass_species_lo[i]   = zero;
            m_mass_species_hi[i]   = zero;
            m_mass_species_average[i]  = zero;
            m_radius_species_lo[i] = zero;
            m_radius_species_hi[i] = zero;
            m_radius_species_average[i] = zero;
        }
        m_radius_species_geo_stdev[i] = two;
    }

    m_num_aerosol_kinds = static_cast<int>(a_aerosol_material.size());
    m_mass_aerosol_lo.resize(m_num_aerosol_kinds);
    m_mass_aerosol_hi.resize(m_num_aerosol_kinds);
    m_mass_aerosol_average.resize(m_num_aerosol_kinds);
    m_radius_aerosol_lo.resize(m_num_aerosol_kinds);
    m_radius_aerosol_hi.resize(m_num_aerosol_kinds);
    m_radius_aerosol_average.resize(m_num_aerosol_kinds);
    m_radius_aerosol_geo_stdev.resize(m_num_aerosol_kinds);
    m_aerosol_init_kind.resize(m_num_aerosol_kinds);

    for (int i = 0; i < m_num_aerosol_kinds; i++) {
        m_aerosol_init_kind[i] = DropDistributionType::mass_fixed;
        m_mass_aerosol_lo[i]   = zero;
        m_mass_aerosol_hi[i]   = zero;
        m_mass_aerosol_average[i]  = zero;
        m_radius_aerosol_lo[i] = amrex::Real(1.0e-9);
        m_radius_aerosol_hi[i] = amrex::Real(1.0e-6);
        m_radius_aerosol_average[i] = amrex::Real(1.0e-40);
        m_radius_aerosol_geo_stdev[i] = two;
    }

    m_multiplicity_kind = DropMultiplicityType::sampled;
}

void DropInitProperties::loadParams ( DropInputs& a_in,
                                    const std::string& a_param_name,
                                    const amrex::Geometry& a_geom,
                                    const MaterialPtrVec& a_species_props,
                                    const MaterialPtrVec& a_aerosol_material )
{
    BL_PROFILE("DropInitProperties::loadParams");
    amrex::ignore_unused(a_geom);
    using namespace amrex;

    a_in.query(std::string(a_param_name+"distribution_type").c_str(), m_type);
    a_in.query("maximum_multiplicity", m_multiplicity_ceiling);
    a_in.query("multiplicity_type", m_multiplicity_kind);
    a_in.query("ice_apparent_density", m_ice_apparent_density);

    m_par_from_inputs = a_in.query(std::string(a_param_name+"particles_per_cell").c_str(), m_par_per_cell);

    if (m_type == DropInitShape::uniform) {

        a_in.queryarr("seed_region_lo", m_init_particle_lo, AMREX_SPACEDIM);
        AMREX_ASSERT(m_init_particle_lo.size() == AMREX_SPACEDIM);

        a_in.queryarr("seed_region_hi", m_init_particle_hi, AMREX_SPACEDIM);
        AMREX_ASSERT(m_init_particle_hi.size() == AMREX_SPACEDIM);

        m_particle_region.setLo(m_init_particle_lo);
        m_particle_region.setHi(m_init_particle_hi);
    } else if (m_type == DropInitShape::risingblob){

        a_in.queryarr("particle_bubble_center", m_init_particle_lo, AMREX_SPACEDIM);
        AMREX_ASSERT(m_init_particle_lo.size() == AMREX_SPACEDIM);

        a_in.queryarr("particle_bubble_radius", m_init_particle_hi, AMREX_SPACEDIM);
        AMREX_ASSERT(m_init_particle_hi.size() == AMREX_SPACEDIM);

        m_particle_region.setLo(m_init_particle_lo);
        m_particle_region.setHi(m_init_particle_hi);
    }

    for (int i = 0; i < m_num_kinds; i++) {
        {
            std::string key = a_param_name+"species_distribution_type_"+getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_species_init_kind[i]);
        }
        {
            std::string key = a_param_name+"species_min_mass_" + getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_mass_species_lo[i]);
        }
        {
            std::string key = a_param_name+"species_mean_mass_" + getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_mass_species_average[i]);
        }
        {
            m_mass_species_hi[i] = 5 * m_mass_species_average[i];
            std::string key = a_param_name+"species_max_mass_" + getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_mass_species_hi[i]);
        }
        {
            std::string key = a_param_name+"species_min_radius_" + getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_radius_species_lo[i]);
        }
        {
            std::string key = a_param_name+"species_max_radius_" + getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_radius_species_hi[i]);
        }
        {
            std::string key = a_param_name+"species_mean_radius_" + getEnumNameString(a_species_props[i]->m_name);
            a_in.query(key.c_str(), m_radius_species_average[i]);
        }
        {
            std::string sigma_key  = a_param_name+"species_std_radius_" + getEnumNameString(a_species_props[i]->m_name);
            std::string geom_sigma_key = a_param_name+"species_geomstd_radius_" + getEnumNameString(a_species_props[i]->m_name);

            amrex::Real sigma_value  = amrex::Real(0.0);
            amrex::Real geom_sigma = m_radius_species_geo_stdev[i];
            const bool has_sigma  = a_in.query(sigma_key,  sigma_value,  false);
            const bool has_geom_sigma = a_in.query(geom_sigma_key, geom_sigma, false);
            if (has_sigma && has_geom_sigma) {
                amrex::Abort("Cannot specify BOTH "+sigma_key+" and "+geom_sigma_key);
            }
            m_radius_species_geo_stdev[i] = has_sigma ? std::exp(sigma_value) : geom_sigma;
            if (!has_sigma && !has_geom_sigma) { a_in.record(geom_sigma_key, m_radius_species_geo_stdev[i]); }
        }
    }

    for (int i = 0; i < m_num_aerosol_kinds; i++) {
        {
            std::string key = a_param_name+"aerosol_distribution_type_"+getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_aerosol_init_kind[i]);
        }
        {
            std::string key = a_param_name+"aerosol_min_mass_" + getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_mass_aerosol_lo[i]);
        }
        {
            std::string key = a_param_name+"aerosol_mean_mass_" + getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_mass_aerosol_average[i]);
        }
        {
            m_mass_aerosol_hi[i] = 5 * m_mass_aerosol_average[i];
            std::string key = a_param_name+"aerosol_max_mass_" + getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_mass_aerosol_hi[i]);
        }
        {
            std::string key = a_param_name+"aerosol_min_radius_" + getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_radius_aerosol_lo[i]);
        }
        {
            std::string key = a_param_name+"aerosol_max_radius_" + getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_radius_aerosol_hi[i]);
        }
        {
            std::string key = a_param_name+"aerosol_mean_radius_" + getEnumNameString(a_aerosol_material[i]->m_name);
            a_in.query(key.c_str(), m_radius_aerosol_average[i]);
        }
        {
            std::string sigma_key  = a_param_name+"aerosol_std_radius_" + getEnumNameString(a_aerosol_material[i]->m_name);
            std::string geom_sigma_key = a_param_name+"aerosol_geomstd_radius_" + getEnumNameString(a_aerosol_material[i]->m_name);

            amrex::Real sigma_value  = amrex::Real(0.0);
            amrex::Real geom_sigma = m_radius_aerosol_geo_stdev[i];
            const bool has_sigma  = a_in.query(sigma_key,  sigma_value,  false);
            const bool has_geom_sigma = a_in.query(geom_sigma_key, geom_sigma, false);
            if (has_sigma && has_geom_sigma) {
                amrex::Abort("Cannot specify BOTH "+sigma_key+" and "+geom_sigma_key);
            }
            m_radius_aerosol_geo_stdev[i] = has_sigma ? std::exp(sigma_value) : geom_sigma;
            if (!has_sigma && !has_geom_sigma) { a_in.record(geom_sigma_key, m_radius_aerosol_geo_stdev[i]); }
        }
    }

}

void DropInitialization::loadParams ( DropInputs& a_in,
                                    const amrex::Geometry& a_geom,
                                    const MaterialPtrVec& a_species_props,
                                    const MaterialPtrVec& a_aerosol_material )
{
    BL_PROFILE("DropInitialization::loadParams");

    DropInitProperties::loadParams( a_in, "initial_", a_geom, a_species_props, a_aerosol_material);

    amrex::ignore_unused(a_geom);
    using namespace amrex;

    a_in.query("initial_number_density", this->m_number_density);
    a_in.query("initial_super_droplet_density", m_init_drop_density);
}

void DropInjection::loadParams ( DropInputs& a_in,
                               const amrex::Geometry& a_geom,
                               const MaterialPtrVec& a_species_props,
                               const MaterialPtrVec& a_aerosol_material,
                               const double a_step_size )
{
    BL_PROFILE("DropInjection::loadParams");

    DropInitProperties::loadParams( a_in, "", a_geom, a_species_props, a_aerosol_material);

    amrex::ignore_unused(a_step_size);
    using namespace amrex;

    m_prefix = a_in.m_block_label;
    a_in.query("rate", m_injection_rate);
    m_drop_set = a_in.query("sd_rate", m_drop_injection_rate);
    m_floor_set = a_in.query("min_multiplicity", m_multiplicity_floor);
    a_in.query("t_start_val", m_start_time);
    a_in.query("t_stop", m_stop_time);
    a_in.queryarr("domain_velocity", m_frame_drift);
    a_in.query("fractional_tol", m_frac_tolerance);

    const auto dx = a_geom.CellSize();
    m_zone_volume = dx[0]*dx[1]*dx[2];
    m_box_vol  = this->volume();

    m_par_set = m_par_from_inputs;
    m_per_box = !m_par_set;
    if (m_per_box) {
        if (m_drop_set && m_floor_set) {
            m_eff_drop_rate    = std::min(m_drop_injection_rate, m_injection_rate / m_multiplicity_floor);
            m_both_set = true;
        } else if (m_drop_set) {
            m_eff_drop_rate    = m_drop_injection_rate;
            m_both_set = false;
        } else {
            m_eff_drop_rate    = m_injection_rate / m_multiplicity_floor;
            m_both_set = false;
        }
    }
}

void DropInitProperties::reportSettings ( const MaterialPtrVec& a_species_props,
                                         const MaterialPtrVec& a_aerosol_material ) const
{
    using namespace amrex;
    if (m_type == DropInitShape::uniform) {
        Print() << "    Particle box: " << m_particle_region << "\n";
    } else if (m_type == DropInitShape::risingblob) {
        Print() << "    Particle risingblob (radius, center): " << m_particle_region << "\n";
    }
    Print() << "    Multiplicity type: " << amrex::getEnumNameString(m_multiplicity_kind) << "\n";
    Print() << "    Particles per cell: " << m_par_per_cell << "\n";

    Print() << "    WaterVapor/Condensate Substance material:\n";
    for (unsigned long i=0; i < a_species_props.size(); i++) {
        Print() << "        "
                << getEnumNameString(a_species_props[i]->m_name)
                << " (distribution: " << getEnumNameString(m_species_init_kind[i]);
        if (m_species_init_kind[i] == DropDistributionType::mass_fixed) {
            Print() << ", value=" << m_mass_species_average[i];
        } else if (m_species_init_kind[i] == DropDistributionType::mass_decay) {
            Print() << ", min=" << m_mass_species_lo[i]
                    << ", mean=" << m_mass_species_average[i]
                    << ", max=" << m_mass_species_hi[i];
            AMREX_ALWAYS_ASSERT(m_mass_species_lo[i] >= zero);
            AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_mass_species_lo[i] > zero || !isSampled(),
                "A sampled exponential species needs a positive min_mass");
            AMREX_ALWAYS_ASSERT(m_mass_species_hi[i] >= m_mass_species_lo[i]);
            AMREX_ALWAYS_ASSERT(    (m_mass_species_average[i] >= m_mass_species_lo[i])
                                 && (m_mass_species_average[i] <= m_mass_species_hi[i]) );
        } else if (m_species_init_kind[i] == DropDistributionType::radius_lognorm) {
            Print() << ", min=" << m_radius_species_lo[i]
                    << ", max=" << m_radius_species_hi[i]
                    << ", mean=" << m_radius_species_average[i]
                    << ", std=" << m_radius_species_geo_stdev[i];
            AMREX_ALWAYS_ASSERT(m_radius_species_lo[i] > zero);
            AMREX_ALWAYS_ASSERT(m_radius_species_hi[i] >= m_radius_species_lo[i]);
            AMREX_ALWAYS_ASSERT(    (m_radius_species_average[i] >= m_radius_species_lo[i])
                                 && (m_radius_species_average[i] <= m_radius_species_hi[i]) );
        } else if (m_species_init_kind[i] == DropDistributionType::radius_auto_range) {
            Print() << ", mean=" << m_radius_species_average[i]
                    << ", std=" << m_radius_species_geo_stdev[i];
            AMREX_ALWAYS_ASSERT(m_radius_species_average[i] > zero);
        }
        Print() << ")" << "\n";
    }

    if (a_aerosol_material.size() > 0) {
        Print() << "    Aerosols material:\n";
        for (unsigned long i=0; i < a_aerosol_material.size(); i++) {
            Print() << "        "
                    << getEnumNameString(a_aerosol_material[i]->m_name)
                    << " (distribution: " << getEnumNameString(m_aerosol_init_kind[i]);
            if (m_aerosol_init_kind[i] == DropDistributionType::mass_fixed) {
                Print() << ", value=" << m_mass_aerosol_average[i];
                AMREX_ALWAYS_ASSERT(m_mass_aerosol_average[i] >= zero);
            } else if (m_aerosol_init_kind[i] == DropDistributionType::mass_decay) {
                Print() << ", min=" << m_mass_aerosol_lo[i]
                        << ", mean=" << m_mass_aerosol_average[i]
                        << ", max=" << m_mass_aerosol_hi[i];
                AMREX_ALWAYS_ASSERT(m_mass_aerosol_lo[i] > zero);
                AMREX_ALWAYS_ASSERT(m_mass_aerosol_hi[i] >= m_mass_aerosol_lo[i]);
                AMREX_ALWAYS_ASSERT(    (m_mass_aerosol_average[i] >= m_mass_aerosol_lo[i])
                                     && (m_mass_aerosol_average[i] <= m_mass_aerosol_hi[i]) );
            } else if (m_aerosol_init_kind[i] == DropDistributionType::radius_lognorm) {
                Print() << ", min=" << m_radius_aerosol_lo[i]
                        << ", max=" << m_radius_aerosol_hi[i]
                        << ", mean=" << m_radius_aerosol_average[i]
                        << ", std=" << m_radius_aerosol_geo_stdev[i];
                AMREX_ALWAYS_ASSERT(m_radius_aerosol_lo[i] > zero);
                AMREX_ALWAYS_ASSERT(m_radius_aerosol_hi[i] >= m_radius_aerosol_lo[i]);
                AMREX_ALWAYS_ASSERT(    (m_radius_aerosol_average[i] >= m_radius_aerosol_lo[i])
                                     && (m_radius_aerosol_average[i] <= m_radius_aerosol_hi[i]) );
            } else if (m_aerosol_init_kind[i] == DropDistributionType::radius_auto_range) {
                Print() << ", mean=" << m_radius_aerosol_average[i]
                        << ", std=" << m_radius_aerosol_geo_stdev[i];
                AMREX_ALWAYS_ASSERT(m_radius_aerosol_average[i] > zero);
            }
            Print() << ")" << "\n";
        }

        bool aerosol_mass_given = false;
        for (unsigned long i=0; i < a_aerosol_material.size(); i++) {
            if (m_aerosol_init_kind[i] == DropDistributionType::mass_fixed) {
                if (m_mass_aerosol_average[i] > zero) { aerosol_mass_given = true; }
            } else {
                aerosol_mass_given = true;
            }
        }
        AMREX_ALWAYS_ASSERT(aerosol_mass_given);
    }
}

void DropInitialization::reportSettings ( const MaterialPtrVec& a_species_props,
                                         const MaterialPtrVec& a_aerosol_material ) const
{
    using namespace amrex;
    Print() << "    Initial number density: " << this->m_number_density << "\n"
            << "    Initial super-droplets number density: " << m_init_drop_density << "\n";
    DropInitProperties::reportSettings(a_species_props, a_aerosol_material);
}

void DropInjection::reportSettings ( const MaterialPtrVec& a_species_props,
                                    const MaterialPtrVec& a_aerosol_material ) const
{
    using namespace amrex;
    Print() << "    Injection rate (# m^{-3} s^{-1}): " << m_injection_rate << "\n"
            << "    Injection domain velocity [m/s]: "
            << m_frame_drift[0] << ","
            << m_frame_drift[1] << ","
            << m_frame_drift[2] << "\n"
            << "    Time (start, stop) [s]: " << m_start_time << ", " << m_stop_time << "\n";
    if (m_per_box) {
        if (m_both_set) {
            Print() << "    Warning: sd_rate and min_multiplicity both specified for "
                    << m_prefix << "\n";
        }
        Print() << "    Injection mode: per-box high-droplet_weight\n"
                << "    SD injection rate (specified): " << m_drop_injection_rate << "\n"
                << "    Minimum droplet_weight: " << m_multiplicity_floor << "\n"
                << "    Effective SD injection rate (# m^{-3} s^{-1}): " << m_eff_drop_rate << "\n"
                << "    Implied droplet_weight: "
                << (m_eff_drop_rate > zero ? m_injection_rate / m_eff_drop_rate : zero) << "\n";
    } else {
        Print() << "    Injection mode: per-cell (particles_per_cell)\n"
                << "    SD injection rate: " << m_drop_injection_rate << "\n";
    }
    Print() << "    Fractional-accumulation tolerance: " << m_frac_tolerance << "\n";
    DropInitProperties::reportSettings(a_species_props, a_aerosol_material);
}

void DropInitProperties::fillSizeDistribution ( amrex::Vector<amrex::Real>& a_drop_masses,
                                         int a_drop_count,
                                         amrex::Real a_fluid_density,
                                         DropDistributionType a_init_kind,
                                         amrex::Real a_mass_lo,
                                         amrex::Real  ,
                                         amrex::Real a_mass_average,
                                         amrex::Real a_radius_lower,
                                         amrex::Real a_radius_upper,
                                         amrex::Real a_radius_average,
                                         amrex::Real a_radius_geo_stdev,
                                         std::mt19937& a_mt_engine ) const
{
    a_drop_masses.resize(a_drop_count);
    if (a_init_kind == DropDistributionType::mass_fixed) {
        for (int n = 0; n < a_drop_count; n++) {
            a_drop_masses[n] = a_mass_average;
        }
    } else if (a_init_kind == DropDistributionType::mass_decay) {
        auto delta = a_mass_average - a_mass_lo;
        std::exponential_distribution<amrex::Real> ed(one/delta);
        for (int n = 0; n < a_drop_count; n++) {
            a_drop_masses[n] = ed(a_mt_engine) + a_mass_lo;
        }
    } else if (a_init_kind == DropDistributionType::radius_lognorm) {
        std::normal_distribution<amrex::Real> nrd(std::log(a_radius_average),
                                                  std::log(a_radius_geo_stdev));
        for (int n = 0; n < a_drop_count; n++) {
            auto dry_radius = std::exp(nrd(a_mt_engine));
            int count = 0;
            while ((dry_radius < a_radius_lower) || (dry_radius > a_radius_upper)) {
                dry_radius = std::exp(nrd(a_mt_engine));
                count++;
                if (count > 100) { break; }
            }
            a_drop_masses[n] = sphere_volume_factor
                                * dry_radius * dry_radius * dry_radius
                                * a_fluid_density;
        }
    } else {
        amrex::Abort("Unknown a_init_kind!");
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
static amrex::Real Drop_inverrfn (const amrex::Real x) {
    amrex::Real a = amrex::Real(0.147);
    amrex::Real eps = std::numeric_limits<amrex::Real>::epsilon();
    amrex::Real term = std::log(1 - x * x + eps);
    amrex::Real p1 = 2 / (PI * a) + term / two;
    amrex::Real p2 = term / a;
    return std::sqrt(std::sqrt(p1 * p1 - p2) - p1);
}

void DropInitProperties::fillSizeDistribution ( amrex::Vector<amrex::Real>& a_drop_masses,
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
                                         std::mt19937& a_mt_engine ) const
{
    a_drop_masses.resize(a_drop_count);
    AMREX_ALWAYS_ASSERT(static_cast<amrex::Long>(a_multiplicity.size()) == a_drop_count);
    if (a_init_kind == DropDistributionType::mass_fixed) {
        std::uniform_real_distribution<amrex::Real> urd(zero, one);
        for (int n = 0; n < a_drop_count; n++) {
            a_drop_masses[n] = a_mass_average;
            a_multiplicity[n] += urd(a_mt_engine);
        }
    } else if (a_init_kind == DropDistributionType::mass_decay) {
        std::uniform_real_distribution<amrex::Real> urd(zero, one);
        auto delta = a_mass_average - a_mass_lo;
        auto log_mass_span = std::log(a_mass_hi) - std::log(a_mass_lo);
        auto log_lo = std::log(a_mass_lo);
        const auto drops_in_cell = m_number_density * a_cell_vol;
        for (int n = 0; n < a_drop_count; n++) {
            auto tmp = log_lo + urd(a_mt_engine) * log_mass_span;
            a_drop_masses[n] = std::exp(tmp);
            a_multiplicity[n] += drops_in_cell * (a_drop_masses[n] / delta)
                       * std::exp(-(a_drop_masses[n] - a_mass_lo) / delta);
        }
    } else if (a_init_kind == DropDistributionType::radius_lognorm) {
        std::uniform_real_distribution<amrex::Real> urd(zero, one);
        auto sigma = std::log(a_radius_geo_stdev);
        auto mu = a_radius_average;
        auto log_mass_span = std::log(a_radius_upper) - std::log(a_radius_lower);
        auto log_lo = std::log(a_radius_lower);
        for (int n = 0; n < a_drop_count; n++) {
            auto tmp = log_lo + urd(a_mt_engine) * log_mass_span;
            auto dry_radius = std::exp(tmp);
            a_drop_masses[n] = sphere_volume_factor * dry_radius * dry_radius * dry_radius * a_fluid_density;
            auto term = std::exp(-std::log(dry_radius/mu)*std::log(dry_radius/mu)/(two*sigma*sigma));
            a_multiplicity[n] += ( m_number_density * a_cell_vol ) / (sigma*std::sqrt(amrex::Real(2)*PI)) * term;
        }
    } else if (a_init_kind == DropDistributionType::radius_auto_range) {
        std::uniform_real_distribution<amrex::Real> urd(zero, one);
        auto sigma = std::log(a_radius_geo_stdev);
        auto mu = a_radius_average;
        auto rmin = amrex::Real(1e-9);
        auto rmax = one;
        auto log_radius_range = (std::log(rmax) - std::log(rmin)) / a_drop_count;
        auto prob_lower = zero;
        auto prob_upper = one;
        auto tol = one / (m_number_density * a_cell_vol);
        int a_tail_count = static_cast<int>(std::ceil(amrex::Real(0.01)*a_drop_count));
        amrex::Vector<amrex::Real> mass_buffer(a_drop_count);
        amrex::Vector<amrex::Real> multiplicity_buffer(a_drop_count);
        amrex::Print() << "Finding aerosol radius sampling range\n";
        while ((prob_upper >= one - tol) || (prob_lower <= tol)) {
            if (prob_upper >= one - tol) {
                rmax = rmax * amrex::Real(0.99);
            }
            if (prob_lower <= tol) {
                rmin = rmin * amrex::Real(1.01);
            }
            prob_lower = (one + std::erf((std::log(rmin / mu)) / sigma / std::sqrt(amrex::Real(2)))) / amrex::Real(2);
            prob_upper = (one + std::erf((std::log(rmax / mu)) / sigma / std::sqrt(amrex::Real(2)))) / amrex::Real(2);
        }
        log_radius_range = (std::log(rmax) - std::log(rmin));
        amrex::Print() << "Range: rmin =" << rmin << ", rmax = " << rmax << ", log_radius_range = " << log_radius_range << "\n";

        amrex::Print() << "Initializing radii\n";
        auto log_radius_min = std::log(rmin);
        for (int n = 0; n < a_drop_count; n++) {
            auto tmp = log_radius_min + urd(a_mt_engine)*log_radius_range;
            auto dry_radius = std::exp(tmp);
            mass_buffer[n] = sphere_volume_factor * dry_radius * dry_radius * dry_radius * a_fluid_density;
            auto term = std::exp(-std::log(dry_radius/mu)*std::log(dry_radius/mu)/(two*sigma*sigma));
            multiplicity_buffer[n] =  (m_number_density * a_cell_vol)/ (sigma*std::sqrt(amrex::Real(2)*PI)) * term;
        }

        amrex::Print() << "Initializing tail: " << a_tail_count << " particles\n";
        auto tail_multiplicity = std::exp(-std::log(rmax/mu)*std::log(rmax/mu)/(two*sigma*sigma)) / (sigma*std::sqrt(amrex::Real(2)*PI));
        for (int n = 0; n < a_tail_count; n++) {
            int drop_seed_idx = amrex::min(static_cast<int>(std::round(urd(a_mt_engine) * a_drop_count)), a_drop_count-1);
            AMREX_ASSERT(drop_seed_idx >= 0 && drop_seed_idx < a_drop_count);
            auto tmp = prob_upper + (one - prob_upper) * urd(a_mt_engine);
            auto tmp2 = Drop_inverrfn(amrex::Real(2) * tmp - amrex::Real(1));
            auto dry_radius = mu * std::exp(sigma * std::sqrt(amrex::Real(2)) * tmp2);
            mass_buffer[drop_seed_idx] = sphere_volume_factor * dry_radius * dry_radius * dry_radius * a_fluid_density;
            multiplicity_buffer[drop_seed_idx] = (m_number_density * a_cell_vol) * tail_multiplicity;
        }
        std::transform(multiplicity_buffer.begin(), multiplicity_buffer.end(),
                       a_multiplicity.begin(), a_multiplicity.begin(),
                       [](amrex::Real sampled, amrex::Real m) { return m + sampled; });
        a_drop_masses = mass_buffer;
        amrex::Print() << "Done sampling\n";
    } else {
        amrex::Abort("Unknown m_init_mode!");
    }
}

DropDistributionParams DropInitProperties::buildDistributionParams (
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
    bool a_sampled_multiplicity) const
{
    DropDistributionParams params;
    params.dist_kind = a_init_kind;
    params.mass_lo = a_mass_lo;
    params.mass_hi = a_mass_hi;
    params.mass_average = a_mass_average;
    params.radius_lo = a_radius_lower;
    params.radius_hi = a_radius_upper;
    params.radius_average = a_radius_average;
    params.radius_geo_stdev = a_radius_geo_stdev;
    params.density = a_fluid_density;
    params.count_density = m_number_density;
    params.cell_volume = a_zone_volume;
    params.delta = a_mass_average - a_mass_lo;
    params.is_sampled = a_sampled_multiplicity ? 1 : 0;

    params.sigma = std::log(a_radius_geo_stdev);

    if (params.dist_kind == DropDistributionType::mass_decay) {
        params.log_lo = std::log(a_mass_lo);
        params.log_mass_span = std::log(a_mass_hi) - params.log_lo;
        params.cdf_lo = zero;
        params.cdf_hi = one;
    } else if (params.dist_kind == DropDistributionType::radius_lognorm ||
               params.dist_kind == DropDistributionType::radius_auto_range) {
        amrex::Real rmin = a_radius_lower;
        amrex::Real rmax = a_radius_upper;
        amrex::Real mu = a_radius_average;
        amrex::Real sigma = params.sigma;

        if (params.dist_kind == DropDistributionType::radius_auto_range) {
            rmin = amrex::Real(1e-9);
            rmax = one;
            amrex::Real tol = (m_number_density > 0 && a_zone_volume > 0) ?
                              one / (m_number_density * a_zone_volume) : amrex::Real(1e-6);
            amrex::Real prob_lower = zero;
            amrex::Real prob_upper = one;
            while ((prob_upper >= one - tol) || (prob_lower <= tol)) {
                if (prob_upper >= one - tol) rmax *= amrex::Real(0.99);
                if (prob_lower <= tol) rmin *= amrex::Real(1.01);
                prob_lower = half_value * (one + std::erf(std::log(rmin / mu) / (sigma * std::sqrt(two))));
                prob_upper = half_value * (one + std::erf(std::log(rmax / mu) / (sigma * std::sqrt(two))));
            }
            params.radius_lo = rmin;
            params.radius_hi = rmax;
        }

        params.cdf_lo = half_value * (one + std::erf(std::log(rmin / mu) / (sigma * std::sqrt(two))));
        params.cdf_hi = half_value * (one + std::erf(std::log(rmax / mu) / (sigma * std::sqrt(two))));
        params.log_lo = std::log(rmin);
        params.log_mass_span = std::log(rmax) - params.log_lo;
    } else {
        params.cdf_lo = zero;
        params.cdf_hi = one;
        params.log_lo = zero;
        params.log_mass_span = zero;
    }

    return params;
}
