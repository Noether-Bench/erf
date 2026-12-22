#ifndef ATMSIM_SPONGE_STRUCT_H_
#define ATMSIM_SPONGE_STRUCT_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>

AMREX_ENUM(AbsorberKind,
    None, Standard, Sponge_File
);


struct SpongeSettings {
  public:
    void load_settings (std::string input_namespace)
    {
        amrex::ParmParse pp(input_namespace);

        pp.query_enum_case_insensitive("sponge_mode",sponge_mode);

        if (sponge_mode == AbsorberKind::None) return;

        pp.queryAdd("sponge_damping_coeff" , sponge_damping_coeff);

        if (!(std::abs(sponge_damping_coeff) == zero)) {
            pp.queryAdd("use_xlo_damping", use_xlo_damping);
            pp.queryAdd("use_xhi_damping", use_xhi_damping);
            pp.queryAdd("use_ylo_damping", use_ylo_damping);
            pp.queryAdd("use_yhi_damping", use_yhi_damping);
            pp.queryAdd("use_zlo_damping", use_zlo_damping);
            pp.queryAdd("use_zhi_damping", use_zhi_damping);

            if (use_xlo_damping) {
                pp.get("xlo_zone_edge"  , xlo_zone_edge);
            }
            if (use_xhi_damping) {
                pp.get("x_high_sponge_start"  , x_high_sponge_start);
            }
            if (use_ylo_damping) {
                pp.get("ylo_zone_edge"  , ylo_zone_edge);
            }
            if (use_yhi_damping) {
                pp.get("y_high_sponge_start"  , y_high_sponge_start);
            }
            if (use_zlo_damping) {
                pp.get("zlo_zone_edge"  , zlo_zone_edge);
            }
            if (use_zhi_damping) {
                pp.get("z_high_sponge_start"  , z_high_sponge_start);
            }

            pp.queryAdd("sponge_reference_density"    , reference.density);
            pp.queryAdd("sponge_reference_rhotheta"   , reference.masstheta);
            pp.queryAdd("sponge_reference_rhomoist"   , reference.rhomoist);
            pp.queryAdd("sponge_reference_u" , reference.u);
            pp.queryAdd("sponge_reference_v" , reference.v);
            pp.queryAdd("sponge_reference_w" , reference.w);
        } else {
            sponge_mode = AbsorberKind::None;
        }
    }

    void display ()
    {
        amrex::Print() << "Absorb_zone choices: " << std::endl;
    }

    bool    use_xlo_damping     = false;
    bool    use_xhi_damping     = false;
    bool    use_ylo_damping     = false;
    bool    use_yhi_damping     = false;
    bool    use_zlo_damping     = false;
    bool    use_zhi_damping     = false;

    amrex::Real sponge_damping_coeff = 0.0;

    inline static
    AbsorberKind sponge_mode = AbsorberKind::Standard;

    amrex::Real xlo_zone_edge = amrex::Real(0.0), x_high_sponge_start = amrex::Real(0.0);
    amrex::Real ylo_zone_edge = amrex::Real(0.0), y_high_sponge_start = amrex::Real(0.0);
    amrex::Real zlo_zone_edge = amrex::Real(0.0), z_high_sponge_start = amrex::Real(0.0);

    struct ReferenceState {
        amrex::Real density  = -one;
        amrex::Real masstheta = -one;
        amrex::Real rhomoist = -one;
        amrex::Real u = zero;
        amrex::Real v = zero;
        amrex::Real w = zero;
    };
    ReferenceState reference;
};

#endif
