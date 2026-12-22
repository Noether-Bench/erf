#ifndef ATMSIM_ADVECTION_OPTIONS_H_
#define ATMSIM_ADVECTION_OPTIONS_H_

#include <string>
#include <iostream>
#include <utility>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>

#include <AtmSim_NumConst.H>
#include <AtmSim_IndexMap.H>


struct AdvectionOptions {
  public:
    void load_settings (std::string input_namespace)
    {
        amrex::ParmParse pp(input_namespace);

        pp.queryAdd("use_efficient_transport", use_efficient_transport);
        std::string dynamics_horizontal_scheme_name    = "" ; std::string dynamics_vertical_scheme_name   = "";
        std::string dry_scalar_horizontal_scheme_name   = "" ; std::string dry_scalar_vertical_scheme_name  = "";
        pp.queryAdd("dynamics_horizontal_scheme"   , dynamics_horizontal_scheme_name);
        pp.queryAdd("dynamics_vertical_scheme"    , dynamics_vertical_scheme_name);
        pp.queryAdd("dry_scalar_horizontal_scheme"  , dry_scalar_horizontal_scheme_name);
        pp.queryAdd("dry_scalar_vertical_scheme"   , dry_scalar_vertical_scheme_name);

        std::string moist_scalar_horizontal_scheme_name = ""; std::string moist_scalar_vertical_scheme_name = "";
        pp.queryAdd("moist_scalar_horizontal_scheme", moist_scalar_horizontal_scheme_name);
        pp.queryAdd("moist_scalar_vertical_scheme" , moist_scalar_vertical_scheme_name);

        if (use_efficient_transport){
           amrex::Print() << "Using efficient advection scheme" << std::endl;
        }

        if ( (dynamics_horizontal_scheme_name == "Blended_3rd4th") ||
             (dynamics_horizontal_scheme_name == "Blended_5th6th") )
        {
            pp.queryAdd("dynamics_horizontal_upwind_fraction" , dynamics_horizontal_upwind_fraction);
            AMREX_ASSERT_WITH_MESSAGE((dynamics_horizontal_upwind_fraction >= zero) && (dynamics_horizontal_upwind_fraction <= one),
                                      "The dycore horizontal upwinding fraction must be between 0 and 1");
        }

        if ( (dynamics_vertical_scheme_name == "Blended_3rd4th") ||
             (dynamics_vertical_scheme_name == "Blended_5th6th") )
        {
            pp.queryAdd("dynamics_vertical_upwind_fraction" , dynamics_vertical_upwind_fraction);
            AMREX_ASSERT_WITH_MESSAGE((dynamics_vertical_upwind_fraction >= zero) && (dynamics_vertical_upwind_fraction <= one),
                                      "The dycore vertical upwinding fraction must be between 0 and 1");
        }

        if ( (dry_scalar_horizontal_scheme_name == "Blended_3rd4th") ||
             (dry_scalar_horizontal_scheme_name == "Blended_5th6th") )
        {
            pp.queryAdd("dry_scalar_horizontal_upwind_fraction" , dry_scalar_horizontal_upwind_fraction);
            AMREX_ASSERT_WITH_MESSAGE((dry_scalar_horizontal_upwind_fraction >= zero) && (dry_scalar_horizontal_upwind_fraction <= one),
                                      "The dry scalar horizontal upwinding fraction must be between 0 and 1");
        }

        if ( (dry_scalar_vertical_scheme_name == "Blended_3rd4th") ||
             (dry_scalar_vertical_scheme_name == "Blended_5th6th") )
        {
            pp.queryAdd("dry_scalar_vertical_upwind_fraction" , dry_scalar_vertical_upwind_fraction);
            AMREX_ASSERT_WITH_MESSAGE((dry_scalar_vertical_upwind_fraction >= zero) && (dry_scalar_vertical_upwind_fraction <= one),
                                      "The dry scalar vertical upwinding fraction must be between 0 and 1");
        }

        if ( (moist_scalar_horizontal_scheme_name == "Blended_3rd4th") ||
             (moist_scalar_horizontal_scheme_name == "Blended_5th6th") )
        {
            pp.queryAdd("moist_scalar_horizontal_upwind_fraction" , moist_scalar_horizontal_upwind_fraction);
            AMREX_ASSERT_WITH_MESSAGE((moist_scalar_horizontal_upwind_fraction >= zero) && (moist_scalar_horizontal_upwind_fraction <= one),
                                      "The moisture_flag scalar horizontal upwinding fraction must be between 0 and 1");
        }

        if ( (moist_scalar_vertical_scheme_name == "Blended_3rd4th") ||
             (moist_scalar_vertical_scheme_name == "Blended_5th6th") )
        {
            pp.queryAdd("moist_scalar_vertical_upwind_fraction" , moist_scalar_vertical_upwind_fraction);
            AMREX_ASSERT_WITH_MESSAGE((moist_scalar_vertical_upwind_fraction >= zero) && (moist_scalar_vertical_upwind_fraction <= one),
                                      "The moisture_flag scalar vertical upwinding fraction must be between 0 and 1");
        }

        if (dynamics_horizontal_scheme_name != "") {
            if ( (dynamics_horizontal_scheme_name == "Symmetric_2nd") ||
                 (dynamics_horizontal_scheme_name == "Upwind_Order3"  ) ||
                 (dynamics_horizontal_scheme_name == "Blended_3rd4th") ||
                 (dynamics_horizontal_scheme_name == "Central_Order4") ||
                 (dynamics_horizontal_scheme_name == "Upwind_Quintic"  ) ||
                (dynamics_horizontal_scheme_name == "Blended_5th6th") ||
                (dynamics_horizontal_scheme_name == "Symmetric_6th") ||
                (dynamics_horizontal_scheme_name == "NONOSCIL3"       ) ||
                (dynamics_horizontal_scheme_name == "WENOZ3"      ) ||
                (dynamics_horizontal_scheme_name == "WENOMZQ3"    ) ||
                (dynamics_horizontal_scheme_name == "NONOSCIL5"       ) ||
                (dynamics_horizontal_scheme_name == "WENOZ5"      ) ||
                (dynamics_horizontal_scheme_name == "NONOSCIL7"       ) ||
                (dynamics_horizontal_scheme_name == "WENOZ7"      ))
           {
               dynamics_horizontal_scheme = scheme_name_to_type(dynamics_horizontal_scheme_name);
           } else {
               amrex::Error("Don't know this dynamics_horizontal_scheme_name");
           }
        }

        if (dynamics_vertical_scheme_name != "") {
            if ( (dynamics_vertical_scheme_name == "Symmetric_2nd") ||
                 (dynamics_vertical_scheme_name == "Upwind_Order3"  ) ||
                 (dynamics_vertical_scheme_name == "Blended_3rd4th") ||
                 (dynamics_vertical_scheme_name == "Central_Order4") ||
                 (dynamics_vertical_scheme_name == "Upwind_Quintic"  ) ||
                 (dynamics_vertical_scheme_name == "Blended_5th6th") ||
                 (dynamics_vertical_scheme_name == "Symmetric_6th") ||
                 (dynamics_vertical_scheme_name == "NONOSCIL3"       ) ||
                 (dynamics_vertical_scheme_name == "WENOZ3"      ) ||
                 (dynamics_vertical_scheme_name == "WENOMZQ3"    ) ||
                 (dynamics_vertical_scheme_name == "NONOSCIL5"       ) ||
                 (dynamics_vertical_scheme_name == "WENOZ5"      ) ||
                 (dynamics_vertical_scheme_name == "NONOSCIL7"       ) ||
                 (dynamics_vertical_scheme_name == "WENOZ7"      ))
            {
                dynamics_vertical_scheme = scheme_name_to_type(dynamics_vertical_scheme_name);
            } else {
                amrex::Error("Don't know this dynamics_vertical_scheme_name");
            }
        }

        if (dry_scalar_horizontal_scheme_name != "") {
            if ( (dry_scalar_horizontal_scheme_name == "Symmetric_2nd") ||
                 (dry_scalar_horizontal_scheme_name == "Upwind_Order3"  ) ||
                 (dry_scalar_horizontal_scheme_name == "Upwind_Order3_SemiLag") ||
                 (dry_scalar_horizontal_scheme_name == "Blended_3rd4th") ||
                 (dry_scalar_horizontal_scheme_name == "Central_Order4") ||
                 (dry_scalar_horizontal_scheme_name == "Upwind_Quintic"  ) ||
                 (dry_scalar_horizontal_scheme_name == "Blended_5th6th") ||
                 (dry_scalar_horizontal_scheme_name == "Symmetric_6th") ||
                 (dry_scalar_horizontal_scheme_name == "NONOSCIL3"       ) ||
                 (dry_scalar_horizontal_scheme_name == "WENOZ3"      ) ||
                 (dry_scalar_horizontal_scheme_name == "WENOMZQ3"    ) ||
                 (dry_scalar_horizontal_scheme_name == "NONOSCIL5"       ) ||
                 (dry_scalar_horizontal_scheme_name == "WENOZ5"      ) ||
                 (dry_scalar_horizontal_scheme_name == "NONOSCIL7"       ) ||
                 (dry_scalar_horizontal_scheme_name == "WENOZ7"      ) )
            {
                dry_scalar_horizontal_scheme = scheme_name_to_type(dry_scalar_horizontal_scheme_name);
            } else {
                amrex::Error("Don't know this dry_scalar_horizontal_scheme_name");
            }
        }

        if (dry_scalar_vertical_scheme_name != "") {
            if ( (dry_scalar_vertical_scheme_name == "Symmetric_2nd") ||
                 (dry_scalar_vertical_scheme_name == "Upwind_Order3"  ) ||
                 (dry_scalar_vertical_scheme_name == "Upwind_Order3_SemiLag") ||
                 (dry_scalar_vertical_scheme_name == "Blended_3rd4th") ||
                 (dry_scalar_vertical_scheme_name == "Central_Order4") ||
                 (dry_scalar_vertical_scheme_name == "Upwind_Quintic"  ) ||
                 (dry_scalar_vertical_scheme_name == "Blended_5th6th") ||
                 (dry_scalar_vertical_scheme_name == "Symmetric_6th") ||
                 (dry_scalar_vertical_scheme_name == "NONOSCIL3"       ) ||
                 (dry_scalar_vertical_scheme_name == "WENOZ3"      ) ||
                 (dry_scalar_vertical_scheme_name == "WENOMZQ3"    ) ||
                 (dry_scalar_vertical_scheme_name == "NONOSCIL5"       ) ||
                 (dry_scalar_vertical_scheme_name == "WENOZ5"      ) ||
                 (dry_scalar_vertical_scheme_name == "NONOSCIL7"       ) ||
                 (dry_scalar_vertical_scheme_name == "WENOZ7"      ))
            {
                dry_scalar_vertical_scheme = scheme_name_to_type(dry_scalar_vertical_scheme_name);
            } else {
                amrex::Error("Don't know this dry_scalar_vertical_scheme_name");
            }
        }

        if (moist_scalar_horizontal_scheme_name != "") {
            if ( (moist_scalar_horizontal_scheme_name == "Symmetric_2nd") ||
                 (moist_scalar_horizontal_scheme_name == "Upwind_Order3"  ) ||
                 (moist_scalar_horizontal_scheme_name == "Upwind_Order3_SemiLag"  ) ||
                 (moist_scalar_horizontal_scheme_name == "Blended_3rd4th") ||
                 (moist_scalar_horizontal_scheme_name == "Central_Order4") ||
                 (moist_scalar_horizontal_scheme_name == "Upwind_Quintic"  ) ||
                 (moist_scalar_horizontal_scheme_name == "Blended_5th6th") ||
                 (moist_scalar_horizontal_scheme_name == "Symmetric_6th") ||
                 (moist_scalar_horizontal_scheme_name == "NONOSCIL3"       ) ||
                 (moist_scalar_horizontal_scheme_name == "WENOZ3"      ) ||
                 (moist_scalar_horizontal_scheme_name == "WENOMZQ3"    ) ||
                 (moist_scalar_horizontal_scheme_name == "NONOSCIL5"       ) ||
                 (moist_scalar_horizontal_scheme_name == "WENOZ5"      ) ||
                 (moist_scalar_horizontal_scheme_name == "NONOSCIL7"       ) ||
                 (moist_scalar_horizontal_scheme_name == "WENOZ7"      ))
            {
                moist_scalar_horizontal_scheme = scheme_name_to_type(moist_scalar_horizontal_scheme_name);
            } else {
                amrex::Error("Don't know this moist_scalar_horizontal_scheme_name");
            }
        }

        if (moist_scalar_vertical_scheme_name != "") {
            if ( (moist_scalar_vertical_scheme_name == "Symmetric_2nd") ||
                 (moist_scalar_vertical_scheme_name == "Upwind_Order3"  ) ||
                 (moist_scalar_vertical_scheme_name == "Upwind_Order3_SemiLag"  ) ||
                 (moist_scalar_vertical_scheme_name == "Blended_3rd4th") ||
                 (moist_scalar_vertical_scheme_name == "Central_Order4") ||
                 (moist_scalar_vertical_scheme_name == "Upwind_Quintic"  ) ||
                 (moist_scalar_vertical_scheme_name == "Blended_5th6th") ||
                 (moist_scalar_vertical_scheme_name == "Symmetric_6th") ||
                 (moist_scalar_vertical_scheme_name == "NONOSCIL3"       ) ||
                 (moist_scalar_vertical_scheme_name == "WENOZ3"      ) ||
                 (moist_scalar_vertical_scheme_name == "WENOMZQ3"    ) ||
                 (moist_scalar_vertical_scheme_name == "NONOSCIL5"       ) ||
                 (moist_scalar_vertical_scheme_name == "WENOZ5"      ) ||
                 (moist_scalar_vertical_scheme_name == "NONOSCIL7"       ) ||
                 (moist_scalar_vertical_scheme_name == "WENOZ7"      ))
            {
                moist_scalar_vertical_scheme = scheme_name_to_type(moist_scalar_vertical_scheme_name);
            } else {
                amrex::Error("Don't know this moist_scalar_vertical_scheme_name");
            }
        }

        pp.queryarr("zero_xflux_faces", no_flux_x_faces);
        pp.queryarr("zero_yflux_faces", no_flux_y_faces);
        pp.queryarr("zero_zflux_faces", no_flux_z_faces);
        has_no_flux_faces = ((no_flux_x_faces.size() > 0) || (no_flux_y_faces.size() > 0) || (no_flux_z_faces.size() > 0));
    }

    void display (std::string& input_namespace)
    {
        amrex::Print() << "Advection Choices: " << std::endl;

        amrex::ParmParse pp(input_namespace);
        std::string dynamics_horizontal_scheme_name    = "" ; std::string dynamics_vertical_scheme_name   = "";
        std::string dry_scalar_horizontal_scheme_name   = "" ; std::string dry_scalar_vertical_scheme_name  = "";
        pp.queryAdd("dynamics_horizontal_scheme"   , dynamics_horizontal_scheme_name);
        pp.queryAdd("dynamics_vertical_scheme"    , dynamics_vertical_scheme_name);
        pp.queryAdd("dry_scalar_horizontal_scheme"  , dry_scalar_horizontal_scheme_name);
        pp.queryAdd("dry_scalar_vertical_scheme"   , dry_scalar_vertical_scheme_name);
        std::string moist_scalar_horizontal_scheme_name = ""; std::string moist_scalar_vertical_scheme_name = "";
        pp.queryAdd("moist_scalar_horizontal_scheme", moist_scalar_horizontal_scheme_name);
        pp.queryAdd("moist_scalar_vertical_scheme" , moist_scalar_vertical_scheme_name);

        if (dynamics_horizontal_scheme_name != "") {
            amrex::Print() << "    dynamics_horizontal_scheme   : " << dynamics_horizontal_scheme_name;
        } else {
            amrex::Print() << "    dynamics_horizontal_scheme   : " << scheme_code_to_name(dynamics_horizontal_scheme);
        }
        if ( (dynamics_horizontal_scheme_name == "Blended_3rd4th") ||
             (dynamics_horizontal_scheme_name == "Blended_5th6th") ) {
            amrex::Print() << " with " << 100*dynamics_horizontal_upwind_fraction << "% upwinding";
        }
        amrex::Print() << std::endl;

        if (dynamics_vertical_scheme_name != "") {
            amrex::Print() << "    dynamics_vertical_scheme    : " << dynamics_vertical_scheme_name;
        } else {
            amrex::Print() << "    dynamics_vertical_scheme    : " << scheme_code_to_name(dynamics_vertical_scheme);
        }
        if ( (dynamics_vertical_scheme_name == "Blended_3rd4th") ||
             (dynamics_vertical_scheme_name == "Blended_5th6th") ) {
            amrex::Print() << " with " << 100*dynamics_vertical_upwind_fraction << "% upwinding";
        }
        amrex::Print() << std::endl;

        if (dry_scalar_horizontal_scheme_name != "") {
            amrex::Print() << "   dry_scalar_horizontal_scheme   : " << dry_scalar_horizontal_scheme_name;
        } else {
            amrex::Print() << "   dry_scalar_horizontal_scheme   : " << scheme_code_to_name(dry_scalar_horizontal_scheme);
        }
        if ( (dry_scalar_horizontal_scheme_name == "Blended_3rd4th") ||
             (dry_scalar_horizontal_scheme_name == "Blended_5th6th") ) {
            amrex::Print() << " with " << 100*dry_scalar_horizontal_upwind_fraction << "% upwinding";
        }
        amrex::Print() << std::endl;

        if (dry_scalar_vertical_scheme_name != "") {
            amrex::Print() << "   dry_scalar_vertical_scheme    : " << dry_scalar_vertical_scheme_name;
        } else {
            amrex::Print() << "   dry_scalar_vertical_scheme    : " << scheme_code_to_name(dry_scalar_vertical_scheme);
        }
        if ( (dry_scalar_vertical_scheme_name == "Blended_3rd4th") ||
             (dry_scalar_vertical_scheme_name == "Blended_5th6th") ) {
            amrex::Print() << " with " << 100*dry_scalar_vertical_upwind_fraction << "% upwinding";
        }
        amrex::Print() << std::endl;

        if (moist_scalar_horizontal_scheme_name != "") {
            amrex::Print() << " moist_scalar_horizontal_scheme   : " << moist_scalar_horizontal_scheme_name;
        } else {
            amrex::Print() << " moist_scalar_horizontal_scheme   : " << scheme_code_to_name(moist_scalar_horizontal_scheme);
        }
        if ( (moist_scalar_horizontal_scheme_name == "Blended_3rd4th") ||
             (moist_scalar_horizontal_scheme_name == "Blended_5th6th") ) {
            amrex::Print() << " with " << 100*moist_scalar_horizontal_upwind_fraction << "% upwinding";
        }
        amrex::Print() << std::endl;

        if (moist_scalar_vertical_scheme_name != "") {
            amrex::Print() << " moist_scalar_vertical_scheme    : " << moist_scalar_vertical_scheme_name;
        } else {
            amrex::Print() << " moist_scalar_vertical_scheme    : " << scheme_code_to_name(moist_scalar_vertical_scheme);
        }
        if ( (moist_scalar_vertical_scheme_name == "Blended_3rd4th") ||
             (moist_scalar_vertical_scheme_name == "Blended_5th6th") ) {
            amrex::Print() << " with " << 100*moist_scalar_vertical_upwind_fraction << "% upwinding";
        }
        amrex::Print() << std::endl;
    }

    std::string
    scheme_code_to_name (AdvectionMethod adv_int)
    {
        if (adv_int == AdvectionMethod::Symmetric_2nd) {
            return "Symmetric_2nd";
        } else if (adv_int == AdvectionMethod::Upwind_Order3) {
            return "Upwind_Order3";
        } else if (adv_int == AdvectionMethod::Upwind_Order3_SemiLag) {
            return "Upwind_Order3_SemiLag";
        } else if (adv_int == AdvectionMethod::Central_Order4) {
            return "Central_Order4";
        } else if (adv_int == AdvectionMethod::Upwind_Quintic) {
            return "Upwind_Quintic";
        } else if (adv_int == AdvectionMethod::Symmetric_6th) {
            return "Symmetric_6th";
        } else if (adv_int == AdvectionMethod::Weno_Order3) {
            return "NONOSCIL3";
        } else if (adv_int == AdvectionMethod::Weno_Order3Z) {
            return "WENOZ3";
        } else if (adv_int == AdvectionMethod::Nonosc_5) {
            return "NONOSCIL5";
        } else if (adv_int == AdvectionMethod::Nonosc_5Z) {
            return "WENOZ5";
        } else if (adv_int == AdvectionMethod::Weno_Order3Mapped) {
            return "WENOMZQ3";
        } else if (adv_int == AdvectionMethod::Nonosc_7) {
            return "NONOSCIL7";
        } else if (adv_int == AdvectionMethod::Nonosc_7Z) {
            return "WENOZ7";
        } else {
            return "Unknown";
        }
    }

    AdvectionMethod scheme_name_to_type (std::string scheme_name)
    {
        static const std::pair<const char*, AdvectionMethod> known_schemes[] = {
            {"Symmetric_2nd",         AdvectionMethod::Symmetric_2nd},
            {"Upwind_Order3",         AdvectionMethod::Upwind_Order3},
            {"Blended_3rd4th",        AdvectionMethod::Upwind_Order3},
            {"Upwind_Order3_SemiLag", AdvectionMethod::Upwind_Order3_SemiLag},
            {"Central_Order4",        AdvectionMethod::Central_Order4},
            {"Upwind_Quintic",        AdvectionMethod::Upwind_Quintic},
            {"Blended_5th6th",        AdvectionMethod::Upwind_Quintic},
            {"Symmetric_6th",         AdvectionMethod::Symmetric_6th},
            {"NONOSCIL3",             AdvectionMethod::Weno_Order3},
            {"WENOZ3",                AdvectionMethod::Weno_Order3Z},
            {"NONOSCIL5",             AdvectionMethod::Nonosc_5},
            {"WENOZ5",                AdvectionMethod::Nonosc_5Z},
            {"WENOMZQ3",              AdvectionMethod::Weno_Order3Mapped},
            {"NONOSCIL7",             AdvectionMethod::Nonosc_7},
            {"WENOZ7",                AdvectionMethod::Nonosc_7Z},
        };
        for (const auto& entry : known_schemes) {
            if (scheme_name == entry.first) { return entry.second; }
        }
        return AdvectionMethod::Unknown;
    }

    bool use_efficient_transport = false;
    AdvectionMethod dynamics_horizontal_scheme    = AdvectionMethod::Upwind_Order3;
    AdvectionMethod dynamics_vertical_scheme     = AdvectionMethod::Upwind_Order3;
    AdvectionMethod dry_scalar_horizontal_scheme   = AdvectionMethod::Upwind_Order3;
    AdvectionMethod dry_scalar_vertical_scheme    = AdvectionMethod::Upwind_Order3;
    AdvectionMethod moist_scalar_horizontal_scheme = AdvectionMethod::Weno_Order3;
    AdvectionMethod moist_scalar_vertical_scheme  = AdvectionMethod::Weno_Order3;

    amrex::Real dynamics_horizontal_upwind_fraction    = one;
    amrex::Real dynamics_vertical_upwind_fraction     = one;
    amrex::Real dry_scalar_horizontal_upwind_fraction   = one;
    amrex::Real dry_scalar_vertical_upwind_fraction    = one;
    amrex::Real moist_scalar_horizontal_upwind_fraction = one;
    amrex::Real moist_scalar_vertical_upwind_fraction  = one;

    amrex::Vector<amrex::IntVect> no_flux_x_faces;
    amrex::Vector<amrex::IntVect> no_flux_y_faces;
    amrex::Vector<amrex::IntVect> no_flux_z_faces;
    bool has_no_flux_faces = false;
};

#endif
