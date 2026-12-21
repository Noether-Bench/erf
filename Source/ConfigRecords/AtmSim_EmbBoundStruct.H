#ifndef ATMSIM_EB_STRUCT_H_
#define ATMSIM_EB_STRUCT_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>

enum struct EBWallCondition {
    SlipWall, NoSlipWall, SurfaceBoundary
};

enum EBStressComponent {
    tau_cutcell13, tau_cutcell23
};

enum EBFaceDirection {
    xface, yface, z_face_mf
};


struct EBSettings {
  public:
    void load_settings (std::string input_namespace, bool cover_mandatory)
    {
        amrex::ParmParse pp(input_namespace);

        static std::string eb_wall_condition_string = "NoSlipWall";
        pp.queryAdd("eb_wall_condition",eb_wall_condition_string);

        if (!eb_wall_condition_string.compare("SlipWall")) {
            eb_wall_condition = EBWallCondition::SlipWall;
        } else if (!eb_wall_condition_string.compare("NoSlipWall")) {
            eb_wall_condition = EBWallCondition::NoSlipWall;
        } else if (!(!eb_wall_condition_string.compare("SurfaceBoundary"))) {
            amrex::Error("Don't know this eb_wall_condition");
        } else {
            eb_wall_condition = EBWallCondition::SurfaceBoundary;
        }

        const bool given = pp.query("eb_fill_degenerate_faces", eb_fill_degenerate_faces);
        if (cover_mandatory) {
            if (given && !eb_fill_degenerate_faces) {
                amrex::Abort("sim.eb_fill_degenerate_faces = false is not allowed with BaseDensityWeighted or "
                             "BasePressureWeighted levels");
            }
            eb_fill_degenerate_faces = true;
        }
    }

    void display ()
    {
        amrex::Print() << "EB choices: " << std::endl;
        if (eb_wall_condition == EBWallCondition::SlipWall) {
            amrex::Print() << "    eb_wall_condition        : SlipWall" << std::endl;
        } else if (eb_wall_condition == EBWallCondition::NoSlipWall) {
            amrex::Print() << "    eb_wall_condition        : NoSlipWall" << std::endl;
        } else if (eb_wall_condition == EBWallCondition::SurfaceBoundary) {
            amrex::Print() << "    eb_wall_condition        : SurfaceBoundary" << std::endl;
        }
        amrex::Print() << "    eb_fill_degenerate_faces: " << ((!(eb_fill_degenerate_faces) ? ("false") : ("true")))
                       << std::endl;
    }

    EBWallCondition eb_wall_condition = EBWallCondition::SlipWall;
    bool eb_fill_degenerate_faces = false;
};

#endif
