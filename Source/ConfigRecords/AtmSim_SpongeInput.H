#ifndef ATMSIM_INPUT_RELAX_DATA_H_
#define ATMSIM_INPUT_RELAX_DATA_H_

#include <string>
#include <iostream>

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_Gpu.H>
#include <AMReX_Geometry.H>

#include <AtmSim_NumConst.H>
#include <AtmSim_Interpolation_1D.H>

struct InputRelaxData {
public:
    InputRelaxData ()
    {
        amrex::ParmParse pp("sim");
        pp.queryAdd("input_relax_file", input_relax_file);
    }

    void load_from_file (const amrex::Geometry &geom,
                         const amrex::Vector<amrex::Real>& level_heights_stag)
    {
        const int klo = 0;
        const int khi = geom.Domain().bigEnd()[AMREX_SPACEDIM-1];
        const int Nz = geom.Domain().size()[AMREX_SPACEDIM-1];

        const amrex::Real z_bottom = level_heights_stag[klo];
        const amrex::Real ztop_val = level_heights_stag[khi+1];

        z_inp_relax.resize(Nz+2);
        sponge_ref_vel_x.resize(Nz+2);
        sponge_ref_vel_y.resize(Nz+2);

        amrex::Print() << "sponge_file file location : " << input_relax_file << std::endl;
        std::ifstream input_relax_reader(input_relax_file);
        if(!input_relax_reader.is_open()) {
            amrex::Error("Error opening the sponge_file file.\n");
        }
        else {
            amrex::Print() << "Successfully opened the sponge_file file. Now reading... " << std::endl;
            std::string line;

            amrex::Vector<amrex::Real> z_inp_relax_tmp, U_inp_relax_tmp, V_inp_relax_tmp;

            z_inp_relax_tmp.push_back(z_bottom);
            U_inp_relax_tmp.push_back(0);
            V_inp_relax_tmp.push_back(0);

            amrex::Real z, U, V;
            int line_no = 0;
            while(std::getline(input_relax_reader, line)) {
                ++line_no;
                const auto first = line.find_first_not_of(" \t\r");
                if (first == std::string::npos || line[first] == '#') { continue; }
                std::istringstream z_line_stream(line);
                if (!(z_line_stream >> z >> U >> V)) {
                    amrex::Abort("sponge_file file " + input_relax_file + ", line " +
                                 std::to_string(line_no) + ": expected three numbers (z U V)");
                }
                if (z == z_bottom) {
                    U_inp_relax_tmp[0] = U;
                    V_inp_relax_tmp[0] = V;
                } else {
                    AMREX_ALWAYS_ASSERT(z > z_inp_relax_tmp[z_inp_relax_tmp.size()-1]);
                    z_inp_relax_tmp.push_back(z);
                    U_inp_relax_tmp.push_back(U);
                    V_inp_relax_tmp.push_back(V);
                    if (z >= ztop_val) break;
                }
            }

            const int NumInputLevels = z_inp_relax_tmp.size();
            z_inp_relax[0]     = z_bottom;
            sponge_ref_vel_x[0]     = U_inp_relax_tmp[0];
            sponge_ref_vel_y[0]     = V_inp_relax_tmp[0];
            for (int k=0; k < Nz; ++k) {
                z_inp_relax[k+1] = half_value * (level_heights_stag[k] + level_heights_stag[k+1]);
                sponge_ref_vel_x[k+1] = lerp_1d(z_inp_relax_tmp.dataPtr(), U_inp_relax_tmp.dataPtr(), z_inp_relax[k+1], NumInputLevels);
                sponge_ref_vel_y[k+1] = lerp_1d(z_inp_relax_tmp.dataPtr(), V_inp_relax_tmp.dataPtr(), z_inp_relax[k+1], NumInputLevels);
            }
            z_inp_relax[Nz+1]     = ztop_val;
            sponge_ref_vel_x[Nz+1] = lerp_1d(z_inp_relax_tmp.dataPtr(), U_inp_relax_tmp.dataPtr(), ztop_val, NumInputLevels);
            sponge_ref_vel_y[Nz+1] = lerp_1d(z_inp_relax_tmp.dataPtr(), V_inp_relax_tmp.dataPtr(), ztop_val, NumInputLevels);
        }

        amrex::Print() << "Successfully read the sponge_file file..." << std::endl;
        input_relax_reader.close();
    }

    int size () const
    {
        AMREX_ALWAYS_ASSERT(z_inp_relax.size() == sponge_ref_vel_x.size());
        AMREX_ALWAYS_ASSERT(z_inp_relax.size() == sponge_ref_vel_y.size());
        return z_inp_relax.size();
    }


    std::string input_relax_file = "input_relax_file.txt";

    amrex::Vector<amrex::Real> z_inp_relax, sponge_ref_vel_x, sponge_ref_vel_y;
};

#endif
