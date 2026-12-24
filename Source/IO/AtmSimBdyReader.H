#ifndef ATMSIM_READ_FROM_ATMSIMBDY_H_
#define ATMSIM_READ_FROM_ATMSIMBDY_H_

#include <AMReX_FArrayBox.H>
#include <AMReX_Vector.H>

double
read_times_from_atmsimbdy (const std::string& lateral_file_name,
                        const amrex::Box& domain,
                        int& ntimes,
                        int& nvars,
                        int& forcing_width,
                        amrex::Vector<double>& lateral_times,
                        double& boundary_start_time,
                        double& final_lateral_time);

void
read_from_atmsimbdy (int time_slot,
                  const std::string& lateral_file_name,
                  amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_xlo,
                  amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_xhi,
                  amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_ylo,
                  amrex::Vector<amrex::Vector<amrex::FArrayBox>>& face_data_yhi,
                  int nvars, int forcing_width);

#endif
