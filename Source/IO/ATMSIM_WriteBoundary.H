#ifndef ATMSIMBDY_WRITE_H_
#define ATMSIMBDY_WRITE_H_

#include <AMReX_Box.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_Vector.H>

void InitAtmSimBoundaryFile (const std::string& lateral_file_name,
                     int ntimes,
                     const amrex::Vector<double>& lateral_times,
                     const amrex::Box& domain,
                     int nvars,
                     int forcing_width);

void WriteAtmSimBoundarySlice (const std::string& lateral_file_name,
                           int time_slot,
                           const amrex::Vector<amrex::FArrayBox>& face_data_xlo,
                           const amrex::Vector<amrex::FArrayBox>& face_data_xhi,
                           const amrex::Vector<amrex::FArrayBox>& face_data_ylo,
                           const amrex::Vector<amrex::FArrayBox>& face_data_yhi,
                           int nvars);

#endif
