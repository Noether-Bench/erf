#ifndef ATMSIM_RADIATION_DIAGNOSTICS_H_
#define ATMSIM_RADIATION_DIAGNOSTICS_H_

#include <string>
#include <fstream>
#include <limits>
#include <AMReX.H>
#include <AMReX_REAL.H>


class RadiationRecorder
{
public:
  RadiationRecorder (int verbosity, const std::string& diagnostic_file, int amr_level,
                      bool diagnostic_enable = true, bool diagnostic_stdout_enable = true,
                      bool diagnostic_tagged_enable = true, bool diagnostic_regtest_line_enable = true,
                      bool diagnostic_csv_enable = true, const std::string& diagnostic_callsite_mode = "both",
                      amrex::Real diagnostic_dedup_tolerance = 1.0e-12);

  ~RadiationRecorder ();

  void append (int step, amrex::Real time, std::string const& call_site,
            amrex::Real shortwave_surface, amrex::Real shortwave_incident_top, amrex::Real shortwave_reflected_top,
            amrex::Real longwave_net_surface, amrex::Real longwave_emitted_top,
            amrex::Real heating_peak_value,
            amrex::Real ebal_residual_mean = std::numeric_limits<amrex::Real>::quiet_NaN(),
            amrex::Real ebal_residual_max = std::numeric_limits<amrex::Real>::quiet_NaN(),
            amrex::Real surface_temp_mean = std::numeric_limits<amrex::Real>::quiet_NaN(),
            amrex::Real surface_temp_max = std::numeric_limits<amrex::Real>::quiet_NaN(),
            amrex::Real surface_moisture_mean = std::numeric_limits<amrex::Real>::quiet_NaN(),
            amrex::Real surface_moisture_max = std::numeric_limits<amrex::Real>::quiet_NaN());

private:
  void ensure_csv_header ();

  int m_print_level;
  std::string m_log_path;
  int m_grid_level = 0;
  int m_prev_step = -1;
  bool m_header_emitted = false;
  std::string m_prev_call_label = "";
  amrex::Real m_prev_time = -1.0;

  bool m_output_on = true;
  bool m_stdout_on = true;
  bool m_tagged_lines_on = true;
  bool m_regtest_line_on = true;
  bool m_csv_output_on = true;
  std::string m_site_filter_mode = "both";
  amrex::Real m_repeat_tolerance = 1.0e-12;
};

#endif
