#include "AtmSim_RadiationDiagnostics.H"
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>
#include <fstream>
#include <iomanip>


RadiationRecorder::RadiationRecorder (int verbosity,
                                            const std::string& diagnostic_file,
                                            int amr_level,
                                            bool diagnostic_enable,
                                            bool diagnostic_stdout_enable,
                                            bool diagnostic_tagged_enable,
                                            bool diagnostic_regtest_line_enable,
                                            bool diagnostic_csv_enable,
                                            const std::string& diagnostic_callsite_mode,
                                            amrex::Real diagnostic_dedup_tolerance)
  : m_print_level(verbosity), m_log_path(diagnostic_file), m_grid_level(amr_level),
    m_output_on(diagnostic_enable), m_stdout_on(diagnostic_stdout_enable),
    m_tagged_lines_on(diagnostic_tagged_enable),
    m_regtest_line_on(diagnostic_regtest_line_enable),
    m_csv_output_on(diagnostic_csv_enable), m_site_filter_mode(diagnostic_callsite_mode),
    m_repeat_tolerance(diagnostic_dedup_tolerance)
{
}

RadiationRecorder::~RadiationRecorder ()
{
}

void RadiationRecorder::ensure_csv_header ()
{
  if (m_header_emitted || !m_csv_output_on || !m_output_on) {
    return;
  }

  if (!amrex::ParallelDescriptor::IOProcessor()) {
    m_header_emitted = true;
    return;
  }

  std::ifstream infile(m_log_path);
  bool file_exists = infile.good();
  infile.close();

  std::ofstream outfile(m_log_path, std::ios::app);
  if (!outfile.good()) {
    amrex::Warning("RadiationRecorder: Could not open file " + m_log_path);
    m_header_emitted = true;
    return;
  }

  if (!file_exists) {
    outfile << "step,time,call_site,SHORTWAVE_surface,SOLAR_TOP,SHORTWAVE_reflected_top,LONGWAVE_net_surface,LONGWAVE_emitted_top,heating_peak_value";
    outfile << ",SEB_residual_mean,SEB_residual_max";
    outfile << ",T_s_mean,T_s_max,surface_moisture_mean,surface_moisture_max";
    outfile << ",level";
    outfile << "\n";
  }
  outfile.close();
  m_header_emitted = true;
}

void RadiationRecorder::append (int step, amrex::Real time, const std::string& call_site,
                                   amrex::Real SHORTWAVE_surface, amrex::Real SOLAR_TOP, amrex::Real SHORTWAVE_reflected_top,
                                   amrex::Real LONGWAVE_net_surface, amrex::Real LONGWAVE_emitted_top,
                                   amrex::Real heating_peak_value,
                                   amrex::Real ebal_residual_mean,
                                   amrex::Real ebal_residual_max,
                                   amrex::Real surface_temp_mean,
                                   amrex::Real surface_temp_max,
                                   amrex::Real surface_moisture_mean,
                                   amrex::Real surface_moisture_max)
{
  if (!m_output_on) {
    return;
  }

  bool log_pre_calls = (m_site_filter_mode == "both" || m_site_filter_mode == "pre_only");
  bool should_emit_post = (m_site_filter_mode == "both" || m_site_filter_mode == "post_only");

  bool tag_has_pre = (call_site.find("pre") != std::string::npos);
  bool tag_has_post = (call_site.find("post") != std::string::npos);

  if ((tag_has_pre && !log_pre_calls) || (tag_has_post && !should_emit_post)) {
    return;
  }

  if (step == m_prev_step &&
      call_site == m_prev_call_label &&
      std::abs(time - m_prev_time) < m_repeat_tolerance) {
    return;
  }
  m_prev_step = step;
  m_prev_call_label = call_site;
  m_prev_time = time;

  if (m_print_level >= 1 && amrex::ParallelDescriptor::IOProcessor() &&
      m_tagged_lines_on && m_stdout_on) {
    amrex::Print() << "[RAD][RadiationRecorder::append] level=" << m_grid_level
                   << " step=" << step
                   << " time=" << time
                   << " call_site=" << call_site
                   << " SHORTWAVE_surface=" << SHORTWAVE_surface
                   << " SOLAR_TOP=" << SOLAR_TOP << " SHORTWAVE_reflected_top=" << SHORTWAVE_reflected_top
                   << " LONGWAVE_net_surface=" << LONGWAVE_net_surface
                   << " LONGWAVE_emitted_top=" << LONGWAVE_emitted_top
                   << " heating_peak_value=" << heating_peak_value << "\n";
  }

  if (amrex::ParallelDescriptor::IOProcessor() && m_regtest_line_on &&
      m_stdout_on) {
    amrex::Print() << "RADIATION_DIAG: level=" << m_grid_level
                   << " step=" << step << " time=" << time
                   << " call_site=" << call_site
                   << " SHORTWAVE_surface=" << std::scientific << std::setprecision(6)
                   << SHORTWAVE_surface << " SOLAR_TOP=" << SOLAR_TOP << " SHORTWAVE_reflected_top=" << SHORTWAVE_reflected_top
                   << " LONGWAVE_net_surface=" << LONGWAVE_net_surface << " LONGWAVE_emitted_top=" << LONGWAVE_emitted_top
                   << " heating_peak_value=" << heating_peak_value << "\n";
  }

  if (!amrex::ParallelDescriptor::IOProcessor() || !m_csv_output_on) {
    return;
  }

  ensure_csv_header();

  std::ofstream outfile(m_log_path, std::ios::app);
  if (!outfile.good()) {
    amrex::Warning("RadiationRecorder: Could not open file " + m_log_path +
                   " for append");
    return;
  }

  outfile << step << "," << std::scientific << std::setprecision(6) << time << ","
          << call_site << ","
          << SHORTWAVE_surface << "," << SOLAR_TOP << "," << SHORTWAVE_reflected_top << "," << LONGWAVE_net_surface << "," << LONGWAVE_emitted_top
          << "," << heating_peak_value;

  outfile << "," << ebal_residual_mean << "," << ebal_residual_max;

  outfile << "," << surface_temp_mean << "," << surface_temp_max << "," << surface_moisture_mean << "," << surface_moisture_max;

  outfile << "," << m_grid_level;

  outfile << "\n";
  outfile.close();
}
