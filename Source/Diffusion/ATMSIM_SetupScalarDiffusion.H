DiffusionSettings diffusionSettings = solveConfig.diffusionSettings;
TurbulenceConfig turbSettings = solveConfig.turbSettings[level];
const bool const_diff_mode = diffusionSettings.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity;
const bool turbulence_on = turbSettings.use_eddy_diffusivity;

[[maybe_unused]] const bool SurfaceLayer_xlo =
  use_SurfaceModel && FaceLayers[amrex::Orientation::xlo()] != nullptr;
[[maybe_unused]] const bool SurfaceLayer_ylo =
  use_SurfaceModel && FaceLayers[amrex::Orientation::ylo()] != nullptr;
[[maybe_unused]] const bool SurfaceLayer_zlo =
  use_SurfaceModel && FaceLayers[amrex::Orientation::zlo()] != nullptr;
[[maybe_unused]] const bool SurfaceLayer_xhi =
  use_SurfaceModel && FaceLayers[amrex::Orientation::xhi()] != nullptr;
[[maybe_unused]] const bool SurfaceLayer_yhi =
  use_SurfaceModel && FaceLayers[amrex::Orientation::yhi()] != nullptr;
[[maybe_unused]] const bool SurfaceLayer_zhi =
  use_SurfaceModel && FaceLayers[amrex::Orientation::zhi()] != nullptr;
const Box zbx = surroundingNodes(bx, 2);
