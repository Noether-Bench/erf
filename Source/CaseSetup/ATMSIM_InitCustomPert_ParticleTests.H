  ParmParse pp("prob");
  Real x_c =    zero; pp.query("x_c", x_c);
  Real x_r = amrex::Real(4000.0); pp.query("x_r", x_r);
  Real z_c = amrex::Real(3000.0); pp.query("z_c", z_c);
  Real z_r = amrex::Real(2000.0); pp.query("z_r", z_r);
  Real bubble_temp_amp = -amrex::Real(15.0); pp.query("bubble_temp_amp", bubble_temp_amp);

  Real C_p = amrex::Real(1004.0);

  ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
  {
    const auto prob_lo  = geomdata.ProbLo();
    const auto dx       = geomdata.CellSize();
    const Real x = prob_lo[0] + (i + half_value) * dx[0];
    const Real z = z_cc_field(i,j,k);

    const Real temp_hse = hydrostatic_pressure(i,j,k) / (R_d * hydrostatic_density(i,j,k));

    Real L = std::sqrt(
        amrex::Math::powi<2>((x - x_c)/x_r) +
        amrex::Math::powi<2>((z - z_c)/z_r)
    );
    if (L <= one) {
        Real dT = bubble_temp_amp * (std::cos(PI*L) + one)/two;

        Real pot_temp_perturbed = (temp_hse+dT)*std::pow(p_0/hydrostatic_pressure(i,j,k), R_d/C_p);

        state_disturbance(i, j, k, ConsDensity_comp) = getRhoThetaFromPressure(hydrostatic_pressure(i,j,k)) / pot_temp_perturbed - hydrostatic_density(i,j,k);
    }
  });
