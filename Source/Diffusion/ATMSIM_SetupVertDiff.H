    const auto& dom_lo = lbound(domain);
    const auto& dom_hi = ubound(domain);
    amrex::ignore_unused(dom_lo, dom_hi);

    DiffusionSettings diffusionSettings = solveConfig.diffusionSettings;
    TurbulenceConfig turbSettings = solveConfig.turbSettings[level];

    bool const_diff_mode  = (diffusionSettings.transport_coeff_mode == TransportCoeffMode::ThermalDiffusivity);
    bool turbulence_on   = turbSettings.use_eddy_diffusivity;

    Vector<Real> prim_mol_diff = VertPrimDiffCoeffs(diffusionSettings);

    Vector<int> turb_diff_comp_z(NPRIMITIVE_max, EddyCoeffIds::Q_v);
    turb_diff_comp_z[PrimPotTemp_comp] = EddyCoeffIds::PotTemp_v;
    turb_diff_comp_z[PrimTurbEnergy_comp]    = EddyCoeffIds::TurbEnergy_v;
    for (int ns = 0; ns < NTRACERS; ++ns) {
        turb_diff_comp_z[PrimTracer_comp + ns] = EddyCoeffIds::Tracer_v;
    }

    Gpu::AsyncVector<Real> eff_diffusivity_d;
    Gpu::AsyncVector<int>  eddy_index_z_d;
    eff_diffusivity_d.resize(prim_mol_diff.size());
    eddy_index_z_d.resize(turb_diff_comp_z.size());

    Gpu::copy(Gpu::hostToDevice, prim_mol_diff.begin()    , prim_mol_diff.end()    , eff_diffusivity_d.begin());
    Gpu::copy(Gpu::hostToDevice, turb_diff_comp_z.begin(), turb_diff_comp_z.end(), eddy_index_z_d.begin());

    [[maybe_unused]] Real* d_effective_diffusivity     = eff_diffusivity_d.data();
    [[maybe_unused]] int*  d_turb_diff_comp_z = eddy_index_z_d.data();
