    ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
    {
        state_disturbance(i, j, k, RhoPotTemp_comp) = std::pow(one,one/Gamma) * amrex::Real(101325.0) / amrex::Real(287.0)
                                           - getRhoThetaFromPressure(hydrostatic_pressure(i,j,k));
    });
