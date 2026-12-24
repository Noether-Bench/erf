    ParmParse problem_parms("prob");
    Real temp_disturb_amp = zero; problem_parms.query("temp_disturb_amp", temp_disturb_amp);

    ParallelForRNG(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k, const amrex::RandomEngine& engine) noexcept
    {
        Real uniform_draw = amrex::Random(engine);
        state_disturbance(i, j, k, RhoPotTemp_comp) = (uniform_draw*two - one)*temp_disturb_amp;
        state_disturbance(i, j, k, RhoPotTemp_comp) *= hydrostatic_density(i,j,k);
    });
