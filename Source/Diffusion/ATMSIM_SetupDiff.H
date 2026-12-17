#include "ATMSIM_SetupVertDiff.H"

    const Box zbx = surroundingNodes(bx,2);

    const Real inv_cell_size = reciprocalSpacing[0];
    const Real inv_spacing_y = reciprocalSpacing[1];
    const Box xbx = surroundingNodes(bx,0);
    const Box ybx = surroundingNodes(bx,1);

    [[maybe_unused]] const bool SurfaceLayer_xlo = use_SurfaceModel && FaceLayers[amrex::Orientation::xlo()] != nullptr;
    [[maybe_unused]] const bool SurfaceLayer_ylo = use_SurfaceModel && FaceLayers[amrex::Orientation::ylo()] != nullptr;
    [[maybe_unused]] const bool SurfaceLayer_zlo = use_SurfaceModel && FaceLayers[amrex::Orientation::zlo()] != nullptr;
    [[maybe_unused]] const bool SurfaceLayer_xhi = use_SurfaceModel && FaceLayers[amrex::Orientation::xhi()] != nullptr;
    [[maybe_unused]] const bool SurfaceLayer_yhi = use_SurfaceModel && FaceLayers[amrex::Orientation::yhi()] != nullptr;
    [[maybe_unused]] const bool SurfaceLayer_zhi = use_SurfaceModel && FaceLayers[amrex::Orientation::zhi()] != nullptr;

    [[maybe_unused]] const int last_comp   = start_comp + num_comp - 1;
    [[maybe_unused]] bool l_use_k_equation = turbSettings.use_k_equation;
    [[maybe_unused]] bool l_implicit_dissipation = turbSettings.use_k_equation && turbSettings.implicit_tke_sink;
    [[maybe_unused]] bool l_use_pbl_scheme = turbSettings.use_pbl_turb_energy;

    [[maybe_unused]] const bool use_ref_potential = (turbSettings.theta_ref_scale > 0);
    [[maybe_unused]] const Real inv_potential_ref = one / amrex::max(turbSettings.theta_ref_scale, std::numeric_limits<Real>::min());
    [[maybe_unused]] const Real l_inv_potential0 = (use_ref_potential) ? inv_potential_ref : one;

    Vector<int> turb_diff_comp_x(NPRIMITIVE_max, EddyCoeffIds::Q_h);
    turb_diff_comp_x[PrimPotTemp_comp] = EddyCoeffIds::PotTemp_h;
    turb_diff_comp_x[PrimTurbEnergy_comp]    = EddyCoeffIds::TurbEnergy_h;
    for (int n = 0; n < NTRACERS; ++n) {
        turb_diff_comp_x[PrimTracer_comp + n] = EddyCoeffIds::Tracer_h;
    }
    Vector<int> turb_diff_comp_y(turb_diff_comp_x);

    AMREX_ALWAYS_ASSERT(turb_diff_comp_x.size() == turb_diff_comp_z.size());
    AMREX_ALWAYS_ASSERT(turb_diff_comp_x.size() == prim_mol_diff.size());
    AMREX_ALWAYS_ASSERT(last_comp-1 < static_cast<int>(prim_mol_diff.size()));

    Gpu::AsyncVector<int>  eddy_index_x_d;
    Gpu::AsyncVector<int>  eddy_index_y_d;

    eddy_index_x_d.resize(turb_diff_comp_x.size());
    eddy_index_y_d.resize(turb_diff_comp_y.size());

    Gpu::copy(Gpu::hostToDevice, turb_diff_comp_x.begin(), turb_diff_comp_x.end(), eddy_index_x_d.begin());
    Gpu::copy(Gpu::hostToDevice, turb_diff_comp_y.begin(), turb_diff_comp_y.end(), eddy_index_y_d.begin());

    [[maybe_unused]] int*  d_eddy_index_x = eddy_index_x_d.data();
    [[maybe_unused]] int*  d_eddy_index_y = eddy_index_y_d.data();
