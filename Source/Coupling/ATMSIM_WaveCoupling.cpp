#include <ATMSIM.H>
#include <AtmSim_NumConst.H>

#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

#include <cmath>
#include <string>

using namespace amrex;

void
ATMSIM::EnableExternalWaves ()
{
    if (finest_level >= 0) {
        Abort("ATMSIM::EnableExternalWaves must be called before InitData: the wave "
              "fields are allocated when level 0 is built");
    }
    m_driver_provides_waves = true;
}

void
ATMSIM::SetWaveInputs (const MultiFab& hs, const MultiFab& wave_length_field)
{
    store_wave_coupling_inputs(0, hs, wave_length_field);
}

void
ATMSIM::FetchWaveFields (const MultiFab*& hs, const MultiFab*& wave_length_field) const
{
    hs    = (!sig_wave_height.empty()) ? sig_wave_height[0].get() : nullptr;
    wave_length_field = (!WaveLength.empty()) ? WaveLength[0].get() : nullptr;
}

void
ATMSIM::DeriveWaveWindForcing (MultiFab& wind_speed_mf, MultiFab& wind_bearing_mf) const
{
    wave_wind_forcing(0, wind_speed_mf, wind_bearing_mf);
}

void
ATMSIM::store_wave_coupling_inputs (int lev, const MultiFab& hs, const MultiFab& wave_length_field)
{
    if (!sig_wave_height[lev] || !WaveLength[lev]) {
        Abort("ATMSIM: no wave fields are allocated at level " + std::to_string(lev) +
              "; call EnableExternalWaves before InitData");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hs.boxArray().contains(sig_wave_height[lev]->boxArray()) &&
                                     wave_length_field.boxArray().contains(WaveLength[lev]->boxArray()),
        "ATMSIM: the wave fields handed in do not cover the 2D domain of the level");

    sig_wave_height[lev]->ParallelCopy(hs);
    sig_wave_height[lev]->FillBoundary(geom[lev].periodicity());
    WaveLength[lev]->ParallelCopy(wave_length_field);
    WaveLength[lev]->FillBoundary(geom[lev].periodicity());
}

void
ATMSIM::wave_wind_forcing (int lev, MultiFab& wind_speed_mf, MultiFab& wind_bearing_mf) const
{
    if (solveConfig.grid_kind != MeshType::UniformSpacing) {
        Abort("The wind for the wave model needs a uniform dz (no terrain, no stretching)");
    }

    const Real dz = geom[lev].CellSize(2);
    int ten_m_level = 0;
    if (dz < Real(10.0)) {
        ten_m_level = static_cast<int>(std::floor(Real(10.0) / dz - half_value));
    }
    if (ten_m_level > geom[lev].Domain().bigEnd(2)) {
        Abort("The 10 m reference height of the wave-model wind lies above the top of the "
              "domain at level " + std::to_string(lev));
    }

    wind_speed_mf.define(ba2d[lev], dmap[lev], 1, 0);
    wind_bearing_mf.define  (ba2d[lev], dmap[lev], 1, 0);

    const MultiFab& xvel = vars_next[lev][Vars::xvel];
    const MultiFab& yvel = vars_next[lev][Vars::yvel];

    for (MFIter mfi(wind_speed_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const Box& b3 = xvel.box(mfi.index());
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(b3.smallEnd(2) <= ten_m_level && b3.bigEnd(2) >= ten_m_level,
            "The wind for the wave model needs each box to span the 10 m reference plane");

        const Box bx = mfi.tilebox();
        auto const& ux  = xvel.const_array(mfi);
        auto const& vy  = yvel.const_array(mfi);
        auto const& spd = wind_speed_mf.array(mfi);
        auto const& dir = wind_bearing_mf.array(mfi);
        const int kr = ten_m_level;
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int n) noexcept
        {
            Real u = half_value * (ux(i,j,kr) + ux(i+1,j,kr));
            Real v = half_value * (vy(i,j,kr) + vy(i,j+1,kr));
            if (u == Real(0.0)) { u = Real(1.e-15); }
            spd(i,j,n) = std::sqrt(u*u + v*v);
            dir(i,j,n) = (u < Real(0.0)) ? PI + std::atan(v/u) : std::atan(v/u);
        });
    }
}
