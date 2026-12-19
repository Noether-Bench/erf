#ifndef ATMSIM_MOISTUTILS_H_
#define ATMSIM_MOISTUTILS_H_

#include "ATMSIM_STATE_LAW.H"
#include "ATMSIM_SaturationUtils.H"
#include "AtmSim_MicrophysicsConstants.H"
#include "AtmSim_Constants.H"


AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
void FetchMoistureSpecies (int i, int j, int k,
                      const amrex::Array4<amrex::Real const>& cell_values,
                      amrex::Real& qv,
                      amrex::Real& liquid_mixing,
                      amrex::Real& ice_mixing,
                      const MoistureSlots& humid_indices)
{
    qv = zero; liquid_mixing = zero; ice_mixing = zero;

    if (humid_indices.qv >= 0) {
        qv = cell_values(i,j,k,humid_indices.qv)/cell_values(i,j,k,ConsDensity_comp);
    }

    if (humid_indices.qc >= 0) {
        liquid_mixing = cell_values(i,j,k,humid_indices.qc)/cell_values(i,j,k,ConsDensity_comp);
    }

    if (humid_indices.qi >= 0) {
        ice_mixing = cell_values(i,j,k,humid_indices.qi)/cell_values(i,j,k,ConsDensity_comp);
    }

    if (humid_indices.qr >= 0) {
        liquid_mixing += cell_values(i,j,k,humid_indices.qr)/cell_values(i,j,k,ConsDensity_comp);
    }
    if (humid_indices.qs >= 0) {
        ice_mixing += cell_values(i,j,k,humid_indices.qs)/cell_values(i,j,k,ConsDensity_comp);
    }
    if (humid_indices.qg >= 0) {
        ice_mixing += cell_values(i,j,k,humid_indices.qg)/cell_values(i,j,k,ConsDensity_comp);
    }
}

struct CloudSpecies {
    amrex::Real qv;
    amrex::Real liquid_mixing;
    amrex::Real ice_mixing;
};

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
CloudSpecies FetchCloudSpecies (int i, int j, int k,
                                const amrex::Array4<amrex::Real const>& cell_values,
                                const MoistureSlots& humid_indices)
{
    const amrex::Real rho = cell_values(i,j,k,ConsDensity_comp);
    CloudSpecies q;
    q.qv            = (humid_indices.qv >= 0) ? cell_values(i,j,k,humid_indices.qv) / rho : zero;
    q.liquid_mixing = (humid_indices.qc >= 0) ? cell_values(i,j,k,humid_indices.qc) / rho : zero;
    q.ice_mixing    = (humid_indices.qi >= 0) ? cell_values(i,j,k,humid_indices.qi) / rho : zero;
    return q;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real VirtualTheta (const amrex::Real& pottemp,
                                                const amrex::Real& qv,
                                                const amrex::Real& liquid_mixing,
                                                const amrex::Real& ice_mixing)
{
    amrex::Real cloud_total = liquid_mixing + ice_mixing;
    return pottemp * (one + virtual_temp_coef * qv - cloud_total);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real CellVirtualTheta (const int& i, const int& j, const int& k,
                       const amrex::Array4<amrex::Real const>& cell_values,
                       const MoistureSlots& humid_indices)
{
    amrex::Real pottemp = cell_values(i, j, k, RhoPotTemp_comp) / cell_values(i, j, k, ConsDensity_comp);

    amrex::Real qv, qcl, qci;
    FetchMoistureSpecies(i, j, k, cell_values, qv, qcl, qci, humid_indices);

    return VirtualTheta(pottemp, qv, qcl, qci);
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real LiquidWaterTheta (const amrex::Real& pottemp,
                                                    const amrex::Real& T,
                                                    const amrex::Real& liquid_mixing,
                                                    const amrex::Real& ice_mixing)
{
    return pottemp - (pottemp / T) * (L_v * liquid_mixing + latent_sublim * ice_mixing) / dry_spheat;
}

AMREX_GPU_DEVICE
AMREX_FORCE_INLINE
amrex::Real GetLiquidWaterPotTemp (const int& i, const int& j, const int& k,
                       const amrex::Array4<amrex::Real const>& cell_values,
                       const MoistureSlots& humid_indices)
{
    const auto [qv, qcl, qci] = FetchCloudSpecies(i, j, k, cell_values, humid_indices);

    amrex::Real pottemp = cell_values(i, j, k, RhoPotTemp_comp) / cell_values(i, j, k, ConsDensity_comp);

    amrex::Real T = getTempFromRhoRhoTheta(cell_values(i, j, k, ConsDensity_comp),
                                     cell_values(i, j, k, RhoPotTemp_comp),
                                     qv);

    return LiquidWaterTheta(pottemp, T, qcl, qci);
}

#endif
