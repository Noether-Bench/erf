#ifndef ATMSIM_AUXILIARY_MAPPED_TRANSPORT_H_
#define ATMSIM_AUXILIARY_MAPPED_TRANSPORT_H_

#include <AMReX_Array4.H>
#include <AMReX.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>

#include <array>
#include <memory>
#include <string>

namespace atmsim_ancillary {

struct FluxRateTag {};
struct AccumulatedFluxTag {};

template <typename Tag>
class StaggeredFaceField {
public:
    StaggeredFaceField () = default;
    StaggeredFaceField (const StaggeredFaceField&) = delete;
    StaggeredFaceField& operator= (const StaggeredFaceField&) = delete;
    StaggeredFaceField (StaggeredFaceField&&) noexcept = default;
    StaggeredFaceField& operator= (StaggeredFaceField&&) noexcept = default;

    void define (const amrex::BoxArray& cell_grids,
                 const amrex::DistributionMapping& dm,
                 const int ncomp,
                 const int ngrow = 0)
    {
        AMREX_ALWAYS_ASSERT(ncomp > 0);
        AMREX_ALWAYS_ASSERT(ngrow >= 0);
        m_ncomp = ncomp;
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            m_face_fields[static_cast<std::size_t>(dir)] = std::make_unique<amrex::MultiFab>(
                amrex::convert(cell_grids, amrex::IntVect::TheDimensionVector(dir)),
                dm, ncomp, ngrow);
        }
    }

    [[nodiscard]] bool is_defined () const noexcept { return m_ncomp > 0; }
    [[nodiscard]] int nComp () const noexcept { return m_ncomp; }

    amrex::MultiFab& dir (const int direction)
    {
        AMREX_ALWAYS_ASSERT(direction >= 0 && direction < AMREX_SPACEDIM);
        AMREX_ALWAYS_ASSERT(m_face_fields[static_cast<std::size_t>(direction)] != nullptr);
        return *m_face_fields[static_cast<std::size_t>(direction)];
    }

    const amrex::MultiFab& dir (const int direction) const
    {
        AMREX_ALWAYS_ASSERT(direction >= 0 && direction < AMREX_SPACEDIM);
        AMREX_ALWAYS_ASSERT(m_face_fields[static_cast<std::size_t>(direction)] != nullptr);
        return *m_face_fields[static_cast<std::size_t>(direction)];
    }

    void setVal (const amrex::Real value)
    {
        AMREX_ALWAYS_ASSERT(is_defined());
        for (auto& face : m_face_fields) { face->setVal(value); }
    }

private:
    std::array<std::unique_ptr<amrex::MultiFab>, AMREX_SPACEDIM> m_face_fields{};
    int m_ncomp{0};
};

using FaceFluxRate = StaggeredFaceField<FluxRateTag>;
using AccumulatedFaceFlux = StaggeredFaceField<AccumulatedFluxTag>;

bool SameBoxLayout (const amrex::MultiFab& lhs, const amrex::MultiFab& rhs);

bool SameHorizontalBoxes (const amrex::MultiFab& centered_field,
                           const amrex::MultiFab& horizontal_map);

template <typename Tag>
bool FaceLayoutMatchesCells (const StaggeredFaceField<Tag>& faces,
                                        const amrex::BoxArray& cell_grids,
                                        const amrex::DistributionMapping& dm)
{
    if (!faces.is_defined()) { return false; }
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        const auto& face = faces.dir(dir);
        if (face.boxArray() !=
                amrex::convert(cell_grids, amrex::IntVect::TheDimensionVector(dir)) ||
            face.DistributionMap() != dm) {
            return false;
        }
    }
    return true;
}

template <typename Tag>
bool FaceLayoutMatchesCells (const StaggeredFaceField<Tag>& faces,
                                        const amrex::MultiFab& cell)
{
    return FaceLayoutMatchesCells(faces, cell.boxArray(), cell.DistributionMap());
}

template <typename LeftTag, typename RightTag>
bool SameFaceLayout (const StaggeredFaceField<LeftTag>& lhs,
                           const StaggeredFaceField<RightTag>& rhs)
{
    if (!lhs.is_defined() || !rhs.is_defined()) { return false; }
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
        if (lhs.dir(dir).boxArray() != rhs.dir(dir).boxArray() ||
            lhs.dir(dir).DistributionMap() != rhs.dir(dir).DistributionMap()) {
            return false;
        }
    }
    return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
FaceFluxDivergence (const amrex::Real fx_hi,
                               const amrex::Real fx_lo,
                               const amrex::Real fy_hi,
                               const amrex::Real fy_lo,
                               const amrex::Real fz_hi,
                               const amrex::Real fz_lo,
                               const amrex::Real inv_cell_size,
                               const amrex::Real inv_spacing_y,
                               const amrex::Real inv_spacing_zeta) noexcept
{
    return (fx_hi - fx_lo) * inv_cell_size +
           (fy_hi - fy_lo) * inv_spacing_y +
           (fz_hi - fz_lo) * inv_spacing_zeta;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
OutflowDemandRate (const amrex::Real fx_hi,
                          const amrex::Real fx_lo,
                          const amrex::Real fy_hi,
                          const amrex::Real fy_lo,
                          const amrex::Real fz_hi,
                          const amrex::Real fz_lo,
                          const amrex::Real measure,
                          const amrex::Real density,
                          const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size) noexcept
{
    const amrex::Real outward =
        (amrex::max(fx_hi, amrex::Real(0.0)) +
         amrex::max(-fx_lo, amrex::Real(0.0))) * inv_cell_size[0] +
        (amrex::max(fy_hi, amrex::Real(0.0)) +
         amrex::max(-fy_lo, amrex::Real(0.0))) * inv_cell_size[1] +
        (amrex::max(fz_hi, amrex::Real(0.0)) +
         amrex::max(-fz_lo, amrex::Real(0.0))) * inv_cell_size[2];
    return outward / (measure * density);
}

bool BuildDryAirFaceRate (
    FaceFluxRate& rate,
    const amrex::MultiFab& x_momentum_arr,
    const amrex::MultiFab& y_momentum_arr,
    const amrex::MultiFab& omega,
    const amrex::MultiFab& ax,
    const amrex::MultiFab& ay,
    const amrex::MultiFab& az,
    const amrex::MultiFab& mf_u_yface,
    const amrex::MultiFab& mf_v_xface,
    const amrex::MultiFab& mx,
    const amrex::MultiFab& my,
    std::string& diagnostic);

bool CopyNativeDryAirRate (
    FaceFluxRate& rate,
    const amrex::MultiFab& x_momentum_arr,
    const amrex::MultiFab& y_momentum_arr,
    const amrex::MultiFab& rho_zface_store,
    std::string& diagnostic);

bool ComputeMaxOutgoingRate (
    const FaceFluxRate& rate,
    const amrex::MultiFab& measure,
    const amrex::MultiFab& conserved,
    int density_index,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size,
    amrex::Real& peak_rate,
    std::string& diagnostic);

bool FixedDtExceedsDonorLimit (double pinned_dt,
                                     amrex::Real peak_out_rate,
                                     double& donor_dt_cap) noexcept;

bool BuildCellMeasure (amrex::MultiFab& omega,
                             const amrex::MultiFab& detJ,
                             const amrex::MultiFab& mx,
                             const amrex::MultiFab& my,
                             std::string& diagnostic);

bool CheckPositiveFiniteComponent (const amrex::MultiFab& field,
                                      int component,
                                      std::string& diagnostic);

bool CheckFiniteComponent (const amrex::MultiFab& field,
                              int component,
                              std::string& diagnostic);

template <typename Tag>
void AddFaceFluxTendency (
    const StaggeredFaceField<Tag>& flux,
    const int flux_evaluator,
    const amrex::MultiFab& omega,
    const int omega_slot,
    amrex::MultiFab& update_field,
    const int update_slot,
    const amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>& inv_cell_size)
{
    AMREX_ALWAYS_ASSERT(flux.is_defined());
    AMREX_ALWAYS_ASSERT(flux_evaluator >= 0 && flux_evaluator < flux.nComp());
    AMREX_ALWAYS_ASSERT(omega_slot >= 0 && omega_slot < omega.nComp());
    AMREX_ALWAYS_ASSERT(update_slot >= 0 && update_slot < update_field.nComp());
    AMREX_ALWAYS_ASSERT(SameBoxLayout(omega, update_field));
    AMREX_ALWAYS_ASSERT(FaceLayoutMatchesCells(flux, update_field));

    for (amrex::MFIter mfi(update_field, amrex::TilingIfNotGPU()); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.tilebox();
        const auto fx = flux.dir(0).const_array(mfi);
        const auto fy = flux.dir(1).const_array(mfi);
        const auto fz = flux.dir(2).const_array(mfi);
        const auto measure = omega.const_array(mfi);
        const auto out = update_field.array(mfi);
        const auto dx = inv_cell_size[0];
        const auto dy = inv_cell_size[1];
        const auto dz = inv_cell_size[2];

        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            const amrex::Real div = FaceFluxDivergence(
                fx(i + 1, j, k, flux_evaluator), fx(i, j, k, flux_evaluator),
                fy(i, j + 1, k, flux_evaluator), fy(i, j, k, flux_evaluator),
                fz(i, j, k + 1, flux_evaluator), fz(i, j, k, flux_evaluator),
                dx, dy, dz);
            out(i, j, k, update_slot) = -div / measure(i, j, k, omega_slot);
        });
    }
}

amrex::Real MaxFaceDifference (const FaceFluxRate& lhs,
                                  int left_slot,
                                  const FaceFluxRate& rhs,
                                  int rhs_comp);

void AccumulateFaceFlux (AccumulatedFaceFlux& flux_tally,
                                 const FaceFluxRate& rate,
                                 amrex::Real weight);

}

#endif
