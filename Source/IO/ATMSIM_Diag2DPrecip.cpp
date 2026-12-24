#include "ATMSIM_Diag2DPrecip.H"

#include <AMReX.H>
#include <AMReX_Gpu.H>

using namespace amrex;

namespace plotfile_slab
{

namespace
{

bool rain_species_present (const MoistureSlots& humid_indices) noexcept
{
    return humid_indices.qr >= 0;
}

bool snow_species_present (const MoistureSlots& humid_indices) noexcept
{
    return humid_indices.qs >= 0;
}

bool graupel_species_present (const MoistureSlots& humid_indices) noexcept
{
    return humid_indices.qg >= 0;
}

bool any_precip_species_present (const MoistureSlots& humid_indices) noexcept
{
    return rain_species_present(humid_indices)
        || snow_species_present(humid_indices)
        || graupel_species_present(humid_indices);
}

const SfcPrecipAccumField* first_present_source (const SfcPrecipAccumFields& sources) noexcept
{
    if (sfc_precip_has_source(sources.total))   return &sources.total;
    if (sfc_precip_has_source(sources.rainfall_src))    return &sources.rainfall_src;
    if (sfc_precip_has_source(sources.snowfall_src))    return &sources.snowfall_src;
    if (sfc_precip_has_source(sources.soft_ice)) return &sources.soft_ice;
    if (sfc_precip_has_source(sources.hard_ice))    return &sources.hard_ice;
    return nullptr;
}

}

bool
is_precip_accum_id (DiagnosticKey id) noexcept
{
    switch (id) {
    case DiagnosticKey::FalloutTotalAccumulated:
    case DiagnosticKey::FalloutRainAccumulated:
    case DiagnosticKey::FalloutSnowAccumulated:
    case DiagnosticKey::FalloutGraupelAccumulated:
    case DiagnosticKey::FalloutHailAccumulated:
    case DiagnosticKey::FalloutFrozenAccumulated:
        return true;
    default:
        return false;
    }
}

bool
is_precip_accum_label (const std::string& name)
{
    const auto* descriptor = lookup_diagnostic(name);
    return descriptor && is_precip_accum_id(descriptor->id);
}

bool
precip_accum_supported (DiagnosticKey id,
                                    const MoistureSlots& humid_indices) noexcept
{
    const bool any_precip_active = any_precip_species_present(humid_indices);

    switch (id) {
    case DiagnosticKey::FalloutTotalAccumulated:
    case DiagnosticKey::FalloutFrozenAccumulated:
        return any_precip_active;
    case DiagnosticKey::FalloutRainAccumulated:
        return rain_species_present(humid_indices);
    case DiagnosticKey::FalloutSnowAccumulated:
        return snow_species_present(humid_indices);
    case DiagnosticKey::FalloutGraupelAccumulated:
        return graupel_species_present(humid_indices);
    case DiagnosticKey::FalloutHailAccumulated:
        return false;
    default:
        return false;
    }
}

PrecipAccumSelection
pick_precip_accum_comps (const amrex::Vector<std::string>& plot_var_list,
                                                const SfcPrecipAccumFields& sources)
{
    PrecipAccumSelection selected;

    for (int dst_comp = 0; dst_comp < static_cast<int>(plot_var_list.size()); ++dst_comp) {
        const auto* descriptor = lookup_diagnostic(plot_var_list[dst_comp]);
        if (!descriptor || !is_precip_accum_id(descriptor->id)) {
            continue;
        }

        const bool has_total_precip = sfc_precip_has_total_source(sources);
        const bool has_liquid = sfc_precip_has_source(sources.rainfall_src);

        const bool diag_input_ready =
            (descriptor->id == DiagnosticKey::FalloutTotalAccumulated)
                ? sfc_precip_has_any_source(sources)
                : (descriptor->id == DiagnosticKey::FalloutRainAccumulated)
                    ? (has_liquid || has_total_precip)
                    : (descriptor->id == DiagnosticKey::FalloutSnowAccumulated)
                        ? sfc_precip_has_source(sources.snowfall_src)
                        : (descriptor->id == DiagnosticKey::FalloutGraupelAccumulated)
                            ? sfc_precip_has_source(sources.soft_ice)
                            : (descriptor->id == DiagnosticKey::FalloutHailAccumulated)
                                ? sfc_precip_has_source(sources.hard_ice)
                                : (descriptor->id == DiagnosticKey::FalloutFrozenAccumulated)
                                    ? sfc_precip_has_any_frozen_source(sources)
                                    : false;

        if (!diag_input_ready) {
            continue;
        }

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(selected.n < MaxPrecipAccumSlots,
            "too many precipitation accumulation components requested (is a name repeated?)");
        selected.dst_comp[selected.n] = dst_comp;
        selected.id[selected.n] = descriptor->id;
        ++selected.n;
    }

    return selected;
}

void
write_precip_accum_fields (MultiFab& dst,
                                  const SfcPrecipAccumFields& sources,
                                  const PrecipAccumSelection& selected,
                                  const int klo)
{
    if (selected.n == 0) {
        return;
    }

    AMREX_ALWAYS_ASSERT(selected.n >= 0);
    AMREX_ALWAYS_ASSERT(selected.n <= MaxPrecipAccumSlots);

    for (int n = 0; n < selected.n; ++n) {
        AMREX_ALWAYS_ASSERT(selected.dst_comp[n] >= 0);
        AMREX_ALWAYS_ASSERT(selected.dst_comp[n] < dst.nComp());
        dst.setVal(0.0, selected.dst_comp[n], 1, 0);
    }

    if (!sfc_precip_has_any_source(sources)) {
        return;
    }

    const SfcPrecipAccumField* anchor = first_present_source(sources);
    AMREX_ALWAYS_ASSERT(anchor != nullptr);
    const MultiFab& driver_mf = *anchor->accum;
    const bool total_source_present = sfc_precip_has_source(sources.total);
    const bool rain_source_present = sfc_precip_has_source(sources.rainfall_src);
    const bool snow_source_present = sfc_precip_has_source(sources.snowfall_src);
    const bool graupel_source_present = sfc_precip_has_source(sources.soft_ice);
    const bool hail_source_present = sfc_precip_has_source(sources.hard_ice);
    const amrex::Real total_to_kgm2 = sources.total.scale_to_kg_m2;
    const amrex::Real rain_to_kgm2 = sources.rainfall_src.scale_to_kg_m2;
    const amrex::Real snow_to_kgm2 = sources.snowfall_src.scale_to_kg_m2;
    const amrex::Real graupel_to_kgm2 = sources.soft_ice.scale_to_kg_m2;
    const amrex::Real hail_to_kgm2 = sources.hard_ice.scale_to_kg_m2;
    const bool rest_all_ice = sources.rest_ice_flag && total_source_present;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!rest_all_ice || rain_source_present,
        "write_precip_accum_fields: rest_ice_flag needs a rainfall_src accumulator");

    for (MFIter mfi(driver_mf, TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();
        const auto target_arr = dst.array(mfi);
        const auto total_accum_arr = total_source_present ? sources.total.accum->const_array(mfi) : Array4<const Real>{};
        const auto rain_src_view = rain_source_present ? sources.rainfall_src.accum->const_array(mfi) : Array4<const Real>{};
        const auto snow_src_view = snow_source_present ? sources.snowfall_src.accum->const_array(mfi) : Array4<const Real>{};
        const auto graupel_surface_arr = graupel_source_present ? sources.soft_ice.accum->const_array(mfi) : Array4<const Real>{};
        const auto hail_accum_arr = hail_source_present ? sources.hard_ice.accum->const_array(mfi) : Array4<const Real>{};

        ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
        {
            if (k != klo) {
                return;
            }

            const amrex::Real total_kgm2 =
                total_source_present ? total_accum_arr(i, j, k, 0) * total_to_kgm2 : amrex::Real(0.0);
            const amrex::Real rain_kgm2 =
                rain_source_present ? rain_src_view(i, j, k, 0) * rain_to_kgm2 : amrex::Real(0.0);
            const amrex::Real snowfall_src =
                snow_source_present ? snow_src_view(i, j, k, 0) * snow_to_kgm2 : amrex::Real(0.0);
            const amrex::Real soft_ice =
                graupel_source_present ? graupel_surface_arr(i, j, k, 0) * graupel_to_kgm2 : amrex::Real(0.0);
            const amrex::Real hard_ice =
                hail_source_present ? hail_accum_arr(i, j, k, 0) * hail_to_kgm2 : amrex::Real(0.0);
            const amrex::Real solid_precip = rest_all_ice ? total_kgm2 - rain_kgm2
                                                   : snowfall_src + soft_ice + hard_ice;
            const amrex::Real total = total_source_present ? total_kgm2 : rain_kgm2 + solid_precip;
            const amrex::Real rainfall_src = rain_source_present ? rain_kgm2
                                                     : amrex::max(amrex::Real(0.0), total - solid_precip);

            for (int n = 0; n < selected.n; ++n) {
                switch (selected.id[n]) {
                case DiagnosticKey::FalloutTotalAccumulated:
                    target_arr(i, j, 0, selected.dst_comp[n]) = total;
                    break;
                case DiagnosticKey::FalloutRainAccumulated:
                    target_arr(i, j, 0, selected.dst_comp[n]) = rainfall_src;
                    break;
                case DiagnosticKey::FalloutSnowAccumulated:
                    target_arr(i, j, 0, selected.dst_comp[n]) = snowfall_src;
                    break;
                case DiagnosticKey::FalloutGraupelAccumulated:
                    target_arr(i, j, 0, selected.dst_comp[n]) = soft_ice;
                    break;
                case DiagnosticKey::FalloutHailAccumulated:
                    target_arr(i, j, 0, selected.dst_comp[n]) = hard_ice;
                    break;
                case DiagnosticKey::FalloutFrozenAccumulated:
                    target_arr(i, j, 0, selected.dst_comp[n]) = solid_precip;
                    break;
                default:
                    break;
                }
            }
        });
    }
}

}
