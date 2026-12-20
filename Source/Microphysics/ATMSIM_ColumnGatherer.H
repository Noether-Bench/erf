
#ifndef ATMSIM_COLUMNGATHERER_H
#define ATMSIM_COLUMNGATHERER_H

#include <array>
#include <memory>

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>

class ColumnGatherer
{
public:
    using SharedFabHandle = std::shared_ptr<amrex::MultiFab>;

    void define (const amrex::BoxArray& ba, const amrex::Box& domain);

    [[nodiscard]] bool is_gather_required () const { return m_is_gather_required; }

    [[nodiscard]] bool is_full_column_layout () const { return m_is_full_column_layout; }

    template <std::size_t N>
    void gather (std::array<SharedFabHandle,N>& vars, std::array<SharedFabHandle,N>& saved) const
    {
        for (std::size_t n = 0; n < N; ++n) {
            saved[n] = vars[n];
            if (vars[n]) { vars[n] = gather_single_field(*vars[n]); }
        }
    }

    template <std::size_t N>
    void scatter (std::array<SharedFabHandle,N>& vars, std::array<SharedFabHandle,N>& saved) const
    {
        for (std::size_t n = 0; n < N; ++n) {
            if (saved[n]) { saved[n]->ParallelCopy(*vars[n], 0, 0, vars[n]->nComp()); }
            vars[n] = saved[n];
            saved[n].reset();
        }
    }

    [[nodiscard]] SharedFabHandle gather_single_field (const amrex::MultiFab& src) const;

    [[nodiscard]] std::unique_ptr<amrex::MultiFab> gather_node_centered (const amrex::MultiFab* src) const;

    [[nodiscard]] std::unique_ptr<amrex::iMultiFab> gather_int_field (const amrex::iMultiFab* src) const;

private:
    bool m_is_gather_required = false;
    bool m_is_full_column_layout = true;
    amrex::BoxArray m_column_boxes;
    amrex::DistributionMapping m_column_dmap;
};

#endif
