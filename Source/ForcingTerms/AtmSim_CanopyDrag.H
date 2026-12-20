#ifndef ATMSIM_CANOPY_DRAG_H_
#define ATMSIM_CANOPY_DRAG_H_

#include <memory>
#include <AMReX_MultiFab.H>

class CanopyDrag
{
public:

    explicit CanopyDrag (std::string canopyfile);

    CanopyDrag (std::string leaf_area_file,
                std::string tree_height_file,
                std::string drag_coeff_file,
                int tree_class = 1,
                amrex::Real leaf_area_peak = 0.8);

    CanopyDrag (std::string leaf_area_file,
                std::string tree_height_file,
                amrex::Real drag_coeff_const,
                int tree_class = 1,
                amrex::Real leaf_area_peak = 0.8);

    ~CanopyDrag () = default;

    void
    define_canopy_field (const amrex::BoxArray& ba,
                       const amrex::DistributionMapping& dm,
                       amrex::Geometry& geom,
                       amrex::MultiFab* z_phys_center,
                       amrex::MultiFab* z_phys_nd,
                       bool need_leaf_area_field,
                       int level);

    amrex::MultiFab*
    fetch_drag_field () { return m_canopy_drag.get(); }

    amrex::MultiFab*
    fetch_leaf_area_field () { return m_leaf_area_field.get(); }

private:
    bool m_use_grid_data{false};

    bool m_need_leaf_area_field{true};

    bool m_use_const_drag_coeff{false};
    amrex::Real m_drag_coeff_const{0.0};

    amrex::Vector<amrex::Real> m_type_canopy;
    amrex::Vector<amrex::Real> m_x_canopy;
    amrex::Vector<amrex::Real> m_y_canopy;
    amrex::Vector<amrex::Real> m_height_canopy;
    amrex::Vector<amrex::Real> m_diameter_canopy;
    amrex::Vector<amrex::Real> m_drag_coeff_canopy;
    amrex::Vector<amrex::Real> m_leaf_area_canopy;
    amrex::Vector<amrex::Real> m_leaf_area_peak_canopy;

    struct SourceGrid {
        amrex::Vector<amrex::Real> leaf_area;
        amrex::Vector<amrex::Real> canopy_height;
        amrex::Vector<amrex::Real> drag_coeff;
        int nx{0};
        int ny{0};
        amrex::Real dx{0.0};
        amrex::Real dy{0.0};
        amrex::Real x0{0.0};
        amrex::Real y0{0.0};
    };
    SourceGrid m_source_grid;

    int m_tree_class{1};
    amrex::Real m_leaf_area_peak{0.8};
    amrex::Real m_leaf_area_norm{1.0};

    std::unique_ptr<amrex::MultiFab> m_canopy_drag;

    std::unique_ptr<amrex::MultiFab> m_leaf_area_field;

    void load_netcdf_grid (const std::string& filename,
                           const std::string& varname,
                           amrex::Vector<amrex::Real>& data,
                           int& nx, int& ny,
                           amrex::Real& dx, amrex::Real& dy,
                           amrex::Real& xmin, amrex::Real& ymin);

};
#endif
