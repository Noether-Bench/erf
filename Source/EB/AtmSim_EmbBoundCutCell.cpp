#include <AMReX_Print.H>
#include <AtmSim_EmbBoundCutCell.H>

using namespace amrex;

#ifndef AMREX_USE_GPU
void
cut_cell_geometry_::
debug ( int const a_face ) {

  amrex::Print() << "\n\nDEBUG THIS "
    << "--------------------------------------"
    << "\nisCovered?       " << isCovered()
    << "\nisRegular?       " << isRegular()
    << "\nisSingleValued?  " << isSingleValued()
    << "\n";

  if ( isCovered() || isRegular() ) { return; }

  amrex::RealVect v0(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  amrex::RealVect v7(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));

  amrex::Print() << "\n"
          << "lo:     " << v0 << '\n'
          << "hi:     " << v7 << '\n'
          << "p:      " << m_facet_point << '\n'
          << "n:      " << m_facet_normal << '\n'
          << "invert? " << m_flip_weight << "\n\n";

  amrex::Print() << "Edge intersections:\n";
  calc_edge_crossings();
  amrex::Print() << '\n';

  if ( a_face == -1 || a_face == 1 ) { m_face_poly1.report(1, v0); }
  if ( a_face == -1 || a_face == 2 ) { m_face_poly2.report(2, v0); }
  if ( a_face == -1 || a_face == 3 ) { m_face_poly3.report(3, v0); }
  if ( a_face == -1 || a_face == 4 ) { m_face_poly4.report(4, v0); }
  if ( a_face == -1 || a_face == 5 ) { m_face_poly5.report(5, v0); }
  if ( a_face == -1 || a_face == 6 ) { m_face_poly6.report(6, v0); }
  if ( a_face == -1 || a_face == 7 ) { m_face_poly7.report(7, v0); }
}
#endif
