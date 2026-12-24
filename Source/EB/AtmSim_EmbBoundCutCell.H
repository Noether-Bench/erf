#ifndef ATMSIM_EB_CUT_CELL_H_
#define ATMSIM_EB_CUT_CELL_H_

#include <AMReX_REAL.H>
#include <AMReX_Array.H>
#include <AMReX_RealBox.H>
#include <AMReX_RealVect.H>
#include <AMReX_Algorithm.H>
#include <AMReX_EBCellFlag.H>
#include <AMReX_GpuPrint.H>

#include "ATMSIM_EBPolygon.H"
#include "AtmSim_NumConst.H"

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int
find_plane_edge_crossing ( amrex::RealVect const& a_facet_point,
                       amrex::RealVect const& a_facet_normal,
                       amrex::RealVect const& a_edge_start,
                       amrex::RealVect const& a_edge_end,
                       amrex::RealVect& a_crossing_point,
                       amrex::Real& a_crossing_distance )
{
  amrex::RealVect const edge(a_edge_end - a_edge_start);
  amrex::Real const edge_span = edge.vectorLength();

  AMREX_ALWAYS_ASSERT(edge_span > zero);

  amrex::RealVect edge_direction = edge / edge_span;

  amrex::Real facet_edge_dot = a_facet_normal.dotProduct(edge_direction);

  if ( amrex::Math::abs(facet_edge_dot) < amrex::Real(10.0) * std::numeric_limits<amrex::Real>::epsilon() )
  { return 0; }

  a_crossing_distance = a_facet_normal.dotProduct(a_facet_point)
                      - a_facet_normal.dotProduct(a_edge_start);
  a_crossing_distance /= facet_edge_dot;

  a_crossing_point = a_edge_start + a_crossing_distance*edge_direction;

  if (zero <= a_crossing_distance && a_crossing_distance <= edge_span) { return 1;}

  return 0;
}

class cut_cell_geometry_ {

  public:

    AMREX_GPU_HOST_DEVICE
    cut_cell_geometry_ ( amrex::EBCellFlag const& a_cell_flag,
                   amrex::RealBox    const& a_cell_bounds,
                   amrex::RealVect   const& a_point,
                   amrex::RealVect   const& a_normal );

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool isCovered () const noexcept { return m_eb_cell_status.isCovered(); }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool isRegular () const noexcept { return m_eb_cell_status.isRegular(); }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool isSingleValued () const noexcept { return m_eb_cell_status.isSingleValued(); }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void set_covered () {
      m_eb_cell_status.setCovered();
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void set_regular () {

      m_eb_cell_status.setRegular();

      m_face_poly1.assign_face_area( m_cell_bounds.length(0)*m_cell_bounds.length(1) );
      m_face_poly3.assign_face_area( m_cell_bounds.length(0)*m_cell_bounds.length(1) );

      m_face_poly2.assign_face_area( m_cell_bounds.length(1)*m_cell_bounds.length(2) );
      m_face_poly4.assign_face_area( m_cell_bounds.length(1)*m_cell_bounds.length(2) );

      m_face_poly5.assign_face_area( m_cell_bounds.length(0)*m_cell_bounds.length(2) );
      m_face_poly6.assign_face_area( m_cell_bounds.length(0)*m_cell_bounds.length(2) );

      m_face_poly7.assign_face_area(amrex::Real(0));

    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real volume () const {

      if (m_eb_cell_status.isCovered() ) { return zero; }
      if (m_eb_cell_status.isRegular() ) { return m_cell_bounds.volume(); }

      amrex::Real volume(zero);

      amrex::Real const* lo = m_cell_bounds.lo();
      amrex::RealVect v0(lo[0], lo[1], lo[2]);

      if (m_face_poly2.ok() ) { volume += m_face_poly2.area() * m_face_poly2.distance(v0); }
      if (m_face_poly3.ok() ) { volume += m_face_poly3.area() * m_face_poly3.distance(v0); }
      if (m_face_poly6.ok() ) { volume += m_face_poly6.area() * m_face_poly6.distance(v0); }
      if (m_face_poly7.ok() ) { volume += m_face_poly7.area() * m_face_poly7.distance(v0); }

      volume /= three;

      return m_flip_weight*volume + (one-m_flip_weight)*(m_cell_bounds.volume()-volume);
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real lowFaceArea ( int const idir ) const noexcept {
      AMREX_ASSERT( idir >=0 && idir < AMREX_SPACEDIM );
      if (m_eb_cell_status.isCovered() ) { return zero; }
      if (m_eb_cell_status.isRegular() ) { return m_low_faces[idir]->area(); }
      amrex::Real const area(m_low_faces[idir]->area());
      return m_flip_weight*area + (one-m_flip_weight)*(m_box_face_areas[idir] - area);
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real highFaceArea ( int const idir ) const noexcept {
      AMREX_ASSERT( idir >= 0 && idir < AMREX_SPACEDIM );
      if (m_eb_cell_status.isCovered() ) { return zero; }
      if (m_eb_cell_status.isRegular() ) { return m_high_faces[idir]->area(); }
      amrex::Real const area(m_high_faces[idir]->area());
      return m_flip_weight*area + (one-m_flip_weight)*(m_box_face_areas[idir] - area);
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real cutFaceArea () const noexcept {
      return m_face_poly7.area();
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect lowFaceCentroid ( int const idir ) const noexcept {
      AMREX_ASSERT( idir >=0 && idir < AMREX_SPACEDIM );
      amrex::RealVect cent = m_face_centroids[ m_low_face_ids[idir] ];
      if (m_eb_cell_status.isCovered() || m_eb_cell_status.isRegular() ) {
      } else {
        amrex::Real const face_part_area = m_low_faces[idir]->area();
        if (amrex::almostEqual(face_part_area,zero) || amrex::almostEqual(face_part_area, m_box_face_areas[idir]) ){
        } else {
          amrex::RealVect   cell_face_centroid = cent;
          amrex::RealVect   face_part_centroid = m_low_faces[idir]->find_centroid();
          amrex::Real const face_remainder_area = m_box_face_areas[idir] - face_part_area;
          cent = m_flip_weight * face_part_centroid + (one-m_flip_weight) * ((one+face_part_area/face_remainder_area)*cell_face_centroid - face_part_area/face_remainder_area*face_part_centroid);
        }
      }
      return cent;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect highFaceCentroid ( int const idir ) const noexcept {
      AMREX_ASSERT( idir >=0 && idir < AMREX_SPACEDIM );
      amrex::RealVect cent = m_face_centroids[ m_high_face_ids[idir] ];
      if (m_eb_cell_status.isCovered() || m_eb_cell_status.isRegular() ) {
      } else {
        amrex::Real const face_part_area = m_high_faces[idir]->area();
        if (amrex::almostEqual(face_part_area,zero) || amrex::almostEqual(face_part_area, m_box_face_areas[idir]) ){
        } else {
          amrex::RealVect   cell_face_centroid = cent;
          amrex::RealVect   face_part_centroid = m_high_faces[idir]->find_centroid();
          amrex::Real const face_remainder_area = m_box_face_areas[idir] - face_part_area;
          cent = m_flip_weight * face_part_centroid + (one-m_flip_weight) * ((one+face_part_area/face_remainder_area)*cell_face_centroid - face_part_area/face_remainder_area*face_part_centroid);
        }
      }
      return cent;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect cutFaceCentroid () const noexcept {
      amrex::RealVect cent{zero,zero,zero};
      if (m_eb_cell_status.isSingleValued()) {
        cent = m_face_poly7.find_centroid();
      }
      return cent;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect cutFaceNormal () const noexcept {
      amrex::RealVect normal{zero,zero,zero};
      if (m_eb_cell_status.isSingleValued()) {
        normal = m_facet_normal;
      }
      return normal;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect cellCentroid () const noexcept {
      amrex::RealVect vcent = m_cell_centroid;
      if (m_eb_cell_status.isSingleValued()) {
        amrex::Real xm = m_cell_bounds.lo(0);
        amrex::Real xp = m_cell_bounds.hi(0);
        amrex::Real ym = m_cell_bounds.lo(1);
        amrex::Real yp = m_cell_bounds.hi(1);
        amrex::Real zm = m_cell_bounds.lo(2);
        amrex::Real zp = m_cell_bounds.hi(2);

        amrex::Real axm = lowFaceArea(0);
        amrex::Real axp = highFaceArea(0);
        amrex::Real aym = lowFaceArea(1);
        amrex::Real ayp = highFaceArea(1);
        amrex::Real azm = lowFaceArea(2);
        amrex::Real azp = highFaceArea(2);

        amrex::Real barea = m_face_poly7.area();
        amrex::RealVect bcent = m_face_poly7.find_centroid();

        amrex::Real vol = volume();

        vcent[0] = half_value * ( - xm * xm * axm + xp * xp * axp + bcent[0] * bcent[0] * m_facet_normal[0] * barea ) / vol;
        vcent[1] = half_value * ( - ym * ym * aym + yp * yp * ayp + bcent[1] * bcent[1] * m_facet_normal[1] * barea ) / vol;
        vcent[2] = half_value * ( - zm * zm * azm + zp * zp * azp + bcent[2] * bcent[2] * m_facet_normal[2] * barea ) / vol;
      }
      return vcent;
    }

    void debug ( int const a_face = -1 );

  private:

    amrex::RealBox  const m_cell_bounds;
    amrex::RealVect const m_facet_point;
    amrex::RealVect const m_facet_normal;

    amrex::Real m_flip_weight;

    amrex::RealVect m_box_face_areas;

    amrex::EBCellFlag m_eb_cell_status;


    face_polygon_ m_face_poly1;
    face_polygon_ m_face_poly2;
    face_polygon_ m_face_poly3;
    face_polygon_ m_face_poly4;
    face_polygon_ m_face_poly5;
    face_polygon_ m_face_poly6;

    static int constexpr m_face_count = 6;
    amrex::Array<amrex::RealVect,m_face_count> m_face_centroids;
    amrex::RealVect m_cell_centroid;
    amrex::RealVect m_grid_spacing;

    face_polygon_ m_face_poly7;

    amrex::Array<face_polygon_ const* const,3> m_low_faces {&m_face_poly4, &m_face_poly5, &m_face_poly1};
    amrex::Array<face_polygon_ const* const,3> m_high_faces {&m_face_poly2, &m_face_poly6, &m_face_poly3};

    amrex::Array<int const,3> m_low_face_ids {3,4,0};
    amrex::Array<int const,3> m_high_face_ids {1,5,2};

    struct edge_hit_record;

    AMREX_GPU_HOST_DEVICE
    void calc_edge_crossings ();

    AMREX_GPU_HOST_DEVICE
    void fill_regular_cell_corners ();
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
cut_cell_geometry_::
cut_cell_geometry_ ( amrex::EBCellFlag const& a_cell_flag,
               amrex::RealBox    const& a_cell_bounds,
               amrex::RealVect   const& a_point,
               amrex::RealVect   const& a_normal )
  : m_cell_bounds(a_cell_bounds)
  , m_facet_point(a_point)
  , m_facet_normal(a_normal)
  , m_flip_weight(zero)
  , m_face_poly1(a_point, a_normal)
  , m_face_poly2(a_point, a_normal)
  , m_face_poly3(a_point, a_normal)
  , m_face_poly4(a_point, a_normal)
  , m_face_poly5(a_point, a_normal)
  , m_face_poly6(a_point, a_normal)
  , m_face_centroids({amrex::RealVect(zero), amrex::RealVect(zero), amrex::RealVect(zero),
                     amrex::RealVect(zero), amrex::RealVect(zero), amrex::RealVect(zero)})
{
  using namespace amrex;

  m_box_face_areas[0] = m_cell_bounds.length(1)*m_cell_bounds.length(2);
  m_box_face_areas[1] = m_cell_bounds.length(0)*m_cell_bounds.length(2);
  m_box_face_areas[2] = m_cell_bounds.length(0)*m_cell_bounds.length(1);

  amrex::RealVect v0(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  amrex::RealVect v1(m_cell_bounds.hi(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  amrex::RealVect v2(m_cell_bounds.lo(0), m_cell_bounds.hi(1), m_cell_bounds.lo(2));
  amrex::RealVect v3(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.hi(2));
  amrex::RealVect v4(m_cell_bounds.hi(0), m_cell_bounds.lo(1), m_cell_bounds.hi(2));
  amrex::RealVect v5(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.lo(2));
  amrex::RealVect v6(m_cell_bounds.lo(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));
  amrex::RealVect v7(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));


  m_face_centroids[0] = fourth * ( v0 + v2 + v5 + v1 );
  m_face_centroids[1] = fourth * ( v1 + v5 + v7 + v4 );
  m_face_centroids[2] = fourth * ( v3 + v4 + v7 + v6 );
  m_face_centroids[3] = fourth * ( v0 + v3 + v6 + v2 );
  m_face_centroids[4] = fourth * ( v0 + v1 + v4 + v3 );
  m_face_centroids[5] = fourth * ( v2 + v5 + v7 + v6 );


  m_cell_centroid[0] = half_value * ( m_cell_bounds.lo(0) + m_cell_bounds.hi(0) );
  m_cell_centroid[1] = half_value * ( m_cell_bounds.lo(1) + m_cell_bounds.hi(1) );
  m_cell_centroid[2] = half_value * ( m_cell_bounds.lo(2) + m_cell_bounds.hi(2) );


  m_grid_spacing[0] = m_cell_bounds.hi(0) - m_cell_bounds.lo(0);
  m_grid_spacing[1] = m_cell_bounds.hi(1) - m_cell_bounds.lo(1);
  m_grid_spacing[2] = m_cell_bounds.hi(2) - m_cell_bounds.lo(2);

  if (a_cell_flag.isCovered() ) {

    set_covered();

  } else if (a_cell_flag.isRegular() ) {

    set_regular();

  } else {

    amrex::RealVect c = half_value*(v0 + v7);
    amrex::RealVect e = v7 - c;

    amrex::Real r = e[0]*amrex::Math::abs(a_normal[0]) +
             e[1]*amrex::Math::abs(a_normal[1]) +
             e[2]*amrex::Math::abs(a_normal[2]);

    amrex::Real s = amrex::Math::abs(c.dotProduct(a_normal)
               - a_point.dotProduct(a_normal));

    if (s > r) {
      if ((a_normal.dotProduct(v0) - a_normal.dotProduct(a_point)) > zero)
      { set_covered(); } else { set_regular(); }
    } else { m_eb_cell_status.setSingleValued(); }
  }

  if ( m_eb_cell_status.isSingleValued() ) {

    m_flip_weight = ((m_facet_normal.dotProduct(v0) - m_facet_normal.dotProduct(m_facet_point)) > zero) ? zero : one;

    calc_edge_crossings();

  }

  m_face_poly1.define();
  m_face_poly2.define();
  m_face_poly3.define();
  m_face_poly4.define();
  m_face_poly5.define();
  m_face_poly6.define();
  m_face_poly7.define();

  if ( !m_eb_cell_status.isSingleValued() ) {
    fill_regular_cell_corners();
  }

}

struct cut_cell_geometry_::edge_hit_record
{
  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  edge_hit_record () = default;

  bool intersected{};
  bool start_on_plane{};
  bool end_on_plane{};
  amrex::RealVect vIP{};
  amrex::Real    hit_distance{};
  amrex::Real    edge_span{};

  AMREX_GPU_HOST_DEVICE
  AMREX_FORCE_INLINE
  void set (const amrex::RealVect& facet_point,
          const amrex::RealVect& eb_normal,
          const amrex::RealVect& seg_start,
          const amrex::RealVect& seg_end)
  {
    constexpr amrex::Real tol = amrex::Real(10)*machine_epsilon;
    amrex::RealVect seg_hit{seg_start};
    amrex::Real    plane_hit_distance = std::numeric_limits<amrex::Real>::quiet_NaN();
    intersected = find_plane_edge_crossing(
      facet_point, eb_normal, seg_start, seg_end, seg_hit, plane_hit_distance
    );
    vIP = seg_hit;
    hit_distance = plane_hit_distance;
    edge_span = (seg_start - seg_end).vectorLength();
    if (intersected) {
      start_on_plane = (amrex::Math::abs(plane_hit_distance) < tol);
      end_on_plane   = (amrex::Math::abs(edge_span - plane_hit_distance) < tol);
    } else {
      start_on_plane = false;
      end_on_plane   = false;
      hit_distance = amrex::Real(-1.0);
    }
  }
};

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
cut_cell_geometry_::
calc_edge_crossings ()
{
  using namespace amrex;

  amrex::RealVect v0(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  amrex::RealVect v1(m_cell_bounds.hi(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  amrex::RealVect v2(m_cell_bounds.lo(0), m_cell_bounds.hi(1), m_cell_bounds.lo(2));
  amrex::RealVect v3(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.hi(2));
  amrex::RealVect v4(m_cell_bounds.hi(0), m_cell_bounds.lo(1), m_cell_bounds.hi(2));
  amrex::RealVect v5(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.lo(2));
  amrex::RealVect v6(m_cell_bounds.lo(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));
  amrex::RealVect v7(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));


  bool trace_probe_match = ( Math::abs(m_facet_point[0]-Real(1.666667e-01))<Real(1.e-4) &&
                         Math::abs(m_facet_point[1]+Real(4.194018e-01))<Real(1.e-4) &&
                         Math::abs(m_facet_point[2]+Real(1.666667e-01))<Real(1.e-4) );
  const bool trace_face_poly1 = trace_probe_match && false;
  const bool trace_face_poly2 = trace_probe_match && false;
  const bool trace_face_poly3 = trace_probe_match && false;
  const bool trace_face_poly4 = trace_probe_match && false;
  const bool trace_face_poly5 = trace_probe_match && false;
  const bool trace_face_poly6 = trace_probe_match && false;
  const bool trace_face_poly7 = trace_probe_match && false;

  m_face_poly1.append_vertex(v0); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Initial: add v0 -> F1");
  m_face_poly4.append_vertex(v0); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Initial: add v0 -> F4");
  m_face_poly5.append_vertex(v0); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Initial: add v0 -> F5");

  int include_far_corner(1);

  amrex::RealVect vIP;
  amrex::Real hit_distance;

  amrex::Array<bool,8> corner_hit_flags{};


  amrex::Array<edge_hit_record,3> p1, p2, p3;
  edge_hit_record p4, p5, p6;

  p1[0].set(m_facet_point, m_facet_normal, v0, v1);
  p1[1].set(m_facet_point, m_facet_normal, v1, v4);
  p1[2].set(m_facet_point, m_facet_normal, v4, v7);

  p2[0].set(m_facet_point, m_facet_normal, v0, v2);
  p2[1].set(m_facet_point, m_facet_normal, v2, v5);
  p2[2].set(m_facet_point, m_facet_normal, v5, v7);

  p3[0].set(m_facet_point, m_facet_normal, v0, v3);
  p3[1].set(m_facet_point, m_facet_normal, v3, v6);
  p3[2].set(m_facet_point, m_facet_normal, v6, v7);

  p4.set(m_facet_point, m_facet_normal, v1, v5);

  p5.set(m_facet_point, m_facet_normal, v2, v6);

  p6.set(m_facet_point, m_facet_normal, v3, v4);


  {
    int cuts(0);
    for (int i = 0; i < 8; ++i) corner_hit_flags[i] = false;

    if (p1[0].intersected) {
      if (p1[0].start_on_plane) {
        m_face_poly1.append_vertex(v0); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v0 -> F1");
        m_face_poly4.append_vertex(v0); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v0 -> F4");
        m_face_poly5.append_vertex(v0); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v0 -> F5");
        m_face_poly7.append_vertex(v0); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v0 -> F7");
        if (!corner_hit_flags[0]) {
          corner_hit_flags[0] = true;
          ++cuts;
        }
      } else if (p1[0].end_on_plane) {
        m_face_poly1.append_vertex(v1); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v1 -> F1");
        m_face_poly2.append_vertex(v1); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v1 -> F2");
        m_face_poly5.append_vertex(v1); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v1 -> F5");
        m_face_poly7.append_vertex(v1); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add v1 -> F7");
        if (!corner_hit_flags[1]) {
          corner_hit_flags[1] = true;
          ++cuts;
        }
      } else {
        m_face_poly1.append_vertex(p1[0].vIP); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add vIP -> F1");
        m_face_poly5.append_vertex(p1[0].vIP); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add vIP -> F5");
        m_face_poly7.append_vertex(p1[0].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v0--v1: add vIP -> F7");
        ++cuts;
      }

    }

    if (cuts%2 == 0) {
      m_face_poly1.append_vertex(v1); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v0--v1, cuts-mod-2==0: add v1 -> F1");
      m_face_poly2.append_vertex(v1); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v0--v1, cuts-mod-2==0: add v1 -> F2");
      m_face_poly5.append_vertex(v1); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v0--v1, cuts-mod-2==0: add v1 -> F5");
    }

    if (p1[1].intersected) {
      if (p1[1].start_on_plane) {
        m_face_poly1.append_vertex(v1); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v1 -> F1");
        m_face_poly2.append_vertex(v1); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v1 -> F2");
        m_face_poly5.append_vertex(v1); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v1 -> F5");
        m_face_poly7.append_vertex(v1); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v1 -> F7");
        if (!corner_hit_flags[1]) {
          corner_hit_flags[1] = true;
          ++cuts;
        }
      } else if (p1[1].end_on_plane) {
        m_face_poly2.append_vertex(v4); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v4 -> F2");
        m_face_poly3.append_vertex(v4); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v4 -> F3");
        m_face_poly5.append_vertex(v4); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v4 -> F5");
        m_face_poly7.append_vertex(v4); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add v4 -> F7");
        if (!corner_hit_flags[4]) {
          corner_hit_flags[4] = true;
          ++cuts;
        }
      } else {
        m_face_poly2.append_vertex(p1[1].vIP); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add vIP -> F2");
        m_face_poly5.append_vertex(p1[1].vIP); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add vIP -> F5");
        m_face_poly7.append_vertex(p1[1].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v1--v4: add vIP -> F7");
        ++cuts;
      }

    }

    if (cuts%2 == 0) {
      m_face_poly2.append_vertex(v4); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v1--v4, cuts-mod-2==0: add v4 -> F2");
      m_face_poly3.append_vertex(v4); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v1--v4, cuts-mod-2==0: add v4 -> F3");
      m_face_poly5.append_vertex(v4); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v1--v4, cuts-mod-2==0: add v4 -> F5");
    }

    if (p1[2].intersected) {
      if (p1[2].start_on_plane) {
        m_face_poly2.append_vertex(v4); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v4 -> F2");
        m_face_poly3.append_vertex(v4); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v4 -> F3");
        m_face_poly5.append_vertex(v4); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v4 -> F5");
        m_face_poly7.append_vertex(v4); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v4 -> F7");
        if (!corner_hit_flags[4]) {
          corner_hit_flags[4] = true;
          ++cuts;
        }
      } else if (p1[2].end_on_plane) {
        m_face_poly2.append_vertex(v7); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v7 -> F2");
        m_face_poly3.append_vertex(v7); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v7 -> F3");
        m_face_poly6.append_vertex(v7); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v7 -> F6");
        m_face_poly7.append_vertex(v7); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add v7 -> F7");
        if (!corner_hit_flags[7]) {
          corner_hit_flags[7] = true;
          ++cuts;
        }
      } else {
        m_face_poly2.append_vertex(p1[2].vIP); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add vIP -> F2");
        m_face_poly3.append_vertex(p1[2].vIP); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add vIP -> F3");
        m_face_poly7.append_vertex(p1[2].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 1: v4--v7: add vIP -> F7");
        ++cuts;
      }

    }

    if (cuts == 2 && include_far_corner) {
      if (!find_plane_edge_crossing(m_facet_point, m_facet_normal, v0, v7, vIP, hit_distance)) {
        m_face_poly2.append_vertex(v7); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v4--v7, cuts == 2 && include_far_corner: add v7 -> F2");
        m_face_poly3.append_vertex(v7); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v4--v7, cuts == 2 && include_far_corner: add v7 -> F3");
        m_face_poly6.append_vertex(v7); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 1: after v4--v7, cuts == 2 && include_far_corner: add v7 -> F6");
        include_far_corner = 0;
      }
    }
  }

  if (p4.intersected) {
    if (p4.start_on_plane) {
      m_face_poly1.append_vertex(v1); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v1 -> F1");
      m_face_poly2.append_vertex(v1); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v1 -> F2");
      m_face_poly5.append_vertex(v1); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v1 -> F5");
      m_face_poly7.append_vertex(v1); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v1 -> F7");
    } else if (p4.end_on_plane) {
      m_face_poly1.append_vertex(v5); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v5 -> F1");
      m_face_poly2.append_vertex(v5); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v5 -> F2");
      m_face_poly6.append_vertex(v5); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v5 -> F6");
      m_face_poly7.append_vertex(v5); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add v5 -> F7");
    } else {
      m_face_poly1.append_vertex(p4.vIP); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add vIP -> F1");
      m_face_poly2.append_vertex(p4.vIP); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add vIP -> F2");
      m_face_poly7.append_vertex(p4.vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 4: v1--v5: add vIP -> F7");
    }
  }

  { int cuts(0);
    for (int i = 0; i < 8; ++i) corner_hit_flags[i] = false;

    if (p2[0].intersected) {
      if (p2[0].start_on_plane) {
        m_face_poly1.append_vertex(v0); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v0 -> F1");
        m_face_poly4.append_vertex(v0); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v0 -> F4");
        m_face_poly5.append_vertex(v0); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v0 -> F5");
        m_face_poly7.append_vertex(v0); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v0 -> F7");
        if (!corner_hit_flags[0]) {
          corner_hit_flags[0] = true;
          ++cuts;
        }
      } else if (p2[0].end_on_plane) {
        m_face_poly1.append_vertex(v2); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v2 -> F1");
        m_face_poly4.append_vertex(v2); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v2 -> F4");
        m_face_poly6.append_vertex(v2); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v2 -> F6");
        m_face_poly7.append_vertex(v2); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add v2 -> F7");
        if (!corner_hit_flags[2]) {
          corner_hit_flags[2] = true;
          ++cuts;
        }
      } else {
        m_face_poly1.append_vertex(p2[0].vIP); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add vIP -> F1");
        m_face_poly4.append_vertex(p2[0].vIP); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add vIP -> F4");
        m_face_poly7.append_vertex(p2[0].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v0--v2: add vIP -> F7");
        ++cuts;
      }

    }

    if (cuts%2 == 0) {
      m_face_poly1.append_vertex(v2); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v0--v2, cuts-mod-2==0: add v2 -> F1");
      m_face_poly4.append_vertex(v2); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v0--v2, cuts-mod-2==0: add v2 -> F4");
      m_face_poly6.append_vertex(v2); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v0--v2, cuts-mod-2==0: add v2 -> F6");
    }

    if (p2[1].intersected) {
      if (p2[1].start_on_plane) {
        m_face_poly1.append_vertex(v2); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v2 -> F1");
        m_face_poly4.append_vertex(v2); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v2 -> F4");
        m_face_poly6.append_vertex(v2); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v2 -> F6");
        m_face_poly7.append_vertex(v2); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v2 -> F7");
        if (!corner_hit_flags[2]) {
          corner_hit_flags[2] = true;
          ++cuts;
        }
      } else if (p2[1].end_on_plane) {
        m_face_poly1.append_vertex(v5); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v5 -> F1");
        m_face_poly2.append_vertex(v5); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v5 -> F2");
        m_face_poly6.append_vertex(v5); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v5 -> F6");
        m_face_poly7.append_vertex(v5); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add v5 -> F7");
        if (!corner_hit_flags[5]) {
          corner_hit_flags[5] = true;
          ++cuts;
        }
      } else {
        m_face_poly1.append_vertex(p2[1].vIP); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add vIP -> F1");
        m_face_poly6.append_vertex(p2[1].vIP); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add vIP -> F6");
        m_face_poly7.append_vertex(p2[1].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v2--v5: add vIP -> F7");
        ++cuts;
      }
    }

    if (cuts%2 == 0) {
      m_face_poly1.append_vertex(v5); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v2--v5, cuts-mod-2==0: add v5 -> F1");
      m_face_poly2.append_vertex(v5); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v2--v5, cuts-mod-2==0: add v5 -> F2");
      m_face_poly6.append_vertex(v5); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v2--v5, cuts-mod-2==0: add v5 -> F6");
    }

    if (p2[2].intersected) {
      if (p2[2].start_on_plane) {
        m_face_poly1.append_vertex(v5); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v5 -> F1");
        m_face_poly2.append_vertex(v5); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v5 -> F2");
        m_face_poly6.append_vertex(v5); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v5 -> F6");
        m_face_poly7.append_vertex(v5); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v5 -> F7");
        if (!corner_hit_flags[5]) {
          corner_hit_flags[5] = true;
          ++cuts;
        }
      } else if (p2[2].end_on_plane) {
        m_face_poly2.append_vertex(v7); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v7 -> F2");
        m_face_poly3.append_vertex(v7); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v7 -> F3");
        m_face_poly6.append_vertex(v7); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v7 -> F6");
        m_face_poly7.append_vertex(v7); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add v7 -> F7");
        if (!corner_hit_flags[7]) {
          corner_hit_flags[7] = true;
          ++cuts;
        }
      } else {
        m_face_poly2.append_vertex(p2[2].vIP); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add vIP -> F2");
        m_face_poly6.append_vertex(p2[2].vIP); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add vIP -> F6");
        m_face_poly7.append_vertex(p2[2].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 2: v5--v7: add vIP -> F7");
        ++cuts;
      }
    }

    if (cuts == 2 && include_far_corner) {
      if (!find_plane_edge_crossing(m_facet_point, m_facet_normal, v0, v7, vIP, hit_distance)) {
        m_face_poly2.append_vertex(v7); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v5--v7, cuts == 2 && include_far_corner: add v7 -> F2");
        m_face_poly3.append_vertex(v7); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v5--v7, cuts == 2 && include_far_corner: add v7 -> F3");
        m_face_poly6.append_vertex(v7); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 2: after v5--v7, cuts == 2 && include_far_corner: add v7 -> F6");
        include_far_corner = 0;
      }
    }

  }

  if (p5.intersected) {
    if (p5.start_on_plane) {
      m_face_poly1.append_vertex(v2); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v2 -> F1");
      m_face_poly4.append_vertex(v2); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v2 -> F4");
      m_face_poly6.append_vertex(v2); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v2 -> F6");
      m_face_poly7.append_vertex(v2); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v2 -> F7");
    } else if (p5.end_on_plane) {
      m_face_poly3.append_vertex(v6); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v6 -> F3");
      m_face_poly4.append_vertex(v6); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v6 -> F4");
      m_face_poly6.append_vertex(v6); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v6 -> F6");
      m_face_poly7.append_vertex(v6); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add v6 -> F7");
    } else {
      m_face_poly4.append_vertex(p5.vIP); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add vIP -> F4");
      m_face_poly6.append_vertex(p5.vIP); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add vIP -> F6");
      m_face_poly7.append_vertex(p5.vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 5: v2--v6: add vIP -> F7");
    }
  }


  { int cuts(0);
    for (int i = 0; i < 8; ++i) corner_hit_flags[i] = false;

    if (p3[0].intersected) {
      if (p3[0].start_on_plane) {
        m_face_poly1.append_vertex(v0); if(trace_face_poly1) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v0 -> F1");
        m_face_poly4.append_vertex(v0); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v0 -> F4");
        m_face_poly5.append_vertex(v0); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v0 -> F5");
        m_face_poly7.append_vertex(v0); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v0 -> F7");
        if (!corner_hit_flags[0]) {
          corner_hit_flags[0] = true;
          ++cuts;
        }
      } else if (p3[0].end_on_plane) {
        m_face_poly3.append_vertex(v3); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v3 -> F3");
        m_face_poly4.append_vertex(v3); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v3 -> F4");
        m_face_poly5.append_vertex(v3); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v3 -> F5");
        m_face_poly7.append_vertex(v3); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add v3 -> F7");
        if (!corner_hit_flags[3]) {
          corner_hit_flags[3] = true;
          ++cuts;
        }
      } else {
        m_face_poly4.append_vertex(p3[0].vIP); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add vIP -> F4");
        m_face_poly5.append_vertex(p3[0].vIP); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add vIP -> F5");
        m_face_poly7.append_vertex(p3[0].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v0--v3: add vIP -> F7");
        ++cuts;
      }

    }

    if (cuts%2 == 0) {
      m_face_poly3.append_vertex(v3); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v0--v3, cuts-mod-2 == 0: add v3 -> F3");
      m_face_poly4.append_vertex(v3); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v0--v3, cuts-mod-2 == 0: add v3 -> F4");
      m_face_poly5.append_vertex(v3); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v0--v3, cuts-mod-2 == 0: add v3 -> F5");
    }

    if (p3[1].intersected) {
      if (p3[1].start_on_plane) {
        m_face_poly3.append_vertex(v3); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v3 -> F3");
        m_face_poly4.append_vertex(v3); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v3 -> F4");
        m_face_poly5.append_vertex(v3); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v3 -> F5");
        m_face_poly7.append_vertex(v3); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v3 -> F7");
        if (!corner_hit_flags[3]) {
          corner_hit_flags[3] = true;
          ++cuts;
        }
      } else if (p3[1].end_on_plane) {
        m_face_poly3.append_vertex(v6); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v6 -> F3");
        m_face_poly4.append_vertex(v6); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v6 -> F4");
        m_face_poly6.append_vertex(v6); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v6 -> F6");
        m_face_poly7.append_vertex(v6); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add v6 -> F7");
        if (!corner_hit_flags[6]) {
          corner_hit_flags[6] = true;
          ++cuts;
        }
      } else {
        m_face_poly3.append_vertex(p3[1].vIP); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add vIP -> F3");
        m_face_poly4.append_vertex(p3[1].vIP); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add vIP -> F4");
        m_face_poly7.append_vertex(p3[1].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v3--v6: add vIP -> F7");
        ++cuts;
      }

    }

    if (cuts%2 == 0) {
      m_face_poly3.append_vertex(v6); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v3--v6, cuts-mod-2 == 0: add v6 -> F3");
      m_face_poly4.append_vertex(v6); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v3--v6, cuts-mod-2 == 0: add v6 -> F4");
      m_face_poly6.append_vertex(v6); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v3--v6, cuts-mod-2 == 0: add v6 -> F6");
    }

    if (p3[2].intersected) {
      if (p3[2].start_on_plane) {
        m_face_poly3.append_vertex(v6); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v6 -> F3");
        m_face_poly4.append_vertex(v6); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v6 -> F4");
        m_face_poly6.append_vertex(v6); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v6 -> F6");
        m_face_poly7.append_vertex(v6); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v6 -> F7");
        if (!corner_hit_flags[6]) {
          corner_hit_flags[6] = true;
          ++cuts;
        }
      } else if (p3[2].end_on_plane) {
        m_face_poly2.append_vertex(v7); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v7 -> F2");
        m_face_poly3.append_vertex(v7); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v7 -> F3");
        m_face_poly6.append_vertex(v7); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v7 -> F6");
        m_face_poly7.append_vertex(v7); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add v7 -> F7");
        if (!corner_hit_flags[7]) {
          corner_hit_flags[7] = true;
          ++cuts;
        }
      } else {
        m_face_poly3.append_vertex(p3[2].vIP); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add vIP -> F3");
        m_face_poly6.append_vertex(p3[2].vIP); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add vIP -> F6");
        m_face_poly7.append_vertex(p3[2].vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 3: v6--v7: add vIP -> F7");
        ++cuts;
      }
    }

    if (cuts == 2 && include_far_corner) {
      if (!find_plane_edge_crossing(m_facet_point, m_facet_normal, v0, v7, vIP, hit_distance)) {
        m_face_poly2.append_vertex(v7); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v6--v7, cuts == 2 && include_far_corner: add v7 -> F2");
        m_face_poly3.append_vertex(v7); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v6--v7, cuts == 2 && include_far_corner: add v7 -> F3");
        m_face_poly6.append_vertex(v7); if(trace_face_poly6) AMREX_DEVICE_PRINTF("%s \n","Path 3: after v6--v7, cuts == 2 && include_far_corner: add v7 -> F6");
        include_far_corner = 0;
      }
    }

  }

  if (p6.intersected) {
    if (p6.start_on_plane) {
      m_face_poly3.append_vertex(v3); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v3 -> F3");
      m_face_poly4.append_vertex(v3); if(trace_face_poly4) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v3 -> F4");
      m_face_poly5.append_vertex(v3); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v3 -> F5");
      m_face_poly7.append_vertex(v3); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v3 -> F7");
    } else if (p6.end_on_plane) {
      m_face_poly2.append_vertex(v4); if(trace_face_poly2) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v4 -> F2");
      m_face_poly3.append_vertex(v4); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v4 -> F3\n");
      m_face_poly5.append_vertex(v4); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v4 -> F5");
      m_face_poly7.append_vertex(v4); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add v4 -> F7");
    } else {
      m_face_poly3.append_vertex(p6.vIP); if(trace_face_poly3) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add vIP -> F3");
      m_face_poly5.append_vertex(p6.vIP); if(trace_face_poly5) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add vIP -> F5");
      m_face_poly7.append_vertex(p6.vIP); if(trace_face_poly7) AMREX_DEVICE_PRINTF("%s \n","Path 6: v3--v4: add vIP -> F7");
    }
  }

  if (trace_face_poly1 || trace_face_poly2 || trace_face_poly3 || trace_face_poly4 || trace_face_poly5 || trace_face_poly6 || trace_face_poly7) {
      AMREX_DEVICE_PRINTF("%s \n"," ");
  }

}

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void
cut_cell_geometry_::
fill_regular_cell_corners ()
{
  using namespace amrex;

  RealVect v0(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  RealVect v1(m_cell_bounds.hi(0), m_cell_bounds.lo(1), m_cell_bounds.lo(2));
  RealVect v2(m_cell_bounds.lo(0), m_cell_bounds.hi(1), m_cell_bounds.lo(2));
  RealVect v3(m_cell_bounds.lo(0), m_cell_bounds.lo(1), m_cell_bounds.hi(2));
  RealVect v4(m_cell_bounds.hi(0), m_cell_bounds.lo(1), m_cell_bounds.hi(2));
  RealVect v5(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.lo(2));
  RealVect v6(m_cell_bounds.lo(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));
  RealVect v7(m_cell_bounds.hi(0), m_cell_bounds.hi(1), m_cell_bounds.hi(2));


  m_face_poly1.append_vertex(v0);
  m_face_poly1.append_vertex(v2);
  m_face_poly1.append_vertex(v5);
  m_face_poly1.append_vertex(v1);

  m_face_poly2.append_vertex(v1);
  m_face_poly2.append_vertex(v5);
  m_face_poly2.append_vertex(v7);
  m_face_poly2.append_vertex(v4);

  m_face_poly3.append_vertex(v3);
  m_face_poly3.append_vertex(v4);
  m_face_poly3.append_vertex(v7);
  m_face_poly3.append_vertex(v6);

  m_face_poly4.append_vertex(v0);
  m_face_poly4.append_vertex(v3);
  m_face_poly4.append_vertex(v6);
  m_face_poly4.append_vertex(v2);

  m_face_poly5.append_vertex(v0);
  m_face_poly5.append_vertex(v1);
  m_face_poly5.append_vertex(v4);
  m_face_poly5.append_vertex(v3);

  m_face_poly6.append_vertex(v2);
  m_face_poly6.append_vertex(v5);
  m_face_poly6.append_vertex(v7);
  m_face_poly6.append_vertex(v6);

}

#endif
