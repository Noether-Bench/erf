#ifndef ATMSIM_EB_POLYGON_H_
#define ATMSIM_EB_POLYGON_H_

#include <AMReX_REAL.H>
#include <AMReX_RealVect.H>

#include <cmath>
#include "AtmSim_NumConst.H"

class face_polygon_ {

  public:

    AMREX_GPU_HOST_DEVICE
    face_polygon_ ( amrex::RealVect a_point,
               amrex::RealVect a_normal )
      : m_face_kind(1)
      , m_facet_point(a_point)
      , m_facet_normal(a_normal)
      , m_defined(0)
      , m_vertex_count(0)
      , m_area(zero)
      , m_sort_state(0)
      , m_vertices({amrex::RealVect(zero), amrex::RealVect(zero), amrex::RealVect(zero),
                  amrex::RealVect(zero), amrex::RealVect(zero), amrex::RealVect(zero)})
      , m_normal_dir(zero)
    {}

    AMREX_GPU_HOST_DEVICE
    face_polygon_ ( )
      : m_face_kind(0)
      , m_facet_point(zero)
      , m_facet_normal(zero)
      , m_defined(0)
      , m_vertex_count(0)
      , m_area(zero)
      , m_sort_state(0)
      , m_vertices({amrex::RealVect(zero), amrex::RealVect(zero), amrex::RealVect(zero),
                  amrex::RealVect(zero), amrex::RealVect(zero), amrex::RealVect(zero)})
      , m_normal_dir(zero)
    {}

    AMREX_GPU_HOST_DEVICE
    void append_vertex ( amrex::RealVect const& a_v ) {
      for ( int i(0); i<m_vertex_count; ++i) {
        if ( amrex::almostEqual(m_vertices[i][0],a_v[0]) &&
             amrex::almostEqual(m_vertices[i][1],a_v[1]) &&
             amrex::almostEqual(m_vertices[i][2],a_v[2]) ) {
          return;
        }
      }
      AMREX_ASSERT( m_vertex_count < m_vertex_capacity );
      m_vertices[m_vertex_count] = a_v;
      m_vertex_count++;
    }

    AMREX_GPU_HOST_DEVICE
    int get_corner_point_count ( ) {
      return m_vertex_count;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void assign_face_area ( amrex::Real const& new_area ) { m_area = new_area; }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    void define () {

      AMREX_ALWAYS_ASSERT( m_defined == 0 );

      m_defined = 1;

      if (m_vertex_count < 3) { return; }

      if ( m_face_kind ) {
        for ( int i(0); i<m_vertex_count; ++i) {
          if ((m_facet_normal.dotProduct(m_vertices[i] - m_facet_point)) >= zero) {
          } else {
          }
        }
      }

      amrex::RealVect centroid = find_centroid();

      amrex::Array<amrex::RealVect,m_vertex_capacity> centered_vertices;
      for ( int i(0); i<m_vertex_count; ++i) {
        centered_vertices[i] = m_vertices[i] - centroid;
      }

      amrex::RealVect poly_normal;
      amrex::Real peak_cross_norm2 = -one;
      const amrex::RealVect& centered_first_vertex = centered_vertices[0];

      for (int i = 1; i < m_vertex_count; ++i)
      {
        amrex::RealVect vi = centered_vertices[i];
        amrex::RealVect centroid_cross = centered_first_vertex.crossProduct(vi);
        amrex::Real n2 = centroid_cross.radSquared();
        if (n2 > peak_cross_norm2)
        {
          peak_cross_norm2 = n2;
          poly_normal = centroid_cross;
        }
      }
      if (!amrex::almostEqual(peak_cross_norm2, zero))
      {
          poly_normal /= std::sqrt(peak_cross_norm2);
      }
      m_normal_dir = poly_normal;


      m_vertex_angle[0] = zero;
      for ( int i(1); i<m_vertex_count; ++i) {

        m_vertex_angle[i] = std::atan2(m_normal_dir.dotProduct( centered_vertices[0].crossProduct(centered_vertices[i]) ),
                              centered_vertices[0].dotProduct(centered_vertices[i]));

        m_vertex_angle[i] += ((m_vertex_angle[i] >= zero) ? zero : two*PI);
      }

      for (int i(0); i<m_vertex_count; ++i) {
        for (int j(0); j < m_vertex_count-i-1; ++j) {
          if ( m_vertex_angle[j] > m_vertex_angle[j+1] ) {
            amrex::Swap(m_vertex_angle[j], m_vertex_angle[j+1]);
            amrex::Swap(m_vertices[j], m_vertices[j+1]);
            amrex::Swap(centered_vertices[j], centered_vertices[j+1]);
          }
        }
      }
      m_sort_state = 1;


      for (int i(0); i<m_vertex_count; ++i) {
        int const j( (i+1 == m_vertex_count) ? 0 : i+1 );
        amrex::RealVect adjacent_cross = centered_vertices[i].crossProduct(centered_vertices[j]);
        m_area += half_value*adjacent_cross.vectorLength();
      }
      AMREX_ALWAYS_ASSERT( m_area > zero );
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    int ok ( ) const noexcept
    { return ((m_area > zero || (m_area == zero && m_defined == 1)) ? 1 : 0); }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real area ( ) const noexcept {
      AMREX_ALWAYS_ASSERT( ok() );
      return m_area;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::Real distance ( amrex::RealVect const& a_point ) const noexcept {
      AMREX_ALWAYS_ASSERT( m_defined == 1 );
      amrex::RealVect x0 = a_point - m_vertices[0];
      return amrex::Math::abs(x0.dotProduct(m_normal_dir));
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect find_centroid ( ) const noexcept {
      amrex::RealVect cent(zero);
      if (m_vertex_count==3) {
        cent = (m_vertices[0] + m_vertices[1] + m_vertices[2]) / three;
      } else {
        amrex::Real area(zero);
        for ( int i(0); i<m_vertex_count-2; ++i) {
          amrex::RealVect const v0 (m_vertices[i+1] - m_vertices[0]);
          amrex::RealVect const v1 (m_vertices[i+2] - m_vertices[0]);
          amrex::RealVect edge_cross = v0.crossProduct(v1);
          amrex::Real fan_piece_area = half_value * edge_cross.vectorLength();
          amrex::RealVect tri_centroid = (m_vertices[0] + m_vertices[i+1] + m_vertices[i+2]) / three;
          area += fan_piece_area;
          cent += fan_piece_area * tri_centroid;
        }
        cent = cent / area;
      }
      return cent;
    }

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    amrex::RealVect normal () const noexcept {
      return m_normal_dir;
    }

#ifndef AMREX_USE_GPU
    void report ( int const a_face_ordinal, amrex::RealVect query_point )
#else
    void report ( int const  , amrex::RealVect   )
#endif
    {

#ifndef AMREX_USE_GPU
      amrex::RealVect centroid = find_centroid();
      amrex::Print() << "Face " << a_face_ordinal
        << " -------------------------------------------\n"
        << "\nok? " << (ok() ? "yes" : "no") << "\n\n";
      for (int i(0); i<m_vertex_count; ++i) {
        amrex::Print() << "v" << i << ":  " << m_vertices[i] << '\n';
      }
      amrex::Print() << "\nvc: " << "  " << centroid << "\n";

      amrex::Real const dist = distance( query_point );

      amrex::Print() << "\narea:     " << m_area
                     << "\ndistance: " << dist
                     << "\nvolume:   " << dist*m_area
      << "\n==================================================\n\n";
#endif
    }

    void debug ( int const a_face_ordinal ) {
      amrex::Print() << "EBPolygon: id = " << a_face_ordinal << ", m_vertex_count = " << m_vertex_count << '\n';
      for (int i(0); i<m_vertex_count; ++i) {
        amrex::Print() << "EBPolygon: v" << i << ":  " << m_vertices[i] << '\n';
      }
    }
    void debug () {
      debug(-1);
    }

  private:

    static int constexpr m_vertex_capacity = 6;

    int const m_face_kind;

    amrex::RealVect const m_facet_point;
    amrex::RealVect const m_facet_normal;

    int m_defined;

    int m_vertex_count;

    amrex::Real m_area;

    int m_sort_state;

    amrex::Array<amrex::RealVect,m_vertex_capacity> m_vertices;

    amrex::GpuArray<amrex::Real,m_vertex_capacity> m_vertex_angle;

    amrex::RealVect m_normal_dir;
};


#endif
