#ifndef ATMSIM_INTERPOLATE_STENCILS_H_
#define ATMSIM_INTERPOLATE_STENCILS_H_

#include "AtmSim_StateData.H"

struct CENTRAL2
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    CENTRAL2 (const amrex::Array4<const amrex::Real>& phi,
               const amrex::Real  )
        : m_scalar_arr(phi) {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInX (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i-1, j  , k  , quantity_index);

        lo_side_val = Evaluate(s,sm1);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInY (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j-1, k  , quantity_index);

        lo_side_val = Evaluate(s,sm1);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);

        lo_side_val = Evaluate(s,sm1);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& s,
              const amrex::Real& sm1) const
    {
        amrex::Real a1 = (s   + sm1);

        return ( g1*a1 );
    }

    int GetStencilReach () const {return 1;}

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    static constexpr amrex::Real g1=(half_value);
};

struct BIASED3
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    BIASED3 (const amrex::Array4<const amrex::Real>& phi,
             const amrex::Real bias_frac)
        : m_scalar_arr(phi)
        , m_bias_frac(bias_frac)
    {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInX (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        amrex::Real sp1 = m_scalar_arr(i+1, j  , k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i-1, j  , k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i-2, j  , k  , quantity_index);

        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        bias_lo *= m_bias_frac;

        lo_side_val = Evaluate(sp1,s,sm1,sm2,bias_lo);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInY (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        amrex::Real sp1 = m_scalar_arr(i  , j+1, k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j-1, k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j-2, k  , quantity_index);

        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        bias_lo *= m_bias_frac;

        lo_side_val = Evaluate(sp1,s,sm1,sm2,bias_lo);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        amrex::Real sp1 = m_scalar_arr(i  , j  , k+1, quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j  , k-2, quantity_index);

        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        bias_lo *= m_bias_frac;

        lo_side_val = Evaluate(sp1,s,sm1,sm2,bias_lo);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& sp1,
              const amrex::Real& s,
              const amrex::Real& sm1,
              const amrex::Real& sm2,
              const amrex::Real& upw) const
    {
        amrex::Real a1 = (s   + sm1);
        amrex::Real d1 = (s   - sm1);
        amrex::Real a2 = (sp1 + sm2);
        amrex::Real d2 = (sp1 - sm2);

        return ( g1*a1 - g2*a2 + upw * g2 * (d2 - three*d1) );
    }

    int GetStencilReach () const {return 2;}

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    void SetUpwindFraction (amrex::Real bias_frac) {m_bias_frac = bias_frac;}

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    amrex::Real m_bias_frac;
    static constexpr amrex::Real g1=(amrex::Real(7.0)/amrex::Real(12.0));
    static constexpr amrex::Real g2=(amrex::Real(1)/amrex::Real(12.0));
};


struct BIASED3SL
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    BIASED3SL (const amrex::Array4<const amrex::Real>& phi,
               const amrex::Real  )
        : m_scalar_arr(phi)
    {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInX (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        amrex::Real sp1 = m_scalar_arr(i+1, j  , k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i-1, j  , k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i-2, j  , k  , quantity_index);

        amrex::Real Fhi = Evaluate(s  ,sm1,sm2);
        amrex::Real Flo = Evaluate(sm1,s  ,sp1);

        lo_side_val = (amrex::Real(1) + bias_lo)/amrex::Real(2) * Fhi + (amrex::Real(1) - bias_lo)/amrex::Real(2) * Flo;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInY (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        amrex::Real sp1 = m_scalar_arr(i  , j+1, k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j-1, k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j-2, k  , quantity_index);

        amrex::Real Fhi = Evaluate(s  ,sm1,sm2);
        amrex::Real Flo = Evaluate(sm1,s  ,sp1);

        lo_side_val = (amrex::Real(1) + bias_lo)/amrex::Real(2) * Fhi + (amrex::Real(1) - bias_lo)/amrex::Real(2) * Flo;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        amrex::Real sp1 = m_scalar_arr(i  , j  , k+1, quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j  , k-2, quantity_index);

        amrex::Real Fhi = Evaluate(s  ,sm1,sm2);
        amrex::Real Flo = Evaluate(sm1,s  ,sp1);

        lo_side_val = (amrex::Real(1) + bias_lo)/amrex::Real(2) * Fhi + (amrex::Real(1) - bias_lo)/amrex::Real(2) * Flo;
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& s,
              const amrex::Real& sm1,
              const amrex::Real& sm2) const
    {
        amrex::Real rmh = (s - sm1) / ((sm1 - sm2) + eps);
        amrex::Real K   = l2 + amrex::Real(2)*l2*rmh;
        amrex::Real phi = amrex::max(amrex::Real(0), amrex::min(amrex::Real(2)*rmh, amrex::min(amrex::Real(2), K)));
        return (sm1 + half_value * phi * (sm1 - sm2));
    }

    int GetStencilReach () const {return 2;}

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    static constexpr amrex::Real eps=(amrex::Real(1.0e-16));
    static constexpr amrex::Real l1 =(amrex::Real(1)/amrex::Real(6.0));
    static constexpr amrex::Real l2 =(amrex::Real(1)/three);
};


struct CENTRAL4
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    CENTRAL4 (const amrex::Array4<const amrex::Real>& phi,
               const amrex::Real  )
        : m_scalar_arr(phi) {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInX (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real sp1 = m_scalar_arr(i+1, j  , k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i-1, j  , k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i-2, j  , k  , quantity_index);

        lo_side_val = Evaluate(sp1,s,sm1,sm2);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInY (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real sp1 = m_scalar_arr(i  , j+1, k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j-1, k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j-2, k  , quantity_index);

        lo_side_val = Evaluate(sp1,s,sm1,sm2);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real sp1 = m_scalar_arr(i  , j  , k+1, quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j  , k-2, quantity_index);

        lo_side_val = Evaluate(sp1,s,sm1,sm2);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& sp1,
              const amrex::Real& s,
              const amrex::Real& sm1,
              const amrex::Real& sm2) const
    {
        amrex::Real a1 = (s   + sm1);
        amrex::Real a2 = (sp1 + sm2);

        return ( g1*a1 - g2*a2 );
    }

    int GetStencilReach () const {return 2;}

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    static constexpr amrex::Real g1=(amrex::Real(7.0)/amrex::Real(12.0));
    static constexpr amrex::Real g2=(amrex::Real(1)/amrex::Real(12.0));
};

struct BIASED5
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    BIASED5 (const amrex::Array4<const amrex::Real>& phi,
             const amrex::Real bias_frac)
        : m_scalar_arr(phi)
        , m_bias_frac(bias_frac)
    {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInX (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        amrex::Real sp2 = m_scalar_arr(i+2, j  , k  , quantity_index);
        amrex::Real sp1 = m_scalar_arr(i+1, j  , k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i-1, j  , k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i-2, j  , k  , quantity_index);
        amrex::Real sm3 = m_scalar_arr(i-3, j  , k  , quantity_index);

        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        bias_lo *= m_bias_frac;

        lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3,bias_lo);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInY (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        amrex::Real sp2 = m_scalar_arr(i  , j+2, k  , quantity_index);
        amrex::Real sp1 = m_scalar_arr(i  , j+1, k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j-1, k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j-2, k  , quantity_index);
        amrex::Real sm3 = m_scalar_arr(i  , j-3, k  , quantity_index);

        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        bias_lo *= m_bias_frac;

        lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3,bias_lo);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo) const
    {
        amrex::Real sp2 = m_scalar_arr(i  , j  , k+2, quantity_index);
        amrex::Real sp1 = m_scalar_arr(i  , j  , k+1, quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j  , k-2, quantity_index);
        amrex::Real sm3 = m_scalar_arr(i  , j  , k-3, quantity_index);

        if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

        bias_lo *= m_bias_frac;

        lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3,bias_lo);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& sp2,
              const amrex::Real& sp1,
              const amrex::Real& s,
              const amrex::Real& sm1,
              const amrex::Real& sm2,
              const amrex::Real& sm3,
              const amrex::Real& upw) const
    {
        amrex::Real a1 = (s   + sm1);
        amrex::Real a2 = (sp1 + sm2);
        amrex::Real a3 = (sp2 + sm3);
        amrex::Real d1 = (s   - sm1);
        amrex::Real d2 = (sp1 - sm2);
        amrex::Real d3 = (sp2 - sm3);

        return ( g1*a1 - g2*a2 + g3*a3 - upw * g3 * (d3 - amrex::Real(5.0)*d2 + amrex::Real(10.0)*d1) );
    }

    int GetStencilReach () const {return 3;}

    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    void SetUpwindFraction (amrex::Real bias_frac) {m_bias_frac = bias_frac;}

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    amrex::Real m_bias_frac;
    static constexpr amrex::Real g1=(amrex::Real(37.0)/amrex::Real(60.0));
    static constexpr amrex::Real g2=(amrex::Real(2)/amrex::Real(15.0));
    static constexpr amrex::Real g3=(amrex::Real(1)/amrex::Real(60.0));
};

struct CENTRAL6
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    CENTRAL6 (const amrex::Array4<const amrex::Real>& phi,
               const amrex::Real  )
        : m_scalar_arr(phi) {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInX (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real sp2 = m_scalar_arr(i+2, j  , k  , quantity_index);
        amrex::Real sp1 = m_scalar_arr(i+1, j  , k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i-1, j  , k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i-2, j  , k  , quantity_index);
        amrex::Real sm3 = m_scalar_arr(i-3, j  , k  , quantity_index);

        lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInY (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real sp2 = m_scalar_arr(i  , j+2, k  , quantity_index);
        amrex::Real sp1 = m_scalar_arr(i  , j+1, k  , quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j-1, k  , quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j-2, k  , quantity_index);
        amrex::Real sm3 = m_scalar_arr(i  , j-3, k  , quantity_index);

        lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real  ) const
    {
        amrex::Real sp2 = m_scalar_arr(i  , j  , k+2, quantity_index);
        amrex::Real sp1 = m_scalar_arr(i  , j  , k+1, quantity_index);
        amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
        amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);
        amrex::Real sm2 = m_scalar_arr(i  , j  , k-2, quantity_index);
        amrex::Real sm3 = m_scalar_arr(i  , j  , k-3, quantity_index);

        lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3);
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& sp2,
              const amrex::Real& sp1,
              const amrex::Real& s,
              const amrex::Real& sm1,
              const amrex::Real& sm2,
              const amrex::Real& sm3) const
    {
        amrex::Real a1 = (s   + sm1);
        amrex::Real a2 = (sp1 + sm2);
        amrex::Real a3 = (sp2 + sm3);

        return ( g1*a1 - g2*a2 + g3*a3 );
    }

    int GetStencilReach () const {return 3;}

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    static constexpr amrex::Real g1=(amrex::Real(37.0)/amrex::Real(60.0));
    static constexpr amrex::Real g2=(amrex::Real(2)/amrex::Real(15.0));
    static constexpr amrex::Real g3=(amrex::Real(1)/amrex::Real(60.0));
};

struct BIASEDALL
{
    AMREX_GPU_HOST_DEVICE
    AMREX_FORCE_INLINE
    BIASEDALL (const amrex::Array4<const amrex::Real>& phi,
               const amrex::Real bias_frac)
        : m_scalar_arr(phi)
        , m_bias_frac(bias_frac)
    {}

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    void
    ReconstructInZ (const int& i,
                    const int& j,
                    const int& k,
                    const int& quantity_index,
                    amrex::Real& lo_side_val,
                    amrex::Real bias_lo,
                    const AdvectionMethod transport_kind) const
    {
        if (transport_kind == AdvectionMethod::Symmetric_2nd) {
            lo_side_val = half_value * ( m_scalar_arr(i,j,k,quantity_index) + m_scalar_arr(i,j,k-1,quantity_index) );
            return;
        } else {
            amrex::Real sp2 = (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th ) ? m_scalar_arr(i  , j  , k+2, quantity_index): amrex::Real(0);
            amrex::Real sp1 = m_scalar_arr(i  , j  , k+1, quantity_index);
            amrex::Real s   = m_scalar_arr(i  , j  , k  , quantity_index);
            amrex::Real sm1 = m_scalar_arr(i  , j  , k-1, quantity_index);
            amrex::Real sm2 = m_scalar_arr(i  , j  , k-2, quantity_index);
            amrex::Real sm3 = (transport_kind == AdvectionMethod::Upwind_Quintic || transport_kind == AdvectionMethod::Symmetric_6th ) ? m_scalar_arr(i  , j  , k-3, quantity_index) : amrex::Real(0);

            if (bias_lo != amrex::Real(0)) bias_lo = (bias_lo > 0) ? amrex::Real(1) : -amrex::Real(1);

            bias_lo *= m_bias_frac;

            lo_side_val = Evaluate(sp2,sp1,s,sm1,sm2,sm3,bias_lo,transport_kind);
        }
    }

    AMREX_GPU_DEVICE
    AMREX_FORCE_INLINE
    amrex::Real
    Evaluate (const amrex::Real& sp2,
              const amrex::Real& sp1,
              const amrex::Real& s,
              const amrex::Real& sm1,
              const amrex::Real& sm2,
              const amrex::Real& sm3,
              const amrex::Real& upw,
              const AdvectionMethod transport_kind) const
    {
        amrex::Real a1 = (s   + sm1);
        amrex::Real a2 = (sp1 + sm2);
        amrex::Real d1 = (s   - sm1);
        amrex::Real d2 = (sp1 - sm2);
        amrex::Real a3 = (sp2 + sm3);
        amrex::Real d3 = (sp2 - sm3);

        amrex::Real iv(amrex::Real(0));
        if (transport_kind == AdvectionMethod::Symmetric_2nd) {
            iv = half_value * a1;
        } else if (transport_kind == AdvectionMethod::Upwind_Order3) {
            iv = coef1_3_4*a1 - coef2_3_4*a2 + upw * coef2_3_4 * (d2 - three*d1);
        } else if (transport_kind == AdvectionMethod::Central_Order4) {
            iv = coef1_3_4*a1 - coef2_3_4*a2;
        } else if (transport_kind == AdvectionMethod::Upwind_Quintic) {
            iv = coef1_5_6*a1 - coef2_5_6*a2 + coef3_5_6*a3 - upw * coef3_5_6 * (d3 - amrex::Real(5.0)*d2 + amrex::Real(10.0)*d1);
        } else if (transport_kind == AdvectionMethod::Symmetric_6th) {
            iv = coef1_5_6*a1 - coef2_5_6*a2 + coef3_5_6*a3;
        }
        return ( iv );
    }

private:
    amrex::Array4<const amrex::Real> m_scalar_arr;
    amrex::Real m_bias_frac;
    static constexpr amrex::Real coef1_3_4=( amrex::Real(7.0)/amrex::Real(12.0));
    static constexpr amrex::Real coef2_3_4=( amrex::Real(1)/amrex::Real(12.0));
    static constexpr amrex::Real coef1_5_6=(amrex::Real(37.0)/amrex::Real(60.0));
    static constexpr amrex::Real coef2_5_6=( amrex::Real(2)/amrex::Real(15.0));
    static constexpr amrex::Real coef3_5_6=( amrex::Real(1)/amrex::Real(60.0));
};
#endif
