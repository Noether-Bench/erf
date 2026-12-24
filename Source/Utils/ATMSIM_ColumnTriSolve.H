#ifndef ATMSIM_COLUMN_TRI_SOLVE
#define ATMSIM_COLUMN_TRI_SOLVE

AMREX_GPU_HOST_DEVICE
AMREX_FORCE_INLINE
void ColumnTriSolve (int i, int j, int klo, int khi,
                   const amrex::Array4<      amrex::Real>& solution_arr,
                   const amrex::Array4<const amrex::Real>& tri_A_a,
                   const amrex::Array4<      amrex::Real>& tri_B_a,
                   const amrex::Array4<      amrex::Real>& inv_diag_coef_a,
                   const amrex::Array4<const amrex::Real>& tri_C_a,
                   const amrex::Array4<const amrex::Real>& source_vec_arr)
{

    amrex::Real bet = tri_B_a(i,j,klo);

    for (int k(klo+1); k<=khi; ++k) {
        amrex::Real gam = tri_C_a(i,j,k-1) / bet;
        bet = tri_B_a(i,j,k) - tri_A_a(i,j,k)*gam;
        AMREX_ASSERT(bet != zero);
        tri_B_a(i,j,k) = bet;
    }

    for (int k(klo); k<=khi; ++k) {
        inv_diag_coef_a(i,j,k) = one / tri_B_a(i,j,k);
    }

    solution_arr(i,j,klo) = source_vec_arr(i,j,klo) * inv_diag_coef_a(i,j,klo);

    for (int k(klo+1); k<=khi; ++k) {
        solution_arr(i,j,k) = (source_vec_arr(i,j,k)-tri_A_a(i,j,k)*solution_arr(i,j,k-1)) * inv_diag_coef_a(i,j,k);
    }

    for (int k(khi-1); k>=klo; --k) {
        solution_arr(i,j,k) -= ( tri_C_a(i,j,k) * inv_diag_coef_a(i,j,k) ) * solution_arr(i,j,k+1);
    }
}
#endif
