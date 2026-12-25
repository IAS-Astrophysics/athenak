// SPDX-License-Identifier: BSD-3-Clause
// C ABI header for libathenak_rattle.so (0-axiom proved x86-64 Linux Rattle kernels)

#ifndef ATHENAK_RATTLE_H
#define ATHENAK_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. 5th-order WENO-Z Reconstruction (src/reconstruct/wenoz.hpp:28-83)
// Precondition: q_len == ql_len == qr_len, non-aliasing, non-NULL when len > 0.
// Interior elements [2, n - 2) are written; callers should initialize boundaries.
// ============================================================================
void athenak_rattle_wenoz5_base(const double* q, size_t q_len,
                                double* ql, size_t ql_len,
                                double* qr, size_t qr_len);
void athenak_rattle_wenoz5_opt(const double* q, size_t q_len,
                               double* ql, size_t ql_len,
                               double* qr, size_t qr_len);

// ============================================================================
// 2. 2D Constrained Transport Field Update (src/mhd/mhd_ct.cpp:45-65)
// Precondition: bx0_len == bx1_len == bx_out_len == ny * (nx + 1),
//               by0_len == by1_len == by_out_len == (ny + 1) * nx,
//               ez_len == (ny + 1) * (nx + 1),
//               non-aliasing, non-NULL when len > 0.
// ============================================================================
void athenak_rattle_mhd_ct_2d_base(
    const double* bx0, size_t bx0_len,
    const double* bx1, size_t bx1_len,
    const double* by0, size_t by0_len,
    const double* by1, size_t by1_len,
    const double* ez, size_t ez_len,
    double gam0, double gam1, double beta_dt, double dx, double dy,
    size_t ny, size_t nx,
    double* bx_out, size_t bx_out_len,
    double* by_out, size_t by_out_len);
void athenak_rattle_mhd_ct_2d_opt(
    const double* bx0, size_t bx0_len,
    const double* bx1, size_t bx1_len,
    const double* by0, size_t by0_len,
    const double* by1, size_t by1_len,
    const double* ez, size_t ez_len,
    double gam0, double gam1, double beta_dt, double dx, double dy,
    size_t ny, size_t nx,
    double* bx_out, size_t bx_out_len,
    double* by_out, size_t by_out_len);

// ============================================================================
// 3. Non-Relativistic Ideal MHD Fast Magnetosonic Speed (src/eos/eos.hpp:50-57)
// Precondition: all 5 input slices and cf have equal length,
//               d > 0, p >= 0, gamma > 0, non-aliasing, non-NULL when len > 0.
// ============================================================================
void athenak_rattle_mhd_fast_speed_base(
    const double* d, size_t d_len,
    const double* p, size_t p_len,
    const double* bx, size_t bx_len,
    const double* by, size_t by_len,
    const double* bz, size_t bz_len,
    double gamma,
    double* cf, size_t cf_len);
void athenak_rattle_mhd_fast_speed_opt(
    const double* d, size_t d_len,
    const double* p, size_t p_len,
    const double* bx, size_t bx_len,
    const double* by, size_t by_len,
    const double* bz, size_t bz_len,
    double gamma,
    double* cf, size_t cf_len);

#ifdef __cplusplus
}
#endif

#endif  // ATHENAK_RATTLE_H
