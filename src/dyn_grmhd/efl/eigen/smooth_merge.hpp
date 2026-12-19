#ifndef DYN_GRMHD_EFL_EIGEN_SMOOTH_MERGE_HPP_
#define DYN_GRMHD_EFL_EIGEN_SMOOTH_MERGE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_state.hpp"

namespace dyngr {
namespace efl {
namespace srmhd {

KOKKOS_FORCEINLINE_FUNCTION
Real Smoothstep01(const Real x) {
  return 3.0*x*x - 2.0*x*x*x;
}

KOKKOS_FORCEINLINE_FUNCTION
bool SmoothMerge(const Real lam_loc[7], Real a[7], const Real sigma_e, unsigned &full6) {
  Real m = 0.0;
  EFL_SRMHD_UNROLL
  for (int j = 0; j < 7; ++j) {
    const Real al = Kokkos::fabs(lam_loc[j]);
    m = (al > m) ? al : m;
  }
  const Real t0 = kMergeTau*m;
  const Real t = (sigma_e > t0) ? sigma_e : t0;
  const bool mpos = (m > 0.0);
  full6 = 0u;
  Real w[6];
  bool active = false;
  EFL_SRMHD_UNROLL
  for (int j = 0; j < 6; ++j) {
    const Real x = Kokkos::fabs(lam_loc[j + 1] - lam_loc[j]);
    const bool full = !mpos || (x <= t);
    Real wj = 0.0;
    if (full) {
      wj = 1.0;
    } else if (!(x >= 2.0*t)) {
      wj = 1.0 - Smoothstep01((x - t)/t);
    }
    w[j] = wj;
    full6 |= (full ? 1u : 0u) << j;
    active = active || (wj > 0.0);
  }
  EFL_SRMHD_UNROLL
  for (int j = 0; j < 6; ++j) {
    const Real mx = (a[j + 1] > a[j]) ? a[j + 1] : a[j];
    a[j] = a[j] + w[j]*(mx - a[j]);
    a[j + 1] = a[j + 1] + w[j]*(mx - a[j + 1]);
  }
  EFL_SRMHD_UNROLL
  for (int j = 5; j >= 0; --j) {
    const Real mx = (a[j + 1] > a[j]) ? a[j + 1] : a[j];
    a[j] = a[j] + w[j]*(mx - a[j]);
    a[j + 1] = a[j + 1] + w[j]*(mx - a[j + 1]);
  }
  if (t > 0.0 && full6 != 0u) {
    Real am = a[0];
    EFL_SRMHD_UNROLL
    for (int j = 1; j < 7; ++j) am = (a[j] > am) ? a[j] : am;
    const Real rt = 1.0/t;
    Real phi[6];
    EFL_SRMHD_UNROLL
    for (int j = 0; j < 6; ++j) {
      const Real x = Kokkos::fabs(lam_loc[j + 1] - lam_loc[j]);
      Real y = 2.0*(x*rt) - 1.0;
      y = (y < 1.0) ? y : 1.0;
      y = (y > 0.0) ? y : 0.0;
      phi[j] = (((full6 >> j) & 1u) != 0u) ? am*y : am;
    }
    EFL_SRMHD_UNROLL
    for (int j = 0; j < 6; ++j) {
      const Real c = a[j] - phi[j];
      a[j + 1] = (c > a[j + 1]) ? c : a[j + 1];
    }
    EFL_SRMHD_UNROLL
    for (int j = 5; j >= 0; --j) {
      const Real c = a[j + 1] - phi[j];
      a[j] = (c > a[j]) ? c : a[j];
    }
  }
  return active;
}

KOKKOS_FORCEINLINE_FUNCTION
bool SmoothMerge(const Real lam_loc[7], Real a[7], unsigned &full6) {
  return SmoothMerge(lam_loc, a, 0.0, full6);
}

KOKKOS_FORCEINLINE_FUNCTION
Real OmegaFromQuality(const Real q) {
  if (!(q > kQLo)) return 1.0;
  if (q >= kQHi) return 0.0;
  return 1.0 - Smoothstep01((Kokkos::log10(q) - Kokkos::log10(kQLo)) /
                            (Kokkos::log10(kQHi) - Kokkos::log10(kQLo)));
}

KOKKOS_FORCEINLINE_FUNCTION
Real OmegaFromErr(const Real qe) {
  if (!(qe < kErrHi)) return 1.0;
  if (qe <= kErrLo) return 0.0;
  return Smoothstep01((Kokkos::log10(qe) - Kokkos::log10(kErrLo)) /
                      (Kokkos::log10(kErrHi) - Kokkos::log10(kErrLo)));
}

} // namespace srmhd
} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EIGEN_SMOOTH_MERGE_HPP_
