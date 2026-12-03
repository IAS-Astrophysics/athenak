#ifndef DYN_GRMHD_EFL_EIGEN_LU7_HPP_
#define DYN_GRMHD_EFL_EIGEN_LU7_HPP_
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

template <int N>
struct LUN {
  Real a[N][N];
  Real rp[N];
  unsigned mask;
};

using LU7 = LUN<7>;

enum LUStatus : int {kLUOK = 0, kLUSingular = 1};

template <int N>
KOKKOS_FORCEINLINE_FUNCTION
constexpr int LUSwapBit(const int k, const int i) {
  return k*(N - 1) - (k*(k - 1))/2 + (i - k - 1);
}

template <int N>
KOKKOS_FORCEINLINE_FUNCTION
int Factor(LUN<N> &f, Real &q) {
  static_assert(N >= 2 && N*(N - 1)/2 <= 32, "LUN<N>: the mask holds N (N-1)/2 bits");
  q = Kokkos::Experimental::infinity_v<Real>;
  f.mask = 0u;
  EFL_SRMHD_UNROLL
  for (int k = 0; k < N; ++k) {
    EFL_SRMHD_UNROLL
    for (int i = k + 1; i < N; ++i) {
      const bool s = Kokkos::fabs(f.a[i][k]) > Kokkos::fabs(f.a[k][k]);
      EFL_SRMHD_UNROLL
      for (int j = k; j < N; ++j) {
        const Real t = f.a[k][j];
        f.a[k][j] = s ? f.a[i][j] : t;
        f.a[i][j] = s ? t : f.a[i][j];
      }
      f.mask |= static_cast<unsigned>(s) << LUSwapBit<N>(k, i);
    }
    const Real u = f.a[k][k];
    const Real au = Kokkos::fabs(u);
    if (!(au > 0.0) || !Kokkos::isfinite(u)) {
      q = 0.0;
      return kLUSingular;
    }
    const Real rinv = 1.0/u;
    f.rp[k] = rinv;
    q = (au < q) ? au : q;
    EFL_SRMHD_UNROLL
    for (int i = k + 1; i < N; ++i) {
      f.a[i][k] = f.a[i][k]*rinv;
      EFL_SRMHD_UNROLL
      for (int j = k + 1; j < N; ++j) f.a[i][j] = f.a[i][j] - f.a[i][k]*f.a[k][j];
    }
  }
  return kLUOK;
}

template <int N>
KOKKOS_FORCEINLINE_FUNCTION
void Solve(const LUN<N> &f, Real w[N]) {
  EFL_SRMHD_UNROLL
  for (int k = 0; k < N - 1; ++k) {
    EFL_SRMHD_UNROLL
    for (int i = k + 1; i < N; ++i) {
      const bool s = ((f.mask >> LUSwapBit<N>(k, i)) & 1u) != 0u;
      const Real t = w[k];
      w[k] = s ? w[i] : t;
      w[i] = s ? t : w[i];
    }
    const Real wk = w[k];
    EFL_SRMHD_UNROLL
    for (int i = k + 1; i < N; ++i) w[i] = w[i] - f.a[i][k]*wk;
  }
  EFL_SRMHD_UNROLL
  for (int k = N - 1; k >= 0; --k) {
    w[k] = w[k]*f.rp[k];
    const Real wk = w[k];
    EFL_SRMHD_UNROLL
    for (int i = 0; i < k; ++i) w[i] = w[i] - f.a[i][k]*wk;
  }
}

KOKKOS_FORCEINLINE_FUNCTION
void Apply(const LUN<7> &f, Real z[7]) {
  Real t[7];
  EFL_SRMHD_UNROLL
  for (int i = 0; i < 7; ++i) {
    Real s = f.a[i][i]*z[i];
    EFL_SRMHD_UNROLL
    for (int j = i + 1; j < 7; ++j) s = s + f.a[i][j]*z[j];
    t[i] = s;
  }
  EFL_SRMHD_UNROLL
  for (int k = 5; k >= 0; --k) {
    const Real tk = t[k];
    EFL_SRMHD_UNROLL
    for (int i = k + 1; i < 7; ++i) t[i] = t[i] + f.a[i][k]*tk;
    EFL_SRMHD_UNROLL
    for (int i = 6; i > k; --i) {
      const bool s = ((f.mask >> LUSwapBit<7>(k, i)) & 1u) != 0u;
      const Real x = t[k];
      t[k] = s ? t[i] : x;
      t[i] = s ? x : t[i];
    }
  }
  EFL_SRMHD_UNROLL
  for (int i = 0; i < 7; ++i) z[i] = t[i];
}

} // namespace srmhd
} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EIGEN_LU7_HPP_
