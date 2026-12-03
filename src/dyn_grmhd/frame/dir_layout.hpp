#ifndef DYN_GRMHD_FRAME_DIR_LAYOUT_HPP_
#define DYN_GRMHD_FRAME_DIR_LAYOUT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"

namespace dyngr {
namespace frame {

KOKKOS_FORCEINLINE_FUNCTION
constexpr int SymIndex(const int a, const int b) {
  return (a == b) ? ((a == 0) ? 0 : ((a == 1) ? 3 : 5)) :
         ((a + b == 1) ? 1 : ((a + b == 2) ? 2 : 4));
}

template<int Dir>
KOKKOS_FORCEINLINE_FUNCTION
void GatherMetric(const Real g3d[6], Real g[6]) {
  constexpr int n = Dir, t1 = (Dir + 1) % 3, t2 = (Dir + 2) % 3;
  g[0] = g3d[SymIndex(n, n)];
  g[1] = g3d[SymIndex(n, t1)];
  g[2] = g3d[SymIndex(n, t2)];
  g[3] = g3d[SymIndex(t1, t1)];
  g[4] = g3d[SymIndex(t1, t2)];
  g[5] = g3d[SymIndex(t2, t2)];
}

template<int Dir>
KOKKOS_FORCEINLINE_FUNCTION
void GatherVector(const Real a[3], Real r[3]) {
  r[0] = a[Dir];
  r[1] = a[(Dir + 1) % 3];
  r[2] = a[(Dir + 2) % 3];
}

template<int Dir>
KOKKOS_FORCEINLINE_FUNCTION
void ScatterVector(const Real r[3], Real a[3]) {
  a[Dir] = r[0];
  a[(Dir + 1) % 3] = r[1];
  a[(Dir + 2) % 3] = r[2];
}

} // namespace frame
} // namespace dyngr

#endif  // DYN_GRMHD_FRAME_DIR_LAYOUT_HPP_
