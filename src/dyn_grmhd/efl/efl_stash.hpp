#ifndef DYN_GRMHD_EFL_EFL_STASH_HPP_
#define DYN_GRMHD_EFL_EFL_STASH_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"

namespace dyngr {
namespace efl {

struct RegStash {
  Real v[2][14];
  KOKKOS_FORCEINLINE_FUNCTION
  void store(const int k, const Real col[7], const Real rho[7]) {
    for (int n = 0; n < 7; ++n) {
      v[k][n] = col[n];
      v[k][7 + n] = rho[n];
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION
  void load(const int k, Real col[7], Real rho[7]) const {
    for (int n = 0; n < 7; ++n) {
      col[n] = v[k][n];
      rho[n] = v[k][7 + n];
    }
  }
};

struct VolatileLocalStash {
  volatile Real v[2][14];
  KOKKOS_FORCEINLINE_FUNCTION
  void store(const int k, const Real col[7], const Real rho[7]) {
    for (int n = 0; n < 7; ++n) {
      v[k][n] = col[n];
      v[k][7 + n] = rho[n];
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION
  void load(const int k, Real col[7], Real rho[7]) const {
    for (int n = 0; n < 7; ++n) {
      col[n] = v[k][n];
      rho[n] = v[k][7 + n];
    }
  }
};

} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EFL_STASH_HPP_
