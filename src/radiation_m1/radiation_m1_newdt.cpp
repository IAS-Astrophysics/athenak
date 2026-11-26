//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radiation_m1_newdt.cpp
//! \brief function to compute radiation timestep across all MeshBlock(s) in a
// MeshBlockPack

#include <math.h>

#include <limits>
#include <iostream>
#include <algorithm> // min

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "driver/driver.hpp"
#include "radiation_m1/radiation_m1.hpp"


namespace radiationm1 {

//----------------------------------------------------------------------------------------
// \!fn void RadiationM1::NewTimeStep()
// \brief calculate the minimum timestep within a MeshBlockPack for radiation problems

TaskStatus RadiationM1::NewTimeStep(Driver *pdrive, int stage) {
  Real dt1 = std::numeric_limits<float>::max();
  Real dt2 = std::numeric_limits<float>::max();
  Real dt3 = std::numeric_limits<float>::max();

  // capture class variables for kernel
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, nx1 = indcs.nx1;
  int js = indcs.js, nx2 = indcs.nx2;
  int ks = indcs.ks, nx3 = indcs.nx3;
  auto &mbsize = pmy_pack->pmb->mb_size;
  int nmb = pmy_pack->nmb_thispack;
  auto &adm = pmy_pack->padm->adm;

  // dx_i over the largest characteristic speed alpha*sqrt(gamma^ii) + |beta^i|, the
  // same speed the flux kernel uses; this reduces to dx_i in flat space.
  const int nmkji = nmb*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji  = nx2*nx1;
  Kokkos::parallel_reduce("radiation_m1_newdt",
                          Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
                          KOKKOS_LAMBDA(const int &idx, Real &min_dt1, Real &min_dt2,
                                        Real &min_dt3) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real uxx, uxy, uxz, uyy, uyz, uzz;
    Real const det = adm::SpatialDet(
        adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i), adm.g_dd(m,0,2,k,j,i),
        adm.g_dd(m,1,1,k,j,i), adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i));
    adm::SpatialInv(1.0/det,
        adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i), adm.g_dd(m,0,2,k,j,i),
        adm.g_dd(m,1,1,k,j,i), adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i),
        &uxx, &uxy, &uxz, &uyy, &uyz, &uzz);
    Real const alp = adm.alpha(m,k,j,i);
    Real const c1 = alp*Kokkos::sqrt(uxx) + Kokkos::fabs(adm.beta_u(m,0,k,j,i));
    Real const c2 = alp*Kokkos::sqrt(uyy) + Kokkos::fabs(adm.beta_u(m,1,k,j,i));
    Real const c3 = alp*Kokkos::sqrt(uzz) + Kokkos::fabs(adm.beta_u(m,2,k,j,i));
    min_dt1 = Kokkos::fmin(mbsize.d_view(m).dx1/c1, min_dt1);
    min_dt2 = Kokkos::fmin(mbsize.d_view(m).dx2/c2, min_dt2);
    min_dt3 = Kokkos::fmin(mbsize.d_view(m).dx3/c3, min_dt3);
  }, Kokkos::Min<Real>(dt1), Kokkos::Min<Real>(dt2), Kokkos::Min<Real>(dt3));

  // compute minimum of dt1/dt2/dt3 for 1D/2D/3D problems
  dtnew = dt1;
  if (pmy_pack->pmesh->multi_d) { dtnew = std::min(dtnew, dt2); }
  if (pmy_pack->pmesh->three_d) { dtnew = std::min(dtnew, dt3); }

  return TaskStatus::complete;
}
} // namespace radiationm1
