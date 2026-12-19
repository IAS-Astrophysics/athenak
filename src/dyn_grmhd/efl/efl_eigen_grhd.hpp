#ifndef DYN_GRMHD_EFL_EFL_EIGEN_GRHD_HPP_
#define DYN_GRMHD_EFL_EFL_EIGEN_GRHD_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <math.h>

#include "athena.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/frame/dir_layout.hpp"

namespace dyngr {
namespace efl {

using frame::SymIndex;
using frame::GatherMetric;
using frame::GatherVector;

KOKKOS_FORCEINLINE_FUNCTION
void NormalCofactors(const Real g[6], Real c[3], Real &det) {
  c[0] = g[3]*g[5] - g[4]*g[4];
  c[1] = g[2]*g[4] - g[1]*g[5];
  c[2] = g[1]*g[4] - g[2]*g[3];
  det = g[0]*c[0] + g[1]*c[1] + g[2]*c[2];
}

KOKKOS_FORCEINLINE_FUNCTION
void AcousticSpeeds(const Real gnn, const Real un, const Real usq, const Real cs2,
                    Real &lam_m, Real &lam_p) {
  const Real vn = un/sqrt(1.0 + usq);
  Real b = gnn*usq - un*un;
  b = (b < 0.0) ? 0.0 : b;
  const Real cs = sqrt(cs2);
  const Real s = sqrt(gnn + b*(1.0 - cs2));
  lam_p = (vn*s + cs*gnn)/(s + cs*vn);
  lam_m = (vn*s - cs*gnn)/(s - cs*vn);
}

KOKKOS_FORCEINLINE_FUNCTION
bool AcousticValid(const Real h, const Real cs2, const Real kt, const Real c2_gate) {
  return (h > 0.0) && (cs2 >= c2_gate) && (cs2 < 1.0) && IsFinite(h) && IsFinite(kt);
}

KOKKOS_INLINE_FUNCTION
void AcousticEigenvectors(const Real g[6], const Real u[3], const Real h,
                          const Real cs2, const Real kt,
                          Real lm[5], Real lp[5], Real rm[5], Real rp[5]) {
  Real c[3], det;
  NormalCofactors(g, c, det);
  const Real gnn = c[0]/det;

  const Real gu0 = g[0]*u[0] + g[1]*u[1] + g[2]*u[2];
  const Real gu1 = g[1]*u[0] + g[3]*u[1] + g[4]*u[2];
  const Real gu2 = g[2]*u[0] + g[4]*u[1] + g[5]*u[2];
  const Real usq = u[0]*gu0 + u[1]*gu1 + u[2]*gu2;
  const Real w = sqrt(1.0 + usq);
  const Real iw = 1.0/w;
  const Real hw = h*w;
  const Real v[3] = {u[0]*iw, u[1]*iw, u[2]*iw};
  const Real vl[3] = {gu0*iw, gu1*iw, gu2*iw};

  Real b = (g[5]*gu1*gu1 - 2.0*g[4]*gu1*gu2 + g[3]*gu2*gu2)/det;
  b = (b < 0.0) ? 0.0 : b;
  const Real cs = sqrt(cs2);
  const Real s = sqrt(gnn + b*(1.0 - cs2));
  const Real ics = cs/s;
  const Real xi = det*(gnn + b)*iw*iw;
  const Real w2xi = det*(gnn + b);
  const Real sn = s/(2.0*hw*cs2*cs*xi);

  rp[0] = 1.0;
  rp[1] = hw*(vl[0] + ics);
  rp[2] = hw*vl[1];
  rp[3] = hw*vl[2];
  rp[4] = hw*(1.0 + ics*v[0]) - 1.0;
  rm[0] = 1.0;
  rm[1] = hw*(vl[0] - ics);
  rm[2] = hw*vl[1];
  rm[3] = hw*vl[2];
  rm[4] = hw*(1.0 - ics*v[0]) - 1.0;

  const Real ktc = kt + cs2;
  const Real ktm = kt - cs2;
  {
    const Real vv = -ics;
    const Real q = -cs*(cs + kt*v[0]/s);
    const Real t5 = -cs2*(vv*det*b - det*v[0]) - kt*w2xi*vv;
    lm[0] = sn*(ktm*hw*vv*xi + t5);
    lm[1] = sn*(c[0]*q + vv*ktc*(w2xi*v[0] - c[0]*v[0]));
    lm[2] = sn*(c[1]*q + vv*ktc*(w2xi*v[1] - c[1]*v[0]));
    lm[3] = sn*(c[2]*q + vv*ktc*(w2xi*v[2] - c[2]*v[0]));
    lm[4] = sn*t5;
  }
  {
    const Real vv = ics;
    const Real q = -cs*(cs - kt*v[0]/s);
    const Real t5 = -cs2*(vv*det*b - det*v[0]) - kt*w2xi*vv;
    lp[0] = -sn*(ktm*hw*vv*xi + t5);
    lp[1] = -sn*(c[0]*q + vv*ktc*(w2xi*v[0] - c[0]*v[0]));
    lp[2] = -sn*(c[1]*q + vv*ktc*(w2xi*v[1] - c[1]*v[0]));
    lp[3] = -sn*(c[2]*q + vv*ktc*(w2xi*v[2] - c[2]*v[0]));
    lp[4] = -sn*t5;
  }
}

KOKKOS_INLINE_FUNCTION
void AcousticPrimitiveRows(const Real g[6], const Real u[3], const Real rho,
                           const Real h, const Real cs2, Real qm[4], Real qp[4]) {
  Real c[3], det;
  NormalCofactors(g, c, det);
  const Real gnn = c[0]/det;

  const Real gu0 = g[0]*u[0] + g[1]*u[1] + g[2]*u[2];
  const Real gu1 = g[1]*u[0] + g[3]*u[1] + g[4]*u[2];
  const Real gu2 = g[2]*u[0] + g[4]*u[1] + g[5]*u[2];
  const Real usq = u[0]*gu0 + u[1]*gu1 + u[2]*gu2;
  const Real w = sqrt(1.0 + usq);
  const Real iw = 1.0/w;
  const Real vn = u[0]*iw;
  Real b = (g[5]*gu1*gu1 - 2.0*g[4]*gu1*gu2 + g[3]*gu2*gu2)/det;
  b = (b < 0.0) ? 0.0 : b;
  const Real cs = sqrt(cs2);
  const Real s = sqrt(gnn + b*(1.0 - cs2));
  const Real xi = det*(gnn + b)*iw*iw;
  const Real sn = s/(2.0*h*w*cs2*cs*xi);

  const Real t[3] = {-(1.0 + u[1]*gu1 + u[2]*gu2)*iw*iw, vn*gu1*iw, vn*gu2*iw};
  const Real ru = rho*h*w*cs2;
  const Real am = sn*det*(1.0 - cs*vn/s);
  const Real ap = sn*det*(1.0 + cs*vn/s);
  for (int k = 0; k < 3; ++k) {
    qm[k] = am*ru*t[k];
    qp[k] = -ap*ru*t[k];
  }
  qm[3] = am*cs*s;
  qp[3] = ap*cs*s;
}

KOKKOS_FORCEINLINE_FUNCTION
void CellFluxGRHD(const Real U[5], const Real alpha, const Real beta_n,
                  const Real sdetg, const Real p, const Real vn, Real F[5]) {
  const Real lam0 = alpha*vn - beta_n;
  const Real pi = alpha*sdetg*p;
  F[0] = lam0*U[0];
  F[1] = lam0*U[1] + pi;
  F[2] = lam0*U[2];
  F[3] = lam0*U[3];
  F[4] = lam0*U[4] + pi*vn;
}

} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EFL_EIGEN_GRHD_HPP_
