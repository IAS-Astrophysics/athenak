#ifndef DYN_GRMHD_EFL_EIGEN_SRMHD_R_HPP_
#define DYN_GRMHD_EFL_EIGEN_SRMHD_R_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_state.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_speeds.hpp"

namespace dyngr {
namespace efl {
namespace srmhd {

struct RFace {
  Real iw, v[3], ih, ics2, dprhoh, sqrtE;
  Real b0, b[3], b2, rhoh;
  Real E, dprho, wboa;
  Real sig1, sig5;
  int  branchA;
};

struct WaveCov { Real du0, du[3], db2, db3, dp; };

KOKKOS_FORCEINLINE_FUNCTION
void MakeRFace(const LocalState &s, const Real lam[7], RFace &rf) {
  rf.iw = 1.0/s.w;
  rf.v[0] = s.v[0];
  rf.v[1] = s.v[1];
  rf.v[2] = s.v[2];
  rf.ih = 1.0/s.h;
  rf.ics2 = 1.0/s.cs2;
  rf.dprhoh = 1.0 + rf.ics2;
  rf.dprho = rf.ih*rf.ics2;
  rf.E = s.rhoh + s.b2;
  rf.sqrtE = Kokkos::sqrt(rf.E);
  rf.b0 = s.b0;
  rf.b[0] = s.b[0];
  rf.b[1] = s.b[1];
  rf.b[2] = s.b[2];
  rf.b2 = s.b2;
  rf.rhoh = s.rhoh;
  rf.wboa = kBoAWindow*Kokkos::sqrt(s.u[0]*s.u[0] + s.w*s.w);
  rf.sig5 = (s.B[0] < 0.0) ? -1.0 : 1.0;
  rf.sig1 = -rf.sig5;
  const bool a0 = Kokkos::fabs(lam[0] - lam[1]) <= Kokkos::fabs(lam[2] - lam[1]);
  const bool a4 = Kokkos::fabs(lam[4] - lam[5]) <= Kokkos::fabs(lam[6] - lam[5]);
  rf.branchA = (a0 ? 1 : 4) | (a4 ? 16 : 64);
}

KOKKOS_FORCEINLINE_FUNCTION
void TangentDir(const RFace &rf, const LocalState &s, const Real lm, const Real iolv,
                Real &g1, Real &g2, Real &f1, Real &f2, int &flags) {
  const Real tt = lm*s.B[0]*iolv;
  g1 = (s.B[1] + tt*rf.v[1])*rf.iw;
  g2 = (s.B[2] + tt*rf.v[2])*rf.iw;
  const Real gn = Kokkos::sqrt(g1*g1 + g2*g2);
  const bool t2 = (gn <= kTypeIITol);
  if (t2) {
    f1 = kInvSqrt2;
    f2 = kInvSqrt2;
    flags |= kSRTypeII;
  } else {
    const Real ign = 1.0/gn;
    f1 = g1*ign;
    f2 = g2*ign;
  }
}

KOKKOS_FORCEINLINE_FUNCTION
void EntropyColumn(const LocalState &s, Real c[7]) {
  const Real w = s.w;
  const Real hk = s.h*(s.kt - s.cs2);
  c[0] = w*s.kt;
  c[1] = w*(s.u[0]*hk);
  c[2] = w*(s.u[1]*hk);
  c[3] = w*(s.u[2]*hk);
  c[4] = w*(w*hk);
  c[5] = 0.0;
  c[6] = 0.0;
}

template <bool kCov>
KOKKOS_FORCEINLINE_FUNCTION
void AlfvenColumn(const RFace &rf, const LocalState &s, const Real lm, const Real sig,
                  Real c[7], WaveCov &cov, int &flags) {
  const Real olv = 1.0 - lm*rf.v[0];
  const Real iolv = 1.0/olv;
  Real g1, g2, f1, f2;
  TangentDir(rf, s, lm, iolv, g1, g2, f1, f2, flags);
  const Real u0 = s.w, ux = s.u[0], uy = s.u[1], uz = s.u[2];
  const Real b0 = rf.b0, bx = rf.b[0], by = rf.b[1], bz = rf.b[2];
  const Real e = rf.E;
  const Real ses = rf.sqrtE*sig;
  const Real eux = e*ux;
  Real v1[7], v2[7];
  v1[0] = s.rho*uz;
  v1[1] = 2.0*uz*(eux + ses*bx);
  v1[2] = (e*uy + ses*by)*uz;
  v1[3] = e*(u0*u0 + uz*uz - ux*ux) + ses*(bz*uz + b0*u0 - bx*ux);
  v1[4] = 2.0*uz*(e*u0 + ses*b0);
  v1[5] = (by + ses*uy)*uz;
  v1[6] = -(by*uy) - ses*(1.0 + uy*uy);
  v2[0] = s.rho*uy;
  v2[1] = 2.0*uy*(eux + ses*bx);
  v2[2] = e*(u0*u0 + uy*uy - ux*ux) + ses*(by*uy + b0*u0 - bx*ux);
  v2[3] = (e*uz + ses*bz)*uy;
  v2[4] = 2.0*uy*(e*u0 + ses*b0);
  v2[5] = -(bz*uz) - ses*(1.0 + uz*uz);
  v2[6] = (bz + ses*uz)*uy;
  EFL_SRMHD_UNROLL
  for (int i = 0; i < 7; ++i) c[i] = f1*v1[i] - f2*v2[i];
  if constexpr (kCov) {
    const Real w = s.w;
    const Real vy = rf.v[1], vz = rf.v[2];
    const Real wo = w*olv;
    cov.du0 = f1*(w*vz) - f2*(w*vy);
    cov.du[0] = f1*(w*(lm*vz)) - f2*(w*(lm*vy));
    cov.du[1] = -(f2*wo);
    cov.du[2] = f1*wo;
    cov.db2 = -(ses*cov.du[1]);
    cov.db3 = -(ses*cov.du[2]);
    cov.dp = 0.0;
  }
}

KOKKOS_FORCEINLINE_FUNCTION
void AlfvenColumn(const RFace &rf, const LocalState &s, const Real lm, const Real sig,
                  Real c[7], int &flags) {
  WaveCov cov;
  AlfvenColumn<false>(rf, s, lm, sig, c, cov, flags);
}

template <bool kCov>
KOKKOS_FORCEINLINE_FUNCTION
int MagnetosonicColumn(const RFace &rf, const LocalState &s, const QuarticInv &qf,
                       const int slot, const Real lm, const bool brA, const Real sig,
                       Real c[7], WaveCov &cov, int &flags) {
  Real g;
  int stg = kSROK;
  if (slot == 0 || slot == 6) {
    stg = FastG(qf, s, lm, g, flags);
  } else {
    g = 1.0 - lm*lm;
  }
  const Real ig = 1.0/g;
  const Real w = s.w, u0 = s.w, ux = s.u[0], uy = s.u[1], uz = s.u[2];
  const Real vx = rf.v[0], vy = rf.v[1], vz = rf.v[2];
  const Real b0 = rf.b0, bx = rf.b[0], by = rf.b[1], bz = rf.b[2];
  const Real cs2 = s.cs2;
  const Real olv = 1.0 - lm*vx;
  const Real iolv = 1.0/olv;
  Real g1, g2, f1, f2;
  TangentDir(rf, s, lm, iolv, g1, g2, f1, f2, flags);
  const Real a = ux - lm*w;
  const Real cb = bx - lm*b0;
  const Real a2 = a*a;
  const Real ga2 = g + a2;
  const Real gac = ga2*cs2;
  const Real opg = 1.0 + a2*ig;
  const Real olv2 = olv*olv;
  const Real w2 = w*w;
  const Real a11 = w2*(olv2 - vz*vz*g);
  const Real a22 = w2*(olv2 - vy*vy*g);
  const Real a12 = w2*vy*vz*g;
  const Real det = w2*w2*olv2*(olv2 - g*(vy*vy + vz*vz));
  const Real idet = 1.0/det;
  const Real al1[4] = {w*vz, w*(lm*vz), 0.0, w*olv};
  const Real al2[4] = {-(w*vy), -(w*(lm*vy)), -(w*olv), 0.0};
  const Real n1 = f1*a12 + f2*a22;
  const Real n2 = f1*a11 + f2*a12;
  const Real irs = 1.0/Kokkos::sqrt(det*(f1*f1*a11 + 2.0*f1*f2*a12 + f2*f2*a22));
  Real bh[4];
  EFL_SRMHD_UNROLL
  for (int i = 0; i < 4; ++i) bh[i] = (n1*al1[i] - n2*al2[i])*irs;
  const Real rq = (a11*g1*g1 + 2.0*a12*g1*g2 + a22*g2*g2)*idet;
  const Real bt = w*olv*Kokkos::sqrt((rq < 0.0) ? 0.0 : rq);
  Real boa;
  if (Kokkos::fabs(a) <= rf.wboa) {
    const Real rad = rf.rhoh + rf.b2*rf.ics2 - rf.rhoh*(rf.ics2 - 1.0)*a2*ig;
    boa = -sig*Kokkos::sqrt((rad < 0.0) ? 0.0 : rad);
    flags |= kSRBoAWindow;
  } else {
    boa = cb/a;
  }
  const Real da = a2 - gac;
  const Real sa = a2 + gac;
  const bool ta = !(Kokkos::fabs(da) > kTypeIIpTol*sa);
  const Real ih = rf.ih, dprho = rf.dprho, dprhoh = rf.dprhoh;
  if (brA) {
    if (ta) flags |= kSRTypeIIpA;
    const Real q = ta ? 0.0 : bt/da;
    const Real cc = -(gac*q);
    const Real k1 = q*(1.0 - cs2);
    const Real k2 = 2.0*u0*cs2*g;
    c[0] = a*q*ih*(lm + a*u0) - boa*ih*bh[0] + cc*u0*dprho;
    c[1] = opg*(k1*a*(ux*lm + u0) + q*ux*k2 - boa*(bh[1]*u0 + bh[0]*ux) +
                (bh[1]*b0 + bh[0]*bx)) + u0*ux*cc*dprhoh;
    const Real kk = k1*a*lm + q*k2;
    c[2] = opg*(uy*kk - boa*(bh[2]*u0 + bh[0]*uy) + (bh[2]*b0 + bh[0]*by)) +
           u0*uy*cc*dprhoh;
    c[3] = opg*(uz*kk - boa*(bh[3]*u0 + bh[0]*uz) + (bh[3]*b0 + bh[0]*bz)) +
           u0*uz*cc*dprhoh;
    c[4] = opg*(2.0*u0*(k1*a*lm + q*u0*cs2*g) + bt + (b0 - boa*u0)*2.0*bh[0]) +
           cc*(dprhoh*u0*u0 - 1.0);
    const Real fac = (ux*lm - u0)*ig;
    c[5] = fac*bh[2] + uy*bh[0];
    c[6] = fac*bh[3] + uz*bh[0];
    if constexpr (kCov) {
      const Real irh = 1.0/rf.rhoh;
      const Real ke = (a*q)*irh;
      const Real kb = boa*irh;
      const Real ku = -(boa*cc)*irh;
      cov.du0 = ke*(lm + a*u0) - kb*bh[0];
      cov.du[0] = ke*(1.0 + a*ux) - kb*bh[1];
      cov.du[1] = ke*(a*uy) - kb*bh[2];
      cov.du[2] = ke*(a*uz) - kb*bh[3];
      cov.db2 = ku*uy - opg*bh[2];
      cov.db3 = ku*uz - opg*bh[3];
      cov.dp = cc;
    }
  } else {
    const Real rbg = rf.rhoh*a2;
    const Real bg = rf.b2*g;
    const Real db = rbg - bg;
    const Real sb = rbg + Kokkos::fabs(bg);
    const bool tb = !(Kokkos::fabs(db) > kTypeIIpTol*sb);
    const bool t2p = ta && tb;
    if (t2p) flags |= kSRTypeIIpB;
    const Real pid = cs2*g*ga2*(bt*bt);
    const bool useid = (Kokkos::fabs(db)*sa < kDBIdentity*Kokkos::fabs(da)*sb) &&
                       (pid > 0.0);
    if (useid) flags |= kSRDBIdentity;
    const Real num = useid ? da : 1.0;
    const Real den = useid ? pid : db;
    const Real idb = t2p ? 0.0 : num/den;
    const Real wo = w*olv*idet;
    const Real cc1 = (g1*a12 + g2*a22)*wo;
    const Real cc2 = -((g1*a11 + g2*a12)*wo);
    Real btq[4];
    EFL_SRMHD_UNROLL
    for (int i = 0; i < 4; ++i) btq[i] = (cc1*al1[i] + cc2*al2[i])*idb;
    const Real igc = ig*rf.ics2;
    const Real m0 = a*(1.0 - cs2);
    const Real k2 = 2.0*u0*cs2*g;
    c[0] = a*ih*rf.ics2/ga2*(lm + a*u0) - boa*ih*btq[0]*g - u0*dprho;
    c[1] = (m0*(ux*lm + u0) + ux*k2)*igc +
           ga2*(btq[1]*b0 + btq[0]*bx - (btq[1]*u0 + btq[0]*ux)*boa) - u0*ux*dprhoh;
    const Real kk = (m0*lm + k2)*igc;
    c[2] = uy*kk + ga2*(btq[2]*b0 + btq[0]*by - (btq[2]*u0 + btq[0]*uy)*boa) -
           u0*uy*dprhoh;
    c[3] = uz*kk + ga2*(btq[3]*b0 + btq[0]*bz - (btq[3]*u0 + btq[0]*uz)*boa) -
           u0*uz*dprhoh;
    c[4] = (2.0*u0*(m0*lm + u0*cs2*g) + da)*igc + 2.0*btq[0]*ga2*(b0 - boa*u0) -
           dprhoh*u0*u0 + 1.0;
    const Real fac = ux*lm - u0;
    c[5] = fac*btq[2] + g*uy*btq[0];
    c[6] = fac*btq[3] + g*uz*btq[0];
    if constexpr (kCov) {
      const Real irh = 1.0/rf.rhoh;
      const Real ke = a*(irh*rf.ics2)/ga2;
      const Real kb = (boa*g)*irh;
      const Real ku = boa*irh;
      cov.du0 = ke*(lm + a*u0) - kb*btq[0];
      cov.du[0] = ke*(1.0 + a*ux) - kb*btq[1];
      cov.du[1] = ke*(a*uy) - kb*btq[2];
      cov.du[2] = ke*(a*uz) - kb*btq[3];
      cov.db2 = ku*uy - ga2*btq[2];
      cov.db3 = ku*uz - ga2*btq[3];
      cov.dp = -1.0;
    }
  }
  return stg;
}

KOKKOS_FORCEINLINE_FUNCTION
int UnitTauColumn(Real c[7]) {
  c[4] = c[4] - c[0];
  Real s2 = c[0]*c[0];
  EFL_SRMHD_UNROLL
  for (int i = 1; i < 7; ++i) s2 = s2 + c[i]*c[i];
  const Real n = Kokkos::sqrt(s2);
  if (!(n > 0.0) || !Kokkos::isfinite(n)) return kSRColumn;
  const Real in = 1.0/n;
  EFL_SRMHD_UNROLL
  for (int i = 0; i < 7; ++i) c[i] = c[i]*in;
  return kSROK;
}

template <bool kCov>
KOKKOS_FORCEINLINE_FUNCTION
int BuildColumn(const int slot, const Real lam_m, const int branchA, const Real sig,
                const RFace &rf, const LocalState &s, const QuarticInv &qf, Real col[7],
                WaveCov &cov, int &flags) {
  int st = kSROK;
  if (slot == 3) {
    EntropyColumn(s, col);
    if constexpr (kCov) {
      cov.du0 = 0.0;
      cov.du[0] = 0.0;
      cov.du[1] = 0.0;
      cov.du[2] = 0.0;
      cov.db2 = 0.0;
      cov.db3 = 0.0;
      cov.dp = 0.0;
    }
  } else if (slot == 1 || slot == 5) {
    AlfvenColumn<kCov>(rf, s, lam_m, sig, col, cov, flags);
  } else {
    st = MagnetosonicColumn<kCov>(rf, s, qf, slot, lam_m, branchA != 0, sig, col, cov,
                                  flags);
  }
  const int su = UnitTauColumn(col);
  return (st == kSROK && su == kSROK) ? kSROK : kSRColumn;
}

KOKKOS_FORCEINLINE_FUNCTION
int BuildR(const LocalState &s, const Real lam[7], Real R[7][7], int &flags) {
  QuarticInv qf;
  Invariants(s, qf);
  RFace rf;
  MakeRFace(s, lam, rf);
  WaveCov cov;
  constexpr int kOrder[7] = {3, 1, 5, 0, 2, 4, 6};
  int st = kSROK;
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) {
    const int m = kOrder[n];
    const Real sig = (m < 3) ? rf.sig1 : rf.sig5;
    Real c[7];
    st |= BuildColumn<false>(m, lam[m], (rf.branchA >> m) & 1, sig, rf, s, qf, c, cov,
                             flags);
    EFL_SRMHD_UNROLL
    for (int i = 0; i < 7; ++i) R[i][m] = c[i];
  }
  return (st == kSROK) ? kSROK : kSRColumn;
}

} // namespace srmhd
} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EIGEN_SRMHD_R_HPP_
