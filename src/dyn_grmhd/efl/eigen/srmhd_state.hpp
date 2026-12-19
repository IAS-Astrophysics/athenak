#ifndef DYN_GRMHD_EFL_EIGEN_SRMHD_STATE_HPP_
#define DYN_GRMHD_EFL_EIGEN_SRMHD_STATE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define EFL_SRMHD_UNROLL _Pragma("unroll")
#else
#define EFL_SRMHD_UNROLL
#endif

namespace dyngr {
namespace efl {
namespace srmhd {

enum SRStatus : int {
  kSROK = 0,
  kSRState = 1,
  kSRBracket = 2,
  kSRRoot = 3,
  kSRColumn = 4,
  kSRSingular = 5
};

enum SRFlag : int {
  kSRZeroBracket = 1,
  kSRTypeII = 2,
  kSRTypeIIpA = 4,
  kSRTypeIIpB = 8,
  kSRBoAWindow = 16,
  kSRFastGRescue = 32,
  kSRDBIdentity = 64
};

constexpr Real kEps        = 2.220446049250313e-16;
constexpr Real kTypeIITol  = 1.0e-14;
constexpr Real kTypeIIpTol = 1.0e-14;
constexpr Real kDBIdentity = 1.0e-2;
constexpr Real kFastGGate  = 1.0e-2;
constexpr int  kFastGRescue = 4;
constexpr Real kBoAWindow  = 1.0e-8;
constexpr Real kRootStep   = 1.0e-9;
constexpr Real kRootQuad   = 0.25;
constexpr Real kRootFloor  = 1.0e-3;
constexpr Real kWeakStart  = 1.0e-4;
constexpr int  kRootMaxIt  = 64;
constexpr Real kMergeTau   = 1.0e-2;
constexpr Real kQLo = 1.0e-9;
constexpr Real kQHi = 1.0e-6;
constexpr Real kErrLo = 1.0e-9;
constexpr Real kErrHi = 1.0e-6;
constexpr Real kFastBoundTol = 1.0e-12;
constexpr Real kInvSqrt2 = 0.7071067811865475;

struct QuarticInv {
  Real c1;
  Real c2;
  Real ux, w, iw;
  Real b0, bx;
  Real sqrtE;
  Real cs2, va2;
};

struct LocalState {
  Real rho, h, cs2, kt;
  Real u[3], w;
  Real B[3];
  Real v[3], b0, b[3], b2, rhoh;
};

KOKKOS_FORCEINLINE_FUNCTION
int MakeQuarticInv(const Real rhoh, const Real cs2, const Real ics2, const Real ux,
                   const Real w, const Real iw, const Real b0, const Real bx,
                   const Real b2, QuarticInv &q) {
  const Real e = rhoh + b2;
  q.c1 = rhoh*(ics2 - 1.0);
  q.c2 = rhoh + b2*ics2;
  q.ux = ux;
  q.w = w;
  q.iw = iw;
  q.b0 = b0;
  q.bx = bx;
  q.sqrtE = Kokkos::sqrt(e);
  q.cs2 = cs2;
  q.va2 = b2/e;
  const bool ok = (rhoh > 0.0) && (cs2 > 0.0) && (cs2 < 1.0) && (ics2 > 1.0) &&
                  (w >= 1.0) && (e > 0.0) &&
                  Kokkos::isfinite(rhoh) && Kokkos::isfinite(ics2) &&
                  Kokkos::isfinite(ux) && Kokkos::isfinite(w) && Kokkos::isfinite(iw) &&
                  Kokkos::isfinite(b0) && Kokkos::isfinite(bx) && Kokkos::isfinite(b2) &&
                  Kokkos::isfinite(e);
  return ok ? kSROK : kSRState;
}

KOKKOS_FORCEINLINE_FUNCTION
int MakeLocalState(const Real rho, const Real h, const Real cs2, const Real kt,
                   const Real u[3], const Real w, const Real B[3], LocalState &s,
                   Real &E, Real &sqrtE) {
  bool ok = (rho > 0.0) && (h > 0.0) && (cs2 > 0.0) && (cs2 < 1.0) && (kt >= 0.0) &&
            (w >= 1.0) && Kokkos::isfinite(rho) && Kokkos::isfinite(h) &&
            Kokkos::isfinite(kt) && Kokkos::isfinite(w);
  EFL_SRMHD_UNROLL
  for (int a = 0; a < 3; ++a) {
    ok = ok && Kokkos::isfinite(u[a]) && Kokkos::isfinite(B[a]);
  }
  const Real iw = 1.0/w;
  const Real v0 = u[0]*iw, v1 = u[1]*iw, v2 = u[2]*iw;
  const Real bv = B[0]*v0 + B[1]*v1 + B[2]*v2;
  const Real bb = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const Real b2 = bb*iw*iw + bv*bv;
  E = rho*h + b2;
  ok = ok && (E > 0.0) && Kokkos::isfinite(E);
  sqrtE = Kokkos::sqrt(E);
  const Real ie = 1.0/E;
  const Real ise = 1.0/sqrtE;
  s.rho = rho*ie;
  s.h = h;
  s.cs2 = cs2;
  s.kt = kt;
  s.u[0] = u[0];
  s.u[1] = u[1];
  s.u[2] = u[2];
  s.w = w;
  s.v[0] = v0;
  s.v[1] = v1;
  s.v[2] = v2;
  s.B[0] = B[0]*ise;
  s.B[1] = B[1]*ise;
  s.B[2] = B[2]*ise;
  s.b0 = w*(s.B[0]*v0 + s.B[1]*v1 + s.B[2]*v2);
  s.b[0] = s.B[0]*iw + s.b0*v0;
  s.b[1] = s.B[1]*iw + s.b0*v1;
  s.b[2] = s.B[2]*iw + s.b0*v2;
  s.b2 = b2*ie;
  s.rhoh = s.rho*h;
  return ok ? kSROK : kSRState;
}

KOKKOS_FORCEINLINE_FUNCTION
void Invariants(const LocalState &s, QuarticInv &q) {
  const Real ics2 = 1.0/s.cs2;
  const Real e = s.rhoh + s.b2;
  q.c1 = s.rhoh*(ics2 - 1.0);
  q.c2 = s.rhoh + s.b2*ics2;
  q.ux = s.u[0];
  q.w = s.w;
  q.iw = 1.0/s.w;
  q.b0 = s.b0;
  q.bx = s.b[0];
  q.sqrtE = Kokkos::sqrt(e);
  q.cs2 = s.cs2;
  q.va2 = s.b2/e;
}

} // namespace srmhd
} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EIGEN_SRMHD_STATE_HPP_
