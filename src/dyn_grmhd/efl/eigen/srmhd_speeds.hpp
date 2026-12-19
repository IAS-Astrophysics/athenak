#ifndef DYN_GRMHD_EFL_EIGEN_SRMHD_SPEEDS_HPP_
#define DYN_GRMHD_EFL_EIGEN_SRMHD_SPEEDS_HPP_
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
void N4Eval(const QuarticInv &q, const Real x, Real &f, Real &fp, Real &scale) {
  const Real a = q.ux - x*q.w;
  const Real cb = q.bx - x*q.b0;
  const Real g = 1.0 - x*x;
  const Real a2 = a*a;
  const Real t1 = q.c1*(a2*a2);
  const Real t2 = q.c2*a2*g;
  const Real t3 = cb*cb*g;
  f = t1 - t2 + t3;
  scale = Kokkos::fabs(t1) + Kokkos::fabs(t2) + Kokkos::fabs(t3);
  fp = -4.0*q.c1*q.w*(a2*a) + 2.0*q.c2*a*(q.w*g + a*x) - 2.0*cb*(q.b0*g + cb*x);
}

KOKKOS_FORCEINLINE_FUNCTION
int AlfvenPair(const QuarticInv &q, Real &la_min, Real &la_max, Real &vx) {
  vx = q.ux*q.iw;
  const Real lp = (q.bx + q.sqrtE*q.ux)/(q.b0 + q.sqrtE*q.w);
  const Real lm = (q.bx - q.sqrtE*q.ux)/(q.b0 - q.sqrtE*q.w);
  const Real mn = (lm < lp) ? lm : lp;
  const Real mx = (lm > lp) ? lm : lp;
  la_min = (vx < mn) ? vx : mn;
  la_max = (vx > mx) ? vx : mx;
  if (!Kokkos::isfinite(lp) || !Kokkos::isfinite(lm) || !Kokkos::isfinite(vx)) {
    return kSRBracket;
  }
  if (!(la_min >= -1.0) || !(la_max <= 1.0)) return kSRBracket;
  return kSROK;
}

KOKKOS_FORCEINLINE_FUNCTION
void IsoFastStart(const QuarticInv &q, const Real vx, Real &xm, Real &xp) {
  const Real cm2 = q.cs2 + q.va2*(1.0 - q.cs2);
  const Real v2 = 1.0 - q.iw*q.iw;
  const Real disc = cm2*(1.0 - v2)*(1.0 - v2*cm2 - vx*vx*(1.0 - cm2));
  const Real sd = Kokkos::sqrt((0.0 > disc) ? 0.0 : disc);
  const Real den = 1.0 - v2*cm2;
  const Real c = vx*(1.0 - cm2);
  xm = (c - sd)/den;
  xp = (c + sd)/den;
}

KOKKOS_FORCEINLINE_FUNCTION
int RootInBracket(const QuarticInv &q, Real lo, Real hi, const int sgn_lo,
                  const Real start, Real &x, int &flags, int *nev = nullptr) {
  if (nev != nullptr) *nev = 0;
  x = 0.5*(lo + hi);
  if (!(hi - lo >= 0.0)) return kSRRoot;
  const Real alo = Kokkos::fabs(lo), ahi = Kokkos::fabs(hi);
  const Real m0 = (ahi > alo) ? ahi : alo;
  const Real d = 4.0*kEps*((kRootFloor > m0) ? kRootFloor : m0);
  if (!(hi - lo > d)) {
    x = 0.5*(lo + hi);
    flags |= kSRZeroBracket;
    return kSROK;
  }
  if (Kokkos::isfinite(start)) {
    const Real lod = lo + d, hid = hi - d;
    const Real xs = (lod > start) ? lod : start;
    x = (hid < xs) ? hid : xs;
  } else {
    x = 0.5*(lo + hi);
  }
  Real dxold = hi - lo;
  Real dx = hi - lo;
  for (int it = 0; it < kRootMaxIt; ++it) {
    Real f, fp, sc;
    if (nev != nullptr) ++(*nev);
    N4Eval(q, x, f, fp, sc);
    if (!Kokkos::isfinite(f) || !Kokkos::isfinite(sc)) return kSRRoot;
    const Real af = Kokkos::fabs(f);
    const Real ax = Kokkos::fabs(x);
    const Real xf = (kRootFloor > ax) ? kRootFloor : ax;
    if (af <= 8.0*kEps*sc) return kSROK;
    if (fp != 0.0 && af <= 4.0*kEps*xf*Kokkos::fabs(fp)) return kSROK;
    if ((f > 0.0) == (sgn_lo > 0)) {
      lo = x;
    } else {
      hi = x;
    }
    Real xn = 0.5*(lo + hi);
    if (fp != 0.0) {
      const Real xt = x - f/fp;
      if ((lo < xt && xt < hi) && !(Kokkos::fabs(2.0*(xt - x)) > Kokkos::fabs(dxold))) {
        if (Kokkos::fabs(xt - x) <= kRootStep*xf &&
            Kokkos::fabs(xt - x) <= kRootQuad*Kokkos::fabs(dx)) {
          x = xt;
          return kSROK;
        }
        xn = xt;
      }
    }
    dxold = dx;
    dx = xn - x;
    x = xn;
    if (!(hi - lo > d)) {
      x = 0.5*(lo + hi);
      return kSROK;
    }
  }
  return kSRRoot;
}

KOKKOS_FORCEINLINE_FUNCTION
int FastRoots(const QuarticInv &q, const Real la_min, const Real la_max, const Real vx,
              Real &lf_m, Real &lf_p, int &flags, int *nev = nullptr) {
  Real xm, xp;
  IsoFastStart(q, vx, xm, xp);
  const int s0 = RootInBracket(q, -1.0, la_min, +1, xm, lf_m, flags, nev);
  const int s3 = RootInBracket(q, la_max, 1.0, -1, xp, lf_p, flags,
                               (nev != nullptr) ? nev + 1 : nullptr);
  return (s0 == kSROK && s3 == kSROK) ? kSROK : kSRRoot;
}

KOKKOS_FORCEINLINE_FUNCTION
int SlowRoots(const QuarticInv &q, const Real la_min, const Real la_max, const Real vx,
              const Real lf_m, const Real lf_p, Real &ls_m, Real &ls_p, int &flags,
              int *nev = nullptr) {
  Real sa, sb;
  if (q.va2 <= kWeakStart*q.cs2) {
    sa = la_min;
    sb = la_max;
  } else {
    const Real w = q.w, ux = q.ux, b0 = q.b0, bx = q.bx, c1 = q.c1, c2 = q.c2;
    const Real w2 = w*w;
    const Real c4 = c1*(w2*w2) + c2*w2 - b0*b0;
    const Real c3 = -4.0*c1*ux*(w2*w) - 2.0*c2*ux*w + 2.0*bx*b0;
    const Real c2e = 6.0*c1*ux*ux*w2 - c2*(w2 - ux*ux) + b0*b0 - bx*bx;
    const Real s = lf_m + lf_p;
    const Real pp = lf_m*lf_p;
    const Real q1 = c3 + s*c4;
    const Real q0 = c2e + s*q1 - pp*c4;
    const Real disc = q1*q1 - 4.0*c4*q0;
    Real r1, r2;
    if (disc < 0.0) {
      r1 = -q1/(2.0*c4);
      r2 = r1;
    } else {
      const Real t = -(q1 + Kokkos::copysign(Kokkos::sqrt(disc), q1))/2.0;
      r1 = t/c4;
      r2 = (t != 0.0) ? q0/t : r1;
    }
    sa = (r2 < r1) ? r2 : r1;
    sb = (r2 > r1) ? r2 : r1;
  }
  const int s1 = RootInBracket(q, la_min, vx, -1, sa, ls_m, flags, nev);
  const int s2 = RootInBracket(q, vx, la_max, +1, sb, ls_p, flags,
                               (nev != nullptr) ? nev + 1 : nullptr);
  return (s1 == kSROK && s2 == kSROK) ? kSROK : kSRRoot;
}

KOKKOS_FORCEINLINE_FUNCTION
int WaveSpeeds(const QuarticInv &q, Real lam[7], int &flags, int *nev = nullptr) {
  Real la_min, la_max, vx;
  const int sa = AlfvenPair(q, la_min, la_max, vx);
  lam[1] = la_min;
  lam[3] = vx;
  lam[5] = la_max;
  if (sa != kSROK) {
    constexpr Real kNaN = Kokkos::Experimental::quiet_NaN_v<Real>;
    lam[0] = kNaN;
    lam[2] = kNaN;
    lam[4] = kNaN;
    lam[6] = kNaN;
    return sa;
  }
  Real lf_m, lf_p, ls_m, ls_p;
  const int sf = FastRoots(q, la_min, la_max, vx, lf_m, lf_p, flags, nev);
  const int ss = SlowRoots(q, la_min, la_max, vx, lf_m, lf_p, ls_m, ls_p, flags,
                           (nev != nullptr) ? nev + 2 : nullptr);
  lam[0] = lf_m;
  lam[2] = ls_m;
  lam[4] = ls_p;
  lam[6] = lf_p;
  return (sf == kSROK && ss == kSROK) ? kSROK : kSRRoot;
}

KOKKOS_FORCEINLINE_FUNCTION
void FastGY(const QuarticInv &qf, const Real sg, const Real wm, const Real bxs,
            const Real y, Real &f, Real &fpy) {
  const Real w = qf.w;
  const Real a = sg*(y*w - wm);
  const Real cb = bxs + sg*y*qf.b0;
  const Real g = y*(2.0 - y);
  const Real a2 = a*a;
  f = qf.c1*(a2*a2) - qf.c2*a*a*g + cb*cb*g;
  const Real x = sg*(1.0 - y);
  const Real fpx = -4.0*qf.c1*w*(a2*a) + 2.0*qf.c2*a*(w*g + a*x) -
                   2.0*cb*(qf.b0*g + cb*x);
  fpy = -sg*fpx;
}

KOKKOS_FORCEINLINE_FUNCTION
int FastG(const QuarticInv &qf, const LocalState &s, const Real lam, Real &G,
          int &flags) {
  const Real y0 = 1.0 - Kokkos::fabs(lam);
  if (!(y0 < kFastGGate)) {
    G = 1.0 - lam*lam;
    return kSROK;
  }
  const Real sg = (lam >= 0.0) ? 1.0 : -1.0;
  const Real w = qf.w, ux = qf.ux;
  const Real ut2 = s.u[1]*s.u[1] + s.u[2]*s.u[2];
  const Real wm = (sg*ux > 0.0) ? (1.0 + ut2)/(w + sg*ux) : w - sg*ux;
  const Real bxs = s.B[0]/w - sg*qf.b0*wm/w;
  Real y = 1.0 - sg*lam;
  Real f, fpy;
  FastGY(qf, sg, wm, bxs, y, f, fpy);
  if (!(fpy != 0.0)) {
    G = y*(2.0 - y);
    return kSROK;
  }
  Real dy = f/fpy;
  if (!Kokkos::isfinite(dy)) {
    G = y*(2.0 - y);
    return kSROK;
  }
  if (Kokkos::fabs(dy) <= 0.5*Kokkos::fabs(y)) {
    y = y - dy;
    G = y*(2.0 - y);
    return kSROK;
  }
  flags |= kSRFastGRescue;
  for (int k = 0; k < kFastGRescue; ++k) {
    const Real yn = y - dy;
    y = (yn > 0.0) ? yn : 0.5*y;
    FastGY(qf, sg, wm, bxs, y, f, fpy);
    if (!(fpy != 0.0)) break;
    dy = f/fpy;
    if (!Kokkos::isfinite(dy)) break;
    if (Kokkos::fabs(dy) <= 0.5*Kokkos::fabs(y)) {
      y = y - dy;
      G = y*(2.0 - y);
      return kSROK;
    }
  }
  G = y*(2.0 - y);
  return kSRColumn;
}

} // namespace srmhd
} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EIGEN_SRMHD_SPEEDS_HPP_
