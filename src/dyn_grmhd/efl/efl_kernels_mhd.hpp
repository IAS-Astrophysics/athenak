#ifndef DYN_GRMHD_EFL_EFL_KERNELS_MHD_HPP_
#define DYN_GRMHD_EFL_EFL_KERNELS_MHD_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <cstdint>

#include "athena.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/efl/efl_eigen_grhd.hpp"
#include "dyn_grmhd/efl/efl_stash.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_state.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_speeds.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_R.hpp"
#include "dyn_grmhd/efl/eigen/lu7.hpp"
#include "dyn_grmhd/efl/eigen/smooth_merge.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_dot.hpp"
#include "dyn_grmhd/frame/face_frame.hpp"

namespace dyngr {
namespace efl {

enum MHDFaceStatus : int {kMHDFaceOK = 0, kMHDFaceSpeed = 1, kMHDFaceFrame = 2};

enum OmegaCode : int {kOmegaNone = 0, kOmegaQuality = 1, kOmegaStatus = 2,
                      kOmegaLargeD = 3};

constexpr Real kInv60 = 1.0/60.0;
constexpr Real kNDReport = 100.0;

struct MHDFaceDiag {
  Real a_cw, omega, q, qe, alpha_min;
  int merged, omega_code, fast_bound, sr_flags, large_d;
};

KOKKOS_FORCEINLINE_FUNCTION
MHDFaceDiag MakeMHDFaceDiag() {
  MHDFaceDiag dg;
  dg.a_cw = 0.0;
  dg.omega = 0.0;
  dg.q = 0.0;
  dg.qe = 0.0;
  dg.alpha_min = Kokkos::Experimental::finite_max_v<Real>;
  dg.merged = 0;
  dg.omega_code = kOmegaNone;
  dg.fast_bound = 0;
  dg.sr_flags = 0;
  dg.large_d = 0;
  return dg;
}

constexpr int kFStatCodeMask = 31;
constexpr int kFStatMergeShift = 5;
constexpr int kFStatOmegaShift = 6;

KOKKOS_INLINE_FUNCTION
std::uint8_t FStatOutcome(const int slot) {
  return static_cast<std::uint8_t>(1 + slot);
}

KOKKOS_INLINE_FUNCTION
std::uint8_t FStatApplied(const int merged, const int omega_code) {
  return static_cast<std::uint8_t>((1 + kHOApplied) |
                                   ((merged != 0) << kFStatMergeShift) |
                                   ((omega_code & 3) << kFStatOmegaShift));
}

KOKKOS_FORCEINLINE_FUNCTION
void MetricPrepDir(const Real g[6], const Real alpha, Real mp4[4]) {
  Real c[3], det;
  NormalCofactors(g, c, det);
  const Real sg = sqrt(det);
  mp4[0] = sg;
  mp4[1] = 1.0/sg;
  mp4[2] = sqrt(det/c[0]);
  mp4[3] = alpha*sqrt(c[0]/det);
}

struct MHDCell {
  Real U[5];
  Real Bd[3];
  Real g[6];
  Real u[3];
  Real alpha, beta[3];
  Real p;
  Real cs2, rhoh, ics2;
  Real sg, isg, s11, an;
};

struct MHDFaceIn {
  Real h, cs2, kt, rho_l, rho_r;
};

enum class DissRoute {kDOT, kLU7};

struct MHDLayoutDefault {
  static constexpr bool kPairLoopRolled = true;
  static constexpr bool kStashFrame = true;
  static constexpr bool kStashC6D5 = false;
  static constexpr bool kColumnLoopRolled = false;
  static constexpr bool kForceOmegaOne = false;
  static constexpr bool kForceSlowStatus = false;
};
struct MHDLayoutFrameHeld : MHDLayoutDefault {
  static constexpr bool kStashFrame = false;
};
struct MHDLayoutPairUnrolled : MHDLayoutDefault {
  static constexpr bool kPairLoopRolled = false;
};
struct MHDLayoutStashC6D5 : MHDLayoutDefault {
  static constexpr bool kStashC6D5 = true;
};
struct MHDLayoutColumnRolled : MHDLayoutDefault {
  static constexpr bool kColumnLoopRolled = true;
};

KOKKOS_FORCEINLINE_FUNCTION
void FaceFluxFromParts(const Real c6[7], const Real d[7], Real fho[7]) {
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) {
    fho[n] = c6[n] - d[n]*kInv60;
  }
}

KOKKOS_FORCEINLINE_FUNCTION
int CellVisitMHD(const MHDCell &c, const Real b0f, Real F[7], Real Uo[7],
                 srmhd::QuarticInv &q, Real &vt) {
  const Real *g = c.g;
  const Real ul0 = g[0]*c.u[0] + g[1]*c.u[1] + g[2]*c.u[2];
  const Real ul1 = g[1]*c.u[0] + g[3]*c.u[1] + g[4]*c.u[2];
  const Real ul2 = g[2]*c.u[0] + g[4]*c.u[1] + g[5]*c.u[2];
  const Real usq = c.u[0]*ul0 + c.u[1]*ul1 + c.u[2]*ul2;
  const Real w = sqrt(1.0 + usq);
  const Real iw = 1.0/w;
  const Real iw2 = iw*iw;
  const Real v0 = c.u[0]*iw, v1 = c.u[1]*iw, v2 = c.u[2]*iw;
  const Real vl[3] = {ul0*iw, ul1*iw, ul2*iw};
  const Real b0 = c.Bd[0]*c.isg, b1 = c.Bd[1]*c.isg, b2c = c.Bd[2]*c.isg;
  const Real d = (b0f - c.Bd[0])*c.isg;
  const Real bl[3] = {g[0]*b0 + g[1]*b1 + g[2]*b2c,
                      g[1]*b0 + g[3]*b1 + g[4]*b2c,
                      g[2]*b0 + g[4]*b1 + g[5]*b2c};
  const Real bv = bl[0]*v0 + bl[1]*v1 + bl[2]*v2;
  const Real bb = b0*bl[0] + b1*bl[1] + b2c*bl[2];
  const Real db2 = 2.0*d*bl[0] + d*d*g[0];
  const Real dbv = d*vl[0];
  const Real de = db2*(1.0 - 0.5*iw2) - dbv*(bv + 0.5*dbv);
  Real dm[3], bpl[3];
  EFL_SRMHD_UNROLL
  for (int j = 0; j < 3; ++j) {
    dm[j] = db2*vl[j] - (bv*d*g[j] + dbv*bl[j] + d*dbv*g[j]);
    bpl[j] = bl[j] + d*g[j];
  }
  const Real bpv = bv + dbv;
  const Real bp2 = bb + db2;
  const Real b2 = bp2*iw2 + bpv*bpv;
  const Real pt = c.p + 0.5*b2;
  Uo[0] = c.U[0];
  Uo[1] = c.U[1] + c.sg*dm[0];
  Uo[2] = c.U[2] + c.sg*dm[1];
  Uo[3] = c.U[3] + c.sg*dm[2];
  Uo[4] = c.U[4] + c.sg*de;
  Uo[5] = c.Bd[1];
  Uo[6] = c.Bd[2];
  vt = c.alpha*v0 - c.beta[0];
  const Real asg = c.alpha*c.sg;
  const Real ab = c.alpha*b0f;
  F[0] = Uo[0]*vt;
  F[1] = Uo[1]*vt - ab*(bpv*vl[0] + bpl[0]*iw2) + asg*pt;
  F[2] = Uo[2]*vt - ab*(bpv*vl[1] + bpl[1]*iw2);
  F[3] = Uo[3]*vt - ab*(bpv*vl[2] + bpl[2]*iw2);
  F[4] = Uo[4]*vt - ab*bpv + asg*pt*v0;
  F[5] = c.Bd[1]*vt - b0f*(c.alpha*v1 - c.beta[1]);
  F[6] = c.Bd[2]*vt - b0f*(c.alpha*v2 - c.beta[2]);
  const Real bw = w*bpv;
  return srmhd::MakeQuarticInv(c.rhoh, c.cs2, c.ics2, c.s11*c.u[0], w, iw, bw,
                               c.s11*(b0f*c.isg*iw + bw*v0), b2, q);
}

KOKKOS_FORCEINLINE_FUNCTION
bool CellRootsCW(const MHDCell &c, const srmhd::QuarticInv &qc, Real &a_cw, int &flags,
                 int &fast_bound) {
  Real la_min, la_max, vx;
  if (srmhd::AlfvenPair(qc, la_min, la_max, vx) != srmhd::kSROK) {
    return false;
  }
  Real lf_m, lf_p;
  if (srmhd::FastRoots(qc, la_min, la_max, vx, lf_m, lf_p, flags) != srmhd::kSROK) {
    return false;
  }
  Real xm, xp;
  srmhd::IsoFastStart(qc, vx, xm, xp);
  const Real axp = fabs(xp), axm = fabs(xm);
  if (lf_p > xp + srmhd::kFastBoundTol*((axp > 1.0) ? axp : 1.0) ||
      lf_m < xm - srmhd::kFastBoundTol*((axm > 1.0) ? axm : 1.0)) {
    fast_bound = 1;
  }
  const Real cm = c.an*lf_m - c.beta[0];
  const Real cp = c.an*lf_p - c.beta[0];
  if (!IsFinite(cm) || !IsFinite(cp)) {
    return false;
  }
  a_cw = (fabs(cm) > a_cw) ? fabs(cm) : a_cw;
  a_cw = (fabs(cp) > a_cw) ? fabs(cp) : a_cw;
  return true;
}

template<bool kSlowFail = false>
KOKKOS_FORCEINLINE_FUNCTION
bool CellRootsChar(const MHDCell &c, const srmhd::QuarticInv &qc, const Real vt,
                   Real a_slot[7], bool &slow_bad, int &flags, int &fast_bound) {
  Real la_min, la_max, vx;
  if (srmhd::AlfvenPair(qc, la_min, la_max, vx) != srmhd::kSROK) {
    return false;
  }
  Real lf_m, lf_p;
  if (srmhd::FastRoots(qc, la_min, la_max, vx, lf_m, lf_p, flags) != srmhd::kSROK) {
    return false;
  }
  Real xm, xp;
  srmhd::IsoFastStart(qc, vx, xm, xp);
  const Real axp = fabs(xp), axm = fabs(xm);
  if (lf_p > xp + srmhd::kFastBoundTol*((axp > 1.0) ? axp : 1.0) ||
      lf_m < xm - srmhd::kFastBoundTol*((axm > 1.0) ? axm : 1.0)) {
    fast_bound = 1;
  }
  Real ls_m, ls_p;
  const bool sok = (srmhd::SlowRoots(qc, la_min, la_max, vx, lf_m, lf_p, ls_m, ls_p,
                                     flags) == srmhd::kSROK) && !kSlowFail;
  slow_bad = slow_bad || !sok;
  const Real l0 = c.an*lf_m - c.beta[0];
  const Real l1 = c.an*la_min - c.beta[0];
  const Real l5 = c.an*la_max - c.beta[0];
  const Real l6 = c.an*lf_p - c.beta[0];
  if (!IsFinite(l0) || !IsFinite(l1) || !IsFinite(l5) || !IsFinite(l6) || !IsFinite(vt)) {
    return false;
  }
  a_slot[0] = (fabs(l0) > a_slot[0]) ? fabs(l0) : a_slot[0];
  a_slot[1] = (fabs(l1) > a_slot[1]) ? fabs(l1) : a_slot[1];
  a_slot[3] = (fabs(vt) > a_slot[3]) ? fabs(vt) : a_slot[3];
  a_slot[5] = (fabs(l5) > a_slot[5]) ? fabs(l5) : a_slot[5];
  a_slot[6] = (fabs(l6) > a_slot[6]) ? fabs(l6) : a_slot[6];
  if (sok) {
    const Real l2 = c.an*ls_m - c.beta[0];
    const Real l4 = c.an*ls_p - c.beta[0];
    a_slot[2] = (fabs(l2) > a_slot[2]) ? fabs(l2) : a_slot[2];
    a_slot[4] = (fabs(l4) > a_slot[4]) ? fabs(l4) : a_slot[4];
  }
  return true;
}

struct MHDStencilAcc {
  Real P[7], A[7], Dd[7], C6[7], D5[7];
  Real a_cw;
  Real a_slot[7];
  Real vt_min, vt_max;
  Real alpha_min;
  int flags, fast_bound;
  bool bad, slow_bad;
};

KOKKOS_FORCEINLINE_FUNCTION
void InitStencilAcc(MHDStencilAcc &acc) {
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) {
    acc.P[n] = 0.0;
    acc.A[n] = 0.0;
    acc.Dd[n] = 0.0;
    acc.C6[n] = 0.0;
    acc.D5[n] = 0.0;
    acc.a_slot[n] = 0.0;
  }
  acc.a_cw = 0.0;
  acc.vt_min = Kokkos::Experimental::infinity_v<Real>;
  acc.vt_max = -Kokkos::Experimental::infinity_v<Real>;
  acc.alpha_min = Kokkos::Experimental::finite_max_v<Real>;
  acc.flags = 0;
  acc.fast_bound = 0;
  acc.bad = false;
  acc.slow_bad = false;
}

template<MHDScheme S, bool kSlowFail = false>
KOKKOS_FORCEINLINE_FUNCTION
void StencilCellRoots(const MHDCell &c, const srmhd::QuarticInv &qc, const Real vt,
                      const bool ok, MHDStencilAcc &acc) {
  acc.alpha_min = (c.alpha < acc.alpha_min) ? c.alpha : acc.alpha_min;
  if (!ok) {
    acc.bad = true;
    return;
  }
  if constexpr (S == MHDScheme::kCW) {
    if (!CellRootsCW(c, qc, acc.a_cw, acc.flags, acc.fast_bound)) {
      acc.bad = true;
    }
  } else {
    if (!CellRootsChar<kSlowFail>(c, qc, vt, acc.a_slot, acc.slow_bad, acc.flags,
                                  acc.fast_bound)) {
      acc.bad = true;
    }
    acc.vt_min = (vt < acc.vt_min) ? vt : acc.vt_min;
    acc.vt_max = (vt > acc.vt_max) ? vt : acc.vt_max;
  }
}

template<MHDScheme S, bool kSlowFail = false, class Loader>
KOKKOS_FORCEINLINE_FUNCTION
void StencilPairStep(const Loader &load, const int q, const Real b0f,
                     MHDStencilAcc &acc) {
  Real fl[7], ul[7];
  {
    MHDCell cl;
    load(q, cl);
    srmhd::QuarticInv ql;
    Real vtl;
    const bool okl = (CellVisitMHD(cl, b0f, fl, ul, ql, vtl) == srmhd::kSROK);
    StencilCellRoots<S, kSlowFail>(cl, ql, vtl, okl, acc);
  }
  MHDCell cr;
  load(5 - q, cr);
  Real fr[7], ur[7];
  srmhd::QuarticInv qr;
  Real vtr;
  const bool okr = (CellVisitMHD(cr, b0f, fr, ur, qr, vtr) == srmhd::kSROK);
  if (q == 0) {
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      acc.P[n] = fl[n] + fr[n];
      acc.Dd[n] = ur[n] - ul[n];
    }
  } else if (q == 1) {
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      const Real p14 = fl[n] + fr[n];
      acc.A[n] = acc.P[n] - p14;
      acc.P[n] = p14;
      acc.Dd[n] = acc.Dd[n] - 5.0*(ur[n] - ul[n]);
    }
  } else {
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      const Real p23 = fl[n] + fr[n];
      acc.C6[n] = 0.5*p23 + (acc.A[n] - 7.0*(acc.P[n] - p23))*kInv60;
      acc.D5[n] = acc.Dd[n] + 10.0*(ur[n] - ul[n]);
    }
  }
  StencilCellRoots<S, kSlowFail>(cr, qr, vtr, okr, acc);
}

template<MHDScheme S, class Lay, class Loader>
KOKKOS_FORCEINLINE_FUNCTION
void StencilLoop(const Loader &load, const Real b0f, MHDStencilAcc &acc) {
  InitStencilAcc(acc);
  if constexpr (Lay::kPairLoopRolled) {
    EFL_SRMHD_ROLLED
    for (int q = 0; q < 3; ++q) {
      StencilPairStep<S, Lay::kForceSlowStatus>(load, q, b0f, acc);
    }
  } else {
    StencilPairStep<S, Lay::kForceSlowStatus>(load, 0, b0f, acc);
    StencilPairStep<S, Lay::kForceSlowStatus>(load, 1, b0f, acc);
    StencilPairStep<S, Lay::kForceSlowStatus>(load, 2, b0f, acc);
  }
}

template<bool kOn, int N>
struct MHDFrameStash {
  frame::FaceFrame f;
  KOKKOS_FORCEINLINE_FUNCTION void store(const frame::FaceFrame &fr) { f = fr; }
  KOKKOS_FORCEINLINE_FUNCTION frame::FaceFrame load() const { return f; }
};
template<>
struct MHDFrameStash<true, 8> {
  volatile Real v[8];
  KOKKOS_FORCEINLINE_FUNCTION void store(const frame::FaceFrame &fr) {
    v[0] = fr.s11;  v[1] = fr.s21;  v[2] = fr.s22;  v[3] = fr.s31;
    v[4] = fr.s32;  v[5] = fr.s33;  v[6] = fr.i22;  v[7] = fr.i33;
  }
  KOKKOS_FORCEINLINE_FUNCTION frame::FaceFrame load() const {
    frame::FaceFrame fb{};
    fb.s11 = v[0];  fb.s21 = v[1];  fb.s22 = v[2];  fb.s31 = v[3];
    fb.s32 = v[4];  fb.s33 = v[5];  fb.i22 = v[6];  fb.i33 = v[7];
    return fb;
  }
};
template<>
struct MHDFrameStash<true, 9> {
  volatile Real v[9];
  KOKKOS_FORCEINLINE_FUNCTION void store(const frame::FaceFrame &fr) {
    v[0] = fr.s11;  v[1] = fr.s21;  v[2] = fr.s22;  v[3] = fr.s31;  v[4] = fr.s32;
    v[5] = fr.s33;  v[6] = fr.i11;  v[7] = fr.i22;  v[8] = fr.i33;
  }
  KOKKOS_FORCEINLINE_FUNCTION frame::FaceFrame load() const {
    frame::FaceFrame fb{};
    fb.s11 = v[0];  fb.s21 = v[1];  fb.s22 = v[2];  fb.s31 = v[3];  fb.s32 = v[4];
    fb.s33 = v[5];  fb.i11 = v[6];  fb.i22 = v[7];  fb.i33 = v[8];
    return fb;
  }
};

template<bool kOn>
struct MHDC6D5Stash {
  KOKKOS_FORCEINLINE_FUNCTION void store(const Real c6[7], const Real d5[7]) {
    (void) c6;
    (void) d5;
  }
  KOKKOS_FORCEINLINE_FUNCTION void load(Real c6[7], Real d5[7]) const {
    (void) c6;
    (void) d5;
  }
};
template<>
struct MHDC6D5Stash<true> {
  volatile Real v[14];
  KOKKOS_FORCEINLINE_FUNCTION void store(const Real c6[7], const Real d5[7]) {
    for (int n = 0; n < 7; ++n) {
      v[n] = c6[n];
      v[7 + n] = d5[n];
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION void load(Real c6[7], Real d5[7]) const {
    for (int n = 0; n < 7; ++n) {
      c6[n] = v[n];
      d5[n] = v[7 + n];
    }
  }
};

template<class Loader>
KOKKOS_FORCEINLINE_FUNCTION
void PrimD5(const Loader &load, Real d5w[6]) {
  Real dd[6];
  EFL_SRMHD_UNROLL
  for (int q = 0; q < 3; ++q) {
    MHDCell cl, cr;
    load(q, cl);
    load(5 - q, cr);
    const Real wl[6] = {cl.u[0], cl.u[1], cl.u[2], cl.p, cl.Bd[1]*cl.isg,
                        cl.Bd[2]*cl.isg};
    const Real wr[6] = {cr.u[0], cr.u[1], cr.u[2], cr.p, cr.Bd[1]*cr.isg,
                        cr.Bd[2]*cr.isg};
    EFL_SRMHD_UNROLL
    for (int k = 0; k < 6; ++k) {
      const Real dk = wr[k] - wl[k];
      if (q == 0) {
        dd[k] = dk;
      } else if (q == 1) {
        dd[k] = dd[k] - 5.0*dk;
      } else {
        d5w[k] = dd[k] + 10.0*dk;
      }
    }
  }
}

KOKKOS_FORCEINLINE_FUNCTION
void PrimWaveInput(const frame::FaceFrame &fr, const srmhd::LocalState &ls,
                   const Real ie, const Real ise, const Real d5w[6], Real w[7]) {
  const Real duc[3] = {d5w[0], d5w[1], d5w[2]};
  Real du[3];
  frame::VecToLocal(fr, duc, du);
  const Real dp = d5w[3]*ie;
  const Real db1 = fr.s22*d5w[4]*ise;
  const Real db2 = (fr.s32*d5w[4] + fr.s33*d5w[5])*ise;
  const Real iw = 1.0/ls.w;
  const Real dw = (ls.u[0]*du[0] + ls.u[1]*du[1] + ls.u[2]*du[2])*iw;
  Real dv[3];
  EFL_SRMHD_UNROLL
  for (int a = 0; a < 3; ++a) {
    dv[a] = (du[a] - ls.v[a]*dw)*iw;
  }
  const Real drho = dp/(ls.h*ls.cs2);
  const Real drhoh = (1.0 + 1.0/ls.cs2)*dp;
  const Real bb = ls.B[0]*ls.B[0] + ls.B[1]*ls.B[1] + ls.B[2]*ls.B[2];
  const Real dbb = 2.0*(ls.B[1]*db1 + ls.B[2]*db2);
  const Real bv = ls.B[0]*ls.v[0] + ls.B[1]*ls.v[1] + ls.B[2]*ls.v[2];
  const Real dbv = db1*ls.v[1] + db2*ls.v[2] +
                   ls.B[0]*dv[0] + ls.B[1]*dv[1] + ls.B[2]*dv[2];
  const Real eh = ls.rhoh*ls.w*ls.w + bb;
  const Real deh = drhoh*ls.w*ls.w + 2.0*ls.rhoh*ls.w*dw + dbb;
  const Real dB[3] = {0.0, db1, db2};
  const Real sg = fr.sdetg;
  w[0] = sg*(drho*ls.w + ls.rho*dw);
  EFL_SRMHD_UNROLL
  for (int a = 0; a < 3; ++a) {
    w[1 + a] = sg*(deh*ls.v[a] + eh*dv[a] - dbv*ls.B[a] - bv*dB[a]);
  }
  w[4] = sg*(deh - dp - 0.5*(dbb*iw*iw - 2.0*bb*iw*iw*iw*dw + 2.0*bv*dbv) -
             drho*ls.w - ls.rho*dw);
  w[5] = sg*db1;
  w[6] = sg*db2;
}

template<MHDScheme S, DissRoute R = DissRoute::kDOT, class Lay = MHDLayoutDefault,
         bool kPrimAmp = false, class Loader>
KOKKOS_FORCEINLINE_FUNCTION
int HOFaceFluxGRMHDAt(const Loader &load, const Real b0f, Real fho[7], MHDFaceDiag &dg,
                      Real *d_out = nullptr) {
  dg = MakeMHDFaceDiag();
  MHDStencilAcc acc;
  StencilLoop<S, Lay>(load, b0f, acc);
  dg.alpha_min = acc.alpha_min;
  dg.fast_bound = acc.fast_bound;
  dg.sr_flags = acc.flags;

  if constexpr (S == MHDScheme::kCW) {
    dg.a_cw = acc.a_cw;
    if (acc.bad) {
      return kMHDFaceSpeed;
    }
    Real dis[7];
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      dis[n] = acc.a_cw*acc.D5[n];
    }
    FaceFluxFromParts(acc.C6, dis, fho);
    dg.omega = 1.0;
    if (d_out != nullptr) {
      for (int n = 0; n < 7; ++n) d_out[n] = dis[n];
    }
    return kMHDFaceOK;
  } else {
    const Real a_cw = (acc.a_slot[0] > acc.a_slot[6]) ? acc.a_slot[0] : acc.a_slot[6];
    dg.a_cw = a_cw;
    Real c6[7], d5[7];
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      c6[n] = acc.C6[n];
      d5[n] = acc.D5[n];
    }
    MHDC6D5Stash<Lay::kStashC6D5> cds;
    cds.store(c6, d5);

    if (acc.bad) {
      return kMHDFaceSpeed;
    }

    frame::FaceFrame fr;
    Real ubar[3], bt[2];
    int fs;
    {
      MHDCell cl, cr;
      load(2, cl);
      load(3, cr);
      fs = frame::BuildFaceFrameFromCells(cl.g, cr.g, cl.alpha, cr.alpha, cl.beta[0],
                                          cr.beta[0], fr);
      EFL_SRMHD_UNROLL
      for (int a = 0; a < 3; ++a) {
        ubar[a] = 0.5*(cl.u[a] + cr.u[a]);
      }
      bt[0] = 0.5*(cl.Bd[1] + cr.Bd[1]);
      bt[1] = 0.5*(cl.Bd[2] + cr.Bd[2]);
    }

    if (fs != frame::kFrameOK) {
      return kMHDFaceFrame;
    }

    Real omega = 1.0;
    int code = kOmegaNone;
    Real qe = 0.0, qlu = 0.0;
    Real dc[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    int fl = acc.flags;

    bool d5zero = true;
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      d5zero = d5zero && (d5[n] == 0.0);
    }
    if (!d5zero) {
      if (acc.slow_bad) {
        code = kOmegaStatus;
      } else {
        MHDFaceIn fin;
        load.face(fin);
        frame::LocalFaceKin kin;
        frame::MakeLocalFaceKin(fr, ubar, b0f, bt, kin);
        const Real rho_f = 0.5*(fin.rho_l + fin.rho_r);
        srmhd::LocalState ls;
        Real e, se;
        int st = srmhd::MakeLocalState(rho_f, fin.h, fin.cs2, fin.kt, kin.u, kin.w, kin.b,
                                       ls, e, se);
        srmhd::QuarticInv qf;
        Real lam[7];
        if (st == srmhd::kSROK) {
          srmhd::Invariants(ls, qf);
          st = srmhd::WaveSpeeds(qf, lam, fl);
        }
        if (st != srmhd::kSROK) {
          code = kOmegaStatus;
        } else {
          Real a[7];
          EFL_SRMHD_UNROLL
          for (int m = 0; m < 7; ++m) {
            const Real al = fabs(frame::SpeedToCoord(fr, lam[m]));
            a[m] = (al > acc.a_slot[m]) ? al : acc.a_slot[m];
          }
          const Real sigma_e = (acc.vt_max - acc.vt_min)/fr.an;
          unsigned full6 = 0u;
          dg.merged = srmhd::SmoothMerge(lam, a, sigma_e, full6) ? 1 : 0;
          const Real a_ref = a[3];
          Real c[7];
          EFL_SRMHD_UNROLL
          for (int m = 0; m < 7; ++m) {
            c[m] = a[m] - a_ref;
          }
          c[3] = 0.0;
          Real amax = a[0];
          EFL_SRMHD_UNROLL
          for (int m = 1; m < 7; ++m) {
            amax = (a[m] > amax) ? a[m] : amax;
          }
          const Real ie = 1.0/e, ise = 1.0/se;
          if constexpr (R == DissRoute::kDOT) {
            srmhd::DotGroupPlan gp;
            srmhd::DotGroups(full6, c, gp);
            srmhd::RFace rf;
            srmhd::MakeRFace(ls, lam, rf);
            Real w[7];
            if constexpr (kPrimAmp) {
              Real d5w[6];
              PrimD5(load, d5w);
              PrimWaveInput(fr, ls, ie, ise, d5w, w);
            } else {
              frame::CoordToLocal<7>(fr, d5, w);
              EFL_SRMHD_UNROLL
              for (int n = 0; n < 5; ++n) w[n] = w[n]*ie;
              w[5] = w[5]*ise;
              w[6] = w[6]*ise;
            }
            Real wmax = 0.0;
            EFL_SRMHD_UNROLL
            for (int n = 0; n < 7; ++n) {
              wmax = (fabs(w[n]) > wmax) ? fabs(w[n]) : wmax;
            }
            Real le[7];
            srmhd::EntropyRow(ls, le);
            const Real lew = srmhd::Dot7(le, w);
            MHDFrameStash<Lay::kStashFrame, 8> fst;
            fst.store(fr);
            const Real le2 = srmhd::Dot7(le, le);
            Real z[7];
            VolatileLocalStash gst;
            st = srmhd::DotDissipation<VolatileLocalStash, false, Lay::kColumnLoopRolled>(
                ls, rf, qf, lam, c, amax, gp, w, le, lew, le2, gst, z, qe, fl);
            if (st != srmhd::kSROK) {
              code = kOmegaStatus;
            } else {
              if constexpr (Lay::kForceOmegaOne) {
                omega = 1.0;
                code = kOmegaStatus;
              } else {
                omega = srmhd::OmegaFromErr(qe);
                if (omega > 0.0) code = kOmegaQuality;
              }
              if (omega < 1.0) {
                if (omega == 0.0) {
                  Real zmax = 0.0;
                  EFL_SRMHD_UNROLL
                  for (int n = 0; n < 7; ++n) {
                    zmax = (fabs(z[n]) > zmax) ? fabs(z[n]) : zmax;
                  }
                  dg.large_d = (zmax > kNDReport*amax*wmax) ? 1 : 0;
                }
                EFL_SRMHD_UNROLL
                for (int n = 0; n < 5; ++n) z[n] = z[n]*e;
                z[5] = z[5]*se;
                z[6] = z[6]*se;
                const frame::FaceFrame fb = fst.load();
                Real x[7];
                frame::LocalToCoord<7>(fb, z, x);
                cds.load(c6, d5);
                bool finite = true;
                EFL_SRMHD_UNROLL
                for (int n = 0; n < 7; ++n) {
                  dc[n] = a_ref*d5[n] + x[n];
                  finite = finite && IsFinite(dc[n]);
                }
                if (!finite) {
                  omega = 1.0;
                  code = kOmegaStatus;
                }
              }
            }
          } else {
            [[maybe_unused]] Real wp[7];
            if constexpr (kPrimAmp) {
              Real d5w[6];
              PrimD5(load, d5w);
              PrimWaveInput(fr, ls, ie, ise, d5w, wp);
            }
            MHDFrameStash<Lay::kStashFrame, 9> fst;
            fst.store(fr);
            srmhd::LU7 f;
            st = srmhd::BuildR(ls, lam, f.a, fl);
            if (st == srmhd::kSROK) {
              st = (srmhd::Factor<7>(f, qlu) == srmhd::kLUOK) ? srmhd::kSROK
                                                                : srmhd::kSRSingular;
            }
            if (st != srmhd::kSROK) {
              code = kOmegaStatus;
            } else {
              if constexpr (Lay::kForceOmegaOne) {
                omega = 1.0;
                code = kOmegaStatus;
              } else {
                omega = srmhd::OmegaFromQuality(qlu);
                if (omega > 0.0) code = kOmegaQuality;
              }
              if (omega < 1.0) {
                const frame::FaceFrame fb = fst.load();
                cds.load(c6, d5);
                Real w[7];
                if constexpr (kPrimAmp) {
                  for (int n = 0; n < 7; ++n) w[n] = wp[n];
                } else {
                  frame::CoordToLocal<7>(fb, d5, w);
                  EFL_SRMHD_UNROLL
                  for (int n = 0; n < 5; ++n) w[n] = w[n]*ie;
                  w[5] = w[5]*ise;
                  w[6] = w[6]*ise;
                }
                Real wmax = 0.0;
                EFL_SRMHD_UNROLL
                for (int n = 0; n < 7; ++n) {
                  wmax = (fabs(w[n]) > wmax) ? fabs(w[n]) : wmax;
                }
                srmhd::Solve<7>(f, w);
                EFL_SRMHD_UNROLL
                for (int m = 0; m < 7; ++m) w[m] = w[m]*c[m];
                srmhd::Apply(f, w);
                if (omega == 0.0) {
                  Real zmax = 0.0;
                  EFL_SRMHD_UNROLL
                  for (int n = 0; n < 7; ++n) {
                    zmax = (fabs(w[n]) > zmax) ? fabs(w[n]) : zmax;
                  }
                  dg.large_d = (zmax > kNDReport*amax*wmax) ? 1 : 0;
                }
                EFL_SRMHD_UNROLL
                for (int n = 0; n < 5; ++n) w[n] = w[n]*e;
                w[5] = w[5]*se;
                w[6] = w[6]*se;
                Real x[7];
                frame::LocalToCoord<7>(fb, w, x);
                bool finite = true;
                EFL_SRMHD_UNROLL
                for (int n = 0; n < 7; ++n) {
                  dc[n] = a_ref*d5[n] + x[n];
                  finite = finite && IsFinite(dc[n]);
                }
                if (!finite) {
                  omega = 1.0;
                  code = kOmegaStatus;
                }
              }
            }
          }
        }
      }
    }

    cds.load(c6, d5);
    Real dis[7];
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      const Real dcw = a_cw*d5[n];
      dis[n] = (omega < 1.0) ? (1.0 - omega)*dc[n] + omega*dcw : dcw;
    }
    FaceFluxFromParts(c6, dis, fho);
    dg.omega = omega;
    dg.qe = qe;
    dg.q = qlu;
    dg.omega_code = code;
    dg.sr_flags = fl;
    if (d_out != nullptr) {
      for (int n = 0; n < 7; ++n) d_out[n] = dis[n];
    }
    return kMHDFaceOK;
  }
}

} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EFL_KERNELS_MHD_HPP_
