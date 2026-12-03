#ifndef DYN_GRMHD_FRAME_FACE_FRAME_HPP_
#define DYN_GRMHD_FRAME_FACE_FRAME_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"
#include "dyn_grmhd/frame/dir_layout.hpp"

namespace dyngr {
namespace frame {

enum FrameStatus : int {
  kFrameOK = 0,
  kFrameLapse = 1,
  kFrameMetric = 2
};

struct FaceFrame {
  Real s11, s21, s22, s31, s32, s33;
  Real i11, i22, i33;
  Real alpha, beta_n;
  Real an;
  Real sdetg;
};

KOKKOS_INLINE_FUNCTION
void SetFlatFrame(FaceFrame &f) {
  f.s11 = 1.0;  f.s21 = 0.0;  f.s22 = 1.0;
  f.s31 = 0.0;  f.s32 = 0.0;  f.s33 = 1.0;
  f.i11 = 1.0;  f.i22 = 1.0;  f.i33 = 1.0;
  f.alpha = 1.0;
  f.beta_n = 0.0;
  f.an = 1.0;
  f.sdetg = 1.0;
}

KOKKOS_INLINE_FUNCTION
int BuildFaceFrame(const Real g[6], const Real alpha, const Real beta_n, FaceFrame &f) {
  const Real r3 = g[5];
  const Real s33 = Kokkos::sqrt(r3);
  const Real i33 = 1.0/s33;
  const Real s32 = g[4]*i33;
  const Real s31 = g[2]*i33;
  const Real r2 = g[3] - s32*s32;
  const Real s22 = Kokkos::sqrt(r2);
  const Real i22 = 1.0/s22;
  const Real s21 = (g[1] - s31*s32)*i22;
  const Real r1 = g[0] - s21*s21 - s31*s31;
  const Real s11 = Kokkos::sqrt(r1);
  const Real i11 = 1.0/s11;
  const Real an = alpha*i11;
  const Real sdetg = s11*s22*s33;

  int status = kFrameOK;
  if (!(alpha > 0.0) || !Kokkos::isfinite(alpha) || !Kokkos::isfinite(beta_n)) {
    status = kFrameLapse;
  } else if (!(r3 > 0.0) || !(r2 > 0.0) || !(r1 > 0.0) || !Kokkos::isfinite(sdetg) ||
             !Kokkos::isfinite(1.0/sdetg) || !Kokkos::isfinite(s21) ||
             !Kokkos::isfinite(s31) || !Kokkos::isfinite(s32)) {
    status = kFrameMetric;
  } else if (!Kokkos::isfinite(an)) {
    status = kFrameLapse;
  }
  if (status != kFrameOK) {
    SetFlatFrame(f);
    return status;
  }
  f.s11 = s11;  f.s21 = s21;  f.s22 = s22;
  f.s31 = s31;  f.s32 = s32;  f.s33 = s33;
  f.i11 = i11;  f.i22 = i22;  f.i33 = i33;
  f.alpha = alpha;
  f.beta_n = beta_n;
  f.an = an;
  f.sdetg = sdetg;
  return kFrameOK;
}

KOKKOS_INLINE_FUNCTION
int BuildFaceFrameFromCells(const Real gl[6], const Real gr[6],
                            const Real alpha_l, const Real alpha_r,
                            const Real beta_n_l, const Real beta_n_r, FaceFrame &f) {
  Real g[6];
  for (int a = 0; a < 6; ++a) {
    g[a] = (gr[a] + gl[a])*0.5;
  }
  return BuildFaceFrame(g, (alpha_r + alpha_l)*0.5, (beta_n_r + beta_n_l)*0.5, f);
}

KOKKOS_FORCEINLINE_FUNCTION
void VecToLocal(const FaceFrame &f, const Real v[3], Real x[3]) {
  x[0] = f.s11*v[0];
  x[1] = f.s21*v[0] + f.s22*v[1];
  x[2] = f.s31*v[0] + f.s32*v[1] + f.s33*v[2];
}

KOKKOS_FORCEINLINE_FUNCTION
void VecToCoord(const FaceFrame &f, const Real x[3], Real v[3]) {
  v[0] = x[0]*f.i11;
  v[1] = (x[1] - f.s21*v[0])*f.i22;
  v[2] = (x[2] - f.s31*v[0] - f.s32*v[1])*f.i33;
}

KOKKOS_FORCEINLINE_FUNCTION
void CovToLocal(const FaceFrame &f, const Real w[3], Real x[3]) {
  x[2] = w[2]*f.i33;
  x[1] = (w[1] - f.s32*x[2])*f.i22;
  x[0] = (w[0] - f.s21*x[1] - f.s31*x[2])*f.i11;
}

KOKKOS_FORCEINLINE_FUNCTION
void CovToCoord(const FaceFrame &f, const Real x[3], Real w[3]) {
  w[0] = f.s11*x[0] + f.s21*x[1] + f.s31*x[2];
  w[1] = f.s22*x[1] + f.s32*x[2];
  w[2] = f.s33*x[2];
}

KOKKOS_FORCEINLINE_FUNCTION
Real SpeedToCoord(const FaceFrame &f, const Real lam_loc) {
  return f.an*lam_loc - f.beta_n;
}

template<int NF>
KOKKOS_FORCEINLINE_FUNCTION
void LocalToCoord(const FaceFrame &f, const Real x[NF], Real y[NF]) {
  static_assert(NF == 5 || NF == 7, "NF must be 5 (hydro) or 7 (MHD)");
  y[0] = x[0];
  y[1] = f.s11*x[1] + f.s21*x[2] + f.s31*x[3];
  y[2] = f.s22*x[2] + f.s32*x[3];
  y[3] = f.s33*x[3];
  y[4] = x[4];
  if constexpr (NF == 7) {
    y[5] = x[5]*f.i22;
    y[6] = (x[6] - f.s32*y[5])*f.i33;
  }
}

template<int NF>
KOKKOS_FORCEINLINE_FUNCTION
void CoordToLocal(const FaceFrame &f, const Real y[NF], Real x[NF]) {
  static_assert(NF == 5 || NF == 7, "NF must be 5 (hydro) or 7 (MHD)");
  x[0] = y[0];
  x[3] = y[3]*f.i33;
  x[2] = (y[2] - f.s32*x[3])*f.i22;
  x[1] = (y[1] - f.s21*x[2] - f.s31*x[3])*f.i11;
  x[4] = y[4];
  if constexpr (NF == 7) {
    x[5] = f.s22*y[5];
    x[6] = f.s32*y[5] + f.s33*y[6];
  }
}

struct LocalFaceKin {
  Real u[3];
  Real w;
  Real b[3];
};

KOKKOS_INLINE_FUNCTION
void MakeLocalFaceKin(const FaceFrame &f, const Real ubar[3], const Real b0_face,
                      const Real bt[2], LocalFaceKin &k) {
  VecToLocal(f, ubar, k.u);
  k.w = Kokkos::sqrt(1.0 + (k.u[0]*k.u[0] + k.u[1]*k.u[1] + k.u[2]*k.u[2]));
  const Real isg = 1.0/f.sdetg;
  const Real bc[3] = {b0_face*isg, bt[0]*isg, bt[1]*isg};
  VecToLocal(f, bc, k.b);
}

KOKKOS_INLINE_FUNCTION
void HydroFluxLocalToCoord(const FaceFrame &f, const Real uloc[5], const Real floc[5],
                           Real fc[5]) {
  Real g[5];
  for (int n = 0; n < 5; ++n) {
    g[n] = f.an*floc[n] - f.beta_n*uloc[n];
  }
  const Real gs[3] = {g[1], g[2], g[3]};
  Real ws[3];
  CovToCoord(f, gs, ws);
  fc[0] = f.sdetg*g[0];
  fc[1] = f.sdetg*ws[0];
  fc[2] = f.sdetg*ws[1];
  fc[3] = f.sdetg*ws[2];
  fc[4] = f.sdetg*g[4];
}

KOKKOS_INLINE_FUNCTION
void FieldFluxLocalToCoord(const FaceFrame &f, const Real beta_t[2], const Real bloc[3],
                           const Real fbloc[3], Real fbc[2]) {
  Real g[3], v[3];
  for (int a = 0; a < 3; ++a) {
    g[a] = f.an*fbloc[a] - f.beta_n*bloc[a];
  }
  VecToCoord(f, g, v);
  const Real bn = bloc[0]*f.i11;
  fbc[0] = f.sdetg*(v[1] + beta_t[0]*bn);
  fbc[1] = f.sdetg*(v[2] + beta_t[1]*bn);
}

} // namespace frame
} // namespace dyngr

#endif  // DYN_GRMHD_FRAME_FACE_FRAME_HPP_
