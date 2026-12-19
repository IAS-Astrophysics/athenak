#ifndef DYN_GRMHD_FRAME_FRAME_REF_HPP_
#define DYN_GRMHD_FRAME_FRAME_REF_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <cmath>

#include "athena.hpp"
#include "dyn_grmhd/frame/face_frame.hpp"

namespace dyngr {
namespace frame {
namespace ref {

KOKKOS_INLINE_FUNCTION
Real FaceVelocity(const FaceFrame &f) {
  return f.beta_n*f.s11/f.alpha;
}

inline void Tetrad4(const FaceFrame &f, const Real beta[3], Real e[4][4], Real c[4][4]) {
  for (int a = 0; a < 4; ++a) {
    for (int b = 0; b < 4; ++b) {
      e[a][b] = 0.0;
      c[a][b] = 0.0;
    }
  }
  const Real s[3][3] = {
    {f.s11, 0.0, 0.0}, {f.s21, f.s22, 0.0}, {f.s31, f.s32, f.s33}
  };
  c[0][0] = f.alpha;
  for (int a = 0; a < 3; ++a) {
    Real sb = 0.0;
    for (int j = 0; j < 3; ++j) {
      c[1 + a][1 + j] = s[a][j];
      sb += s[a][j]*beta[j];
    }
    c[1 + a][0] = sb;
  }
  e[0][0] = 1.0/f.alpha;
  for (int j = 0; j < 3; ++j) {
    e[1 + j][0] = -beta[j]/f.alpha;
  }
  for (int a = 0; a < 3; ++a) {
    Real x[3] = {0.0, 0.0, 0.0}, v[3];
    x[a] = 1.0;
    VecToCoord(f, x, v);
    for (int j = 0; j < 3; ++j) {
      e[1 + j][1 + a] = v[j];
    }
  }
}

inline void AppCalculateTransformation(const Real g[4][4], const Real gi[4][4],
                                       const int face, Real tet[4][4], Real cot[4][4]) {
  const int i0 = 0;
  const int i1 = face;
  const int i2 = 1 + face%3;
  const int i3 = 1 + (face+1)%3;

  const Real &g_22 = g[i2][i2];
  const Real &g_23 = g[i2][i3];
  const Real &g_33 = g[i3][i3];
  const Real &g00 = gi[i0][i0];
  const Real &g01 = gi[i0][i1];
  const Real &g02 = gi[i0][i2];
  const Real &g03 = gi[i0][i3];
  const Real &g11 = gi[i1][i1];
  const Real &g12 = gi[i1][i2];
  const Real &g13 = gi[i1][i3];

  Real aa = -1.0 / std::sqrt(-g00);
  Real bb = 1.0 / std::sqrt(g00 * (g00 * g11 - SQR(g01)));
  Real cc = 1.0 / std::sqrt(g_33);
  Real dd = 1.0 / std::sqrt(g_33 * (g_22 * g_33 - SQR(g_23)));
  Real ee = g01 * g12 - g11 * g02;
  Real ff = g01 * g02 - g00 * g12;
  Real gg = g01 * g13 - g11 * g03;
  Real hh = g01 * g03 - g00 * g13;
  Real ii = SQR(bb)/cc * g00 * (gg + ee * g_23/g_33);
  Real jj = SQR(bb)/cc * g00 * (hh + ff * g_23/g_33);

  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      tet[r][c] = 0.0;
      cot[r][c] = 0.0;
    }
  }
  tet[0][0] = aa * g00;
  tet[1][0] = aa * g01;
  tet[2][0] = aa * g02;
  tet[3][0] = aa * g03;
  tet[1][1] = bb * (g01 * g01 - g00 * g11);
  tet[2][1] = bb * (g01 * g02 - g00 * g12);
  tet[3][1] = bb * (g01 * g03 - g00 * g13);
  tet[2][2] = dd * g_33;
  tet[3][2] = -dd * g_23;
  tet[3][3] = cc;

  cot[0][0] = -aa;
  cot[1][0] = bb * g01;
  cot[1][1] = -bb * g00;
  cot[2][0] = SQR(bb)*ee/dd * g00/g_33;
  cot[2][1] = SQR(bb)*ff/dd * g00/g_33;
  cot[2][2] = 1.0 / (dd * g_33);
  cot[3][0] = ii;
  cot[3][1] = jj;
  cot[3][2] = 1.0/cc * g_23/g_33;
  cot[3][3] = 1.0/cc;
}

constexpr int kS11 = 0, kS12 = 1, kS13 = 2, kS22 = 3, kS23 = 4, kS33 = 5;

template<int Dir>
inline void AktOrthonormalTetrad(const Real g3d[6], const Real beta_u[3],
                                 const Real alpha, const Real idetg, Real e[4][4],
                                 Real ie[4][4]) {
  constexpr int ix = Dir;
  constexpr int iy = (Dir + 1) % 3;
  constexpr int iz = (Dir + 2) % 3;

  constexpr int sx = ix + 1;
  constexpr int sy = iy + 1;
  constexpr int sz = iz + 1;

  constexpr int diag[3] = {kS11, kS22, kS33};
  constexpr int nearoff[3] = {kS12, kS23, kS13};
  constexpr int faroff[3] = {kS23, kS13, kS12};
  constexpr int corner[3] = {kS13, kS12, kS23};
  constexpr int s22 = diag[iy];
  constexpr int s33 = diag[iz];
  constexpr int s12 = nearoff[ix];
  constexpr int s13 = corner[ix];
  constexpr int s23 = faroff[ix];

  Real g11 = (-g3d[s23]*g3d[s23] + g3d[s22]*g3d[s33])*idetg;
  Real g12 = (g3d[s13]*g3d[s23] - g3d[s12]*g3d[s33])*idetg;
  Real g13 = (g3d[s12]*g3d[s23] - g3d[s13]*g3d[s22])*idetg;

  Real g_12 = g3d[s12];
  Real g_13 = g3d[s13];
  Real g_22 = g3d[s22];
  Real g_23 = g3d[s23];
  Real g_33 = g3d[s33];

  Real beta_d[3];
  beta_d[0] = g3d[kS11]*beta_u[0] + g3d[kS12]*beta_u[1] + g3d[kS13]*beta_u[2];
  beta_d[1] = g3d[kS12]*beta_u[0] + g3d[kS22]*beta_u[1] + g3d[kS23]*beta_u[2];
  beta_d[2] = g3d[kS13]*beta_u[0] + g3d[kS23]*beta_u[1] + g3d[kS33]*beta_u[2];

  Real A = -1.0/alpha;
  Real B = 1.0/Kokkos::sqrt(g11);
  Real C = 1.0/Kokkos::sqrt(g_33);
  Real D = 1.0/Kokkos::sqrt(g_33*(g_22*g_33 - g_23*g_23));

  e[0][0] = -A;
  e[sx][0] = A*beta_u[ix];
  e[sy][0] = A*beta_u[iy];
  e[sz][0] = A*beta_u[iz];

  e[0 ][sx] = 0.0;
  e[sx][sx] = B*g11;
  e[sy][sx] = B*g12;
  e[sz][sx] = B*g13;

  e[0 ][sy] = 0.0;
  e[sx][sy] = 0.0;
  e[sy][sy] = D*g_33;
  e[sz][sy] = -D*g_23;

  e[0 ][sz] = 0.0;
  e[sx][sz] = 0.0;
  e[sy][sz] = 0.0;
  e[sz][sz] = C;

  ie[0][0] = -alpha;
  ie[0][1] = 0.0;
  ie[0][2] = 0.0;
  ie[0][3] = 0.0;

  ie[sx][0 ] = B*beta_u[ix];
  ie[sx][sx] = B;
  ie[sx][sy] = 0.0;
  ie[sx][sz] = 0.0;

  ie[sy][0 ] = D*(beta_d[iy]*g_33 - beta_d[iz]*g_23);
  ie[sy][sx] = D*(g_12*g_33 - g_13*g_23);
  ie[sy][sy] = D*(g_22*g_33 - g_23*g_23);
  ie[sy][sz] = 0.0;

  ie[sz][0 ] = C*beta_d[iz];
  ie[sz][sx] = C*g_13;
  ie[sz][sy] = C*g_23;
  ie[sz][sz] = C*g_33;
}

KOKKOS_INLINE_FUNCTION
void SRStateFlux(const Real rho, const Real p, const Real h, const Real u[3],
                 const Real bb[3], Real U[8], Real F[8]) {
  const Real w = Kokkos::sqrt(1.0 + (u[0]*u[0] + u[1]*u[1] + u[2]*u[2]));
  const Real iw = 1.0/w;
  const Real v[3] = {u[0]*iw, u[1]*iw, u[2]*iw};
  const Real bv = bb[0]*v[0] + bb[1]*v[1] + bb[2]*v[2];
  const Real b2 = bb[0]*bb[0] + bb[1]*bb[1] + bb[2]*bb[2];
  const Real bsq = b2*iw*iw + bv*bv;
  const Real ptot = p + 0.5*bsq;
  const Real e = rho*h*w*w + b2;
  U[0] = rho*w;
  for (int a = 0; a < 3; ++a) {
    U[1 + a] = e*v[a] - bv*bb[a];
  }
  U[4] = e - ptot - U[0];
  U[5] = bb[0];
  U[6] = bb[1];
  U[7] = bb[2];
  F[0] = U[0]*v[0];
  for (int a = 0; a < 3; ++a) {
    const Real b_a = bb[a]*iw + bv*u[a];
    F[1 + a] = U[1 + a]*v[0] - b_a*bb[0]*iw;
  }
  F[1] += ptot;
  F[4] = (U[4] + ptot)*v[0] - bv*bb[0];
  F[5] = 0.0;
  F[6] = bb[1]*v[0] - bb[0]*v[1];
  F[7] = bb[2]*v[0] - bb[0]*v[2];
}

inline void FieldFluxNoShiftEMF(const FaceFrame &f, const Real bloc[3],
                                const Real fbloc[3], Real fbc[2]) {
  Real g[3], v[3];
  for (int a = 0; a < 3; ++a) {
    g[a] = f.an*fbloc[a] - f.beta_n*bloc[a];
  }
  VecToCoord(f, g, v);
  fbc[0] = f.sdetg*v[1];
  fbc[1] = f.sdetg*v[2];
}

inline void FieldFluxLeg1Zeroed(const FaceFrame &f, const Real beta_t[2],
                                const Real bloc[3], const Real fbloc[3], Real fbc[2]) {
  Real g[3], v[3];
  g[0] = 0.0;
  for (int a = 1; a < 3; ++a) {
    g[a] = f.an*fbloc[a] - f.beta_n*bloc[a];
  }
  VecToCoord(f, g, v);
  const Real bn = bloc[0]*f.i11;
  fbc[0] = f.sdetg*(v[1] + beta_t[0]*bn);
  fbc[1] = f.sdetg*(v[2] + beta_t[1]*bn);
}

} // namespace ref
} // namespace frame
} // namespace dyngr

#endif  // DYN_GRMHD_FRAME_FRAME_REF_HPP_
