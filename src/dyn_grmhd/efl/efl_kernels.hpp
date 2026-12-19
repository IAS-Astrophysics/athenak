#ifndef DYN_GRMHD_EFL_EFL_KERNELS_HPP_
#define DYN_GRMHD_EFL_EFL_KERNELS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"
#include "coordinates/adm.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/efl/efl_eigen_grhd.hpp"

class MeshBlockPack;

namespace dyngr {
namespace efl {

void ComputeResidual(MeshBlockPack *ppack, EFLData &d, const EFLParams &p,
                     Real gamma_th, bool needs_norm);

void SetBlockFlags(MeshBlockPack *ppack, EFLData &d, const EFLParams &p);

void FillPhysicalBoundaryER(MeshBlockPack *ppack, EFLData &d);

template<int Dir>
KOKKOS_FORCEINLINE_FUNCTION
constexpr int Slot(const int n) {
  return (n == 0) ? static_cast<int>(IDN) :
         (n == 4) ? static_cast<int>(IEN) :
                    static_cast<int>(IVX) + (Dir + n - 1) % 3;
}

KOKKOS_FORCEINLINE_FUNCTION
Real C6FromPairs(const Real p05, const Real p14, const Real p23) {
  return 0.5*p23 + ((p05 - p14) - 7.0*(p14 - p23))/60.0;
}

KOKKOS_FORCEINLINE_FUNCTION
Real D5FromPairs(const Real d05, const Real d14, const Real d23) {
  return (d05 - 5.0*d14) + 10.0*d23;
}

KOKKOS_INLINE_FUNCTION
void RankTwoDissipation(const Real a0, const Real am, const Real ap,
                        const Real lm[5], const Real lp[5],
                        const Real rm[5], const Real rp[5],
                        const Real d5u[5], Real dis[5]) {
  Real wm = 0.0, wp = 0.0;
  for (int n = 0; n < 5; ++n) {
    wm += lm[n]*d5u[n];
    wp += lp[n]*d5u[n];
  }
  wm *= (am - a0);
  wp *= (ap - a0);
  for (int n = 0; n < 5; ++n) {
    dis[n] = a0*d5u[n] + wp*rp[n] + wm*rm[n];
  }
}

KOKKOS_INLINE_FUNCTION
void PrimitiveAcousticDissipation(const Real a0, const Real am, const Real ap,
                                  const Real sdetg, const Real qm[4], const Real qp[4],
                                  const Real rm[5], const Real rp[5],
                                  const Real d5u[5], const Real d5w[4], Real dis[5]) {
  Real wm = 0.0, wp = 0.0;
  for (int k = 0; k < 4; ++k) {
    wm += qm[k]*d5w[k];
    wp += qp[k]*d5w[k];
  }
  wm *= sdetg*(am - a0);
  wp *= sdetg*(ap - a0);
  for (int n = 0; n < 5; ++n) {
    dis[n] = a0*d5u[n] + wp*rp[n] + wm*rm[n];
  }
}

struct HOCell {
  Real U[5];
  Real g[6];
  Real u[3];
  Real alpha, beta_n, p, cs2, rho;
};

struct HOFaceSpeeds {
  Real a0, am, ap;
};

enum HOFaceStatus {kHOFaceOK = 0, kHOFaceSpeedNonfinite, kHOFaceEigenInvalid};

KOKKOS_INLINE_FUNCTION
void HOCellTerms(const HOCell &c, Real F[5], Real &lam0, Real &lamm, Real &lamp) {
  Real cof[3], det;
  NormalCofactors(c.g, cof, det);
  const Real gu0 = c.g[0]*c.u[0] + c.g[1]*c.u[1] + c.g[2]*c.u[2];
  const Real gu1 = c.g[1]*c.u[0] + c.g[3]*c.u[1] + c.g[4]*c.u[2];
  const Real gu2 = c.g[2]*c.u[0] + c.g[4]*c.u[1] + c.g[5]*c.u[2];
  const Real usq = c.u[0]*gu0 + c.u[1]*gu1 + c.u[2]*gu2;
  const Real vn = c.u[0]/sqrt(1.0 + usq);
  Real lm, lp;
  AcousticSpeeds(cof[0]/det, c.u[0], usq, c.cs2, lm, lp);
  lam0 = c.alpha*vn - c.beta_n;
  lamm = c.alpha*lm - c.beta_n;
  lamp = c.alpha*lp - c.beta_n;
  CellFluxGRHD(c.U, c.alpha, c.beta_n, sqrt(det), c.p, vn, F);
}

template<class CellLoader>
KOKKOS_INLINE_FUNCTION
int HOFaceFluxGRHDAt(const CellLoader &load, const Real *gf_in, const Real *uf_in,
                     const Real hf, const Real cs2f, const Real kt, const Real c2_gate,
                     Real fho[5], HOFaceSpeeds &sp, const bool prim_amp = false) {
  Real psum[3][5], pdif[3][5];
  Real wdif[3][4];
  Real gface[6], uface[3];
  Real rhof = 0.0;
  Real a0 = 0.0, am = 0.0, ap = 0.0;
  bool finite = true;
  for (int q = 0; q < 3; ++q) {
    HOCell cl, cr;
    load(q, cl);
    load(5 - q, cr);
    Real fl[5], fr[5], l0, lm, lp, r0, rm, rp;
    HOCellTerms(cl, fl, l0, lm, lp);
    HOCellTerms(cr, fr, r0, rm, rp);
    finite = finite && IsFinite(l0) && IsFinite(lm) && IsFinite(lp) &&
             IsFinite(r0) && IsFinite(rm) && IsFinite(rp);
    a0 = (fabs(l0) > a0) ? fabs(l0) : a0;
    a0 = (fabs(r0) > a0) ? fabs(r0) : a0;
    am = (fabs(lm) > am) ? fabs(lm) : am;
    am = (fabs(rm) > am) ? fabs(rm) : am;
    ap = (fabs(lp) > ap) ? fabs(lp) : ap;
    ap = (fabs(rp) > ap) ? fabs(rp) : ap;
    for (int n = 0; n < 5; ++n) {
      psum[q][n] = fl[n] + fr[n];
      pdif[q][n] = cr.U[n] - cl.U[n];
    }
    for (int a = 0; a < 3; ++a) wdif[q][a] = cr.u[a] - cl.u[a];
    wdif[q][3] = cr.p - cl.p;
    if (q == 2) {
      for (int a = 0; a < 6; ++a) gface[a] = 0.5*(cl.g[a] + cr.g[a]);
      for (int a = 0; a < 3; ++a) uface[a] = 0.5*(cl.u[a] + cr.u[a]);
      if (prim_amp) {
        rhof = 0.5*(cl.rho + cr.rho);
      }
    }
  }
  sp.a0 = a0;
  sp.am = am;
  sp.ap = ap;
  if (!finite) {
    return kHOFaceSpeedNonfinite;
  }

  const Real *gf = (gf_in != nullptr) ? gf_in : gface;
  const Real *uf = (uf_in != nullptr) ? uf_in : uface;
  Real cof[3], detf;
  NormalCofactors(gf, cof, detf);
  if (!(detf > 0.0) || !IsFinite(detf) || !AcousticValid(hf, cs2f, kt, c2_gate)) {
    return kHOFaceEigenInvalid;
  }
  Real lm[5], lp[5], rm[5], rp[5];
  AcousticEigenvectors(gf, uf, hf, cs2f, kt, lm, lp, rm, rp);

  Real c6[5], d5[5], dis[5];
  for (int n = 0; n < 5; ++n) {
    c6[n] = C6FromPairs(psum[0][n], psum[1][n], psum[2][n]);
    d5[n] = D5FromPairs(pdif[0][n], pdif[1][n], pdif[2][n]);
  }
  if (prim_amp) {
    Real qm[4], qp[4], d5w[4];
    AcousticPrimitiveRows(gf, uf, rhof, hf, cs2f, qm, qp);
    for (int k = 0; k < 4; ++k) {
      d5w[k] = D5FromPairs(wdif[0][k], wdif[1][k], wdif[2][k]);
    }
    PrimitiveAcousticDissipation(a0, am, ap, sqrt(detf), qm, qp, rm, rp, d5, d5w, dis);
  } else {
    RankTwoDissipation(a0, am, ap, lm, lp, rm, rp, d5, dis);
  }
  for (int n = 0; n < 5; ++n) {
    fho[n] = c6[n] - dis[n]/60.0;
  }
  return kHOFaceOK;
}

template<class CellLoader>
KOKKOS_INLINE_FUNCTION
int HOFaceFluxGRHD(const CellLoader &load, const Real hf, const Real cs2f, const Real kt,
                   const Real c2_gate, Real fho[5], HOFaceSpeeds &sp,
                   const bool prim_amp = false) {
  return HOFaceFluxGRHDAt(load, nullptr, nullptr, hf, cs2f, kt, c2_gate, fho, sp,
                          prim_amp);
}

struct FaceRange {
  int il, iu, jl, ju, kl, ku;
};

inline FaceRange HOFaceRange(const int dir, const bool use_fofc, const RegionIndcs &indcs,
                             const bool multi_d, const bool three_d,
                             const bool ct_rows = false) {
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  FaceRange r;
  if (!use_fofc) {
    r.il = is;  r.iu = ie;  r.jl = js;  r.ju = je;  r.kl = ks;  r.ku = ke;
    if (ct_rows) {
      if (dir != 0) { r.il = is - 1;  r.iu = ie + 1; }
      if (dir != 1 && multi_d) { r.jl = js - 1;  r.ju = je + 1; }
      if (dir != 2 && three_d) { r.kl = ks - 1;  r.ku = ke + 1; }
    }
    if (dir == 0) r.iu = ie + 1;
    if (dir == 1) r.ju = je + 1;
    if (dir == 2) r.ku = ke + 1;
    return r;
  }
  r.il = is - 1;  r.iu = ie + 1;
  r.jl = multi_d ? js - 1 : js;  r.ju = multi_d ? je + 1 : je;
  r.kl = three_d ? ks - 1 : ks;  r.ku = three_d ? ke + 1 : ke;
  if (dir == 0) r.iu = ie + 2;
  if (dir == 1) r.ju = je + 2;
  if (dir == 2) r.ku = ke + 2;
  return r;
}

KOKKOS_INLINE_FUNCTION
bool AtmHaloCell(const DvceArray5D<Real> &w0, const Real rho_thr, const int m,
                 const int k, const int j, const int i,
                 const int n3m1, const int n2m1, const int n1m1) {
  return !(w0(m,IDN,k,j,i) > rho_thr) ||
         (i > 0 && !(w0(m,IDN,k,j,i-1) > rho_thr)) ||
         (i < n1m1 && !(w0(m,IDN,k,j,i+1) > rho_thr)) ||
         (j > 0 && !(w0(m,IDN,k,j-1,i) > rho_thr)) ||
         (j < n2m1 && !(w0(m,IDN,k,j+1,i) > rho_thr)) ||
         (k > 0 && !(w0(m,IDN,k-1,j,i) > rho_thr)) ||
         (k < n3m1 && !(w0(m,IDN,k+1,j,i) > rho_thr));
}

void SetAtmHalo(MeshBlockPack *ppack, EFLData &d, const EFLParams &p);

struct FaceGateArgs {
  DvceArray4D<bool> exc_floor;
  DvceArray4D<bool> exc_flux;
  DvceArray4D<bool> halo;
  Real rho_thr = 0.0;
  Real kc = 0.0;
  bool use_excise = false;
  bool use_halo = false;
};

template<int Dir>
KOKKOS_INLINE_FUNCTION
int FaceGate(const DvceArray5D<Real> &w0, const FaceGateArgs &g, const int m,
             const int k, const int j, const int i) {
  constexpr int di = (Dir == 0) ? 1 : 0;
  constexpr int dj = (Dir == 1) ? 1 : 0;
  constexpr int dk = (Dir == 2) ? 1 : 0;
  const Real rl = w0(m,IDN,k-dk,j-dj,i-di);
  const Real rr = w0(m,IDN,k,j,i);
  if (!(rl > g.rho_thr) || !(rr > g.rho_thr)) {
    return kLORhoStencil;
  }
  if (g.use_halo) {
    for (int s = -3; s <= 2; ++s) {
      if (g.halo(m,k+s*dk,j+s*dj,i+s*di)) {
        return kLOAtmHalo;
      }
    }
  }
  if (g.use_excise) {
    for (int s = -3; s <= 2; ++s) {
      const int kk = k + s*dk, jj = j + s*dj, ii = i + s*di;
      if (g.exc_floor(m,kk,jj,ii) || g.exc_flux(m,kk,jj,ii)) {
        return kLOExcStencil;
      }
    }
  }
  const Real kc = g.kc;
  if (kc > 0.0) {
    const Real r0 = w0(m,IDN,k-3*dk,j-3*dj,i-3*di);
    const Real r1 = w0(m,IDN,k-2*dk,j-2*dj,i-2*di);
    const Real r4 = w0(m,IDN,k+dk,j+dj,i+di);
    const Real r5 = w0(m,IDN,k+2*dk,j+2*dj,i+2*di);
    Real rmax = (rl < rr) ? rr : rl;
    rmax = (r0 > rmax) ? r0 : rmax;
    rmax = (r1 > rmax) ? r1 : rmax;
    rmax = (r4 > rmax) ? r4 : rmax;
    rmax = (r5 > rmax) ? r5 : rmax;
    if (rmax >= kc*((rl < rr) ? rl : rr)) {
      return kLOContrast;
    }
  }
  return -1;
}

struct EFLFaceArgs {
  DvceArray5D<Real> u0;
  DvceArray5D<Real> w0;
  DvceArray5D<Real> er;
  adm::ADM::ADM_vars adm;

  FaceGateArgs gate;

  DvceArray5D<Real> flx;

  DvceArray5D<Real> prep;
  DvceArray5D<Real> face;

  DvceArray1D<int> blk;
  DvceArray1D<EFLCount> cnt;

  EFLHOScheme scheme = EFLHOScheme::cs5;
  EFLFaceRule face_rule = EFLFaceRule::mean;
  bool diag = false;
  bool prim_amp = false;
};

template<int Dir>
void LaunchHOFaces(const EFLFaceArgs &a, const FaceRange &r, const int nmb);

enum class MHDScheme {kCW, kChar};

struct FaceGateArgsMHD {
  FaceGateArgs base;
  DvceArray5D<Real> bcc0;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> g_dd;
  Real sigma_max = 0.0;
};

template<int Dir>
KOKKOS_FORCEINLINE_FUNCTION
int FaceGateMHD(const DvceArray5D<Real> &w0, const FaceGateArgsMHD &g,
                const int m, const int k, const int j, const int i) {
  const int r = FaceGate<Dir>(w0, g.base, m, k, j, i);
  if (r >= 0) {
    return r;
  }
  if (g.sigma_max > 0.0) {
    constexpr int di = (Dir == 0) ? 1 : 0;
    constexpr int dj = (Dir == 1) ? 1 : 0;
    constexpr int dk = (Dir == 2) ? 1 : 0;
    for (int c = 0; c < 2; ++c) {
      const int kk = k - (1 - c)*dk, jj = j - (1 - c)*dj, ii = i - (1 - c)*di;
      const Real gxx = g.g_dd(m,0,0,kk,jj,ii), gxy = g.g_dd(m,0,1,kk,jj,ii);
      const Real gxz = g.g_dd(m,0,2,kk,jj,ii), gyy = g.g_dd(m,1,1,kk,jj,ii);
      const Real gyz = g.g_dd(m,1,2,kk,jj,ii), gzz = g.g_dd(m,2,2,kk,jj,ii);
      const Real det = adm::SpatialDet(gxx, gxy, gxz, gyy, gyz, gzz);
      const Real u0 = w0(m,IVX,kk,jj,ii), u1 = w0(m,IVY,kk,jj,ii);
      const Real u2 = w0(m,IVZ,kk,jj,ii);
      const Real b0 = g.bcc0(m,IBX,kk,jj,ii), b1 = g.bcc0(m,IBY,kk,jj,ii);
      const Real b2 = g.bcc0(m,IBZ,kk,jj,ii);
      const Real ul0 = gxx*u0 + gxy*u1 + gxz*u2;
      const Real ul1 = gxy*u0 + gyy*u1 + gyz*u2;
      const Real ul2 = gxz*u0 + gyz*u1 + gzz*u2;
      const Real bl0 = gxx*b0 + gxy*b1 + gxz*b2;
      const Real bl1 = gxy*b0 + gyy*b1 + gyz*b2;
      const Real bl2 = gxz*b0 + gyz*b1 + gzz*b2;
      const Real b2d = b0*bl0 + b1*bl1 + b2*bl2;
      const Real w2 = 1.0 + (u0*ul0 + u1*ul1 + u2*ul2);
      const Real bud = b0*ul0 + b1*ul1 + b2*ul2;
      if (!((b2d + bud*bud) <= g.sigma_max*w0(m,IDN,kk,jj,ii)*w2*det)) {
        return kSigmaGate;
      }
    }
  }
  return -1;
}

struct EFLFaceArgsMHD {
  DvceArray5D<Real> u0, w0, er, bcc0;
  adm::ADM::ADM_vars adm;
  FaceGateArgsMHD gate;
  DvceArray5D<Real> flx;
  DvceArray4D<Real> b0f;
  DvceArray4D<Real> ey, ez;
  DvceArray5D<Real> prep, mprep, face;
  DvceArray1D<int> blk;
  DvceArray1D<EFLCount> cnt;
  DvceArray4D<std::uint8_t> fstat;
  EFLFaceRule face_rule = EFLFaceRule::mean;
  bool diag = false, echo = false;
  bool prim_amp = false;
  Real lag_lapse = -1.0;
};

template<int Dir, class MHDT>
inline void MHDFaceViews(const MHDT &mhd, EFLFaceArgsMHD &a) {
  static_assert(Dir >= 0 && Dir <= 2, "MHDFaceViews: Dir must be 0, 1 or 2");
  if constexpr (Dir == 0) {
    a.flx = mhd.uflx.x1f;
    a.b0f = mhd.b0.x1f;
    a.ey = mhd.e3x1;
    a.ez = mhd.e2x1;
  } else if constexpr (Dir == 1) {
    a.flx = mhd.uflx.x2f;
    a.b0f = mhd.b0.x2f;
    a.ey = mhd.e1x2;
    a.ez = mhd.e3x2;
  } else {
    a.flx = mhd.uflx.x3f;
    a.b0f = mhd.b0.x3f;
    a.ey = mhd.e2x3;
    a.ez = mhd.e1x3;
  }
}

template<int Dir, MHDScheme S>
void LaunchHOFacesMHD(const EFLFaceArgsMHD &a, const FaceRange &r, const int nmb);

void BuildMetricPrep(MeshBlockPack *ppack, EFLData &d, const bool all_blocks);
void BuildMetricPrepViews(const adm::ADM::ADM_vars &adm, const DvceArray5D<Real> &mprep,
                          const DvceArray1D<int> &blk, const int nmb, const int n3m1,
                          const int n2m1, const int n1m1, const bool all_blocks);

template<int Dir>
void CountFaceStatus(const DvceArray4D<std::uint8_t> &fstat, const DvceArray1D<int> &blk,
                     const FaceRange &r, const int nmb,
                     const DvceArray1D<EFLCount> &kc_tmp,
                     const DvceArray1D<EFLCount> &cnt);

} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EFL_KERNELS_HPP_
