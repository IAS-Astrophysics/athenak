//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <cstdint>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/efl/efl_kernels.hpp"
#include "dyn_grmhd/efl/efl_kernels_mhd.hpp"

namespace dyngr {
namespace efl {

namespace {

template<int Dir>
struct MHDCellLoader {
  DvceArray5D<Real> u0, w0, bcc0, prep, mprep, face;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> g_dd;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> beta_u;
  AthenaTensor<Real, TensorSymm::NONE, 3, 0> alpha;

  KOKKOS_FORCEINLINE_FUNCTION
  void Fill(const int m, const int k, const int j, const int i, const int s,
            MHDCell &c) const {
    constexpr int di = (Dir == 0) ? 1 : 0;
    constexpr int dj = (Dir == 1) ? 1 : 0;
    constexpr int dk = (Dir == 2) ? 1 : 0;
    const int kk = k + (s - 3)*dk, jj = j + (s - 3)*dj, ii = i + (s - 3)*di;
    for (int n = 0; n < 5; ++n) {
      c.U[n] = u0(m,Slot<Dir>(n),kk,jj,ii);
    }
    const Real ba[3] = {bcc0(m,IBX,kk,jj,ii), bcc0(m,IBY,kk,jj,ii), bcc0(m,IBZ,kk,jj,ii)};
    GatherVector<Dir>(ba, c.Bd);
    Real g3d[6];
    for (int p = 0; p < 3; ++p) {
      for (int q = p; q < 3; ++q) {
        g3d[SymIndex(p, q)] = g_dd(m,p,q,kk,jj,ii);
      }
    }
    GatherMetric<Dir>(g3d, c.g);
    const Real ua[3] = {w0(m,IVX,kk,jj,ii), w0(m,IVY,kk,jj,ii), w0(m,IVZ,kk,jj,ii)};
    GatherVector<Dir>(ua, c.u);
    c.alpha = alpha(m,kk,jj,ii);
    const Real bu[3] = {beta_u(m,0,kk,jj,ii), beta_u(m,1,kk,jj,ii), beta_u(m,2,kk,jj,ii)};
    GatherVector<Dir>(bu, c.beta);
    c.p = w0(m,IPR,kk,jj,ii);
    c.cs2 = prep(m,0,kk,jj,ii);
    c.rhoh = prep(m,1,kk,jj,ii);
    c.ics2 = prep(m,2,kk,jj,ii);
    if constexpr (kLoaderUsesMprep) {
      c.sg = mprep(m,4*Dir+0,kk,jj,ii);
      c.isg = mprep(m,4*Dir+1,kk,jj,ii);
      c.s11 = mprep(m,4*Dir+2,kk,jj,ii);
      c.an = mprep(m,4*Dir+3,kk,jj,ii);
    } else {
      Real mp4[4];
      MetricPrepDir(c.g, c.alpha, mp4);
      c.sg = mp4[0];
      c.isg = mp4[1];
      c.s11 = mp4[2];
      c.an = mp4[3];
    }
  }
};

template<int Dir>
struct MHDFaceStencil {
  const MHDCellLoader<Dir> &ld;
  int m, k, j, i;
  KOKKOS_FORCEINLINE_FUNCTION
  void operator()(const int s, MHDCell &c) const { ld.Fill(m, k, j, i, s, c); }
  KOKKOS_FORCEINLINE_FUNCTION
  void face(MHDFaceIn &fin) const {
    constexpr int di = (Dir == 0) ? 1 : 0;
    constexpr int dj = (Dir == 1) ? 1 : 0;
    constexpr int dk = (Dir == 2) ? 1 : 0;
    fin.h = ld.face(m,0,k,j,i);
    fin.cs2 = ld.face(m,1,k,j,i);
    fin.kt = ld.face(m,2,k,j,i);
    fin.rho_l = ld.w0(m,IDN,k-dk,j-dj,i-di);
    fin.rho_r = ld.w0(m,IDN,k,j,i);
  }
};
} // namespace

template<int Dir, MHDScheme S, bool kPrimAmp>
void LaunchHOFacesMHDAmp(const EFLFaceArgsMHD &a, const FaceRange &r, const int nmb) {
  static_assert(Dir >= 0 && Dir <= 2, "Dir must be 0, 1 or 2");
  static_assert(S == MHDScheme::kChar, "the MHD face kernel is instantiated for kChar "
                "only (the componentwise flux is its in-kernel fallback)");
  if (nmb <= 0) {
    return;
  }

  auto w0 = a.w0;
  auto er = a.er;
  auto flx = a.flx;
  auto ey = a.ey;
  auto ez = a.ez;
  auto b0f = a.b0f;
  auto blk = a.blk;
  auto cnt = a.cnt;
  auto fstat = a.fstat;
  auto alpha = a.adm.alpha;
  const FaceGateArgsMHD gates = a.gate;
  const EFLFaceRule face_rule = a.face_rule;
  const bool diag = a.diag;
  const bool echo = a.echo;
  const Real lag_lapse = a.lag_lapse;

  MHDCellLoader<Dir> loader;
  loader.u0 = a.u0;
  loader.w0 = a.w0;
  loader.bcc0 = a.bcc0;
  loader.prep = a.prep;
  loader.mprep = a.mprep;
  loader.face = a.face;
  loader.g_dd = a.adm.g_dd;
  loader.beta_u = a.adm.beta_u;
  loader.alpha = a.adm.alpha;

  const char *name = kPrimAmp ?
      ((Dir == 0) ? "efl_mhd_char_prim_x1" :
       ((Dir == 1) ? "efl_mhd_char_prim_x2" : "efl_mhd_char_prim_x3")) :
      ((Dir == 0) ? "efl_mhd_char_x1" :
       ((Dir == 1) ? "efl_mhd_char_x2" : "efl_mhd_char_x3"));

  par_for(name, DevExeSpace(), 0, nmb-1, r.kl, r.ku, r.jl, r.ju, r.il, r.iu,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    constexpr int di = (Dir == 0) ? 1 : 0;
    constexpr int dj = (Dir == 1) ? 1 : 0;
    constexpr int dk = (Dir == 2) ? 1 : 0;

    if (blk(m) == 0) {
      return;
    }
    const Real th = Theta(er(m,0,k-dk,j-dj,i-di), er(m,0,k,j,i), face_rule);
    if (!(th > 0.0)) {
      if (diag) {
        fstat(m,k,j,i) = 0;
      }
      return;
    }
    const int gate = FaceGateMHD<Dir>(w0, gates, m, k, j, i);
    if (gate >= 0) {
      if (diag) {
        fstat(m,k,j,i) = FStatOutcome(gate);
      }
      return;
    }

    Real fho[7];
    MHDFaceDiag dg = MakeMHDFaceDiag();
    if (echo) {
      for (int n = 0; n < 5; ++n) {
        fho[n] = flx(m,Slot<Dir>(n),k,j,i);
      }
      fho[5] = -ey(m,k,j,i);
      fho[6] = ez(m,k,j,i);
      if (lag_lapse > 0.0) {
        for (int s = -3; s <= 2; ++s) {
          const Real al = alpha(m,k+s*dk,j+s*dj,i+s*di);
          dg.alpha_min = (al < dg.alpha_min) ? al : dg.alpha_min;
        }
      }
    } else {
      const MHDFaceStencil<Dir> stencil{loader, m, k, j, i};
      const int st = HOFaceFluxGRMHDAt<S, DissRoute::kDOT, MHDLayoutDefault, kPrimAmp>(
          stencil, b0f(m,k,j,i), fho, dg);
      if (st != kMHDFaceOK) {
        if (diag) {
          fstat(m,k,j,i) = FStatOutcome((st == kMHDFaceFrame) ? kLOFrameInvalid
                                                               : kSpeedNonfinite);
        }
        return;
      }
    }

    bool finite = true;
    for (int n = 0; n < 7; ++n) {
      finite = finite && IsFinite(fho[n]);
    }
    if (!finite) {
      if (diag) {
        fstat(m,k,j,i) = FStatOutcome(kNonfiniteHO);
      }
      return;
    }

    for (int n = 0; n < 5; ++n) {
      const int sl = Slot<Dir>(n);
      const Real flo = flx(m,sl,k,j,i);
      flx(m,sl,k,j,i) = flo + th*(fho[n] - flo);
    }
    const Real eyl = ey(m,k,j,i);
    ey(m,k,j,i) = eyl + th*(-fho[5] - eyl);
    const Real ezl = ez(m,k,j,i);
    ez(m,k,j,i) = ezl + th*(fho[6] - ezl);

    if (diag) {
      int code = dg.omega_code;
      if (code == kOmegaNone && dg.large_d != 0) {
        code = kOmegaLargeD;
      }
      fstat(m,k,j,i) = FStatApplied(dg.merged, code);
      if (dg.fast_bound != 0) {
        Kokkos::atomic_inc(&cnt(kFastBoundViolation));
      }
      if (dg.alpha_min < lag_lapse) {
        Kokkos::atomic_inc(&cnt(kHOLapseLag));
      }
    }
  });
}

template<int Dir, MHDScheme S>
void LaunchHOFacesMHD(const EFLFaceArgsMHD &a, const FaceRange &r, const int nmb) {
  if (a.prim_amp) {
    LaunchHOFacesMHDAmp<Dir, S, true>(a, r, nmb);
  } else {
    LaunchHOFacesMHDAmp<Dir, S, false>(a, r, nmb);
  }
}

template void LaunchHOFacesMHD<0, MHDScheme::kChar>(const EFLFaceArgsMHD &a,
                                                    const FaceRange &r, const int nmb);
template void LaunchHOFacesMHD<1, MHDScheme::kChar>(const EFLFaceArgsMHD &a,
                                                    const FaceRange &r, const int nmb);
template void LaunchHOFacesMHD<2, MHDScheme::kChar>(const EFLFaceArgsMHD &a,
                                                    const FaceRange &r, const int nmb);

void BuildMetricPrepViews(const adm::ADM::ADM_vars &adm, const DvceArray5D<Real> &mprep,
                          const DvceArray1D<int> &blk, const int nmb, const int n3m1,
                          const int n2m1, const int n1m1, const bool all_blocks) {
  if (nmb <= 0) {
    return;
  }
  auto g_dd = adm.g_dd;
  auto alpha = adm.alpha;
  auto mp = mprep;
  auto blk_ = blk;
  par_for("efl_mprep", DevExeSpace(), 0, nmb-1, 0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (!all_blocks && blk_(m) == 0) {
      return;
    }
    Real g3d[6];
    for (int p = 0; p < 3; ++p) {
      for (int q = p; q < 3; ++q) {
        g3d[SymIndex(p, q)] = g_dd(m,p,q,k,j,i);
      }
    }
    const Real al = alpha(m,k,j,i);
    Real g[6], mp4[4];
    GatherMetric<0>(g3d, g);
    MetricPrepDir(g, al, mp4);
    for (int n = 0; n < 4; ++n) {
      mp(m,n,k,j,i) = mp4[n];
    }
    GatherMetric<1>(g3d, g);
    MetricPrepDir(g, al, mp4);
    for (int n = 0; n < 4; ++n) {
      mp(m,4+n,k,j,i) = mp4[n];
    }
    GatherMetric<2>(g3d, g);
    MetricPrepDir(g, al, mp4);
    for (int n = 0; n < 4; ++n) {
      mp(m,8+n,k,j,i) = mp4[n];
    }
  });
}

void BuildMetricPrep(MeshBlockPack *ppack, EFLData &d, const bool all_blocks) {
  auto &indcs = ppack->pmesh->mb_indcs;
  const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng - 1) : 0;
  BuildMetricPrepViews(ppack->padm->adm, d.mprep, d.blk.d_view, ppack->nmb_thispack,
                       n3m1, n2m1, n1m1, all_blocks);
}

namespace {
struct CountFunctor {
  using value_type = EFLCount[];
  unsigned value_count = kNCounters;
  DvceArray4D<std::uint8_t> fstat;
  DvceArray1D<int> blk;
  int il, jl, kl, ni, nj, nk;

  KOKKOS_FORCEINLINE_FUNCTION
  void operator()(const int idx, value_type dst) const {
    const int nji = nj*ni;
    const int nkji = nk*nji;
    const int m = idx/nkji;
    int rem = idx - m*nkji;
    const int k = rem/nji;
    rem -= k*nji;
    const int j = rem/ni;
    const int i = rem - j*ni;
    if (blk(m) == 0) {
      return;
    }
    const int b = fstat(m, k + kl, j + jl, i + il);
    const int code = b & kFStatCodeMask;
    if (code == 0) {
      return;
    }
    dst[kHOAttempted] += 1;
    if (code <= kNCounters) {
      dst[code - 1] += 1;
    }
    if ((b >> kFStatMergeShift) & 1) {
      dst[kMergeActive] += 1;
    }
    const int oc = (b >> kFStatOmegaShift) & 3;
    if (oc == kOmegaQuality) {
      dst[kCWByQuality] += 1;
    } else if (oc == kOmegaStatus) {
      dst[kCWByStatus] += 1;
    } else if (oc == kOmegaLargeD) {
      dst[kLargeMergedD] += 1;
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION
  void init(value_type dst) const {
    for (int n = 0; n < kNCounters; ++n) {
      dst[n] = 0;
    }
  }
  KOKKOS_FORCEINLINE_FUNCTION
  void join(value_type dst, const value_type src) const {
    for (int n = 0; n < kNCounters; ++n) {
      dst[n] += src[n];
    }
  }
};
} // namespace

template<int Dir>
void CountFaceStatus(const DvceArray4D<std::uint8_t> &fstat, const DvceArray1D<int> &blk,
                     const FaceRange &r, const int nmb,
                     const DvceArray1D<EFLCount> &kc_tmp,
                     const DvceArray1D<EFLCount> &cnt) {
  static_assert(Dir >= 0 && Dir <= 2, "Dir must be 0, 1 or 2");
  if (nmb <= 0) {
    return;
  }
  CountFunctor f;
  f.fstat = fstat;
  f.blk = blk;
  f.il = r.il;
  f.jl = r.jl;
  f.kl = r.kl;
  f.ni = r.iu - r.il + 1;
  f.nj = r.ju - r.jl + 1;
  f.nk = r.ku - r.kl + 1;
  const int nface = nmb*f.nk*f.nj*f.ni;
  const char *name = (Dir == 0) ? "efl_count_x1" :
                     ((Dir == 1) ? "efl_count_x2" : "efl_count_x3");
  Kokkos::parallel_reduce(name, Kokkos::RangePolicy<DevExeSpace>(DevExeSpace(), 0, nface),
                          f, kc_tmp);
  auto kc = kc_tmp;
  auto c = cnt;
  par_for("efl_count_add", DevExeSpace(), 0, kNCounters - 1,
  KOKKOS_LAMBDA(const int n) {
    c(n) += kc(n);
  });
}

template void CountFaceStatus<0>(const DvceArray4D<std::uint8_t> &fstat,
                                 const DvceArray1D<int> &blk, const FaceRange &r,
                                 const int nmb, const DvceArray1D<EFLCount> &kc_tmp,
                                 const DvceArray1D<EFLCount> &cnt);
template void CountFaceStatus<1>(const DvceArray4D<std::uint8_t> &fstat,
                                 const DvceArray1D<int> &blk, const FaceRange &r,
                                 const int nmb, const DvceArray1D<EFLCount> &kc_tmp,
                                 const DvceArray1D<EFLCount> &cnt);
template void CountFaceStatus<2>(const DvceArray4D<std::uint8_t> &fstat,
                                 const DvceArray1D<int> &blk, const FaceRange &r,
                                 const int nmb, const DvceArray1D<EFLCount> &kc_tmp,
                                 const DvceArray1D<EFLCount> &cnt);

} // namespace efl
} // namespace dyngr
