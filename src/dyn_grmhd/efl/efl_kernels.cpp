//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <math.h>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/efl/efl_kernels.hpp"

namespace dyngr {
namespace efl {

void ComputeResidual(MeshBlockPack *ppack, EFLData &d, const EFLParams &p,
                     Real gamma_th, bool needs_norm) {
  auto &indcs = ppack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng - 1) : 0;
  const int nmb1 = ppack->nmb_thispack - 1;

  const bool multi_d = ppack->pmesh->multi_d;
  const bool three_d = ppack->pmesh->three_d;

  const int il = is, iu = ie;
  const int jl = js, ju = je;
  const int kl = ks, ku = ke;

  const Real dx1_root = ppack->pmesh->mesh_size.dx1;
  const Real dx2_root = ppack->pmesh->mesh_size.dx2;
  const Real dx3_root = ppack->pmesh->mesh_size.dx3;
  const int root_level = ppack->pmesh->root_level;
  auto &mblev = ppack->pmb->mb_lev;

  auto &w0_ = ppack->pmhd->w0;
  auto &adm = ppack->padm->adm;
  auto s_ = d.s;
  auto er_ = d.er;
  auto cnt_ = d.cnt;
  auto full_ = d.ring_full.d_view;

  const int nvalid = d.nvalid;
  int slot[kNRing];
  Real wt[kNRing];
  for (int j = 0; j < kNRing; ++j) {
    slot[j] = d.Slot(j);
    wt[j] = d.wtab[j];
  }
  const int s_head = slot[0];

  const Real cE = p.cE;
  const Real cmax = p.cmax;
  const Real rho_thr = p.rho_thr;
  const bool diag = p.diag;

  const bool use_excise = ppack->pcoord->coord_data.bh_excise;
  auto exc_floor = ppack->pcoord->excision_floor;
  auto exc_flux = ppack->pcoord->excision_flux;

  par_for("efl_residual", DevExeSpace(), 0, nmb1, 0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const int ic = (i < il) ? il : ((i > iu) ? iu : i);
    const int jc = (j < jl) ? jl : ((j > ju) ? ju : j);
    const int kc = (k < kl) ? kl : ((k > ku) ? ku : k);

    const Real rho = w0_(m,IDN,kc,jc,ic);
    const Real alpha = adm.alpha(m,kc,jc,ic);

    bool gated = (rho <= rho_thr);
    if (!gated && use_excise) {
      gated = exc_floor(m,kc,jc,ic) || exc_flux(m,kc,jc,ic);
    }
    if (gated) {
      er_(m,0,k,j,i) = cmax;
      return;
    }

    if (nvalid < 2 || full_(m) == 0) {
      er_(m,0,k,j,i) = cmax;
      return;
    }

    Real res = 0.0;
    for (int n = 0; n < nvalid; ++n) {
      res += wt[n]*s_(m,slot[n],kc,jc,ic);
    }

    const Real uu[3] = {w0_(m,IVX,kc,jc,ic), w0_(m,IVY,kc,jc,ic), w0_(m,IVZ,kc,jc,ic)};
    Real usq = 0.0;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        usq += adm.g_dd(m,a,b,kc,jc,ic)*uu[a]*uu[b];
      }
    }
    const Real iW = 1.0/sqrt(1.0 + usq);

    const int lev = mblev.d_view(m) - root_level;
    const Real idx1 = static_cast<Real>(1 << lev)/dx1_root;
    const Real idx2 = static_cast<Real>(1 << lev)/dx2_root;
    const Real idx3 = static_cast<Real>(1 << lev)/dx3_root;

    const Real c1 = 45.0/60.0, c2 = -9.0/60.0, c3 = 1.0/60.0;
    const Real v1 = alpha*uu[0]*iW - adm.beta_u(m,0,kc,jc,ic);
    res += v1*idx1*(c1*(s_(m,s_head,kc,jc,ic+1) - s_(m,s_head,kc,jc,ic-1)) +
                    c2*(s_(m,s_head,kc,jc,ic+2) - s_(m,s_head,kc,jc,ic-2)) +
                    c3*(s_(m,s_head,kc,jc,ic+3) - s_(m,s_head,kc,jc,ic-3)));
    if (multi_d) {
      const Real v2 = alpha*uu[1]*iW - adm.beta_u(m,1,kc,jc,ic);
      res += v2*idx2*(c1*(s_(m,s_head,kc,jc+1,ic) - s_(m,s_head,kc,jc-1,ic)) +
                      c2*(s_(m,s_head,kc,jc+2,ic) - s_(m,s_head,kc,jc-2,ic)) +
                      c3*(s_(m,s_head,kc,jc+3,ic) - s_(m,s_head,kc,jc-3,ic)));
    }
    if (three_d) {
      const Real v3 = alpha*uu[2]*iW - adm.beta_u(m,2,kc,jc,ic);
      res += v3*idx3*(c1*(s_(m,s_head,kc+1,jc,ic) - s_(m,s_head,kc-1,jc,ic)) +
                      c2*(s_(m,s_head,kc+2,jc,ic) - s_(m,s_head,kc-2,jc,ic)) +
                      c3*(s_(m,s_head,kc+3,jc,ic) - s_(m,s_head,kc-3,jc,ic)));
    }

    if (needs_norm) {
      res /= (w0_(m,IPR,kc,jc,ic)*pow(rho, -gamma_th));
    }

    const Real x = cE*fabs(res);
    if (!Kokkos::isfinite(x)) {
      er_(m,0,k,j,i) = cmax;
      if (diag) {
        Kokkos::atomic_inc(&cnt_(kNonfiniteResidual));
      }
    } else {
      er_(m,0,k,j,i) = (x < cmax) ? x : cmax;
    }
  });
}

void SetBlockFlags(MeshBlockPack *ppack, EFLData &d, const EFLParams &p) {
  auto &indcs = ppack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = ppack->nmb_thispack - 1;
  const bool multi_d = ppack->pmesh->multi_d;
  const bool three_d = ppack->pmesh->three_d;

  auto er_ = d.er;
  auto blk_ = d.blk;
  const Real cmax = p.cmax;

  const bool history_ready = (d.nvalid >= kNRing) &&
                             (d.ncycle_since_start >= p.buffer_cycles);
  Kokkos::deep_copy(blk_.d_view, 0);
  if (!history_ready) {
    blk_.template modify<DevExeSpace>();
    blk_.template sync<HostMemSpace>();
    return;
  }

  const int nl = p.use_fofc ? 2 : 1;
  const int il = is - nl, iu = ie + nl;
  const int jl = multi_d ? (js - nl) : js, ju = multi_d ? (je + nl) : je;
  const int kl = three_d ? (ks - nl) : ks, ku = three_d ? (ke + nl) : ke;

  auto blkd = blk_.d_view;
  par_for("efl_blockflag", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (er_(m,0,k,j,i) < cmax) {
      blkd(m) = 1;
    }
  });

  blk_.template modify<DevExeSpace>();
  blk_.template sync<HostMemSpace>();
}

namespace {

KOKKOS_INLINE_FUNCTION
bool PhysicalFace(const BoundaryFlag f) {
  return (f == BoundaryFlag::reflect) || (f == BoundaryFlag::inflow) ||
         (f == BoundaryFlag::outflow) || (f == BoundaryFlag::diode) ||
         (f == BoundaryFlag::user) || (f == BoundaryFlag::vacuum);
}
} // namespace

void FillPhysicalBoundaryER(MeshBlockPack *ppack, EFLData &d) {
  Mesh *pm = ppack->pmesh;
  auto &indcs = pm->mb_indcs;
  const int ng = indcs.ng;
  const int n1m1 = indcs.nx1 + 2*ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng - 1) : 0;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb1 = ppack->nmb_thispack - 1;
  auto &mb_bcs = ppack->pmb->mb_bcs;
  auto er_ = d.er;

  par_for("efl_er_bc_x1", DevExeSpace(), 0, nmb1, 0, n3m1, 0, n2m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j) {
    if (PhysicalFace(mb_bcs.d_view(m, BoundaryFace::inner_x1))) {
      for (int g = 1; g <= ng; ++g) {er_(m,0,k,j,is-g) = er_(m,0,k,j,is);}
    }
    if (PhysicalFace(mb_bcs.d_view(m, BoundaryFace::outer_x1))) {
      for (int g = 1; g <= ng; ++g) {er_(m,0,k,j,ie+g) = er_(m,0,k,j,ie);}
    }
  });
  if (!pm->multi_d) return;

  par_for("efl_er_bc_x2", DevExeSpace(), 0, nmb1, 0, n3m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int i) {
    if (PhysicalFace(mb_bcs.d_view(m, BoundaryFace::inner_x2))) {
      for (int g = 1; g <= ng; ++g) {er_(m,0,k,js-g,i) = er_(m,0,k,js,i);}
    }
    if (PhysicalFace(mb_bcs.d_view(m, BoundaryFace::outer_x2))) {
      for (int g = 1; g <= ng; ++g) {er_(m,0,k,je+g,i) = er_(m,0,k,je,i);}
    }
  });
  if (!pm->three_d) return;

  par_for("efl_er_bc_x3", DevExeSpace(), 0, nmb1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int j, const int i) {
    if (PhysicalFace(mb_bcs.d_view(m, BoundaryFace::inner_x3))) {
      for (int g = 1; g <= ng; ++g) {er_(m,0,ks-g,j,i) = er_(m,0,ks,j,i);}
    }
    if (PhysicalFace(mb_bcs.d_view(m, BoundaryFace::outer_x3))) {
      for (int g = 1; g <= ng; ++g) {er_(m,0,ke+g,j,i) = er_(m,0,ke,j,i);}
    }
  });
}

void SetAtmHalo(MeshBlockPack *ppack, EFLData &d, const EFLParams &p) {
  auto &indcs = ppack->pmesh->mb_indcs;
  const int nmb1 = ppack->nmb_thispack - 1;
  const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng - 1) : 0;
  const Real rho_thr = p.rho_thr;
  auto &w0_ = ppack->pmhd->w0;
  auto blk_ = d.blk.d_view;
  auto halo_ = d.halo;

  par_for("efl_atm_halo", DevExeSpace(), 0, nmb1, 0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (blk_(m) != 0) {
      halo_(m,k,j,i) = AtmHaloCell(w0_, rho_thr, m, k, j, i, n3m1, n2m1, n1m1);
    }
  });
}

namespace {

template<int Dir>
struct HOCellLoader {
  DvceArray5D<Real> u0, w0, prep;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> g_dd;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> beta_u;
  AthenaTensor<Real, TensorSymm::NONE, 3, 0> alpha;
  bool load_rho = false;

  KOKKOS_INLINE_FUNCTION
  void Load(const int m, const int k, const int j, const int i, const int s,
            HOCell &c) const {
    constexpr int di = (Dir == 0) ? 1 : 0;
    constexpr int dj = (Dir == 1) ? 1 : 0;
    constexpr int dk = (Dir == 2) ? 1 : 0;
    const int kk = k + (s - 3)*dk, jj = j + (s - 3)*dj, ii = i + (s - 3)*di;
    for (int n = 0; n < 5; ++n) {
      c.U[n] = u0(m,Slot<Dir>(n),kk,jj,ii);
    }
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
    c.beta_n = beta_u(m,Dir,kk,jj,ii);
    c.p = w0(m,IPR,kk,jj,ii);
    c.cs2 = prep(m,0,kk,jj,ii);
    c.rho = load_rho ? w0(m,IDN,kk,jj,ii) : 0.0;
  }
};

template<int Dir>
struct HOFaceStencil {
  const HOCellLoader<Dir> &ld;
  int m, k, j, i;
  KOKKOS_INLINE_FUNCTION
  void operator()(const int s, HOCell &c) const { ld.Load(m, k, j, i, s, c); }
};
} // namespace

template<int Dir>
void LaunchHOFaces(const EFLFaceArgs &a, const FaceRange &r, const int nmb) {
  static_assert(Dir >= 0 && Dir <= 2, "Dir must be 0, 1 or 2");
  if (nmb <= 0) {
    return;
  }

  auto w0 = a.w0;
  auto er = a.er;
  auto flx = a.flx;
  auto blk = a.blk;
  auto cnt = a.cnt;
  const FaceGateArgs gates = a.gate;
  const bool diag = a.diag;
  const bool cs5 = (a.scheme == EFLHOScheme::cs5);
  const EFLFaceRule face_rule = a.face_rule;

  HOCellLoader<Dir> loader;
  loader.u0 = a.u0;
  loader.w0 = a.w0;
  loader.prep = a.prep;
  loader.g_dd = a.adm.g_dd;
  loader.beta_u = a.adm.beta_u;
  loader.alpha = a.adm.alpha;
  loader.load_rho = a.prim_amp;
  auto face = a.face;
  const bool prim_amp = a.prim_amp;

  const char *name = (Dir == 0) ? "efl_ho_x1" : ((Dir == 1) ? "efl_ho_x2" : "efl_ho_x3");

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
      return;
    }
    if (diag) {
      Kokkos::atomic_inc(&cnt(kHOAttempted));
    }

    const int gate = FaceGate<Dir>(w0, gates, m, k, j, i);
    if (gate >= 0) {
      if (diag) {
        Kokkos::atomic_inc(&cnt(gate));
      }
      return;
    }

    Real fho[5];
    if (cs5) {
      const HOFaceStencil<Dir> stencil{loader, m, k, j, i};
      HOFaceSpeeds sp;
      const int st = HOFaceFluxGRHD(stencil, face(m,0,k,j,i), face(m,1,k,j,i),
                                    face(m,2,k,j,i), kC2Gate, fho, sp, prim_amp);
      if (st != kHOFaceOK) {
        if (diag) {
          Kokkos::atomic_inc(&cnt((st == kHOFaceSpeedNonfinite) ? kSpeedNonfinite
                                                                : kLOEigenInvalid));
        }
        return;
      }
    } else {
      for (int n = 0; n < 5; ++n) {
        fho[n] = flx(m,Slot<Dir>(n),k,j,i);
      }
    }

    bool finite = true;
    for (int n = 0; n < 5; ++n) {
      finite = finite && IsFinite(fho[n]);
    }
    if (!finite) {
      if (diag) {
        Kokkos::atomic_inc(&cnt(kNonfiniteHO));
      }
      return;
    }

    for (int n = 0; n < 5; ++n) {
      const int sl = Slot<Dir>(n);
      const Real flo = flx(m,sl,k,j,i);
      flx(m,sl,k,j,i) = flo + th*(fho[n] - flo);
    }
    if (diag) {
      Kokkos::atomic_inc(&cnt(kHOApplied));
    }
  });
}

template void LaunchHOFaces<0>(const EFLFaceArgs &a, const FaceRange &r, const int nmb);
template void LaunchHOFaces<1>(const EFLFaceArgs &a, const FaceRange &r, const int nmb);
template void LaunchHOFaces<2>(const EFLFaceArgs &a, const FaceRange &r, const int nmb);

} // namespace efl
} // namespace dyngr
