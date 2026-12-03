//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/rsolvers/flux_dyn_grmhd.hpp"
#include "dyn_grmhd/frame/dir_layout.hpp"
#include "dyn_grmhd/frame/face_frame.hpp"
#include "dyn_grmhd/frame/frame_ref.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/reset_floor.hpp"
#include "eos/primitive-solver/geom_math.hpp"
#include "pgen/pgen.hpp"

#if SINGLE_PRECISION_ENABLED

void ProblemGenerator::DynGRFrame(ParameterInput *pin, const bool restart) {
  if (restart) return;
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "<problem> pgen_name = " << pin->GetString("problem", "pgen_name")
            << ": the dyn-GR frame unit test needs a double-precision build" << std::endl;
  std::exit(EXIT_FAILURE);
}

#else

namespace {

namespace fr = dyngr::frame;
namespace ref = dyngr::frame::ref;
using fr::FaceFrame;
using fr::LocalFaceKin;
using Rng = std::mt19937_64;
using cplx = std::complex<Real>;
constexpr Real kEps = std::numeric_limits<Real>::epsilon();
constexpr int kNFrame = 13;
static_assert(sizeof(FaceFrame) == kNFrame*sizeof(Real), "FaceFrame has no padding");
static_assert(fr::kFrameOK == 0 && fr::kFrameLapse == 1 && fr::kFrameMetric == 2,
              "FrameStatus values are 0 (frame), 1 (lapse), 2 (metric)");
static_assert(std::is_same<decltype(&fr::MakeLocalFaceKin),
                           void (*)(const FaceFrame &, const Real *, Real, const Real *,
                                    LocalFaceKin &)>::value,
              "exactly one MakeLocalFaceKin, with B^(1) from the scalar b0_face");

struct Tally {
  std::string name, thr;
  int n = 0, nfail = 0, nnan = 0;
  Real worst = 0.0;
  Real med_tol = -1.0;
  std::vector<Real> vals;
  Tally(const std::string &s, const std::string &t) : name(s), thr(t) {}
  void Add(const Real err, const Real tol) {
    ++n;
    if (!(err <= tol)) ++nfail;
    if (std::isnan(err)) {
      ++nnan;
    } else {
      worst = std::max(worst, err);
      vals.push_back(err);
    }
  }
  void Bit(const bool ok) { Add(ok ? 0.0 : 1.0, 0.0); }
  Real Median() const {
    if (vals.empty()) return 0.0;
    std::vector<Real> s(vals);
    std::nth_element(s.begin(), s.begin() + s.size()/2, s.end());
    return s[s.size()/2];
  }
  int Failures() const {
    const bool med_ok = (med_tol < 0.0) || (Median() <= med_tol);
    return nfail + ((n == 0) ? 1 : 0) + (med_ok ? 0 : 1);
  }
  void Print() const {
    std::printf("  %-58s %7d  %9.2e  %9.2e  %-24s %6d  %s%s\n", name.c_str(), n, worst,
                Median(), thr.c_str(), nfail, (Failures() == 0) ? "PASS" : "FAIL",
                (nnan > 0) ? "  (NaN seen)" : "");
  }
};

Real Unif(Rng &rng, const Real a, const Real b) {
  std::uniform_real_distribution<Real> d(a, b);
  return d(rng);
}
Real Gauss(Rng &rng) {
  std::normal_distribution<Real> d(0.0, 1.0);
  return d(rng);
}
Real LogUnif(Rng &rng, const Real a, const Real b) {
  if (!(b > a)) return a;
  return std::exp(Unif(rng, std::log(a), std::log(b)));
}

Real MaxAbs(const Real *x, const int n) {
  Real m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
  return m;
}
bool SameBits(const Real *a, const Real *b, const int n) {
  return std::memcmp(a, b, n*sizeof(Real)) == 0;
}
bool SameFrame(const FaceFrame &a, const FaceFrame &b) {
  return std::memcmp(&a, &b, sizeof(FaceFrame)) == 0;
}
bool AllFinite(const Real *x, const int n) {
  for (int i = 0; i < n; ++i) {
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

KOKKOS_INLINE_FUNCTION
void PackFrame(const FaceFrame &f, Real o[kNFrame]) {
  o[0] = f.s11;   o[1] = f.s21;   o[2] = f.s22;   o[3] = f.s31;   o[4] = f.s32;
  o[5] = f.s33;   o[6] = f.i11;   o[7] = f.i22;   o[8] = f.i33;   o[9] = f.alpha;
  o[10] = f.beta_n;  o[11] = f.an;  o[12] = f.sdetg;
}

FaceFrame FlatFrame() {
  FaceFrame f = {1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0};
  return f;
}

template<class T>
void Lower(const Real g[6], const T v[3], T w[3]) {
  for (int a = 0; a < 3; ++a) {
    w[a] = g[fr::SymIndex(a, 0)]*v[0] + g[fr::SymIndex(a, 1)]*v[1] +
           g[fr::SymIndex(a, 2)]*v[2];
  }
}
Real Quad(const Real g[6], const Real v[3]) {
  Real w[3];
  Lower(g, v, w);
  return v[0]*w[0] + v[1]*w[1] + v[2]*w[2];
}
Real DetSym(const Real s[6]) {
  return s[0]*s[3]*s[5] + 2.0*s[1]*s[2]*s[4] -
         (s[0]*s[4]*s[4] + s[1]*s[1]*s[5] + s[2]*s[2]*s[3]);
}
Real DetSymAccurate(const Real s[6]) {
  const Real f[5][4] = {
    {1.0, s[0], s[3], s[5]}, {2.0, s[1], s[2], s[4]}, {-1.0, s[0], s[4], s[4]},
    {-1.0, s[1], s[1], s[5]}, {-1.0, s[2], s[2], s[3]}
  };
  Real sum = 0.0, comp = 0.0;
  auto add = [&sum, &comp](const Real x) {
    const Real t = sum + x;
    comp += (std::fabs(sum) >= std::fabs(x)) ? (sum - t) + x : (x - t) + sum;
    sum = t;
  };
  for (int q = 0; q < 5; ++q) {
    const Real p1 = f[q][1]*f[q][2], e1 = std::fma(f[q][1], f[q][2], -p1);
    const Real p2 = p1*f[q][3], e2 = std::fma(p1, f[q][3], -p2);
    add(f[q][0]*p2);
    add(f[q][0]*e2);
    add(f[q][0]*(e1*f[q][3]));
  }
  return sum + comp;
}
void InvSym(const Real s[6], Real inv[3][3]) {
  const Real c11 = s[3]*s[5] - s[4]*s[4], c12 = s[2]*s[4] - s[1]*s[5];
  const Real c13 = s[1]*s[4] - s[2]*s[3], c22 = s[0]*s[5] - s[2]*s[2];
  const Real c23 = s[1]*s[2] - s[0]*s[4], c33 = s[0]*s[3] - s[1]*s[1];
  const Real idet = 1.0/(s[0]*c11 + s[1]*c12 + s[2]*c13);
  inv[0][0] = c11*idet;  inv[0][1] = c12*idet;  inv[0][2] = c13*idet;
  inv[1][0] = c12*idet;  inv[1][1] = c22*idet;  inv[1][2] = c23*idet;
  inv[2][0] = c13*idet;  inv[2][1] = c23*idet;  inv[2][2] = c33*idet;
}
bool InvertN(const int n, const Real *a, Real *inv) {
  Real m[8][16];
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      m[i][j] = a[i*n + j];
      m[i][n + j] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < n; ++c) {
    int piv = c;
    for (int r = c + 1; r < n; ++r) {
      if (std::fabs(m[r][c]) > std::fabs(m[piv][c])) piv = r;
    }
    if (!(std::fabs(m[piv][c]) > 0.0)) return false;
    if (piv != c) {
      for (int j = 0; j < 2*n; ++j) std::swap(m[c][j], m[piv][j]);
    }
    const Real ip = 1.0/m[c][c];
    for (int j = 0; j < 2*n; ++j) m[c][j] *= ip;
    for (int r = 0; r < n; ++r) {
      if (r == c) continue;
      const Real q = m[r][c];
      for (int j = 0; j < 2*n; ++j) m[r][j] -= q*m[c][j];
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) inv[i*n + j] = m[i][n + j];
  }
  return true;
}

Real RandomMetric(Rng &rng, const Real cond_max, const Real scale, Real g3d[6]) {
  Real q[3][3];
  bool ok = false;
  while (!ok) {
    ok = true;
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) q[a][b] = Gauss(rng);
    }
    for (int c = 0; c < 3; ++c) {
      for (int d = 0; d < c; ++d) {
        Real dot = 0.0;
        for (int a = 0; a < 3; ++a) dot += q[a][c]*q[a][d];
        for (int a = 0; a < 3; ++a) q[a][c] -= dot*q[a][d];
      }
      Real nrm = 0.0;
      for (int a = 0; a < 3; ++a) nrm += q[a][c]*q[a][c];
      nrm = std::sqrt(nrm);
      if (nrm < 1.0e-3) {
        ok = false;
      } else {
        for (int a = 0; a < 3; ++a) q[a][c] /= nrm;
      }
    }
  }
  const Real ev[3] = {1.0, LogUnif(rng, 1.0 + kEps, cond_max),
                      LogUnif(rng, std::sqrt(cond_max), cond_max)};
  for (int a = 0; a < 3; ++a) {
    for (int b = a; b < 3; ++b) {
      Real s = 0.0;
      for (int k = 0; k < 3; ++k) s += q[a][k]*ev[k]*q[b][k];
      g3d[fr::SymIndex(a, b)] = scale*s;
    }
  }
  return std::max(ev[1], ev[2]);
}

struct Regime {
  Real cond_max, scale_lo, scale_hi;
  Real amin, amax, bfac;
  Real wmax, sigmax;
};

struct FaceSample {
  Real g3d[6], cond;
  Real alpha, beta[3];
  Real rho, p, u[3], B[3];
};

void RandomFace(Rng &rng, const Regime &r, FaceSample &s) {
  s.cond = RandomMetric(rng, r.cond_max, LogUnif(rng, r.scale_lo, r.scale_hi), s.g3d);
  s.alpha = LogUnif(rng, r.amin, r.amax);
  Real d[3] = {Gauss(rng), Gauss(rng), Gauss(rng)};
  Real nb = std::sqrt(Quad(s.g3d, d));
  const Real bmag = Unif(rng, 0.05, r.bfac)*s.alpha;
  for (int a = 0; a < 3; ++a) s.beta[a] = d[a]/nb*bmag;
  s.rho = LogUnif(rng, 0.05, 3.0);
  s.p = s.rho*LogUnif(rng, 1.0e-4, 1.0);
  const Real w = Unif(rng, 1.0, r.wmax);
  for (int a = 0; a < 3; ++a) d[a] = Gauss(rng);
  nb = std::sqrt(Quad(s.g3d, d));
  for (int a = 0; a < 3; ++a) s.u[a] = d[a]/nb*std::sqrt(w*w - 1.0);
  for (int a = 0; a < 3; ++a) d[a] = Gauss(rng);
  nb = std::sqrt(Quad(s.g3d, d));
  const Real bmod = std::sqrt(LogUnif(rng, 1.0e-3, r.sigmax)*s.rho);
  for (int a = 0; a < 3; ++a) s.B[a] = d[a]/nb*bmod;
}

template<int Dir>
void GatherFace(const FaceSample &s, Real g[6], Real b[3], Real u[3], Real bb[3]) {
  fr::GatherMetric<Dir>(s.g3d, g);
  fr::GatherVector<Dir>(s.beta, b);
  fr::GatherVector<Dir>(s.u, u);
  fr::GatherVector<Dir>(s.B, bb);
}

void FourMetric(const Real g[6], const Real alpha, const Real beta[3], Real g4[4][4]) {
  Real bd[3];
  Lower(g, beta, bd);
  g4[0][0] = -alpha*alpha + (beta[0]*bd[0] + beta[1]*bd[1] + beta[2]*bd[2]);
  for (int a = 0; a < 3; ++a) {
    g4[0][1 + a] = bd[a];
    g4[1 + a][0] = bd[a];
    for (int b = 0; b < 3; ++b) g4[1 + a][1 + b] = g[fr::SymIndex(a, b)];
  }
}
void FourInverse(const Real g[6], const Real alpha, const Real beta[3], Real gi[4][4]) {
  Real ig[3][3];
  InvSym(g, ig);
  const Real ia2 = 1.0/(alpha*alpha);
  gi[0][0] = -ia2;
  for (int a = 0; a < 3; ++a) {
    gi[0][1 + a] = beta[a]*ia2;
    gi[1 + a][0] = beta[a]*ia2;
    for (int b = 0; b < 3; ++b) gi[1 + a][1 + b] = ig[a][b] - beta[a]*beta[b]*ia2;
  }
}

void FrameFlux(const FaceFrame &f, const Real beta_t[2], const Real rho, const Real p,
               const Real h, const Real u[3], const Real b0, const Real bt[2],
               Real out[7], Real uloc[8] = nullptr, Real floc[8] = nullptr) {
  LocalFaceKin k;
  fr::MakeLocalFaceKin(f, u, b0, bt, k);
  Real uu[8], ff[8];
  ref::SRStateFlux(rho, p, h, k.u, k.b, uu, ff);
  fr::HydroFluxLocalToCoord(f, uu, ff, out);
  fr::FieldFluxLocalToCoord(f, beta_t, uu + 5, ff + 5, out + 5);
  if (uloc != nullptr) {
    for (int n = 0; n < 8; ++n) uloc[n] = uu[n];
  }
  if (floc != nullptr) {
    for (int n = 0; n < 8; ++n) floc[n] = ff[n];
  }
}

Real RouteScale(const FaceFrame &f, const Real beta_t[2], const Real uloc[8],
                const Real floc[8]) {
  Real a[8];
  for (int n = 0; n < 8; ++n) {
    a[n] = f.an*std::fabs(floc[n]) + std::fabs(f.beta_n)*std::fabs(uloc[n]);
  }
  Real si[3][3];
  for (int c = 0; c < 3; ++c) {
    Real x[3] = {0.0, 0.0, 0.0}, v[3];
    x[c] = 1.0;
    fr::VecToCoord(f, x, v);
    for (int r = 0; r < 3; ++r) si[r][c] = std::fabs(v[r]);
  }
  const Real bn = std::fabs(uloc[5]*f.i11);
  Real sc[7];
  sc[0] = a[0];
  sc[1] = f.s11*a[1] + std::fabs(f.s21)*a[2] + std::fabs(f.s31)*a[3];
  sc[2] = f.s22*a[2] + std::fabs(f.s32)*a[3];
  sc[3] = f.s33*a[3];
  sc[4] = a[4];
  sc[5] = si[1][0]*a[5] + si[1][1]*a[6] + si[1][2]*a[7] + std::fabs(beta_t[0])*bn;
  sc[6] = si[2][0]*a[5] + si[2][1]*a[6] + si[2][2]*a[7] + std::fabs(beta_t[1])*bn;
  return std::fabs(f.sdetg)*MaxAbs(sc, 7);
}

struct LOOut {
  Real sdetg;
  Real h;
  Real cons[5];
  Real flux[5], bflux[3];
};
using LOFluxFn = std::function<void(int dir, const Real g3d[6], const Real beta[3],
                                    Real alpha, Real rho, Real p, const Real u[3],
                                    const Real bb[3], LOOut &o)>;

template<int Dir>
void LOFlux7(const LOFluxFn &lo, const FaceSample &s, Real ak[7], LOOut &o) {
  lo(Dir, s.g3d, s.beta, s.alpha, s.rho, s.p, s.u, s.B, o);
  const Real vol = o.sdetg*s.alpha;
  ak[0] = vol*o.flux[0];
  ak[1] = vol*o.flux[1 + Dir];
  ak[2] = vol*o.flux[1 + (Dir + 1)%3];
  ak[3] = vol*o.flux[1 + (Dir + 2)%3];
  ak[4] = vol*o.flux[4];
  ak[5] = vol*o.bflux[(Dir + 1)%3];
  ak[6] = vol*o.bflux[(Dir + 2)%3];
}

template<class T>
void CoordFluxT(const Real g[6], const Real alpha, const Real beta[3], const Real gam,
                const Real hfix, const Real bn, const T P[7], T U[7], T F[7]) {
  const T rho = P[0], p = P[4];
  const T uu[3] = {P[1], P[2], P[3]};
  const T bu[3] = {T(bn), P[5], P[6]};
  const T h = (hfix > 0.0) ? T(hfix) : T(1.0) + (gam/(gam - 1.0))*p/rho;
  T ud[3], bd[3];
  Lower(g, uu, ud);
  const T wsq = 1.0 + (uu[0]*ud[0] + uu[1]*ud[1] + uu[2]*ud[2]);
  const T w = std::sqrt(wsq);
  const T iw = 1.0/w;
  const T vd[3] = {ud[0]*iw, ud[1]*iw, ud[2]*iw};
  Lower(g, bu, bd);
  const T bsq = bu[0]*bd[0] + bu[1]*bd[1] + bu[2]*bd[2];
  const T bv = bu[0]*vd[0] + bu[1]*vd[1] + bu[2]*vd[2];
  const T d = rho*w;
  const T hwsqpb = rho*h*wsq + bsq;
  T s[3];
  for (int a = 0; a < 3; ++a) s[a] = hwsqpb*vd[a] - bv*bd[a];
  const T tau = (hwsqpb - p - 0.5*(bv*bv + bsq*(iw*iw))) - d;
  const Real ialpha = 1.0/alpha;
  const T iwsq = 1.0/(1.0 + (uu[0]*ud[0] + uu[1]*ud[1] + uu[2]*ud[2]));
  const T iwl = std::sqrt(iwsq);
  const T vc = uu[0]*iwl - beta[0]*ialpha;
  const T bu0 = (bu[0]*ud[0] + bu[1]*ud[1] + bu[2]*ud[2])*ialpha;
  T bdl[3];
  for (int a = 0; a < 3; ++a) bdl[a] = (alpha*bu0*ud[a] + bd[a])*iwl;
  const T bsql = (bsq + (alpha*bu0)*(alpha*bu0))*iwsq;
  T fl[7];
  fl[0] = d*vc;
  for (int a = 0; a < 3; ++a) fl[1 + a] = s[a]*vc - bdl[a]*bu[0]*iwl;
  fl[1] += p + 0.5*bsql;
  fl[4] = tau*vc - alpha*bu0*bu[0]*iwl + (p + 0.5*bsql)*uu[0]*iwl;
  fl[5] = bu[1]*vc - bu[0]*(uu[1]*iwl - beta[1]*ialpha);
  fl[6] = bu[2]*vc - bu[0]*(uu[2]*iwl - beta[2]*ialpha);
  U[0] = d;  U[1] = s[0];  U[2] = s[1];  U[3] = s[2];  U[4] = tau;
  U[5] = bu[1];  U[6] = bu[2];
  for (int n = 0; n < 7; ++n) F[n] = alpha*fl[n];
}

bool JacobianAt(const Real g[6], const Real alpha, const Real beta[3], const Real gam,
                const Real bn, const Real P[7], Real A[7][7]) {
  Real du[49], df[49], idu[49];
  const Real hs = 1.0e-30;
  for (int k = 0; k < 7; ++k) {
    cplx pc[7], uc[7], fc[7];
    for (int q = 0; q < 7; ++q) pc[q] = cplx(P[q], (q == k) ? hs : 0.0);
    CoordFluxT<cplx>(g, alpha, beta, gam, 0.0, bn, pc, uc, fc);
    for (int q = 0; q < 7; ++q) {
      du[q*7 + k] = uc[q].imag()/hs;
      df[q*7 + k] = fc[q].imag()/hs;
    }
  }
  if (!InvertN(7, du, idu)) return false;
  for (int i = 0; i < 7; ++i) {
    for (int j = 0; j < 7; ++j) {
      Real s = 0.0;
      for (int k = 0; k < 7; ++k) s += df[i*7 + k]*idu[k*7 + j];
      A[i][j] = s;
    }
  }
  return true;
}

template<int Dir>
void CheckU1(const FaceSample &s, Tally &tsts, Tally &tdiag, Tally &teta, Tally &tdual,
             Tally &tkin, Tally &tspeed) {
  Real g[6], b[3], u[3], bb[3];
  GatherFace<Dir>(s, g, b, u, bb);
  FaceFrame f;
  const int st = fr::BuildFaceFrame(g, s.alpha, b[0], f);
  {
    const Real sdet = std::sqrt(DetSymAccurate(g));
    LocalFaceKin k;
    const Real bt[2] = {f.sdetg*bb[1], f.sdetg*bb[2]};
    fr::MakeLocalFaceKin(f, u, f.sdetg*bb[0], bt, k);
    const Real uu = Quad(g, u), b2 = Quad(g, bb);
    const Real ul2 = k.u[0]*k.u[0] + k.u[1]*k.u[1] + k.u[2]*k.u[2];
    const Real bl2 = k.b[0]*k.b[0] + k.b[1]*k.b[1] + k.b[2]*k.b[2];
    Real wv[3], x[3], y[3];
    Lower(g, bb, wv);
    fr::CovToLocal(f, wv, x);
    fr::VecToLocal(f, u, y);
    const Real dot = wv[0]*u[0] + wv[1]*u[1] + wv[2]*u[2];
    const Real ldot = x[0]*y[0] + x[1]*y[1] + x[2]*y[2];
    const Real sdot = std::fabs(x[0]*y[0]) + std::fabs(x[1]*y[1]) + std::fabs(x[2]*y[2]);
    Real e = std::fabs(f.sdetg - sdet)/sdet;
    e = std::max(e, std::fabs(ul2 - uu)/uu);
    e = std::max(e, std::fabs(k.w*k.w - (1.0 + uu))/(1.0 + uu));
    e = std::max(e, std::fabs(bl2 - b2)/b2);
    e = std::max(e, std::fabs(ldot - dot)/sdot);
    tkin.Add(e/s.cond, 1.0e-14);
  }
  const Real sm[3][3] = {
    {f.s11, 0.0, 0.0}, {f.s21, f.s22, 0.0}, {f.s31, f.s32, f.s33}
  };
  Real d[6];
  for (int a = 0; a < 3; ++a) {
    for (int c = a; c < 3; ++c) {
      Real sts = 0.0;
      for (int k = 0; k < 3; ++k) sts += sm[k][a]*sm[k][c];
      d[fr::SymIndex(a, c)] = sts - g[fr::SymIndex(a, c)];
    }
  }
  tsts.Add(MaxAbs(d, 6)/MaxAbs(g, 6)/s.cond, 1.0e-14);
  tdiag.Bit(st == fr::kFrameOK && f.s11 > 0.0 && f.s22 > 0.0 && f.s33 > 0.0 &&
            std::fabs(f.s11*f.i11 - 1.0) <= 2.0*kEps &&
            std::fabs(f.s22*f.i22 - 1.0) <= 2.0*kEps &&
            std::fabs(f.s33*f.i33 - 1.0) <= 2.0*kEps &&
            f.an == s.alpha*f.i11 && f.alpha == s.alpha && f.beta_n == b[0]);
  Real e[4][4], c[4][4], g4[4][4];
  ref::Tetrad4(f, b, e, c);
  FourMetric(g, s.alpha, b, g4);
  Real worst_eta = 0.0, worst_dual = 0.0;
  const Real tiny = std::numeric_limits<Real>::min();
  for (int a = 0; a < 4; ++a) {
    for (int q = 0; q < 4; ++q) {
      Real m = 0.0, ce = 0.0, ec = 0.0, am = 0.0, ace = 0.0, aec = 0.0;
      for (int mu = 0; mu < 4; ++mu) {
        for (int nu = 0; nu < 4; ++nu) {
          m += e[mu][a]*g4[mu][nu]*e[nu][q];
          am += std::fabs(e[mu][a]*g4[mu][nu]*e[nu][q]);
        }
        ce += c[a][mu]*e[mu][q];
        ace += std::fabs(c[a][mu]*e[mu][q]);
        ec += e[a][mu]*c[mu][q];
        aec += std::fabs(e[a][mu]*c[mu][q]);
      }
      const Real eta = (a != q) ? 0.0 : ((a == 0) ? -1.0 : 1.0);
      const Real id = (a == q) ? 1.0 : 0.0;
      worst_eta = std::max(worst_eta, std::fabs(m - eta)/std::max(am, tiny));
      worst_dual = std::max(worst_dual,
                            std::max(std::fabs(ce - id)/std::max(ace, tiny),
                                     std::fabs(ec - id)/std::max(aec, tiny)));
    }
  }
  teta.Add(worst_eta/s.cond, 1.0e-14);
  tdual.Add(worst_dual/s.cond, 1.0e-14);
  const Real gnn = (g[3]*g[5] - g[4]*g[4])/DetSymAccurate(g);
  const Real lams[5] = {-1.0, -0.7, 0.0, 0.3, 1.0};
  for (const Real lam : lams) {
    const Real kt = e[0][0] + lam*e[0][1], kn = e[1][0] + lam*e[1][1];
    const Real sc = f.an*std::fabs(lam) + std::fabs(f.beta_n);
    Real err = std::fabs(fr::SpeedToCoord(f, lam) - kn/kt)/sc;
    if (lam == 1.0 || lam == -1.0) {
      const Real cone = -b[0] + lam*s.alpha*std::sqrt(gnn);
      err = std::max(err, std::fabs(fr::SpeedToCoord(f, lam) - cone)/sc);
    }
    tspeed.Add(err/s.cond, 1.0e-14);
  }
}

Real BlockErr(const Real x[4][4], const Real r[4][4]) {
  Real d0 = 0.0, m0 = 0.0, d1 = 0.0, m1 = 0.0;
  for (int i = 0; i < 4; ++i) {
    d0 = std::max(d0, std::fabs(x[i][0] - r[i][0]));
    m0 = std::max(m0, std::fabs(r[i][0]));
    for (int j = 1; j < 4; ++j) {
      d1 = std::max(d1, std::fabs(x[i][j] - r[i][j]));
      m1 = std::max(m1, std::fabs(r[i][j]));
    }
  }
  return std::max(d0/m0, d1/m1);
}

template<int Dir>
void CheckU2(const FaceSample &s, Tally &tae, Tally &tac, Tally &tke, Tally &tkc) {
  Real g[6], b[3], u[3], bb[3];
  GatherFace<Dir>(s, g, b, u, bb);
  FaceFrame f;
  fr::BuildFaceFrame(g, s.alpha, b[0], f);
  Real e[4][4], c[4][4];
  ref::Tetrad4(f, b, e, c);
  Real g4[4][4], gi4[4][4], tet[4][4], cot[4][4];
  FourMetric(s.g3d, s.alpha, s.beta, g4);
  FourInverse(s.g3d, s.alpha, s.beta, gi4);
  ref::AppCalculateTransformation(g4, gi4, Dir + 1, tet, cot);
  tae.Add(BlockErr(tet, e), 1.0e-13);
  tac.Add(BlockErr(cot, c), 1.0e-13);
  Real ea[4][4], iea[4][4], er[4][4], cr[4][4];
  ref::AktOrthonormalTetrad<Dir>(s.g3d, s.beta, s.alpha, 1.0/DetSymAccurate(s.g3d), ea,
                                 iea);
  const int pm[4] = {0, 1 + Dir, 1 + (Dir + 1)%3, 1 + (Dir + 2)%3};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      er[i][j] = ea[pm[i]][pm[j]];
      cr[i][j] = ((i == 0) ? -1.0 : 1.0)*iea[pm[i]][pm[j]];
    }
  }
  tke.Add(BlockErr(er, e), 1.0e-13);
  tkc.Add(BlockErr(cr, c), 1.0e-13);
}

void CheckU3Flat(Rng &rng, Tally &tflat) {
  const Real g[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
  FaceFrame f;
  int st = fr::BuildFaceFrame(g, 1.0, 0.0, f);
  const FaceFrame fl = FlatFrame();
  tflat.Bit(st == fr::kFrameOK && SameFrame(f, fl));
  for (int trial = 0; trial < 1000; ++trial) {
    Real x[7], y[7], z[7];
    for (int n = 0; n < 7; ++n) x[n] = Gauss(rng);
    bool ok = true;
    fr::LocalToCoord<7>(f, x, y);
    fr::CoordToLocal<7>(f, x, z);
    ok = ok && SameBits(x, y, 7) && SameBits(x, z, 7);
    fr::LocalToCoord<5>(f, x, y);
    fr::CoordToLocal<5>(f, x, z);
    ok = ok && SameBits(x, y, 5) && SameBits(x, z, 5);
    fr::VecToLocal(f, x, y);
    fr::VecToCoord(f, x, z);
    ok = ok && SameBits(x, y, 3) && SameBits(x, z, 3);
    fr::CovToLocal(f, x, y);
    fr::CovToCoord(f, x, z);
    ok = ok && SameBits(x, y, 3) && SameBits(x, z, 3);
    const Real lam = x[0], lc = fr::SpeedToCoord(f, lam);
    ok = ok && SameBits(&lam, &lc, 1);
    FaceFrame fa;
    const Real alpha = LogUnif(rng, 1.0e-6, 2.0);
    st = fr::BuildFaceFrame(g, alpha, 0.0, fa);
    Real pf[kNFrame], pa[kNFrame];
    PackFrame(f, pf);
    PackFrame(fa, pa);
    ok = ok && st == fr::kFrameOK && SameBits(pf, pa, 9) && fa.an == alpha &&
         fa.sdetg == 1.0;
    tflat.Bit(ok);
  }
}

void CheckU3Bn(Rng &rng, Tally &tzero, Tally &tsign) {
  const Regime r = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 10.0, 10.0};
  for (int trial = 0; trial < 2000; ++trial) {
    FaceSample s;
    RandomFace(rng, r, s);
    Real g[6], b[3], u[3], bb[3];
    GatherFace<0>(s, g, b, u, bb);
    FaceFrame f;
    fr::BuildFaceFrame(g, s.alpha, b[0], f);
    const Real bt[2] = {Gauss(rng), Gauss(rng)};
    LocalFaceKin k;
    const Real zero = (trial % 2 == 0) ? 0.0 : -0.0;
    fr::MakeLocalFaceKin(f, u, zero, bt, k);
    tzero.Bit(k.b[0] == 0.0 && std::signbit(k.b[0]) == std::signbit(zero));
    const Real mag = LogUnif(rng, 1.0e-300, 1.0e300);
    const Real b0 = (Unif(rng, 0.0, 1.0) < 0.5) ? -mag : mag;
    fr::MakeLocalFaceKin(f, u, b0, bt, k);
    tsign.Bit(k.b[0] != 0.0 && !std::isnan(k.b[0]) &&
              (std::signbit(k.b[0]) == std::signbit(b0)));
  }
}

template<int Dir>
void AbsRoute(const Real g3d[6], const Real alpha, const Real beta[3], const Real rho,
              const Real p, const Real h, const Real u[3], const Real bdens[3],
              Real flx[5], Real &ey, Real &ez) {
  Real g[6], b[3], ur[3], br[3];
  fr::GatherMetric<Dir>(g3d, g);
  fr::GatherVector<Dir>(beta, b);
  fr::GatherVector<Dir>(u, ur);
  fr::GatherVector<Dir>(bdens, br);
  FaceFrame f;
  fr::BuildFaceFrame(g, alpha, b[0], f);
  const Real beta_t[2] = {b[1], b[2]}, bt[2] = {br[1], br[2]};
  Real out[7];
  FrameFlux(f, beta_t, rho, p, h, ur, br[0], bt, out);
  const Real srel[3] = {out[1], out[2], out[3]};
  Real sabs[3];
  fr::ScatterVector<Dir>(srel, sabs);
  flx[0] = out[0];
  flx[1] = sabs[0];
  flx[2] = sabs[1];
  flx[3] = sabs[2];
  flx[4] = out[4];
  ey = -out[5];
  ez = out[6];
}

template<int Dir>
void RotateTo(const FaceSample &q, const Real bdens_rel[3], Real g3d[6], Real beta[3],
              Real u[3], Real bdens[3]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = r; c < 3; ++c) {
      g3d[fr::SymIndex((Dir + r)%3, (Dir + c)%3)] = q.g3d[fr::SymIndex(r, c)];
    }
    beta[(Dir + r)%3] = q.beta[r];
    u[(Dir + r)%3] = q.u[r];
    bdens[(Dir + r)%3] = bdens_rel[r];
  }
}

void CheckU3Rotation(Rng &rng, Tally &t5, Tally &t7) {
  const Regime r = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 10.0, 10.0};
  for (int trial = 0; trial < 500; ++trial) {
    FaceSample q;
    RandomFace(rng, r, q);
    const Real h = 1.0 + 4.0*q.p/q.rho;
    const Real sdet = std::sqrt(DetSym(q.g3d));
    for (int withb = 0; withb < 2; ++withb) {
      Real bdr[3];
      for (int a = 0; a < 3; ++a) bdr[a] = (withb == 1) ? sdet*q.B[a] : 0.0;
      Real flx[3][5], ey[3], ez[3];
      Real g3d[6], beta[3], u[3], bd[3];
      RotateTo<0>(q, bdr, g3d, beta, u, bd);
      AbsRoute<0>(g3d, q.alpha, beta, q.rho, q.p, h, u, bd, flx[0], ey[0], ez[0]);
      RotateTo<1>(q, bdr, g3d, beta, u, bd);
      AbsRoute<1>(g3d, q.alpha, beta, q.rho, q.p, h, u, bd, flx[1], ey[1], ez[1]);
      RotateTo<2>(q, bdr, g3d, beta, u, bd);
      AbsRoute<2>(g3d, q.alpha, beta, q.rho, q.p, h, u, bd, flx[2], ey[2], ez[2]);
      bool ok = true;
      for (int d = 1; d < 3; ++d) {
        ok = ok && SameBits(&flx[0][0], &flx[d][0], 1) &&
             SameBits(&flx[0][4], &flx[d][4], 1);
        for (int c = 0; c < 3; ++c) {
          ok = ok && SameBits(&flx[0][1 + c], &flx[d][1 + (d + c)%3], 1);
        }
      }
      if (withb == 0) {
        t5.Bit(ok);
      } else {
        const Real e31 = ey[0], e21 = ez[0], e12 = ey[1], e32 = ez[1];
        const Real e23 = ey[2], e13 = ez[2];
        ok = ok && SameBits(&e31, &e12, 1) && SameBits(&e12, &e23, 1) &&
             SameBits(&e21, &e32, 1) && SameBits(&e32, &e13, 1);
        t7.Bit(ok);
      }
    }
  }
}

template<int Dir>
bool FaceMetricSame(const Real gl3[6], const Real gr3[6], const Real al, const Real ar,
                    const Real bl3[3], const Real br3[3]) {
  Real g3f[6], bf3[3];
  for (int n = 0; n < 6; ++n) g3f[n] = (gr3[n] + gl3[n])*0.5;
  const Real af = (ar + al)*0.5;
  for (int a = 0; a < 3; ++a) bf3[a] = (br3[a] + bl3[a])*0.5;
  Real g[6], b[3];
  fr::GatherMetric<Dir>(g3f, g);
  fr::GatherVector<Dir>(bf3, b);
  FaceFrame fa, fb;
  const int sa = fr::BuildFaceFrame(g, af, b[0], fa);
  Real gl[6], gr[6], bl[3], br[3];
  fr::GatherMetric<Dir>(gl3, gl);
  fr::GatherMetric<Dir>(gr3, gr);
  fr::GatherVector<Dir>(bl3, bl);
  fr::GatherVector<Dir>(br3, br);
  const int sb = fr::BuildFaceFrameFromCells(gl, gr, al, ar, bl[0], br[0], fb);
  return sa == sb && SameFrame(fa, fb);
}

void CheckU3FaceMetric(Rng &rng, Tally &t) {
  const Regime r = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 10.0, 10.0};
  for (int trial = 0; trial < 2000; ++trial) {
    FaceSample sl, sr;
    RandomFace(rng, r, sl);
    RandomFace(rng, r, sr);
    if (trial % 10 == 0) sr = sl;
    if (trial % 10 == 1) sr.g3d[1] = -sl.g3d[1];
    t.Bit(FaceMetricSame<0>(sl.g3d, sr.g3d, sl.alpha, sr.alpha, sl.beta, sr.beta));
    t.Bit(FaceMetricSame<1>(sl.g3d, sr.g3d, sl.alpha, sr.alpha, sl.beta, sr.beta));
    t.Bit(FaceMetricSame<2>(sl.g3d, sr.g3d, sl.alpha, sr.alpha, sl.beta, sr.beta));
  }
  const Real dmin = std::numeric_limits<Real>::denorm_min();
  const Real big = 0.9*std::numeric_limits<Real>::max();
  for (int trial = 0; trial < 8; ++trial) {
    FaceSample sl, sr;
    RandomFace(rng, r, sl);
    for (int n : {0, 3, 5}) sl.g3d[n] = 1.0;
    sr = sl;
    for (int n : {1, 2, 4}) {
      sl.g3d[n] = (trial % 2 == 0) ? dmin : -0.0;
      sr.g3d[n] = (trial % 2 == 0) ? dmin : 0.0;
    }
    if (trial >= 4) {
      sl.alpha = big;
      sr.alpha = big;
      for (int a = 0; a < 3; ++a) {
        sl.beta[a] = (a == trial % 3) ? big : 0.0;
        sr.beta[a] = sl.beta[a];
      }
    }
    t.Bit(FaceMetricSame<0>(sl.g3d, sr.g3d, sl.alpha, sr.alpha, sl.beta, sr.beta));
    t.Bit(FaceMetricSame<1>(sl.g3d, sr.g3d, sl.alpha, sr.alpha, sl.beta, sr.beta));
    t.Bit(FaceMetricSame<2>(sl.g3d, sr.g3d, sl.alpha, sr.alpha, sl.beta, sr.beta));
  }
}

struct U4Tallies {
  Tally t4{"U4  frame route vs AthenaK LO flux (err/RouteScale)", "max 1e-12, med 1e-14"};
  Tally t4n{"U4  same, plain normwise max|diff|/max|F| (info)", "max 1e-10, med 1e-14"};
  Tally t4b{"U4b complex-step transcription vs AthenaK LO", "<= 1e-13 (RouteScale)"};
  Tally t4c{"U4c sdetg x2: B_loc/2, fluxes x2, u_loc and W kept", "bitwise"};
  Tally tni{"U4neg (i) no shift-EMF: diff == -sqrt(g) beta^t B^n", "<= 1e-12"};
  Tally tnii{"U4neg (ii) leg 1 zeroed: diff == closed form", "<= 1e-12"};
  Tally tnz{"U4neg both closed forms nonzero", "every face"};
  Tally tnf{"U4neg faces where a variant passes U4 (fraction)", "<= 1e-3"};
  int nface = 0, npass_variant = 0;
  U4Tallies() {
    t4.med_tol = 1.0e-14;
    t4n.med_tol = 1.0e-14;
  }
};

template<int Dir>
void CheckU4(const LOFluxFn &lo, const FaceSample &s, U4Tallies &t) {
  Real ak[7];
  LOOut o;
  LOFlux7<Dir>(lo, s, ak, o);
  Real g[6], b[3], u[3], bb[3];
  GatherFace<Dir>(s, g, b, u, bb);
  FaceFrame f;
  const int st = fr::BuildFaceFrame(g, s.alpha, b[0], f);
  f.sdetg = o.sdetg;
  const Real b0 = o.sdetg*bb[0];
  const Real bt[2] = {o.sdetg*bb[1], o.sdetg*bb[2]};
  const Real beta_t[2] = {b[1], b[2]};
  Real fc[7], uloc[8], floc[8], d[7];
  FrameFlux(f, beta_t, s.rho, s.p, o.h, u, b0, bt, fc, uloc, floc);
  const Real scale = RouteScale(f, beta_t, uloc, floc);
  for (int n = 0; n < 7; ++n) d[n] = fc[n] - ak[n];
  t.t4.Add((st == fr::kFrameOK) ? MaxAbs(d, 7)/scale : 1.0, 1.0e-12);
  t.t4n.Add((st == fr::kFrameOK) ? MaxAbs(d, 7)/MaxAbs(ak, 7) : 1.0, 1.0e-10);

  {
    FaceFrame f2 = f;
    f2.sdetg = 2.0*f.sdetg;
    LocalFaceKin k1, k2;
    fr::MakeLocalFaceKin(f, u, b0, bt, k1);
    fr::MakeLocalFaceKin(f2, u, b0, bt, k2);
    const Real hb[3] = {0.5*k1.b[0], 0.5*k1.b[1], 0.5*k1.b[2]};
    bool ok = SameBits(k1.u, k2.u, 3) && SameBits(&k1.w, &k2.w, 1) &&
              SameBits(hb, k2.b, 3);
    Real c1[7], c2[7];
    fr::HydroFluxLocalToCoord(f, uloc, floc, c1);
    fr::HydroFluxLocalToCoord(f2, uloc, floc, c2);
    fr::FieldFluxLocalToCoord(f, beta_t, uloc + 5, floc + 5, c1 + 5);
    fr::FieldFluxLocalToCoord(f2, beta_t, uloc + 5, floc + 5, c2 + 5);
    for (int n = 0; n < 7; ++n) {
      const Real dbl = 2.0*c1[n];
      ok = ok && SameBits(&dbl, &c2[n], 1);
    }
    t.t4c.Bit(st == fr::kFrameOK && ok);
  }

  const Real P[7] = {s.rho, u[0], u[1], u[2], s.p, bb[1], bb[2]};
  Real ut[7], ft[7], du[5], df[7];
  CoordFluxT<Real>(g, s.alpha, b, 0.0, o.h, bb[0], P, ut, ft);
  const Real ucons[5] = {o.cons[0], o.cons[1 + Dir], o.cons[1 + (Dir + 1)%3],
                         o.cons[1 + (Dir + 2)%3], o.cons[4]};
  for (int n = 0; n < 5; ++n) du[n] = ut[n] - ucons[n];
  for (int n = 0; n < 7; ++n) df[n] = o.sdetg*ft[n] - ak[n];
  t.t4b.Add(std::max(MaxAbs(du, 5)/MaxAbs(ucons, 5), MaxAbs(df, 7)/scale), 1.0e-13);

  Real m1[2], m2[2];
  ref::FieldFluxNoShiftEMF(f, uloc + 5, floc + 5, m1);
  ref::FieldFluxLeg1Zeroed(f, beta_t, uloc + 5, floc + 5, m2);
  const Real c0 = g[3]*g[5] - g[4]*g[4];
  const Real ct[2] = {g[2]*g[4] - g[1]*g[5], g[1]*g[4] - g[2]*g[3]};
  Real ei = 0.0, eii = 0.0, vi = 0.0, vii = 0.0, nzi = 0.0, nzii = 0.0;
  for (int q = 0; q < 2; ++q) {
    const Real cfi = -o.sdetg*beta_t[q]*bb[0];
    const Real cfii = o.sdetg*b[0]*bb[0]*ct[q]/c0;
    const Real sc = std::max(scale, std::max(std::fabs(cfi), std::fabs(cfii)));
    ei = std::max(ei, std::fabs((m1[q] - fc[5 + q]) - cfi)/sc);
    eii = std::max(eii, std::fabs((m2[q] - fc[5 + q]) - cfii)/sc);
    nzi = std::max(nzi, std::fabs(cfi));
    nzii = std::max(nzii, std::fabs(cfii));
    vi = std::max(vi, std::fabs(m1[q] - ak[5 + q])/scale);
    vii = std::max(vii, std::fabs(m2[q] - ak[5 + q])/scale);
  }
  t.tni.Add(ei, 1.0e-12);
  t.tnii.Add(eii, 1.0e-12);
  t.tnz.Bit(nzi > 0.0 && nzii > 0.0);
  t.nface += 2;
  t.npass_variant += ((vi <= 1.0e-12) ? 1 : 0) + ((vii <= 1.0e-12) ? 1 : 0);
}

template<int Dir>
void CheckU5(const FaceSample &s, const Real gam, Tally &t5, Tally &t5b, int &nvface) {
  Real g[6], b[3], u[3], bb[3];
  GatherFace<Dir>(s, g, b, u, bb);
  FaceFrame f;
  const int st = fr::BuildFaceFrame(g, s.alpha, b[0], f);
  {
    const Real sent = -1.0e300, s2[2] = {sent, sent};
    const Real x[7] = {s.rho, u[0], u[1], u[2], s.p, bb[1], bb[2]};
    Real y7[7], z7[7], y5[7], z5[7];
    for (int n = 0; n < 7; ++n) {
      y5[n] = sent;
      z5[n] = sent;
    }
    fr::LocalToCoord<7>(f, x, y7);
    fr::CoordToLocal<7>(f, x, z7);
    fr::LocalToCoord<5>(f, x, y5);
    fr::CoordToLocal<5>(f, x, z5);
    t5b.Bit(st == fr::kFrameOK && SameBits(y5, y7, 5) && SameBits(z5, z7, 5) &&
            SameBits(y5 + 5, s2, 2) && SameBits(z5 + 5, s2, 2));
  }
  Real ac[7][7], al[7][7];
  const Real pc[7] = {s.rho, u[0], u[1], u[2], s.p, bb[1], bb[2]};
  const bool okc = JacobianAt(g, s.alpha, b, gam, bb[0], pc, ac);
  const Real b0 = f.sdetg*bb[0], bt[2] = {f.sdetg*bb[1], f.sdetg*bb[2]};
  LocalFaceKin k;
  fr::MakeLocalFaceKin(f, u, b0, bt, k);
  const Real flat[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0}, zero[3] = {0.0, 0.0, 0.0};
  const Real pl[7] = {s.rho, k.u[0], k.u[1], k.u[2], s.p, k.b[1], k.b[2]};
  const bool okl = JacobianAt(flat, 1.0, zero, gam, k.b[0], pl, al);
  Real worst = 0.0, big = 0.0;
  for (int j = 0; j < 7; ++j) {
    Real ej[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, x[7], y[7], z[7];
    ej[j] = 1.0;
    fr::CoordToLocal<7>(f, ej, x);
    for (int i = 0; i < 7; ++i) {
      y[i] = 0.0;
      for (int q = 0; q < 7; ++q) y[i] += al[i][q]*x[q];
    }
    fr::LocalToCoord<7>(f, y, z);
    for (int i = 0; i < 7; ++i) {
      const Real pred = f.an*z[i] - ((i == j) ? f.beta_n : 0.0);
      worst = std::max(worst, std::fabs(pred - ac[i][j]));
      big = std::max(big, std::fabs(ac[i][j]));
    }
  }
  t5.Add((st == fr::kFrameOK && okc && okl) ? worst/big : 1.0, 1.0e-8);
  if (std::fabs(ref::FaceVelocity(f)) > 1.0) ++nvface;
}

void CheckU6(Rng &rng, Tally &tind, Tally &tstat, Tally &tfin, Tally &tval, Tally &ttiny,
             Tally &tzero) {
  const FaceFrame flat = FlatFrame();
  const Real nan = std::numeric_limits<Real>::quiet_NaN();
  const Real inf = std::numeric_limits<Real>::infinity();
  const Real dmin = std::numeric_limits<Real>::denorm_min();
  const Real alphas[8] = {2.0, 0.3, 1.0e-3, 1.0e-6, 1.0e-12, 1.0e-100, 1.0e-300, dmin};
  for (int trial = 0; trial < 300; ++trial) {
    Real g[6];
    RandomMetric(rng, 1.0e2, LogUnif(rng, 1.0e-6, 1.0e2), g);
    const Real bn = Gauss(rng);
    FaceFrame f1;
    fr::BuildFaceFrame(g, 1.0, bn, f1);
    Real p1[kNFrame];
    PackFrame(f1, p1);
    for (const Real alpha : alphas) {
      FaceFrame fa;
      const int st = fr::BuildFaceFrame(g, alpha, bn, fa);
      Real pa[kNFrame];
      PackFrame(fa, pa);
      tind.Bit(st == fr::kFrameOK && SameBits(p1, pa, 9) && SameBits(p1 + 12, pa + 12, 1)
               && fa.alpha == alpha && fa.beta_n == bn && fa.an == alpha*fa.i11);
      tfin.Bit(AllFinite(pa, kNFrame));
    }
  }
  Real g[6];
  RandomMetric(rng, 1.0e2, 1.0, g);
  const Real bad_alpha[8] = {0.0, -0.0, -dmin, -1.0e-300, -1.0, nan, inf, -inf};
  for (const Real alpha : bad_alpha) {
    FaceFrame f;
    const int st = fr::BuildFaceFrame(g, alpha, 0.5, f);
    tstat.Bit(st == fr::kFrameLapse && SameFrame(f, flat));
  }
  const Real bad_beta[3] = {nan, inf, -inf};
  for (const Real bn : bad_beta) {
    FaceFrame f;
    const int st = fr::BuildFaceFrame(g, 0.7, bn, f);
    tstat.Bit(st == fr::kFrameLapse && SameFrame(f, flat));
  }
  {
    const Real gs[6] = {1.0e-300, 0.0, 0.0, 1.0, 0.0, 1.0};
    FaceFrame f;
    const int st = fr::BuildFaceFrame(gs, 1.0e300, 0.0, f);
    tstat.Bit(st == fr::kFrameLapse && SameFrame(f, flat));
  }
  const Real bad_val[3] = {nan, inf, -inf};
  for (int n = 0; n < 6; ++n) {
    for (const Real v : bad_val) {
      Real gb[6];
      for (int q = 0; q < 6; ++q) gb[q] = g[q];
      gb[n] = v;
      FaceFrame f;
      const int st = fr::BuildFaceFrame(gb, 0.7, 0.5, f);
      tstat.Bit(st == fr::kFrameMetric && SameFrame(f, flat));
      const int st2 = fr::BuildFaceFrame(gb, -1.0, 0.5, f);
      tstat.Bit(st2 == fr::kFrameLapse && SameFrame(f, flat));
    }
  }
  const Real indef[9][6] = {
    {1.0, 0.0, 0.0, 1.0, 0.0, -1.0},
    {1.0, 0.0, 0.0, -1.0, 0.0, 1.0},
    {-1.0, 0.0, 0.0, 1.0, 0.0, 1.0},
    {1.0, 2.0, 0.0, 1.0, 0.0, 1.0},
    {1.0, 0.0, 0.0, 1.0, 2.0, 1.0},
    {1.0, 1.0, 0.0, 1.0, 0.0, 1.0},
    {1.0, 0.0, 0.0, 1.0, 1.0, 1.0},
    {1.0, 0.0, 0.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}
  };
  for (const auto &gi : indef) {
    FaceFrame f;
    const int st = fr::BuildFaceFrame(gi, 0.7, 0.5, f);
    tstat.Bit(st == fr::kFrameMetric && SameFrame(f, flat));
  }
  {
    FaceFrame f;
    const Real gn[6] = {nan, nan, nan, nan, nan, nan};
    fr::BuildFaceFrame(gn, nan, nan, f);
    const Real u[3] = {0.3, -0.2, 0.1}, bt[2] = {0.4, -0.5};
    LocalFaceKin k;
    fr::MakeLocalFaceKin(f, u, 0.2, bt, k);
    Real x[7] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0}, y[7];
    fr::LocalToCoord<7>(f, x, y);
    const Real kk[7] = {k.u[0], k.u[1], k.u[2], k.w, k.b[0], k.b[1], k.b[2]};
    tfin.Bit(AllFinite(kk, 7) && AllFinite(y, 7) &&
             std::isfinite(fr::SpeedToCoord(f, 0.5)));
  }
  {
    const Real gok[6] = {1.0, 0.1, 0.0, 1.0, 0.0, 1.0};
    const Real gind[6] = {1.0, 0.0, 0.0, 1.0, 0.0, -1.0};
    FaceFrame f;
    tval.Bit(fr::BuildFaceFrame(gok, 1.0, 0.0, f) == 0);
    tval.Bit(fr::BuildFaceFrame(gok, -1.0, 0.0, f) == 1);
    tval.Bit(fr::BuildFaceFrame(gind, 1.0, 0.0, f) == 2);
  }
  {
    struct Tiny {
      Real a, b, c;
      int expect;
    };
    const Tiny cases[12] = {
      {1.0e-150, 1.0e-150, 1.0e-150, fr::kFrameOK},
      {1.0e-200, 1.0e-200, 1.0e-200, fr::kFrameOK},
      {1.0e-204, 1.0e-204, 1.0e-204, fr::kFrameOK},
      {4.0e-206, 4.0e-206, 4.0e-206, -1},
      {1.0e-206, 1.0e-206, 1.0e-206, fr::kFrameMetric},
      {1.0e-208, 1.0e-208, 1.0e-208, fr::kFrameMetric},
      {1.0e-220, 1.0e-220, 1.0e-220, fr::kFrameMetric},
      {1.0e-250, 1.0e-250, 1.0e-250, fr::kFrameMetric},
      {1.0e-300, 1.0e-300, 1.0e-300, fr::kFrameMetric},
      {1.0e-300, 1.0e-300, 1.0e-100, fr::kFrameMetric},
      {dmin, dmin, 1.0, fr::kFrameMetric},
      {dmin, 1.0, 1.0, fr::kFrameOK}
    };
    for (const Tiny &c : cases) {
      const Real gt[6] = {c.a, 0.0, 0.0, c.b, 0.0, c.c};
      FaceFrame f;
      const int st = fr::BuildFaceFrame(gt, 0.7, 0.5, f);
      Real pf[kNFrame];
      PackFrame(f, pf);
      const Real u[3] = {0.3, -0.2, 0.1}, bt[2] = {c.a, -c.a};
      LocalFaceKin k;
      fr::MakeLocalFaceKin(f, u, 0.0, bt, k);
      const Real kk[7] = {k.u[0], k.u[1], k.u[2], k.w, k.b[0], k.b[1], k.b[2]};
      bool ok = (c.expect < 0 || st == c.expect) && AllFinite(pf, kNFrame) &&
                std::isfinite(1.0/f.sdetg) && AllFinite(kk, 7) && k.b[0] == 0.0;
      if (st != fr::kFrameOK) ok = ok && st == fr::kFrameMetric && SameFrame(f, flat);
      ttiny.Bit(ok);
    }
  }
  {
    const Real tiny_alphas[3] = {1.0e-100, 1.0e-300, dmin};
    for (int trial = 0; trial < 300; ++trial) {
      Real gg[6];
      RandomMetric(rng, 1.0e2, LogUnif(rng, 1.0e-2, 1.0e2), gg);
      const Real bn = Gauss(rng), beta_t[2] = {Gauss(rng), Gauss(rng)};
      Real ul[5], fl[5], bl[3], fb[3];
      for (int n = 0; n < 5; ++n) {
        ul[n] = Gauss(rng);
        fl[n] = Gauss(rng);
      }
      for (int a = 0; a < 3; ++a) {
        bl[a] = Gauss(rng);
        fb[a] = (a == 0) ? 0.0 : Gauss(rng);
      }
      FaceFrame f0;
      fr::BuildFaceFrame(gg, 1.0, bn, f0);
      f0.an = 0.0;
      Real c0[7];
      fr::HydroFluxLocalToCoord(f0, ul, fl, c0);
      fr::FieldFluxLocalToCoord(f0, beta_t, bl, fb, c0 + 5);
      const Real m0 = MaxAbs(c0, 7);
      for (const Real alpha : tiny_alphas) {
        FaceFrame f;
        const int st = fr::BuildFaceFrame(gg, alpha, bn, f);
        Real c[7], d[7];
        fr::HydroFluxLocalToCoord(f, ul, fl, c);
        fr::FieldFluxLocalToCoord(f, beta_t, bl, fb, c + 5);
        for (int n = 0; n < 7; ++n) d[n] = c[n] - c0[n];
        const bool ok = st == fr::kFrameOK && AllFinite(c, 7);
        tzero.Add(ok ? MaxAbs(d, 7)/m0 : 1.0, 1.0e-12);
      }
    }
  }
}

template<int Dir>
void CheckU7(const LOFluxFn &lo, Rng &rng, Tally &tok, Tally &tfail, Tally &tord) {
  const Regime r = {1.0e2, 0.3, 3.0, 1.0e-2, 2.0, 3.0, 5.0, 10.0};
  FaceSample s0, s1;
  RandomFace(rng, r, s0);
  RandomFace(rng, r, s1);
  Real g1[6];
  RandomMetric(rng, 10.0, 0.5, g1);
  const Real arate = Unif(rng, -0.5, 0.5);
  auto at = [&](const Real t, FaceSample &s) {
    s = s0;
    for (int n = 0; n < 6; ++n) s.g3d[n] = s0.g3d[n] + t*g1[n];
    s.alpha = s0.alpha*(1.0 + arate*t);
    for (int a = 0; a < 3; ++a) s.beta[a] = s0.beta[a] + t*s1.beta[a]/s1.alpha;
  };
  const Real t = 0.5;
  FaceSample st;
  at(t, st);
  Real ak[7];
  LOOut o;
  LOFlux7<Dir>(lo, st, ak, o);
  Real u[3], bb[3], bc[3];
  fr::GatherVector<Dir>(st.u, u);
  fr::GatherVector<Dir>(st.B, bb);
  fr::GatherVector<Dir>(st.beta, bc);
  const Real b0 = o.sdetg*bb[0], bt[2] = {o.sdetg*bb[1], o.sdetg*bb[2]};
  const Real beta_t[2] = {bc[1], bc[2]};
  const Real dts[6] = {0.0, 1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5};
  Real err[6], scale = 1.0;
  for (int q = 0; q < 6; ++q) {
    FaceSample ss;
    at(t - dts[q], ss);
    Real g[6], b[3];
    fr::GatherMetric<Dir>(ss.g3d, g);
    fr::GatherVector<Dir>(ss.beta, b);
    FaceFrame f;
    fr::BuildFaceFrame(g, ss.alpha, b[0], f);
    if (q == 0) f.sdetg = o.sdetg;
    Real fc[7], d[7], uloc[8], floc[8];
    FrameFlux(f, beta_t, st.rho, st.p, o.h, u, b0, bt, fc, uloc, floc);
    if (q == 0) scale = RouteScale(f, beta_t, uloc, floc);
    for (int n = 0; n < 7; ++n) d[n] = fc[n] - ak[n];
    err[q] = MaxAbs(d, 7)/scale;
  }
  tok.Add(err[0], 1.0e-12);
  for (int q = 1; q < 6; ++q) tfail.Bit(err[q] > 1.0e-12);
  for (int q = 4; q < 6; ++q) {
    tord.Add(std::fabs(std::log10(err[q - 1]/err[q]) - 1.0), 0.1);
  }
}

constexpr int kU8In = 29, kU8Out = 80, kU8Exact = 50;

KOKKOS_INLINE_FUNCTION
void U8Compute(const Real in[kU8In], Real out[kU8Out]) {
  FaceFrame f;
  out[0] = static_cast<Real>(fr::BuildFaceFrame(in, in[6], in[7], f));
  PackFrame(f, out + 1);
  const Real *x = in + 19;
  fr::LocalToCoord<7>(f, x, out + 14);
  fr::CoordToLocal<7>(f, x, out + 21);
  fr::LocalToCoord<5>(f, x, out + 28);
  fr::CoordToLocal<5>(f, x, out + 33);
  fr::VecToCoord(f, x, out + 38);
  fr::CovToLocal(f, x + 3, out + 41);
  fr::CovToCoord(f, x + 3, out + 44);
  for (int q = 0; q < 3; ++q) out[47 + q] = fr::SpeedToCoord(f, in[26 + q]);
  LocalFaceKin k;
  fr::MakeLocalFaceKin(f, in + 10, in[13], in + 14, k);
  for (int a = 0; a < 3; ++a) {
    out[50 + a] = k.u[a];
    out[54 + a] = k.b[a];
  }
  out[53] = k.w;
  ref::SRStateFlux(in[16], in[17], in[18], k.u, k.b, out + 57, out + 65);
  fr::HydroFluxLocalToCoord(f, out + 57, out + 65, out + 73);
  fr::FieldFluxLocalToCoord(f, in + 8, out + 62, out + 70, out + 78);
}

void MakeU8Input(Rng &rng, const int group, Real in[kU8In]) {
  const Regime r1 = {1.0e2, 0.3, 3.0, 1.0e-6, 2.0, 3.0, 10.0, 10.0};
  const Regime r4 = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 10.0, 10.0};
  FaceSample s;
  RandomFace(rng, (group == 0) ? r1 : r4, s);
  Real g[6], b[3], u[3], bb[3];
  GatherFace<0>(s, g, b, u, bb);
  if (group == 2) {
    const Real gf[6] = {1.0, 0.0, 0.0, 1.0, 0.0, 1.0};
    for (int n = 0; n < 6; ++n) g[n] = gf[n];
    s.alpha = 1.0;
    b[0] = 0.0;
  } else if (group == 3) {
    const int w = static_cast<int>(Unif(rng, 0.0, 4.0));
    if (w == 0) s.alpha = -s.alpha;
    if (w == 1) g[3] = -g[3];
    if (w == 2) g[1] = std::numeric_limits<Real>::quiet_NaN();
    if (w == 3) b[0] = std::numeric_limits<Real>::infinity();
  }
  for (int n = 0; n < 6; ++n) in[n] = g[n];
  in[6] = s.alpha;
  in[7] = b[0];
  in[8] = b[1];
  in[9] = b[2];
  for (int a = 0; a < 3; ++a) in[10 + a] = u[a];
  const Real sdet = std::sqrt(std::fabs(DetSym(s.g3d)));
  in[13] = sdet*bb[0];
  in[14] = sdet*bb[1];
  in[15] = sdet*bb[2];
  in[16] = s.rho;
  in[17] = s.p;
  in[18] = 1.0 + 4.0*s.p/s.rho;
  for (int n = 0; n < 7; ++n) in[19 + n] = Gauss(rng);
  for (int q = 0; q < 3; ++q) in[26 + q] = Unif(rng, -1.0, 1.0);
  if (group <= 1 && Unif(rng, 0.0, 1.0) < 0.25) {
    in[13] = (Unif(rng, 0.0, 1.0) < 0.5) ? 0.0 : -0.0;
  }
}

void CheckU8Outputs(const int group, const Real *in, const Real *out, Tally &t) {
  bool ok = AllFinite(out, kU8Out) && ((group < 3) ? (out[0] == 0.0) : (out[0] != 0.0));
  if (in[13] == 0.0) {
    ok = ok && out[54] == 0.0 && std::signbit(out[54]) == std::signbit(in[13]);
  }
  t.Bit(ok);
}

void CompareU8(const int group, const Real *in, const Real *h, const Real *d,
               Tally &tbit, Tally &trel) {
  if (group >= 2) tbit.Bit(SameBits(h, d, kU8Exact) && SameBits(h + 54, d + 54, 1));
  const int blocks[7][2] = {
    {0, 1}, {1, 14}, {14, 38}, {38, 47}, {47, 50}, {50, 57}, {57, 73}
  };
  Real worst = 0.0;
  for (const auto &bl : blocks) {
    const Real m = MaxAbs(h + bl[0], bl[1] - bl[0]);
    for (int n = bl[0]; n < bl[1]; ++n) {
      const Real e = std::fabs(d[n] - h[n]);
      worst = std::max(worst, (m > 0.0) ? e/m : e);
    }
  }
  const FaceFrame f = {h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9], h[10],
                       h[11], h[12], h[13]};
  const Real m = RouteScale(f, in + 8, h + 57, h + 65);
  for (int n = 73; n < 80; ++n) {
    const Real e = std::fabs(d[n] - h[n]);
    worst = std::max(worst, (m > 0.0) ? e/m : e);
  }
  trel.Add(worst, 1.0e-13);
}

struct HostTallies {
  Tally u1s{"U1  S^T S = gamma (err/cond)", "<= 1e-14"};
  Tally u1d{"U1  S lower-triangular, positive diagonal, 1/s, an", "exact"};
  Tally u1e{"U1  E^T g E = eta via ref::Tetrad4 (err/cond)", "<= 1e-14"};
  Tally u1c{"U1  duality c e = e c = I (err/cond)", "<= 1e-14"};
  Tally u1k{"U1  sdetg, |Sv|^2, W, |B_loc|^2, (S^-T w).(Sv) (err/cond)", "<= 1e-14"};
  Tally u1v{"U1  SpeedToCoord = dx^n/dt of e_(0) + lam e_(1), light cone", "<= 1e-14"};
  Tally u2ae{"U2  tetrad vs Athena++ CalculateTransformation", "<= 1e-13"};
  Tally u2ac{"U2  co-tetrad vs Athena++ CalculateTransformation", "<= 1e-13"};
  Tally u2ke{"U2  tetrad vs upstream ComputeOrthonormalTetrad", "<= 1e-13"};
  Tally u2kc{"U2  co-tetrad vs upstream (time row eta-flipped)", "<= 1e-13"};
  Tally u3f{"U3  flat metric: S = I, P = I, SpeedToCoord = id", "bitwise"};
  Tally u3z{"U3  b0 = +-0 -> B^(1) == the same signed zero", "exact"};
  Tally u3s{"U3  sign(B^(1)) = sign(b0), |b0| in [1e-300,1e300]", "exact"};
  Tally u3r5{"U3  x1/x2/x3 rotation, 5 fields (B = 0)", "bitwise"};
  Tally u3r7{"U3  x1/x2/x3 rotation, 7 fields + EMF containers", "bitwise"};
  Tally u3m{"U3f BuildFaceFrameFromCells == LO face-metric frame", "bitwise"};
  U4Tallies u4;
  Tally u5{"U5  A_c = an P A_loc P^-1 - beta^n I (complex step)", "max 1e-8, med 1e-13"};
  Tally u5v{"U5  sample includes faces with |v_face| > 1", "> 0 faces"};
  Tally u5b{"U5b NF=5 maps == first 5 of NF=7, entries 5, 6 untouched", "bitwise"};
  Tally u6i{"U6  S independent of the lapse, an = alpha/s11", "bitwise"};
  Tally u6s{"U6  statuses (lapse, shift, metric, precedence)", "exact"};
  Tally u6f{"U6  no NaN/inf leaves the frame", "exact"};
  Tally u6v{"U6  status values: frame 0, lapse 1, metric 2", "exact"};
  Tally u6t{"U6  tiny sqrt(gamma): rejected, or finite and b0=0->B^(1)=0", "exact"};
  Tally u6z{"U6  back-transforms at lapse 1e-100..denorm_min == lapse->0", "<= 1e-12"};
  Tally u7ok{"U7  correct frame, time-dependent metric", "<= 1e-12"};
  Tally u7f{"U7  stale frame g(t-dt) fails U4, dt = 1e-1..1e-5", "err > 1e-12"};
  Tally u7o{"U7  stale-frame error order in dt, |p - 1|", "<= 0.1"};
  HostTallies() {
    u5.med_tol = 1.0e-13;
  }
};

void RunHostChecks(const LOFluxFn &lo, const Real gam, const int nsamples,
                   const std::uint64_t seed, HostTallies &t) {
  {
    Rng rng(seed + 1);
    const Regime cls[3] = {
      {1.0e2, 1.0, 1.0, 1.0e-6, 2.0, 3.0, 10.0, 10.0},
      {1.0e4, 1.0, 1.0, 1.0e-6, 2.0, 3.0, 10.0, 10.0},
      {1.0e2, 1.0e-6, 1.0e-6, 1.0e-6, 2.0, 3.0, 10.0, 10.0}
    };
    for (int i = 0; i < nsamples; ++i) {
      FaceSample s;
      RandomFace(rng, cls[i % 3], s);
      CheckU1<0>(s, t.u1s, t.u1d, t.u1e, t.u1c, t.u1k, t.u1v);
      CheckU1<1>(s, t.u1s, t.u1d, t.u1e, t.u1c, t.u1k, t.u1v);
      CheckU1<2>(s, t.u1s, t.u1d, t.u1e, t.u1c, t.u1k, t.u1v);
    }
  }
  {
    Rng rng(seed + 2);
    const Regime r = {1.0e2, 1.0, 1.0, 1.0e-6, 2.0, 3.0, 10.0, 10.0};
    for (int i = 0; i < nsamples; ++i) {
      FaceSample s;
      RandomFace(rng, r, s);
      CheckU2<0>(s, t.u2ae, t.u2ac, t.u2ke, t.u2kc);
      CheckU2<1>(s, t.u2ae, t.u2ac, t.u2ke, t.u2kc);
      CheckU2<2>(s, t.u2ae, t.u2ac, t.u2ke, t.u2kc);
    }
  }
  {
    Rng rng(seed + 3);
    CheckU3Flat(rng, t.u3f);
    CheckU3Bn(rng, t.u3z, t.u3s);
    CheckU3Rotation(rng, t.u3r5, t.u3r7);
    CheckU3FaceMetric(rng, t.u3m);
  }
  {
    Rng rng(seed + 4);
    const Regime r = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 10.0, 10.0};
    for (int i = 0; i < nsamples; ++i) {
      FaceSample s;
      RandomFace(rng, r, s);
      CheckU4<0>(lo, s, t.u4);
      CheckU4<1>(lo, s, t.u4);
      CheckU4<2>(lo, s, t.u4);
    }
    t.u4.tnf.Add(static_cast<Real>(t.u4.npass_variant)/std::max(1, t.u4.nface), 1.0e-3);
  }
  {
    Rng rng(seed + 5);
    const Regime r = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 5.0, 10.0};
    int nvface = 0;
    for (int i = 0; i < nsamples; ++i) {
      FaceSample s;
      RandomFace(rng, r, s);
      CheckU5<0>(s, gam, t.u5, t.u5b, nvface);
      CheckU5<1>(s, gam, t.u5, t.u5b, nvface);
      CheckU5<2>(s, gam, t.u5, t.u5b, nvface);
    }
    t.u5v.Add((nvface > 0) ? 0.0 : 1.0, 0.0);
    t.u5v.worst = static_cast<Real>(nvface);
  }
  {
    Rng rng(seed + 6);
    CheckU6(rng, t.u6i, t.u6s, t.u6f, t.u6v, t.u6t, t.u6z);
  }
  {
    Rng rng(seed + 7);
    for (int i = 0; i < std::max(1, nsamples/20); ++i) {
      CheckU7<0>(lo, rng, t.u7ok, t.u7f, t.u7o);
      CheckU7<1>(lo, rng, t.u7ok, t.u7f, t.u7o);
      CheckU7<2>(lo, rng, t.u7ok, t.u7f, t.u7o);
    }
  }
}

std::vector<const Tally*> AllHost(const HostTallies &t) {
  return {&t.u1s, &t.u1d, &t.u1e, &t.u1c, &t.u1k, &t.u1v, &t.u2ae, &t.u2ac, &t.u2ke,
          &t.u2kc, &t.u3f, &t.u3z, &t.u3s, &t.u3r5, &t.u3r7, &t.u3m, &t.u4.t4, &t.u4.t4n,
          &t.u4.t4b, &t.u4.t4c, &t.u4.tni, &t.u4.tnii, &t.u4.tnz, &t.u4.tnf, &t.u5,
          &t.u5v, &t.u5b, &t.u6i, &t.u6s, &t.u6f, &t.u6v, &t.u6t, &t.u6z, &t.u7ok, &t.u7f,
          &t.u7o};
}

int CountFailures(const std::vector<const Tally*> &all) {
  int nfail = 0;
  for (const Tally *x : all) nfail += x->Failures();
  return nfail;
}

int PrintTallies(const std::vector<const Tally*> &all) {
  std::printf("  %-58s %7s  %9s  %9s  %-24s %6s\n", "check", "cases", "max", "median",
              "threshold", "fails");
  int nfail = 0;
  for (const Tally *x : all) {
    x->Print();
    nfail += x->Failures();
  }
  return nfail;
}

} // namespace

namespace {

static_assert(NSPMETRIC == 6 && S11 == fr::SymIndex(0, 0) && S12 == fr::SymIndex(0, 1) &&
              S13 == fr::SymIndex(0, 2) && S22 == fr::SymIndex(1, 1) &&
              S23 == fr::SymIndex(1, 2) && S33 == fr::SymIndex(2, 2),
              "SymIndex layout != Primitive::S11..S33");
static_assert(ref::kS11 == S11 && ref::kS12 == S12 && ref::kS13 == S13 &&
              ref::kS22 == S22 && ref::kS23 == S23 && ref::kS33 == S33,
              "frame_ref slot names != Primitive::S11..S33");
static_assert(sizeof(Real) == 8, "the dyn-GR frame unit test needs double precision");

template<int Dir, class EOSPolicy, class ErrorPolicy>
void LOSingleState(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &eos,
                   const int nmhd, const Real g3d_in[6], const Real beta_in[3],
                   const Real alpha, const Real rho, const Real p, const Real u[3],
                   const Real bb[3], LOOut &o) {
  Real g3d[NSPMETRIC], beta_u[3];
  for (int n = 0; n < NSPMETRIC; ++n) g3d[n] = g3d_in[n];
  for (int a = 0; a < 3; ++a) beta_u[a] = beta_in[a];
  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  Real prim[NPRIM] = {0.0}, bu[NPRIM] = {0.0};
  Real y[MAX_SPECIES] = {0.0};
  prim[PRH] = rho/mb;
  prim[PVX] = u[0];
  prim[PVY] = u[1];
  prim[PVZ] = u[2];
  prim[PPR] = p;
  prim[PTM] = eos.ps.GetEOS().GetTemperatureFromP(prim[PRH], p, y);
  for (int a = 0; a < 3; ++a) bu[a] = bb[a];
  Real prim_r[NPRIM], bu_r[NPRIM];
  for (int q = 0; q < NPRIM; ++q) {
    prim_r[q] = prim[q];
    bu_r[q] = bu[q];
  }
  Real cons_l[NCONS], cons_r[NCONS], fl[NCONS], fr_[NCONS], bfl[NMAG], bfr[NMAG];
  Real bsql, bsqr;
  dyngr::SingleStateFlux<IVX + Dir>(eos, prim, prim_r, bu, bu_r, nmhd, 0, g3d, beta_u,
                                    alpha, cons_l, cons_r, fl, fr_, bfl, bfr, bsql, bsqr);
  o.sdetg = std::sqrt(Primitive::GetDeterminant(g3d));
  o.h = eos.ps.GetEOS().GetEnthalpy(prim[PRH], prim[PTM], y);
  for (int n = 0; n < 5; ++n) {
    o.cons[n] = cons_l[n];
    o.flux[n] = fl[n];
  }
  for (int a = 0; a < 3; ++a) o.bflux[a] = bfl[a];
}

} // namespace

namespace dyngr_frame_test {

namespace fr = dyngr::frame;
constexpr int kNAdmOut = 2 + 2*kNFrame;

template<int Dir>
KOKKOS_INLINE_FUNCTION
void AdmFaceFrames(const adm::ADM::ADM_vars &adm, const int m, const int k, const int j,
                   const int i, Real out[kNAdmOut]) {
  Real g3d[NSPMETRIC], beta_u[3], alpha;
  if constexpr (Dir == 0) {
    adm::Face1Metric(m, k, j, i, adm.g_dd, adm.beta_u, adm.alpha, g3d, beta_u, alpha);
  } else if constexpr (Dir == 1) {
    adm::Face2Metric(m, k, j, i, adm.g_dd, adm.beta_u, adm.alpha, g3d, beta_u, alpha);
  } else {
    adm::Face3Metric(m, k, j, i, adm.g_dd, adm.beta_u, adm.alpha, g3d, beta_u, alpha);
  }
  Real g[6], b[3];
  fr::GatherMetric<Dir>(g3d, g);
  fr::GatherVector<Dir>(beta_u, b);
  fr::FaceFrame fa, fb;
  out[0] = static_cast<Real>(fr::BuildFaceFrame(g, alpha, b[0], fa));
  constexpr int di = (Dir == 0) ? 1 : 0;
  constexpr int dj = (Dir == 1) ? 1 : 0;
  constexpr int dk = (Dir == 2) ? 1 : 0;
  Real gl3[6], gr3[6], gl[6], gr[6];
  for (int p = 0; p < 3; ++p) {
    for (int q = p; q < 3; ++q) {
      gl3[fr::SymIndex(p, q)] = adm.g_dd(m, p, q, k - dk, j - dj, i - di);
      gr3[fr::SymIndex(p, q)] = adm.g_dd(m, p, q, k, j, i);
    }
  }
  fr::GatherMetric<Dir>(gl3, gl);
  fr::GatherMetric<Dir>(gr3, gr);
  out[1] = static_cast<Real>(fr::BuildFaceFrameFromCells(gl, gr,
               adm.alpha(m, k - dk, j - dj, i - di), adm.alpha(m, k, j, i),
               adm.beta_u(m, Dir, k - dk, j - dj, i - di), adm.beta_u(m, Dir, k, j, i),
               fb));
  PackFrame(fa, out + 2);
  PackFrame(fb, out + 2 + kNFrame);
}

template<int Dir>
int RunU3Adm(MeshBlockPack *pmbp, std::vector<Real> &res) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int nmb = pmbp->nmb_thispack;
  const int il = indcs.is, iu = indcs.ie + ((Dir == 0) ? 1 : 0);
  const int jl = indcs.js, ju = indcs.je + ((Dir == 1) ? 1 : 0);
  const int kl = indcs.ks, ku = indcs.ke + ((Dir == 2) ? 1 : 0);
  const int ni = iu - il + 1, nj = ju - jl + 1, nk = ku - kl + 1;
  const int nface = nmb*nk*nj*ni;
  DvceArray2D<Real> dres("dyngr_frame_u3adm", nface, kNAdmOut);
  auto adm = pmbp->padm->adm;
  par_for("dyngr_frame_u3adm", DevExeSpace(), 0, nface - 1,
  KOKKOS_LAMBDA(const int idx) {
    const int m = idx/(nk*nj*ni);
    const int rem = idx - m*(nk*nj*ni);
    const int k = kl + rem/(nj*ni);
    const int j = jl + (rem%(nj*ni))/ni;
    const int i = il + rem%ni;
    Real out[kNAdmOut];
    AdmFaceFrames<Dir>(adm, m, k, j, i, out);
    for (int n = 0; n < kNAdmOut; ++n) dres(idx, n) = out[n];
  });
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dres);
  res.assign(static_cast<std::size_t>(nface)*kNAdmOut, 0.0);
  for (int f = 0; f < nface; ++f) {
    for (int n = 0; n < kNAdmOut; ++n) res[f*kNAdmOut + n] = h(f, n);
  }
  return nface;
}

void RunU8Device(const int n, const std::vector<Real> &in, std::vector<Real> &out) {
  DvceArray2D<Real> din("dyngr_frame_u8_in", n, kU8In);
  DvceArray2D<Real> dout("dyngr_frame_u8_out", n, kU8Out);
  auto hin = Kokkos::create_mirror_view(din);
  for (int s = 0; s < n; ++s) {
    for (int q = 0; q < kU8In; ++q) hin(s, q) = in[s*kU8In + q];
  }
  Kokkos::deep_copy(din, hin);
  par_for("dyngr_frame_u8", DevExeSpace(), 0, n - 1,
  KOKKOS_LAMBDA(const int s) {
    Real xin[kU8In], xout[kU8Out];
    for (int q = 0; q < kU8In; ++q) xin[q] = din(s, q);
    U8Compute(xin, xout);
    for (int q = 0; q < kU8Out; ++q) dout(s, q) = xout[q];
  });
  auto hout = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), dout);
  out.assign(static_cast<std::size_t>(n)*kU8Out, 0.0);
  for (int s = 0; s < n; ++s) {
    for (int q = 0; q < kU8Out; ++q) out[s*kU8Out + q] = hout(s, q);
  }
}

} // namespace dyngr_frame_test

void ProblemGenerator::DynGRFrame(ParameterInput *pin, const bool restart) {
  if (restart) return;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pdyngr == nullptr || pmbp->padm == nullptr || pmbp->pz4c != nullptr ||
      pin->GetString("mhd", "dyn_eos").compare("ideal") != 0 ||
      pin->GetString("mhd", "dyn_error").compare("reset_floor") != 0 ||
      pmy_mesh_->mb_indcs.nx3 < 2) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "the dyn-GR frame unit test needs dyn_grmhd with mhd/dyn_eos = ideal "
              << "and mhd/dyn_error = reset_floor, <adm> without <z4c>, and a 3D mesh"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &eos = static_cast<dyngr::DynGRMHDPS<Primitive::IdealGas, Primitive::ResetFloor>*>(
                  pmbp->pdyngr)->eos;
  const int nmhd = pmbp->pmhd->nmhd;
  const Real gam = pin->GetReal("mhd", "gamma");
  const int nsamples = pin->GetOrAddInteger("problem", "nsamples", 2000);
  const int seed = pin->GetOrAddInteger("problem", "seed", 20260924);

  const LOFluxFn lo = [&eos, nmhd](int dir, const Real g3d[6], const Real beta[3],
                                   Real alpha, Real rho, Real p, const Real u[3],
                                   const Real bb[3], LOOut &o) {
    if (dir == 0) {
      LOSingleState<0>(eos, nmhd, g3d, beta, alpha, rho, p, u, bb, o);
    } else if (dir == 1) {
      LOSingleState<1>(eos, nmhd, g3d, beta, alpha, rho, p, u, bb, o);
    } else {
      LOSingleState<2>(eos, nmhd, g3d, beta, alpha, rho, p, u, bb, o);
    }
  };
  HostTallies t;
  RunHostChecks(lo, gam, nsamples, static_cast<std::uint64_t>(seed), t);

  Tally u3a("U3adm BuildFaceFrameFromCells == adm::Face{d}Metric", "bitwise");
  {
    auto &indcs = pmy_mesh_->mb_indcs;
    auto hadm = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                    pmbp->padm->u_adm);
    Rng rng(static_cast<std::uint64_t>(seed) + 9);
    const Regime r = {1.0e2, 0.3, 3.0, 1.0e-3, 2.0, 3.0, 10.0, 10.0};
    const int nc1 = indcs.nx1 + 2*indcs.ng, nc2 = indcs.nx2 + 2*indcs.ng;
    const int nc3 = indcs.nx3 + 2*indcs.ng;
    for (int m = 0; m < pmbp->nmb_thispack; ++m) {
      for (int k = 0; k < nc3; ++k) {
        for (int j = 0; j < nc2; ++j) {
          for (int i = 0; i < nc1; ++i) {
            FaceSample s;
            RandomFace(rng, r, s);
            for (int n = 0; n < 6; ++n) {
              hadm(m, adm::ADM::I_ADM_GXX + n, k, j, i) = s.g3d[n];
            }
            hadm(m, adm::ADM::I_ADM_ALPHA, k, j, i) = s.alpha;
            for (int a = 0; a < 3; ++a) {
              hadm(m, adm::ADM::I_ADM_BETAX + a, k, j, i) = s.beta[a];
            }
          }
        }
      }
    }
    Kokkos::deep_copy(pmbp->padm->u_adm, hadm);
    std::vector<Real> res;
    for (int dir = 0; dir < 3; ++dir) {
      const int nface = (dir == 0) ? dyngr_frame_test::RunU3Adm<0>(pmbp, res) :
                        ((dir == 1) ? dyngr_frame_test::RunU3Adm<1>(pmbp, res) :
                                      dyngr_frame_test::RunU3Adm<2>(pmbp, res));
      for (int f = 0; f < nface; ++f) {
        const Real *a = res.data() + f*dyngr_frame_test::kNAdmOut;
        u3a.Bit(a[0] == 0.0 && SameBits(a, a + 1, 1) &&
                SameBits(a + 2, a + 2 + kNFrame, kNFrame));
      }
    }
  }
  Tally u8d("U8  device outputs finite, statuses, B^(1) of b0 = +-0", "exact");
  Tally u8b("U8  device == host, flat and rejected faces (exact block)", "bitwise");
  Tally u8r("U8  device vs host, all outputs", "<= 1e-13");
  {
    const int n = 4*std::max(1, nsamples/4);
    std::vector<Real> hin(static_cast<std::size_t>(n)*kU8In), dev;
    Rng rng(static_cast<std::uint64_t>(seed) + 8);
    for (int s = 0; s < n; ++s) MakeU8Input(rng, s % 4, hin.data() + s*kU8In);
    dyngr_frame_test::RunU8Device(n, hin, dev);
    for (int s = 0; s < n; ++s) {
      const Real *in = hin.data() + s*kU8In, *d = dev.data() + s*kU8Out;
      Real h[kU8Out];
      U8Compute(in, h);
      CheckU8Outputs(s % 4, in, d, u8d);
      CompareU8(s % 4, in, h, d, u8b, u8r);
    }
  }

  std::vector<const Tally*> all = AllHost(t);
  all.push_back(&u3a);
  all.push_back(&u8d);
  all.push_back(&u8b);
  all.push_back(&u8r);
  const int nfail = CountFailures(all);
  if (global_variable::my_rank == 0 || nfail != 0) {
    std::printf("\nDYNGR FRAME UNIT TEST: %d samples per check, seed %d, gamma %.6g, "
                "rank %d of %d\n", nsamples, seed, gam, global_variable::my_rank,
                global_variable::nranks);
    PrintTallies(all);
  }
  int nfail_all = nfail;
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &nfail_all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (nfail_all != 0) {
    if (global_variable::my_rank == 0 || nfail != 0) {
      std::printf("DYNGR FRAME UNIT TEST: FAILED (%d failures on rank %d, %d on all "
                  "ranks)\n", nfail, global_variable::my_rank, nfail_all);
    }
    std::exit(EXIT_FAILURE);
  }
  if (global_variable::my_rank == 0) {
    std::printf("DYNGR FRAME UNIT TEST: ALL CHECKS PASSED\n\n");
  }

  pmbp->padm->SetADMVariables(pmbp);
}

#endif  // SINGLE_PRECISION_ENABLED
