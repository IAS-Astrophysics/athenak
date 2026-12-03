//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/rsolvers/flux_dyn_grmhd.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/efl/efl_kernels.hpp"
#include "dyn_grmhd/efl/efl_eigen_grhd.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/reset_floor.hpp"
#include "pgen/pgen.hpp"

namespace {

using cplx = std::complex<double>;
constexpr double kEps = std::numeric_limits<double>::epsilon();

struct Tally {
  std::string name;
  int n = 0, nfail = 0, nnan = 0;
  double worst = 0.0;
  explicit Tally(const std::string &s) : name(s) {}
  void Add(double err, double tol) {
    ++n;
    const double r = err/tol;
    if (!(err <= tol)) ++nfail;
    if (std::isnan(r)) {
      ++nnan;
    } else if (r > worst) {
      worst = r;
    }
  }
  void Bit(bool ok) {
    ++n;
    if (!ok) {
      ++nfail;
      worst = 1.0e300;
    }
  }
  void Print() const {
    std::printf("  %-66s %8d   %10.3e   %6d  %s%s\n", name.c_str(), n, worst, nfail,
                (nfail == 0 && n > 0) ? "PASS" : "FAIL",
                (nnan > 0) ? "  (NaN seen)" : "");
  }
};

struct EOSModel {
  int kind = 0;
  double G = 5.0/3.0;
  double K = 100.0, Gc = 2.0, Gth = 1.75;
};

template<class T>
T Pressure(const EOSModel &e, const T &rho, const T &eps) {
  if (e.kind == 0) return (e.G - 1.0)*rho*eps;
  const T ec = e.K*std::pow(rho, e.Gc - 1.0)/(e.Gc - 1.0);
  return e.K*std::pow(rho, e.Gc) + (e.Gth - 1.0)*rho*(eps - ec);
}

void Thermo(const EOSModel &e, double rho, double eps, double &h, double &cs2,
            double &kt) {
  const double p = Pressure(e, rho, eps);
  h = 1.0 + eps + p/rho;
  double chi;
  if (e.kind == 0) {
    kt = e.G - 1.0;
    chi = (e.G - 1.0)*eps;
  } else {
    kt = e.Gth - 1.0;
    const double ec = e.K*std::pow(rho, e.Gc - 1.0)/(e.Gc - 1.0);
    chi = e.K*e.Gc*std::pow(rho, e.Gc - 1.0) + (e.Gth - 1.0)*(eps - ec)
          - (e.Gth - 1.0)*e.K*std::pow(rho, e.Gc - 1.0);
  }
  cs2 = (chi + p*kt/rho)/h;
}

template<class T>
void ConsFlux(const EOSModel &e, const double g[3][3], double alpha, const double beta[3],
              int dir, const T P[5], T U[5], T F[5]) {
  const T rho = P[0], eps = P[4];
  const T v[3] = {P[1], P[2], P[3]};
  T vl[3];
  for (int a = 0; a < 3; ++a) vl[a] = g[a][0]*v[0] + g[a][1]*v[1] + g[a][2]*v[2];
  const T v2 = v[0]*vl[0] + v[1]*vl[1] + v[2]*vl[2];
  const T w = 1.0/std::sqrt(1.0 - v2);
  const T p = Pressure(e, rho, eps);
  const T h = 1.0 + eps + p/rho;
  const T d = rho*w;
  U[0] = d;
  for (int a = 0; a < 3; ++a) U[1+a] = rho*h*w*w*vl[a];
  U[4] = rho*h*w*w - p - d;
  const T vt = v[dir] - beta[dir]/alpha;
  F[0] = alpha*U[0]*vt;
  for (int a = 0; a < 3; ++a) {
    F[1+a] = alpha*(U[1+a]*vt + ((a == dir) ? p : T(0.0)));
  }
  F[4] = alpha*(U[4]*vt + p*v[dir]);
}

bool Invert5(const double ain[5][5], double inv[5][5]) {
  double a[5][10];
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      a[i][j] = ain[i][j];
      a[i][5+j] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < 5; ++c) {
    int piv = c;
    for (int r = c + 1; r < 5; ++r) {
      if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
    }
    if (a[piv][c] == 0.0) return false;
    if (piv != c) {
      for (int j = 0; j < 10; ++j) std::swap(a[c][j], a[piv][j]);
    }
    const double ip = 1.0/a[c][c];
    for (int j = 0; j < 10; ++j) a[c][j] *= ip;
    for (int r = 0; r < 5; ++r) {
      if (r == c) continue;
      const double f = a[r][c];
      for (int j = 0; j < 10; ++j) a[r][j] -= f*a[c][j];
    }
  }
  for (int i = 0; i < 5; ++i) for (int j = 0; j < 5; ++j) inv[i][j] = a[i][5+j];
  return true;
}

bool Jacobian(const EOSModel &e, const double g[3][3], double alpha, const double beta[3],
              int dir, const double P[5], double A[5][5]) {
  double du[5][5], df[5][5];
  const double hstep = 1.0e-30;
  for (int k = 0; k < 5; ++k) {
    cplx pc[5], uc[5], fc[5];
    for (int q = 0; q < 5; ++q) pc[q] = cplx(P[q], (q == k) ? hstep : 0.0);
    ConsFlux(e, g, alpha, beta, dir, pc, uc, fc);
    for (int q = 0; q < 5; ++q) {
      du[q][k] = uc[q].imag()/hstep;
      df[q][k] = fc[q].imag()/hstep;
    }
  }
  double idu[5][5];
  if (!Invert5(du, idu)) return false;
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      double s = 0.0;
      for (int k = 0; k < 5; ++k) s += df[i][k]*idu[k][j];
      A[i][j] = s;
    }
  }
  return true;
}

double NormInf(const double *x, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(x[i]));
  return m;
}
double Norm1(const double *x, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m += std::fabs(x[i]);
  return m;
}
double Dot(const double *a, const double *b) {
  double s = 0.0;
  for (int i = 0; i < 5; ++i) s += a[i]*b[i];
  return s;
}

struct State {
  EOSModel eos;
  double g[3][3];
  double alpha, beta[3];
  double rho, eps;
  double u[3];
  double h, cs2, kt, w;
};

void RandomMetric(std::mt19937_64 &rng, double g[3][3]) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);
  const double conf = std::pow(10.0, -0.3 + ud(rng));
  const double pick = ud(rng);
  if (pick < 0.1) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) g[i][j] = (i == j) ? conf : 0.0;
    }
    return;
  }
  if (pick < 0.2) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        g[i][j] = (i == j) ? conf*std::pow(10.0, -0.5 + ud(rng)) : 0.0;
      }
    }
    return;
  }
  const bool strong = (pick > 0.75);
  double m[3][3];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      m[i][j] = (i == j ? 1.0 : 0.0) + (strong ? 1.0 : 0.3)*nd(rng);
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0.0;
      for (int k = 0; k < 3; ++k) s += m[i][k]*m[j][k];
      g[i][j] = conf*(s + (i == j ? 0.2 : 0.0));
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < i; ++j) g[i][j] = g[j][i];
  }
}

bool RandomState(std::mt19937_64 &rng, int dir, State &s) {
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> ud(0.0, 1.0);
  RandomMetric(rng, s.g);
  s.alpha = 0.1 + 0.9*ud(rng);
  for (int a = 0; a < 3; ++a) s.beta[a] = 0.5*s.alpha*nd(rng);

  if (ud(rng) < 0.5) {
    s.eos.kind = 0;
    const double gs[3] = {4.0/3.0, 5.0/3.0, 2.0};
    s.eos.G = gs[static_cast<int>(3.0*ud(rng)) % 3];
    s.rho = std::pow(10.0, -6.0 + 3.0*ud(rng));
    s.eps = std::pow(10.0, -6.0 + 6.5*ud(rng));
  } else {
    s.eos.kind = 1;
    s.eos.K = 100.0;
    s.eos.Gc = 1.5 + 1.5*ud(rng);
    s.eos.Gth = 1.2 + 0.8*ud(rng);
    s.rho = std::pow(10.0, -6.0 + 3.0*ud(rng));
    const double ec = s.eos.K*std::pow(s.rho, s.eos.Gc - 1.0)/(s.eos.Gc - 1.0);
    s.eps = ec*(1.0 + std::pow(10.0, -4.0 + 5.0*ud(rng)));
  }
  Thermo(s.eos, s.rho, s.eps, s.h, s.cs2, s.kt);

  double d[3];
  const double flow = ud(rng);
  if (flow < 0.2) {
    for (int a = 0; a < 3; ++a) d[a] = (a == dir) ? 1.0 : 0.05*nd(rng);
  } else if (flow < 0.4) {
    const double (&m)[3][3] = s.g;
    const double cof[3][3] = {
      {m[1][1]*m[2][2] - m[1][2]*m[2][1], m[1][2]*m[2][0] - m[1][0]*m[2][2],
       m[1][0]*m[2][1] - m[1][1]*m[2][0]},
      {m[0][2]*m[2][1] - m[0][1]*m[2][2], m[0][0]*m[2][2] - m[0][2]*m[2][0],
       m[0][1]*m[2][0] - m[0][0]*m[2][1]},
      {m[0][1]*m[1][2] - m[0][2]*m[1][1], m[0][2]*m[1][0] - m[0][0]*m[1][2],
       m[0][0]*m[1][1] - m[0][1]*m[1][0]}
    };
    const double jit = (ud(rng) < 0.5) ? 0.0 : 1.0e-3;
    for (int a = 0; a < 3; ++a) d[a] = cof[a][dir] + jit*nd(rng)*std::fabs(cof[dir][dir]);
  } else {
    for (int a = 0; a < 3; ++a) d[a] = nd(rng);
  }
  double n2 = 0.0;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) n2 += s.g[a][b]*d[a]*d[b];
  }
  s.w = std::pow(10.0, std::log10(50.0)*ud(rng));
  const double umag = std::sqrt(s.w*s.w - 1.0);
  for (int a = 0; a < 3; ++a) s.u[a] = d[a]*umag/std::sqrt(n2);
  return (s.cs2 > 0.0) && (s.cs2 < 1.0) && std::isfinite(s.cs2);
}

struct EigenOut {
  double lm[5], lp[5], rm[5], rp[5];
  double lam0, lamm, lamp;
  double gnn, speed_scale;
};

template<int Dir>
void EFLEigen(const State &s, EigenOut &o) {
  using dyngr::efl::Slot;
  double g3d[6];
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) g3d[dyngr::efl::SymIndex(a, b)] = s.g[a][b];
  double g[6], u[3], beta_rel[3];
  dyngr::efl::GatherMetric<Dir>(g3d, g);
  dyngr::efl::GatherVector<Dir>(s.u, u);
  dyngr::efl::GatherVector<Dir>(s.beta, beta_rel);
  double lm[5], lp[5], rm[5], rp[5];
  dyngr::efl::AcousticEigenvectors(g, u, s.h, s.cs2, s.kt, lm, lp, rm, rp);
  for (int n = 0; n < 5; ++n) {
    o.lm[Slot<Dir>(n)] = lm[n];  o.lp[Slot<Dir>(n)] = lp[n];
    o.rm[Slot<Dir>(n)] = rm[n];  o.rp[Slot<Dir>(n)] = rp[n];
  }
  double c[3], det;
  dyngr::efl::NormalCofactors(g, c, det);
  o.gnn = c[0]/det;
  double usq = 0.0;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) usq += s.g[a][b]*s.u[a]*s.u[b];
  }
  double Lm, Lp;
  dyngr::efl::AcousticSpeeds(o.gnn, u[0], usq, s.cs2, Lm, Lp);
  const double vn = u[0]/std::sqrt(1.0 + usq);
  o.lam0 = s.alpha*vn - beta_rel[0];
  o.lamm = s.alpha*Lm - beta_rel[0];
  o.lamp = s.alpha*Lp - beta_rel[0];
  o.speed_scale = std::max(std::max(std::fabs(o.lam0), std::fabs(o.lamm)),
                           std::fabs(o.lamp))
                  + s.alpha*std::sqrt(o.gnn) + std::fabs(beta_rel[0]);
}

void EFLEigenDir(int dir, const State &s, EigenOut &o) {
  switch (dir) {
    case 0:  EFLEigen<0>(s, o);  break;
    case 1:  EFLEigen<1>(s, o);  break;
    default: EFLEigen<2>(s, o);  break;
  }
}

double TolJac(double w) { return 1.0e3*kEps*(w*w*w + 10.0); }
double TolDot(const double *lm, const double *lp, const double *r) {
  const double li = std::max(NormInf(lm, 5), NormInf(lp, 5));
  const double l1 = std::max(Norm1(lm, 5), Norm1(lp, 5));
  return 64.0*kEps*(li*Norm1(r, 5) + l1*NormInf(r, 5)) + 1.0e-15;
}

void CheckEigen(const State &s, int dir, Tally &t1r, Tally &t1l, Tally &t2n, Tally &t2x,
                Tally &t3, std::mt19937_64 &rng) {
  double A[5][5];
  const double P[5] = {s.rho, s.u[0]/s.w, s.u[1]/s.w, s.u[2]/s.w, s.eps};
  if (!Jacobian(s.eos, s.g, s.alpha, s.beta, dir, P, A)) return;
  EigenOut o;
  EFLEigenDir(dir, s, o);
  const double sig = o.speed_scale;
  const double tj = TolJac(s.w);

  const double *rv[2] = {o.rm, o.rp}, *lv[2] = {o.lm, o.lp};
  const double lam[2] = {o.lamm, o.lamp};
  for (int q = 0; q < 2; ++q) {
    double res[5];
    for (int i = 0; i < 5; ++i) {
      double s1 = 0.0;
      for (int j = 0; j < 5; ++j) s1 += A[i][j]*rv[q][j];
      res[i] = s1 - lam[q]*rv[q][i];
    }
    t1r.Add(NormInf(res, 5)/(sig*NormInf(rv[q], 5)), tj);
    for (int j = 0; j < 5; ++j) {
      double s1 = 0.0;
      for (int i = 0; i < 5; ++i) s1 += lv[q][i]*A[i][j];
      res[j] = s1 - lam[q]*lv[q][j];
    }
    t1l.Add(NormInf(res, 5)/(sig*NormInf(lv[q], 5)), tj);
  }

  t2n.Add(std::fabs(Dot(o.lm, o.rm) - 1.0), TolDot(o.lm, o.lp, o.rm));
  t2n.Add(std::fabs(Dot(o.lp, o.rp) - 1.0), TolDot(o.lm, o.lp, o.rp));
  t2x.Add(std::fabs(Dot(o.lm, o.rp)), TolDot(o.lm, o.lp, o.rp));
  t2x.Add(std::fabs(Dot(o.lp, o.rm)), TolDot(o.lm, o.lp, o.rm));

  std::normal_distribution<double> nd(0.0, 1.0);
  double d[5], ad[5], dis[5];
  for (int i = 0; i < 5; ++i) d[i] = nd(rng);
  for (int i = 0; i < 5; ++i) {
    double s1 = 0.0;
    for (int j = 0; j < 5; ++j) s1 += A[i][j]*d[j];
    ad[i] = s1;
  }
  dyngr::efl::RankTwoDissipation(o.lam0, o.lamm, o.lamp, o.lm, o.lp, o.rm, o.rp, d, dis);
  double diff[5];
  for (int i = 0; i < 5; ++i) diff[i] = dis[i] - ad[i];
  const double amp = (std::fabs(o.lamp - o.lam0)*Norm1(o.lp, 5)*NormInf(o.rp, 5) +
                      std::fabs(o.lamm - o.lam0)*Norm1(o.lm, 5)*NormInf(o.rm, 5))/sig;
  const double cond = Norm1(o.lp, 5)*NormInf(o.rp, 5) + Norm1(o.lm, 5)*NormInf(o.rm, 5);
  t3.Add(NormInf(diff, 5)/(sig*NormInf(d, 5)), tj + 256.0*kEps*amp + 16.0*kEps*cond);
}

template<int Dir>
void RotatedEigen(const double gx[3][3], const double ux[3], const double h,
                  const double cs2, const double kt, const double d5x[5],
                  double out[4][5]) {
  using dyngr::efl::Slot;
  double g3d[6], ua[3], d5a[5];
  for (int r = 0; r < 3; ++r) {
    for (int q = r; q < 3; ++q) {
      g3d[dyngr::efl::SymIndex((Dir + r) % 3, (Dir + q) % 3)] = gx[r][q];
    }
    ua[(Dir + r) % 3] = ux[r];
  }
  for (int n = 0; n < 5; ++n) d5a[Slot<Dir>(n)] = d5x[Slot<0>(n)];
  double g[6], u[3], d5[5];
  dyngr::efl::GatherMetric<Dir>(g3d, g);
  dyngr::efl::GatherVector<Dir>(ua, u);
  for (int n = 0; n < 5; ++n) d5[n] = d5a[Slot<Dir>(n)];
  double lm[5], lp[5], rm[5], rp[5], dis[5];
  dyngr::efl::AcousticEigenvectors(g, u, h, cs2, kt, lm, lp, rm, rp);
  dyngr::efl::RankTwoDissipation(0.3, 0.1, 0.7, lm, lp, rm, rp, d5, dis);
  double abs_l[5], abs_r[5], abs_d[5], abs_lm[5];
  for (int n = 0; n < 5; ++n) {
    abs_l[Slot<Dir>(n)] = lp[n];  abs_r[Slot<Dir>(n)] = rp[n];
    abs_d[Slot<Dir>(n)] = dis[n]; abs_lm[Slot<Dir>(n)] = lm[n];
  }
  for (int n = 0; n < 5; ++n) {
    out[0][n] = abs_l[Slot<Dir>(n)];
    out[1][n] = abs_r[Slot<Dir>(n)];
    out[2][n] = abs_d[Slot<Dir>(n)];
    out[3][n] = abs_lm[Slot<Dir>(n)];
  }
}

void CheckRotation(const State &s, std::mt19937_64 &rng, Tally &t4, Tally &t4g) {
  std::normal_distribution<double> nd(0.0, 1.0);
  double d5x[5];
  for (int n = 0; n < 5; ++n) d5x[n] = nd(rng);
  double o0[4][5], o1[4][5], o2[4][5];
  RotatedEigen<0>(s.g, s.u, s.h, s.cs2, s.kt, d5x, o0);
  RotatedEigen<1>(s.g, s.u, s.h, s.cs2, s.kt, d5x, o1);
  RotatedEigen<2>(s.g, s.u, s.h, s.cs2, s.kt, d5x, o2);
  bool ok = true;
  for (int q = 0; q < 4; ++q) {
    for (int n = 0; n < 5; ++n) {
      ok = ok && (o0[q][n] == o1[q][n]) && (o0[q][n] == o2[q][n]);
    }
  }
  t4.Bit(ok);

  double g3d[6];
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) g3d[dyngr::efl::SymIndex(a, b)] = s.g[a][b];
  double g1[6], g2[6], v1[3], v2[3];
  dyngr::efl::GatherMetric<1>(g3d, g1);
  dyngr::efl::GatherMetric<2>(g3d, g2);
  dyngr::efl::GatherVector<1>(s.u, v1);
  dyngr::efl::GatherVector<2>(s.u, v2);
  const int y = 1, z = 2, x = 0;
  bool okg = (g1[0] == s.g[y][y]) && (g1[1] == s.g[y][z]) && (g1[2] == s.g[y][x]) &&
             (g1[3] == s.g[z][z]) && (g1[4] == s.g[z][x]) && (g1[5] == s.g[x][x]) &&
             (g2[0] == s.g[z][z]) && (g2[1] == s.g[z][x]) && (g2[2] == s.g[z][y]) &&
             (g2[3] == s.g[x][x]) && (g2[4] == s.g[x][y]) && (g2[5] == s.g[y][y]) &&
             (v1[0] == s.u[y]) && (v1[1] == s.u[z]) && (v1[2] == s.u[x]) &&
             (v2[0] == s.u[z]) && (v2[1] == s.u[x]) && (v2[2] == s.u[y]);
  okg = okg && (dyngr::efl::Slot<1>(0) == IDN) && (dyngr::efl::Slot<1>(1) == IM2) &&
        (dyngr::efl::Slot<1>(2) == IM3) && (dyngr::efl::Slot<1>(3) == IM1) &&
        (dyngr::efl::Slot<1>(4) == IEN) && (dyngr::efl::Slot<2>(1) == IM3) &&
        (dyngr::efl::Slot<2>(2) == IM1) && (dyngr::efl::Slot<2>(3) == IM2) &&
        (dyngr::efl::Slot<0>(1) == IM1) && (dyngr::efl::Slot<0>(2) == IM2) &&
        (dyngr::efl::Slot<0>(3) == IM3);
  t4g.Bit(okg);
}

void CheckConstantState(std::mt19937_64 &rng, Tally &t5c, Tally &t5m) {
  std::uniform_real_distribution<double> ud(-1.0, 1.0);
  auto rnd = [&]() { return ud(rng)*std::pow(10.0, 30.0*ud(rng)); };
  double Uc[5], Fc[5], d5[5], c6[5];
  for (int n = 0; n < 5; ++n) { Uc[n] = rnd(); Fc[n] = rnd(); }
  for (int n = 0; n < 5; ++n) {
    d5[n] = dyngr::efl::D5FromPairs(Uc[n] - Uc[n], Uc[n] - Uc[n], Uc[n] - Uc[n]);
    c6[n] = dyngr::efl::C6FromPairs(Fc[n] + Fc[n], Fc[n] + Fc[n], Fc[n] + Fc[n]);
  }
  double l[5], r[5], dis[5];
  for (int n = 0; n < 5; ++n) { l[n] = rnd(); r[n] = rnd(); }
  dyngr::efl::RankTwoDissipation(0.5, 0.2, 0.9, l, l, r, r, d5, dis);
  bool ok = true;
  for (int n = 0; n < 5; ++n) {
    const double fho = c6[n] - dis[n]/60.0;
    ok = ok && (d5[n] == 0.0) && (c6[n] == Fc[n]) && (dis[n] == 0.0) && (fho == Fc[n]);
  }
  t5c.Bit(ok);
  double f[6], uu[6];
  for (int s = 0; s < 6; ++s) { f[s] = rnd(); uu[s] = rnd(); }
  const double c6f = dyngr::efl::C6FromPairs(f[0] + f[5], f[1] + f[4], f[2] + f[3]);
  const double c6r = dyngr::efl::C6FromPairs(f[5] + f[0], f[4] + f[1], f[3] + f[2]);
  const double d5f = dyngr::efl::D5FromPairs(uu[5] - uu[0], uu[4] - uu[1], uu[3] - uu[2]);
  const double d5r = dyngr::efl::D5FromPairs(uu[0] - uu[5], uu[1] - uu[4], uu[2] - uu[3]);
  t5m.Bit((c6f == c6r) && (d5f == -d5r));
}

void CheckWeights(Tally &t5p) {
  const double c6ref[6] = {1.0, 0.0, -1.0/12.0, 0.0, 7.0/240.0, 0.0};
  const double w6[6] = {1.0, -8.0, 37.0, 37.0, -8.0, 1.0};
  for (int k = 0; k <= 5; ++k) {
    double f[6], u[6], scale = 0.0;
    for (int s = 0; s < 6; ++s) {
      f[s] = std::pow(static_cast<double>(s) - 2.5, k);
      u[s] = std::pow(static_cast<double>(s), k);
      scale += std::fabs(w6[s]*f[s])/60.0;
    }
    const double c6 = dyngr::efl::C6FromPairs(f[0] + f[5], f[1] + f[4], f[2] + f[3]);
    t5p.Add(std::fabs(c6 - c6ref[k]), 8.0*kEps*scale);
    const double d5 = dyngr::efl::D5FromPairs(u[5] - u[0], u[4] - u[1], u[3] - u[2]);
    t5p.Bit(d5 == ((k == 5) ? 120.0 : 0.0));
  }
}

void CheckAxisFlow(std::mt19937_64 &rng, Tally &t2b) {
  std::uniform_real_distribution<double> ud(0.0, 1.0);
  for (int i = 0; i < 200; ++i) {
    const double conf = std::pow(10.0, -0.3 + ud(rng));
    const bool iso = (ud(rng) < 0.5);
    double g[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    g[0] = iso ? conf : conf*std::pow(10.0, -0.5 + ud(rng));
    g[3] = iso ? conf : conf*std::pow(10.0, -0.5 + ud(rng));
    g[5] = iso ? conf : conf*std::pow(10.0, -0.5 + ud(rng));
    const double w = 10.0*std::pow(5.0, ud(rng));
    const double sgn = (ud(rng) < 0.5) ? -1.0 : 1.0;
    const double u[3] = {sgn*std::sqrt(w*w - 1.0)/std::sqrt(g[0]), 0.0, 0.0};
    const double h = 1.0 + 3.0*ud(rng);
    const double cs2 = std::pow(10.0, -6.0 + (6.0 + std::log10(0.9))*ud(rng));
    const double kt = 0.2 + 0.8*ud(rng);
    double lm[5], lp[5], rm[5], rp[5];
    dyngr::efl::AcousticEigenvectors(g, u, h, cs2, kt, lm, lp, rm, rp);
    const double cs = std::sqrt(cs2), sq = 1.0/std::sqrt(g[0]);
    const double vn = u[0]/w, pre = w/(2.0*h*cs2);
    const double err = std::max(std::fabs(lp[1] - pre*(cs*sq - kt*vn)),
                                std::fabs(lm[1] + pre*(cs*sq + kt*vn)));
    t2b.Add(err, 16.0*kEps*pre*(cs*sq + kt*std::fabs(vn)));
  }
}

void CheckValidity(Tally &t6) {
  const double gate = 1.0e-6;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  using dyngr::efl::AcousticValid;
  t6.Bit(AcousticValid(1.1, 0.3, 0.6, gate));
  t6.Bit(AcousticValid(1.1, gate, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, 0.5*gate, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, 0.0, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, -1.0e-3, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, 1.0, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, 1.5, 0.6, gate));
  t6.Bit(!AcousticValid(0.0, 0.3, 0.6, gate));
  t6.Bit(!AcousticValid(-1.0, 0.3, 0.6, gate));
  t6.Bit(!AcousticValid(nan, 0.3, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, nan, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, 0.3, nan, gate));
  t6.Bit(!AcousticValid(inf, 0.3, 0.6, gate));
  t6.Bit(!AcousticValid(1.1, 0.3, inf, gate));
}

template<int Dir, class EOSPolicy, class ErrorPolicy>
void CheckAgainstLO(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &eos,
                    const State &s, int nmhd, Tally &t7, Tally &t8) {
  using dyngr::efl::Slot;
  constexpr int ivx = IVX + Dir;
  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  Real g3d[NSPMETRIC];
  for (int a = 0; a < 3; ++a)
    for (int b = a; b < 3; ++b) g3d[dyngr::efl::SymIndex(a, b)] = s.g[a][b];
  Real beta_u[3] = {s.beta[0], s.beta[1], s.beta[2]};
  const Real sdetg = std::sqrt(Primitive::GetDeterminant(g3d));

  Real prim[NPRIM] = {0.0};
  prim[PRH] = s.rho/mb;
  prim[PVX] = s.u[0];  prim[PVY] = s.u[1];  prim[PVZ] = s.u[2];
  Real Y[MAX_SPECIES] = {0.0};
  const Real e_dens = s.rho*(1.0 + s.eps);
  prim[PTM] = eos.ps.GetEOS().GetTemperatureFromE(prim[PRH], e_dens, Y);
  prim[PPR] = eos.ps.GetEOS().GetPressure(prim[PRH], prim[PTM], Y);
  Real bzero[NPRIM] = {0.0};
  Real cons_l[NCONS], cons_r[NCONS], fl[NCONS], fr[NCONS], bfl[NMAG], bfr[NMAG];
  Real bsql, bsqr;
  Real prim_r[NPRIM];
  for (int q = 0; q < NPRIM; ++q) prim_r[q] = prim[q];
  dyngr::SingleStateFlux<ivx>(eos, prim, prim_r, bzero, bzero, nmhd, 0, g3d, beta_u,
                              s.alpha, cons_l, cons_r, fl, fr, bfl, bfr, bsql, bsqr);

  Real g[6], u[3], brel[3], U[5], F[5];
  dyngr::efl::GatherMetric<Dir>(g3d, g);
  dyngr::efl::GatherVector<Dir>(s.u, u);
  dyngr::efl::GatherVector<Dir>(s.beta, brel);
  for (int n = 0; n < 5; ++n) U[n] = sdetg*cons_l[Slot<Dir>(n)];
  Real usq = 0.0;
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) usq += s.g[a][b]*s.u[a]*s.u[b];
  const Real vn = u[0]/std::sqrt(1.0 + usq);
  dyngr::efl::CellFluxGRHD(U, s.alpha, brel[0], sdetg, prim[PPR], vn, F);
  Real ref[5], dif[5];
  for (int n = 0; n < 5; ++n) {
    ref[n] = s.alpha*sdetg*fl[Slot<Dir>(n)];
    dif[n] = F[n] - ref[n];
  }
  const Real scale7 = (s.alpha*std::fabs(vn) + std::fabs(brel[0]))*NormInf(U, 5) +
                      s.alpha*sdetg*prim[PPR]*(1.0 + std::fabs(vn));
  t7.Add(NormInf(dif, 5)/scale7, 64.0*kEps);

  Real c[3], det;
  dyngr::efl::NormalCofactors(g, c, det);
  const Real gnn = c[0]/det;
  const Real cs = eos.ps.GetEOS().GetSoundSpeed(prim[PRH], prim[PTM], Y);
  Real Lm, Lp;
  dyngr::efl::AcousticSpeeds(gnn, u[0], usq, cs*cs, Lm, Lp);
  Real lop, lom;
  eos.GetGRFastMagnetosonicSpeeds(lop, lom, prim, 0.0, g3d, beta_u, s.alpha, gnn,
                                  PVX + Dir);
  const Real sig = std::max(std::fabs(lop), std::fabs(lom)) + s.alpha*std::sqrt(gnn) +
                   std::fabs(brel[0]);
  const Real e8 = std::max(std::fabs(s.alpha*Lp - brel[0] - lop),
                           std::fabs(s.alpha*Lm - brel[0] - lom));
  const Real gap = std::fabs(lop - lom);
  t8.Add(e8/sig, 64.0*kEps*(s.w*s.w + sig/gap));
}

using dyngr::efl::HOCell;
using dyngr::efl::HOFaceSpeeds;

double Det3(const double g[3][3]) {
  return g[0][0]*(g[1][1]*g[2][2] - g[1][2]*g[2][1]) -
         g[0][1]*(g[1][0]*g[2][2] - g[1][2]*g[2][0]) +
         g[0][2]*(g[1][0]*g[2][1] - g[1][1]*g[2][0]);
}

struct AbsCell {
  double g[3][3], u[3], beta[3], alpha;
  double U[5];
  double rho, eps, p, cs2;
};

AbsCell MakeCell(const EOSModel &e, const double g[3][3], double alpha,
                 const double beta[3], double rho, const double u[3], double eps) {
  AbsCell c;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) c.g[a][b] = g[a][b];
    c.u[a] = u[a];
    c.beta[a] = beta[a];
  }
  c.alpha = alpha;
  c.rho = rho;
  c.eps = eps;
  double usq = 0.0;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) usq += g[a][b]*u[a]*u[b];
  }
  const double w = std::sqrt(1.0 + usq);
  const double P[5] = {rho, u[0]/w, u[1]/w, u[2]/w, eps};
  double U[5], F[5];
  ConsFlux(e, g, alpha, beta, 0, P, U, F);
  const double sdet = std::sqrt(Det3(g));
  for (int n = 0; n < 5; ++n) c.U[n] = sdet*U[n];
  double h, kt;
  Thermo(e, rho, eps, h, c.cs2, kt);
  c.p = Pressure(e, rho, eps);
  return c;
}

AbsCell StencilCell(const State &s0, int s, double amp = 1.0) {
  const double f = amp*(s - 2.5);
  double g[3][3], beta[3], u[3];
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) g[a][b] = s0.g[a][b]*(1.0 + 0.01*f);
    beta[a] = s0.beta[a]*(1.0 - 0.03*f);
    u[a] = s0.u[a]*(1.0 + 0.02*f);
  }
  const double rho = s0.rho*(1.0 + 0.1*f);
  double eps = s0.eps*(1.0 + 0.05*f);
  if (s0.eos.kind == 1) {
    const EOSModel &e = s0.eos;
    auto ec = [&](double r) { return e.K*std::pow(r, e.Gc - 1.0)/(e.Gc - 1.0); };
    eps = ec(rho) + (s0.eps - ec(s0.rho))*(1.0 + 0.05*f);
  }
  return MakeCell(s0.eos, g, s0.alpha*(1.0 + 0.02*f), beta, rho, u, eps);
}

void FaceThermo(const EOSModel &e, const AbsCell &l, const AbsCell &r, double &h,
                double &cs2, double &kt, double *eps_face = nullptr) {
  const double rb = 0.5*(l.rho + r.rho);
  double eb;
  if (e.kind == 0) {
    eb = 0.5*((e.G - 1.0)*l.eps + (e.G - 1.0)*r.eps)/(e.G - 1.0);
  } else {
    auto ec = [&](double rho) { return e.K*std::pow(rho, e.Gc - 1.0)/(e.Gc - 1.0); };
    const double tb = 0.5*((e.Gth - 1.0)*(l.eps - ec(l.rho)) +
                           (e.Gth - 1.0)*(r.eps - ec(r.rho)));
    eb = ec(rb) + tb/(e.Gth - 1.0);
  }
  Thermo(e, rb, eb, h, cs2, kt);
  if (eps_face != nullptr) *eps_face = eb;
}

template<int Dir>
HOCell ToCell(const AbsCell &a) {
  using dyngr::efl::Slot;
  HOCell c;
  double g3d[6];
  for (int p = 0; p < 3; ++p)
    for (int q = p; q < 3; ++q) g3d[dyngr::efl::SymIndex(p, q)] = a.g[p][q];
  dyngr::efl::GatherMetric<Dir>(g3d, c.g);
  dyngr::efl::GatherVector<Dir>(a.u, c.u);
  for (int n = 0; n < 5; ++n) c.U[n] = a.U[Slot<Dir>(n)];
  c.alpha = a.alpha;
  c.beta_n = a.beta[Dir];
  c.p = a.p;
  c.cs2 = a.cs2;
  c.rho = a.rho;
  return c;
}

struct ArrayStencil {
  HOCell c[6];
  KOKKOS_INLINE_FUNCTION
  void operator()(const int s, HOCell &x) const { x = c[s]; }
};

template<int Dir>
int FaceFlux(const EOSModel &e, const AbsCell cells[6], double fho[5], HOFaceSpeeds &sp,
             const bool prim_amp = false) {
  ArrayStencil st;
  for (int s = 0; s < 6; ++s) st.c[s] = ToCell<Dir>(cells[s]);
  double h, cs2, kt;
  FaceThermo(e, cells[2], cells[3], h, cs2, kt);
  return dyngr::efl::HOFaceFluxGRHD(st, h, cs2, kt, dyngr::efl::kC2Gate, fho, sp,
                                    prim_amp);
}

template<int Dir>
void CheckHOConstant(const State &s, Tally &t9c) {
  AbsCell cells[6];
  const AbsCell c0 = StencilCell(s, 0, 0.0);
  for (int q = 0; q < 6; ++q) cells[q] = c0;
  double fho[5];
  HOFaceSpeeds sp;
  const int st = FaceFlux<Dir>(s.eos, cells, fho, sp);
  double F[5], l0, lm, lp;
  dyngr::efl::HOCellTerms(ToCell<Dir>(c0), F, l0, lm, lp);
  bool ok = (st == dyngr::efl::kHOFaceOK);
  for (int n = 0; n < 5 && ok; ++n) ok = (fho[n] == F[n]);
  t9c.Bit(ok);
}

template<int Dir>
void RelabelledFlux(const EOSModel &e, const AbsCell x[6], int &st, double out[5]) {
  using dyngr::efl::Slot;
  AbsCell y[6];
  for (int s = 0; s < 6; ++s) {
    y[s] = x[s];
    for (int r = 0; r < 3; ++r) {
      for (int q = 0; q < 3; ++q) y[s].g[(Dir + r) % 3][(Dir + q) % 3] = x[s].g[r][q];
      y[s].u[(Dir + r) % 3] = x[s].u[r];
      y[s].beta[(Dir + r) % 3] = x[s].beta[r];
    }
    for (int n = 0; n < 5; ++n) y[s].U[Slot<Dir>(n)] = x[s].U[Slot<0>(n)];
  }
  double fho[5] = {0.0, 0.0, 0.0, 0.0, 0.0}, abs[5];
  HOFaceSpeeds sp;
  st = FaceFlux<Dir>(e, y, fho, sp);
  for (int n = 0; n < 5; ++n) abs[Slot<Dir>(n)] = fho[n];
  for (int n = 0; n < 5; ++n) out[n] = abs[Slot<Dir>(n)];
}

void CheckHORotation(const State &s, Tally &t9x) {
  AbsCell x[6];
  for (int q = 0; q < 6; ++q) x[q] = StencilCell(s, q);
  int s0, s1, s2;
  double o0[5], o1[5], o2[5];
  RelabelledFlux<0>(s.eos, x, s0, o0);
  RelabelledFlux<1>(s.eos, x, s1, o1);
  RelabelledFlux<2>(s.eos, x, s2, o2);
  bool ok = (s0 == s1) && (s0 == s2);
  for (int n = 0; n < 5; ++n) ok = ok && (o0[n] == o1[n]) && (o0[n] == o2[n]);
  t9x.Bit(ok);
}

void CheckHOMirror(const State &s, Tally &t9m) {
  HOCell c[6], cm[6];
  for (int q = 0; q < 6; ++q) c[q] = ToCell<0>(StencilCell(s, q));
  for (int q = 0; q < 6; ++q) {
    cm[q] = c[5 - q];
    cm[q].u[0] = -cm[q].u[0];
    cm[q].beta_n = -cm[q].beta_n;
    cm[q].g[1] = -cm[q].g[1];
    cm[q].g[2] = -cm[q].g[2];
    cm[q].U[1] = -cm[q].U[1];
  }
  AbsCell l = StencilCell(s, 2), r = StencilCell(s, 3);
  double g3d[6], gf[6], uf[3], ua[3];
  for (int p = 0; p < 3; ++p) {
    for (int q = p; q < 3; ++q) {
      g3d[dyngr::efl::SymIndex(p, q)] = 0.5*(l.g[p][q] + r.g[p][q]);
    }
    ua[p] = 0.5*(l.u[p] + r.u[p]);
  }
  dyngr::efl::GatherMetric<0>(g3d, gf);
  dyngr::efl::GatherVector<0>(ua, uf);
  double h, cs2, kt;
  FaceThermo(s.eos, l, r, h, cs2, kt);
  ArrayStencil st, stm;
  for (int q = 0; q < 6; ++q) { st.c[q] = c[q]; stm.c[q] = cm[q]; }
  const double gate = dyngr::efl::kC2Gate;
  double f[5], fm[5];
  HOFaceSpeeds sp, spm;
  const int a = dyngr::efl::HOFaceFluxGRHD(st, h, cs2, kt, gate, f, sp);
  const int b = dyngr::efl::HOFaceFluxGRHD(stm, h, cs2, kt, gate, fm, spm);
  if (a != dyngr::efl::kHOFaceOK || b != dyngr::efl::kHOFaceOK) {
    t9m.Bit(a == b);
    return;
  }
  double lm[5], lp[5], rm[5], rp[5], d5[5], c6[5], F[6][5], l0, lmm, lpp;
  dyngr::efl::AcousticEigenvectors(gf, uf, h, cs2, kt, lm, lp, rm, rp);
  for (int q = 0; q < 6; ++q) dyngr::efl::HOCellTerms(c[q], F[q], l0, lmm, lpp);
  for (int n = 0; n < 5; ++n) {
    c6[n] = dyngr::efl::C6FromPairs(F[0][n] + F[5][n], F[1][n] + F[4][n],
                                    F[2][n] + F[3][n]);
    d5[n] = dyngr::efl::D5FromPairs(c[5].U[n] - c[0].U[n], c[4].U[n] - c[1].U[n],
                                    c[3].U[n] - c[2].U[n]);
  }
  const double dn = NormInf(d5, 5);
  const double scale = NormInf(c6, 5) + (sp.a0*dn +
      std::fabs(sp.ap - sp.a0)*Norm1(lp, 5)*dn*NormInf(rp, 5) +
      std::fabs(sp.am - sp.a0)*Norm1(lm, 5)*dn*NormInf(rm, 5))/60.0;
  const double sign[5] = {-1.0, 1.0, -1.0, -1.0, -1.0};
  double err = 0.0;
  for (int n = 0; n < 5; ++n) err = std::max(err, std::fabs(fm[n] - sign[n]*f[n]));
  t9m.Add(err, 16.0*kEps*scale);
}

template<int Dir>
void CheckHODissipation(const State &s, Tally &t13) {
  using dyngr::efl::Slot;
  if (s.w > 3.0 || s.cs2 < 0.01) return;
  AbsCell c[6];
  for (int q = 0; q < 6; ++q) c[q] = StencilCell(s, q);
  double fho[5];
  HOFaceSpeeds sp;
  if (FaceFlux<Dir>(s.eos, c, fho, sp) != dyngr::efl::kHOFaceOK) return;
  double gf[3][3], uf[3], h, cs2, kt, eb;
  for (int a = 0; a < 3; ++a) {
    for (int b = 0; b < 3; ++b) gf[a][b] = 0.5*(c[2].g[a][b] + c[3].g[a][b]);
    uf[a] = 0.5*(c[2].u[a] + c[3].u[a]);
  }
  FaceThermo(s.eos, c[2], c[3], h, cs2, kt, &eb);
  if (cs2 < 0.01) return;
  double usq = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) usq += gf[a][b]*uf[a]*uf[b];
  const double w = std::sqrt(1.0 + usq);
  const double P[5] = {0.5*(c[2].rho + c[3].rho), uf[0]/w, uf[1]/w, uf[2]/w, eb};
  const double zero[3] = {0.0, 0.0, 0.0};
  double A[5][5];
  if (!Jacobian(s.eos, gf, 1.0, zero, Dir, P, A)) return;
  const double gnn = (gf[(Dir+1)%3][(Dir+1)%3]*gf[(Dir+2)%3][(Dir+2)%3] -
                      gf[(Dir+1)%3][(Dir+2)%3]*gf[(Dir+2)%3][(Dir+1)%3])/Det3(gf);
  double Lm, Lp;
  dyngr::efl::AcousticSpeeds(gnn, uf[Dir], usq, cs2, Lm, Lp);
  const double L0 = uf[Dir]/w;
  double d5[5], c6[5];
  {
    double F[6][5], l0, lm, lp;
    for (int q = 0; q < 6; ++q) {
      dyngr::efl::HOCellTerms(ToCell<Dir>(c[q]), F[q], l0, lm, lp);
    }
    for (int n = 0; n < 5; ++n) {
      const int sl = Slot<Dir>(n);
      c6[sl] = dyngr::efl::C6FromPairs(F[0][n] + F[5][n], F[1][n] + F[4][n],
                                       F[2][n] + F[3][n]);
      d5[sl] = dyngr::efl::D5FromPairs(c[5].U[sl] - c[0].U[sl], c[4].U[sl] - c[1].U[sl],
                                       c[3].U[sl] - c[2].U[sl]);
    }
  }
  auto shifted = [&](const double x[5], double lam, double y[5]) {
    for (int i = 0; i < 5; ++i) {
      double t = -lam*x[i];
      for (int j = 0; j < 5; ++j) t += A[i][j]*x[j];
      y[i] = t;
    }
  };
  double t1[5], pp[5], pm[5];
  shifted(d5, Lm, t1);
  shifted(t1, L0, pp);
  shifted(d5, Lp, t1);
  shifted(t1, L0, pm);
  const double gp = (Lp - L0)*(Lp - Lm), gm = (Lm - L0)*(Lm - Lp);
  double err = 0.0, scale = NormInf(c6, 5);
  double dref[5];
  for (int i = 0; i < 5; ++i) {
    dref[i] = sp.a0*d5[i] + (sp.ap - sp.a0)*pp[i]/gp + (sp.am - sp.a0)*pm[i]/gm;
  }
  scale += NormInf(dref, 5)/60.0 + sp.a0*NormInf(d5, 5)/60.0;
  for (int n = 0; n < 5; ++n) {
    err = std::max(err, std::fabs(fho[n] - (c6[Slot<Dir>(n)] - dref[Slot<Dir>(n)]/60.0)));
  }
  t13.Add(err, TolJac(s.w)*scale);
}

void CheckHOOrder(Tally &t10) {
  EOSModel e;
  e.kind = 0;
  e.G = 5.0/3.0;
  const double g[3][3] = {{1.2, 0.1, 0.05},
                          {0.1, 1.1, 0.02},
                          {0.05, 0.02, 0.9}
  };
  const double alpha = 0.8, beta[3] = {0.1, -0.05, 0.02};
  const double sdet = std::sqrt(Det3(g));
  const double tpi = 2.0*3.14159265358979323846;
  auto prim = [&](auto x, auto *P) {
    P[0] = 1.0 + 0.2*std::sin(tpi*x);
    P[1] = 0.3 + 0.1*std::sin(tpi*x + 1.0);
    P[2] = 0.1*std::cos(tpi*x);
    P[3] = 0.05*std::sin(2.0*tpi*x);
    const auto p = 1.0 + 0.2*std::cos(tpi*x + 0.5);
    P[4] = p/((e.G - 1.0)*P[0]);
  };
  constexpr int kNRes = 4;
  const int Ns[kNRes] = {64, 128, 256, 512};
  double err[kNRes];
  bool all_ok = true;
  for (int ir = 0; ir < kNRes; ++ir) {
    const int N = Ns[ir];
    const double dx = 1.0/N;
    std::vector<AbsCell> cell(N);
    for (int i = 0; i < N; ++i) {
      double P[5];
      prim((i + 0.5)*dx, P);
      const double v2 = [&] {
        double s = 0.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) s += g[a][b]*P[1+a]*P[1+b];
        return s;
      }();
      const double w = 1.0/std::sqrt(1.0 - v2);
      const double u[3] = {w*P[1], w*P[2], w*P[3]};
      cell[i] = MakeCell(e, g, alpha, beta, P[0], u, P[4]);
    }
    std::vector<double> fho(5*N);
    for (int i = 0; i < N; ++i) {
      AbsCell st[6];
      for (int s = 0; s < 6; ++s) st[s] = cell[((i - 2 + s) % N + N) % N];
      HOFaceSpeeds sp;
      all_ok = all_ok && (FaceFlux<0>(e, st, &fho[5*i], sp) == dyngr::efl::kHOFaceOK);
    }
    double emax = 0.0, dmax = 0.0;
    for (int i = 0; i < N; ++i) {
      const double hstep = 1.0e-30;
      cplx Pc[5], Uc[5], Fc[5];
      prim(cplx((i + 0.5)*dx, hstep), Pc);
      ConsFlux(e, g, alpha, beta, 0, Pc, Uc, Fc);
      const int im = (i - 1 + N) % N;
      for (int n = 0; n < 5; ++n) {
        const double exact = sdet*Fc[n].imag()/hstep;
        const double num = (fho[5*i+n] - fho[5*im+n])/dx;
        emax = std::max(emax, std::fabs(num - exact));
        dmax = std::max(dmax, std::fabs(exact));
      }
    }
    err[ir] = emax/dmax;
  }
  t10.Bit(all_ok);
  t10.Add(4.7, std::log2(err[1]/err[2]));
  t10.Add(4.7, std::log2(err[2]/err[3]));
}

State FixedState(EOSModel &e) {
  e.kind = 0;
  e.G = 5.0/3.0;
  State s;
  s.eos = e;
  const double g[3][3] = {{1.1, 0.05, 0.02},
                          {0.05, 1.2, -0.03},
                          {0.02, -0.03, 0.9}
  };
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) s.g[a][b] = g[a][b];
  s.alpha = 0.9;
  s.beta[0] = 0.05;  s.beta[1] = 0.02;  s.beta[2] = -0.01;
  s.rho = 1.0;
  s.eps = 0.5;
  s.u[0] = 0.3;  s.u[1] = 0.1;  s.u[2] = -0.2;
  return s;
}

void FixedStencil(EOSModel &e, AbsCell c[6]) {
  const State s = FixedState(e);
  for (int q = 0; q < 6; ++q) c[q] = StencilCell(s, q);
}

void CheckHOStatus(Tally &t11) {
  using dyngr::efl::kHOFaceOK;
  using dyngr::efl::kHOFaceSpeedNonfinite;
  using dyngr::efl::kHOFaceEigenInvalid;
  EOSModel e;
  AbsCell c[6];
  FixedStencil(e, c);
  double f[5];
  HOFaceSpeeds sp;
  t11.Bit(FaceFlux<0>(e, c, f, sp) == kHOFaceOK);
  AbsCell bad[6];
  for (int q = 0; q < 6; ++q) bad[q] = c[q];
  bad[1].cs2 = std::numeric_limits<double>::quiet_NaN();
  t11.Bit(FaceFlux<0>(e, bad, f, sp) == kHOFaceSpeedNonfinite);
  for (int s = 0; s < 6; ++s) {
    for (int k = 0; k < 2; ++k) {
      for (int q = 0; q < 6; ++q) bad[q] = c[q];
      if (k == 0) bad[s].cs2 = std::numeric_limits<double>::quiet_NaN();
      if (k == 1) bad[s].alpha = std::numeric_limits<double>::quiet_NaN();
      t11.Bit(FaceFlux<0>(e, bad, f, sp) == kHOFaceSpeedNonfinite);
    }
  }
  ArrayStencil st;
  for (int q = 0; q < 6; ++q) st.c[q] = ToCell<0>(c[q]);
  const double gf[6] = {st.c[2].g[0], st.c[2].g[1], st.c[2].g[2],
                        st.c[2].g[3], st.c[2].g[4], st.c[2].g[5]};
  const double gneg[6] = {-gf[0], gf[1], gf[2], gf[3], gf[4], gf[5]};
  const double *uf = st.c[2].u;
  const double gate = dyngr::efl::kC2Gate, kt = e.G - 1.0;
  t11.Bit(dyngr::efl::HOFaceFluxGRHD(st, 1.5, 0.2, kt, gate, f, sp) == kHOFaceOK);
  t11.Bit(dyngr::efl::HOFaceFluxGRHD(st, 1.5, 0.5*gate, kt, gate, f, sp) ==
          kHOFaceEigenInvalid);
  t11.Bit(dyngr::efl::HOFaceFluxGRHD(st, 1.5, 1.0, kt, gate, f, sp) ==
          kHOFaceEigenInvalid);
  t11.Bit(dyngr::efl::HOFaceFluxGRHD(st, 0.0, 0.2, kt, gate, f, sp) ==
          kHOFaceEigenInvalid);
  t11.Bit(dyngr::efl::HOFaceFluxGRHDAt(st, gneg, uf, 1.5, 0.2, kt, gate, f, sp) ==
          kHOFaceEigenInvalid);
  const double ginf[6] = {std::numeric_limits<double>::infinity(), gf[1], gf[2],
                          gf[3], gf[4], gf[5]};
  t11.Bit(dyngr::efl::HOFaceFluxGRHDAt(st, ginf, uf, 1.5, 0.2, kt, gate, f, sp) ==
          kHOFaceEigenInvalid);
}

void CheckHOEdgeSpeeds(Tally &t12) {
  EOSModel e;
  AbsCell c[6];
  FixedStencil(e, c);
  for (int s = 0; s < 6; ++s) {
    for (int sgn = -1; sgn <= 1; sgn += 2) {
      AbsCell d[6];
      for (int q = 0; q < 6; ++q) d[q] = c[q];
      d[s].beta[0] += sgn*3.0*d[s].alpha;
      double F[5], l0, lm, lp, f[5];
      dyngr::efl::HOCellTerms(ToCell<0>(d[s]), F, l0, lm, lp);
      HOFaceSpeeds sp;
      FaceFlux<0>(e, d, f, sp);
      const double e0 = std::fabs(sp.a0 - std::fabs(l0))/std::fabs(l0);
      const double em = std::fabs(sp.am - std::fabs(lm))/std::fabs(lm);
      const double ep = std::fabs(sp.ap - std::fabs(lp))/std::fabs(lp);
      const double e12 = std::max(std::max(e0, em), ep);
      t12.Add(e12, 4.0*kEps);
    }
  }
}

void CheckHOFaceState(Tally &t9f) {
  EOSModel e;
  const State s = FixedState(e);
  for (int dir = 0; dir < 3; ++dir) {
    AbsCell c[6];
    for (int q = 0; q < 6; ++q) c[q] = StencilCell(s, q, (q < 2) ? 2.0 : 1.0);
    ArrayStencil st;
    for (int q = 0; q < 6; ++q) {
      st.c[q] = (dir == 0) ? ToCell<0>(c[q]) : ((dir == 1) ? ToCell<1>(c[q])
                                                            : ToCell<2>(c[q]));
    }
    double gf[6], uf[3];
    for (int a = 0; a < 6; ++a) gf[a] = 0.5*(st.c[2].g[a] + st.c[3].g[a]);
    for (int a = 0; a < 3; ++a) uf[a] = 0.5*(st.c[2].u[a] + st.c[3].u[a]);
    double h, cs2, kt, f[5], fr[5], d[5];
    FaceThermo(e, c[2], c[3], h, cs2, kt);
    HOFaceSpeeds sp, spr;
    const double gate = dyngr::efl::kC2Gate;
    const int a = dyngr::efl::HOFaceFluxGRHD(st, h, cs2, kt, gate, f, sp);
    const int b = dyngr::efl::HOFaceFluxGRHDAt(st, gf, uf, h, cs2, kt, gate, fr, spr);
    if (a != dyngr::efl::kHOFaceOK || b != dyngr::efl::kHOFaceOK) {
      t9f.Bit(false);
      continue;
    }
    for (int n = 0; n < 5; ++n) d[n] = f[n] - fr[n];
    t9f.Add(NormInf(d, 5)/NormInf(fr, 5), 16.0*kEps);
  }
}

template<int Dir>
void CheckHOCellTerms(const State &s, Tally &t14s, Tally &t14f) {
  using dyngr::efl::Slot;
  AbsCell c0 = StencilCell(s, 0, 0.0);
  c0.cs2 = s.cs2;
  double F[5], l0, lm, lp;
  dyngr::efl::HOCellTerms(ToCell<Dir>(c0), F, l0, lm, lp);
  EigenOut o;
  EFLEigen<Dir>(s, o);
  const double es = std::max(std::max(std::fabs(l0 - o.lam0), std::fabs(lm - o.lamm)),
                             std::fabs(lp - o.lamp));
  t14s.Add(es/o.speed_scale, 1024.0*kEps);
  double usq = 0.0;
  for (int a = 0; a < 3; ++a)
    for (int b = 0; b < 3; ++b) usq += c0.g[a][b]*c0.u[a]*c0.u[b];
  const double w = std::sqrt(1.0 + usq);
  const double P[5] = {c0.rho, c0.u[0]/w, c0.u[1]/w, c0.u[2]/w, c0.eps};
  double U[5], Fa[5];
  ConsFlux(s.eos, c0.g, c0.alpha, c0.beta, Dir, P, U, Fa);
  const double sdet = std::sqrt(Det3(c0.g));
  double dif[5], Ud[5];
  for (int n = 0; n < 5; ++n) {
    dif[n] = F[n] - sdet*Fa[Slot<Dir>(n)];
    Ud[n] = c0.U[Slot<Dir>(n)];
  }
  const double vn = c0.u[Dir]/w;
  const double scale = (c0.alpha*std::fabs(vn) + std::fabs(c0.beta[Dir]))*NormInf(Ud, 5) +
                       c0.alpha*sdet*c0.p*(1.0 + std::fabs(vn));
  t14f.Add(NormInf(dif, 5)/scale, 256.0*kEps);
}

template<class T>
T EpsFromP(const EOSModel &e, const T &rho, const T &p) {
  if (e.kind == 0) return p/((e.G - 1.0)*rho);
  const T ec = e.K*std::pow(rho, e.Gc - 1.0)/(e.Gc - 1.0);
  return ec + (p - e.K*std::pow(rho, e.Gc))/((e.Gth - 1.0)*rho);
}

bool ThermalOK(const EOSModel &e, double rho, double eps) {
  if (e.kind == 0) return eps > 0.0;
  return eps > e.K*std::pow(rho, e.Gc - 1.0)/(e.Gc - 1.0);
}

template<int Dir>
void CheckPrimRows(const State &s, Tally &t15a, Tally &t15z) {
  if (s.w > 10.0 || s.cs2 < 1.0e-3) return;
  double g3d[6], g6[6], u3[3];
  for (int p = 0; p < 3; ++p)
    for (int q = p; q < 3; ++q) g3d[dyngr::efl::SymIndex(p, q)] = s.g[p][q];
  dyngr::efl::GatherMetric<Dir>(g3d, g6);
  dyngr::efl::GatherVector<Dir>(s.u, u3);
  double lm[5], lp[5], rm[5], rp[5], qm[4], qp[4];
  dyngr::efl::AcousticEigenvectors(g6, u3, s.h, s.cs2, s.kt, lm, lp, rm, rp);
  dyngr::efl::AcousticPrimitiveRows(g6, u3, s.rho, s.h, s.cs2, qm, qp);
  const double gr[3][3] = {{g6[0], g6[1], g6[2]}, {g6[1], g6[3], g6[4]},
                           {g6[2], g6[4], g6[5]}
  };
  const double zero[3] = {0.0, 0.0, 0.0};
  const double w0[5] = {s.rho, u3[0], u3[1], u3[2], Pressure(s.eos, s.rho, s.eps)};
  const double hstep = 1.0e-30;
  double J[5][5];
  for (int k = 0; k < 5; ++k) {
    cplx w[5], P[5], U[5], F[5];
    for (int q = 0; q < 5; ++q) w[q] = cplx(w0[q], (q == k) ? hstep : 0.0);
    cplx usq = 0.0;
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) usq += gr[a][b]*w[1+a]*w[1+b];
    const cplx wl = std::sqrt(1.0 + usq);
    P[0] = w[0];
    for (int a = 0; a < 3; ++a) P[1+a] = w[1+a]/wl;
    P[4] = EpsFromP(s.eos, w[0], w[4]);
    ConsFlux(s.eos, gr, 1.0, zero, 0, P, U, F);
    for (int q = 0; q < 5; ++q) J[q][k] = U[q].imag()/hstep;
  }
  double rowm[5], rowp[5];
  for (int k = 0; k < 5; ++k) {
    rowm[k] = rowp[k] = 0.0;
    for (int a = 0; a < 5; ++a) {
      rowm[k] += lm[a]*J[a][k];
      rowp[k] += lp[a]*J[a][k];
    }
  }
  const double rh = s.rho*s.h;
  const double scm = std::fabs(qm[3]) +
                     (std::fabs(qm[0]) + std::fabs(qm[1]) + std::fabs(qm[2]))/rh;
  const double scp = std::fabs(qp[3]) +
                     (std::fabs(qp[0]) + std::fabs(qp[1]) + std::fabs(qp[2]))/rh;
  double err = 0.0;
  for (int k = 0; k < 4; ++k) {
    const double wk = (k < 3) ? 1.0/rh : 1.0;
    err = std::max(err, std::fabs(rowm[1+k] - qm[k])*wk/scm);
    err = std::max(err, std::fabs(rowp[1+k] - qp[k])*wk/scp);
  }
  t15a.Add(err, TolJac(s.w));
  t15z.Add(std::max(std::fabs(rowm[0])/scm, std::fabs(rowp[0])/scp)*s.h*s.cs2,
           TolJac(s.w));
}

template<int Dir>
void CheckPrimConstant(const State &s, Tally &t15c) {
  AbsCell cells[6];
  const AbsCell c0 = StencilCell(s, 0, 0.0);
  for (int q = 0; q < 6; ++q) cells[q] = c0;
  double fho[5];
  HOFaceSpeeds sp;
  const int st = FaceFlux<Dir>(s.eos, cells, fho, sp, true);
  double F[5], l0, lm, lp;
  dyngr::efl::HOCellTerms(ToCell<Dir>(c0), F, l0, lm, lp);
  bool ok = (st == dyngr::efl::kHOFaceOK);
  for (int n = 0; n < 5 && ok; ++n) ok = (fho[n] == F[n]);
  t15c.Bit(ok);
}

template<int Dir>
void StencilSums(const AbsCell c[6], double c6[5], double d5[5]) {
  using dyngr::efl::Slot;
  double F[6][5], l0, lm, lp;
  for (int q = 0; q < 6; ++q) {
    dyngr::efl::HOCellTerms(ToCell<Dir>(c[q]), F[q], l0, lm, lp);
  }
  for (int n = 0; n < 5; ++n) {
    const int sl = Slot<Dir>(n);
    c6[n] = dyngr::efl::C6FromPairs(F[0][n] + F[5][n], F[1][n] + F[4][n],
                                    F[2][n] + F[3][n]);
    d5[n] = dyngr::efl::D5FromPairs(c[5].U[sl] - c[0].U[sl], c[4].U[sl] - c[1].U[sl],
                                    c[3].U[sl] - c[2].U[sl]);
  }
}

template<int Dir>
void CheckPrimEntropyWave(const State &s, Tally &t15e) {
  const double p0 = Pressure(s.eos, s.rho, s.eps);
  AbsCell c[6];
  for (int q = 0; q < 6; ++q) {
    const double rho = s.rho*(1.0 + 0.05*std::sin(1.7*q + 0.4));
    const double eps = EpsFromP(s.eos, rho, p0);
    if (!ThermalOK(s.eos, rho, eps)) return;
    c[q] = MakeCell(s.eos, s.g, s.alpha, s.beta, rho, s.u, eps);
    if (!(c[q].cs2 > 0.0 && c[q].cs2 < 1.0)) return;
    c[q].p = p0;
  }
  double fho[5];
  HOFaceSpeeds sp;
  if (FaceFlux<Dir>(s.eos, c, fho, sp, true) != dyngr::efl::kHOFaceOK) return;
  double c6[5], d5[5];
  StencilSums<Dir>(c, c6, d5);
  double err = 0.0;
  for (int n = 0; n < 5; ++n) {
    err = std::max(err, std::fabs(fho[n] - (c6[n] - sp.a0*d5[n]/60.0)));
  }
  t15e.Add(err, 4.0*kEps*(NormInf(c6, 5) + sp.a0*NormInf(d5, 5)/60.0));
}

template<int Dir>
void CheckPrimLinear(const State &s, Tally &t15l) {
  if (s.w > 3.0 || s.cs2 < 0.01) return;
  const double p0 = Pressure(s.eos, s.rho, s.eps);
  const double um = std::sqrt(s.w*s.w - 1.0) + 0.1;
  double ratio[2];
  for (int it = 0; it < 2; ++it) {
    const double del = (it == 0) ? 1.0e-4 : 1.0e-5;
    AbsCell c[6];
    for (int q = 0; q < 6; ++q) {
      const double rho = s.rho*(1.0 + del*std::sin(2.1*q + 0.3));
      const double p = p0*(1.0 + del*std::sin(2.9*q + 1.9));
      const double u[3] = {s.u[0] + del*um*std::sin(3.7*q + 1.1),
                           s.u[1] + del*um*std::sin(1.3*q + 2.0),
                           s.u[2] + del*um*std::sin(4.9*q + 0.7)};
      const double eps = EpsFromP(s.eos, rho, p);
      if (!ThermalOK(s.eos, rho, eps)) return;
      c[q] = MakeCell(s.eos, s.g, s.alpha, s.beta, rho, u, eps);
      if (!(c[q].cs2 > 0.0 && c[q].cs2 < 1.0)) return;
    }
    double fp[5], fc[5], c6[5], d5[5];
    HOFaceSpeeds sp;
    if (FaceFlux<Dir>(s.eos, c, fp, sp, true) != dyngr::efl::kHOFaceOK) return;
    if (FaceFlux<Dir>(s.eos, c, fc, sp, false) != dyngr::efl::kHOFaceOK) return;
    StencilSums<Dir>(c, c6, d5);
    double dif = 0.0, dsz = 0.0;
    for (int n = 0; n < 5; ++n) {
      dif = std::max(dif, std::fabs(fp[n] - fc[n]));
      dsz = std::max(dsz, std::fabs(fc[n] - c6[n]));
    }
    if (!(dsz > 0.0)) return;
    ratio[it] = dif/dsz;
  }
  t15l.Add(ratio[1], std::max(0.2*ratio[0], 1.0e-8));
}

} // namespace

void ProblemGenerator::EFLEigenGRHD(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->pdyngr == nullptr || pin->GetString("mhd", "dyn_eos").compare("ideal") != 0) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "the EFL eigenstructure unit test needs dyn_grmhd with "
              << "mhd/dyn_eos = ideal"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto &eos = static_cast<dyngr::DynGRMHDPS<Primitive::IdealGas, Primitive::ResetFloor>*>(
                  pmbp->pdyngr)->eos;
  const int nmhd = pmbp->pmhd->nmhd;
  const int nstates = pin->GetOrAddInteger("problem", "nstates", 4000);
  const int seed = pin->GetOrAddInteger("problem", "seed", 20260921);
  std::mt19937_64 rng(seed);

  Tally t1r("T1  A r = lambda r, acoustic pair, 3 dirs (complex-step Jacobian)");
  Tally t1l("T1  l A = lambda l, acoustic pair, 3 dirs");
  Tally t2n("T2  |l.r - 1|, pair normalisation (dot-product round-off bound)");
  Tally t2x("T2  |l-.r+|, |l+.r-|, cross terms");
  Tally t2b("T2b axis flow, diagonal metric (B = 0): l+-[n] closed form");
  Tally t3("T3  rank-2 form with a = lambda reproduces A d");
  Tally t4("T4  same physics along x, y, z: identical results, bitwise");
  Tally t4g("T4  GatherMetric/GatherVector/Slot vs explicit cyclic relabelling");
  Tally t5c("T5  constant state: d5U = 0, C6 = F, D = 0, F_HO = F, bitwise");
  Tally t5m("T5  mirror symmetry: C6 -> C6, d5U -> -d5U, bitwise");
  Tally t5p("T5  C6 and d5 weights on polynomials of degree 0..5");
  Tally t6("T6  AcousticValid: cold, acausal, h <= 0, NaN, inf");
  Tally t7("T7  CellFluxGRHD == alpha sqrt(gamma) SingleStateFlux (LO), B = 0");
  Tally t8("T8  acoustic speeds == GetGRFastMagnetosonicSpeeds (LO), B = 0");
  Tally t9c("T9  HO face flux, constant state: F_HO == F, 3 dirs");
  Tally t9x("T9  HO face flux, same stencil along x, y, z: identical, bitwise");
  Tally t9m("T9  HO face flux, mirror x_n -> -x_n: F_HO -> P F_HO");
  Tally t9f("T9  HO face flux, face state = average of cells c-1 and c");
  Tally t10("T10 HO face flux, fifth order of the flux difference (>= 4.7)");
  Tally t11("T11 HO face flux, LO rules: non-finite speed, bad face state, det");
  Tally t12("T12 HO face flux, LF speeds are the maxima over all six cells");
  Tally t13("T13 HO face flux, D vs Jacobian projectors (W <= 3, cs2 >= 0.01)");
  Tally t14s("T14 HOCellTerms speeds vs alpha*Lambda - beta^n (EFLEigen)");
  Tally t14f("T14 HOCellTerms flux vs sqrt(det g) ConsFlux");
  Tally t15a("T15 primitive rows vs l . dU/dW (complex step; W <= 10, cs2 >= 1e-3)");
  Tally t15z("T15 primitive rows: rho component of l . dU/dW vanishes");
  Tally t15c("T15 HO face flux, primitive amplitudes, constant state: F_HO == F");
  Tally t15e("T15 HO face flux, primitive amplitudes, entropy wave: no acoustic part");
  Tally t15l("T15 HO face flux, primitive vs conserved amplitudes agree to O(delta)");

  const Real c2_gate = dyngr::efl::kC2Gate;
  int nused = 0, nattempt = 0;
  while (nused < nstates && nattempt < 50*nstates) {
    ++nattempt;
    const int dir = nattempt % 3;
    State s;
    if (!RandomState(rng, dir, s)) continue;
    if (!dyngr::efl::AcousticValid(s.h, s.cs2, s.kt, c2_gate)) continue;
    ++nused;
    for (int d = 0; d < 3; ++d) CheckEigen(s, d, t1r, t1l, t2n, t2x, t3, rng);
    CheckRotation(s, rng, t4, t4g);
    CheckConstantState(rng, t5c, t5m);
    CheckHOConstant<0>(s, t9c);
    CheckHOConstant<1>(s, t9c);
    CheckHOConstant<2>(s, t9c);
    CheckHORotation(s, t9x);
    CheckHOMirror(s, t9m);
    CheckHODissipation<0>(s, t13);
    CheckHODissipation<1>(s, t13);
    CheckHODissipation<2>(s, t13);
    CheckHOCellTerms<0>(s, t14s, t14f);
    CheckHOCellTerms<1>(s, t14s, t14f);
    CheckHOCellTerms<2>(s, t14s, t14f);
    CheckPrimRows<0>(s, t15a, t15z);
    CheckPrimRows<1>(s, t15a, t15z);
    CheckPrimRows<2>(s, t15a, t15z);
    CheckPrimConstant<0>(s, t15c);
    CheckPrimConstant<1>(s, t15c);
    CheckPrimConstant<2>(s, t15c);
    CheckPrimEntropyWave<0>(s, t15e);
    CheckPrimEntropyWave<1>(s, t15e);
    CheckPrimEntropyWave<2>(s, t15e);
    CheckPrimLinear<0>(s, t15l);
    CheckPrimLinear<1>(s, t15l);
    CheckPrimLinear<2>(s, t15l);
    if (s.eos.kind == 0) {
      State si = s;
      si.eos.G = pin->GetReal("mhd", "gamma");
      Real h, cs2, kt;
      Thermo(si.eos, si.rho, si.eps, h, cs2, kt);
      if (cs2 > 0.0 && cs2 < 1.0) {
        CheckAgainstLO<0>(eos, si, nmhd, t7, t8);
        CheckAgainstLO<1>(eos, si, nmhd, t7, t8);
        CheckAgainstLO<2>(eos, si, nmhd, t7, t8);
      }
    }
  }
  CheckValidity(t6);
  CheckWeights(t5p);
  CheckAxisFlow(rng, t2b);
  CheckHOOrder(t10);
  CheckHOStatus(t11);
  CheckHOEdgeSpeeds(t12);
  CheckHOFaceState(t9f);

  std::printf("\nEFL GRHD eigenstructure unit test: %d states (cs2 >= %.0e, W <= 50), "
              "seed %d\n", nused, c2_gate, seed);
  std::printf("  %-66s %8s   %10s   %6s\n", "check", "cases", "max err/tol", "fails");
  const Tally *all[] = {&t1r, &t1l, &t2n, &t2x, &t2b, &t3, &t4, &t4g, &t5c, &t5m, &t5p,
                        &t6, &t7, &t8, &t9c, &t9x, &t9m, &t9f, &t10, &t11, &t12, &t13,
                        &t14s, &t14f, &t15a, &t15z, &t15c, &t15e, &t15l};
  int nfail = 0;
  for (const Tally *t : all) {
    t->Print();
    nfail += t->nfail + ((t->n == 0) ? 1 : 0);
  }
  if (nfail != 0) {
    std::printf("EFL GRHD eigenstructure unit test: FAILED (%d failures)\n", nfail);
    std::exit(EXIT_FAILURE);
  }
  std::printf("EFL GRHD eigenstructure unit test: ALL CHECKS PASSED\n\n");

  pmbp->padm->SetADMVariables(pmbp);
}
