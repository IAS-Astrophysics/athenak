#ifndef DYN_GRMHD_EFL_EIGEN_SRMHD_DOT_HPP_
#define DYN_GRMHD_EFL_EIGEN_SRMHD_DOT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "athena.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_state.hpp"
#include "dyn_grmhd/efl/eigen/srmhd_R.hpp"
#include "dyn_grmhd/efl/eigen/lu7.hpp"

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define EFL_SRMHD_ROLLED _Pragma("unroll 1")
#else
#define EFL_SRMHD_ROLLED
#endif

namespace dyngr {
namespace efl {
namespace srmhd {

struct DotGroupPlan {
  unsigned need;
  int l0, ln, r0, rn;
};

KOKKOS_FORCEINLINE_FUNCTION
void DotGroups(const unsigned full6, const Real c[7], DotGroupPlan &gp) {
  unsigned need = 0u;
  need |= (c[0] != 0.0) ? 1u : 0u;
  need |= (c[1] != 0.0) ? 2u : 0u;
  need |= (c[2] != 0.0) ? 4u : 0u;
  need |= (c[4] != 0.0) ? 16u : 0u;
  need |= (c[5] != 0.0) ? 32u : 0u;
  need |= (c[6] != 0.0) ? 64u : 0u;
  gp.need = need;
  const bool k0 = (full6 & 1u) != 0u, k1 = (full6 & 2u) != 0u;
  const bool k4 = (full6 & 16u) != 0u, k5 = (full6 & 32u) != 0u;
  const unsigned runl = (k0 ? 3u : 0u) | (k1 ? 6u : 0u);
  const unsigned runr = (k4 ? 48u : 0u) | (k5 ? 96u : 0u);
  const unsigned reml = runl & need;
  const unsigned remr = runr & need;
  const bool gl = (reml == 3u) || (reml == 6u) || (reml == 7u);
  const bool gr = (remr == 48u) || (remr == 96u) || (remr == 112u);
  gp.l0 = (gl && (reml & 1u) == 0u) ? 1 : 0;
  gp.ln = gl ? ((reml == 7u) ? 3 : 2) : 0;
  gp.r0 = (gr && (remr & 16u) == 0u) ? 5 : 4;
  gp.rn = gr ? ((remr == 112u) ? 3 : 2) : 0;
}

KOKKOS_FORCEINLINE_FUNCTION
Real Dot7(const Real x[7], const Real y[7]) {
  Real s = x[0]*y[0];
  EFL_SRMHD_UNROLL
  for (int i = 1; i < 7; ++i) s = s + x[i]*y[i];
  return s;
}

KOKKOS_FORCEINLINE_FUNCTION
void EntropyRow(const LocalState &s, Real le[7]) {
  le[0] = s.h - s.w;
  le[1] = s.u[0];
  le[2] = s.u[1];
  le[3] = s.u[2];
  le[4] = -s.w;
  le[5] = s.b[1];
  le[6] = s.b[2];
}

KOKKOS_FORCEINLINE_FUNCTION
void WaveRow(const LocalState &s, const WaveCov &cov, Real rho[7], Real &th) {
  rho[0] = cov.dp/s.rho - cov.du0;
  rho[1] = cov.du[0];
  rho[2] = cov.du[1];
  rho[3] = cov.du[2];
  rho[4] = -cov.du0;
  rho[5] = cov.db2;
  rho[6] = cov.db3;
  th = s.kt*cov.dp/(s.rho*s.h*s.cs2);
}

template <class GroupStash, bool kExactQe, int kBase>
KOKKOS_FORCEINLINE_FUNCTION
int DotSide(const LocalState &s, const RFace &rf, const QuarticInv &qf, const Real lam[7],
            const Real c[7], const Real amax, const unsigned need, const int g0,
            const int gn, const Real w[7], const Real lew, const Real le2,
            GroupStash &gst, Real z[7], Real &qe, int &flags) {
  static_assert(kBase == 0 || kBase == 4, "DotSide: kBase is 0 or 4");
  constexpr Real kErrLo2 = kErrLo*kErrLo;
  const Real sig = (kBase == 0) ? rf.sig1 : rf.sig5;
  Real num_s[3] = {0.0, 0.0, 0.0};
  Real den_s[3] = {1.0, 1.0, 1.0};
  Real col[7], rho[7];
  EFL_SRMHD_UNROLL
  for (int j = 0; j < 3; ++j) {
    const int m = kBase + j;
    if (((need >> m) & 1u) == 0u) continue;
    WaveCov cov;
    const int stc = BuildColumn<true>(m, lam[m], (rf.branchA >> m) & 1, sig, rf, s, qf,
                                      col, cov, flags);
    if (stc != kSROK) return kSRColumn;
    Real th;
    WaveRow(s, cov, rho, th);
    const Real num = Dot7(rho, w) - th*lew;
    const Real den = Dot7(rho, col);
    if (!(den > 0.0) || !Kokkos::isfinite(num)) return kSRColumn;
    const Real n2 = Dot7(rho, rho) + th*th*le2;
    const Real en = Kokkos::fabs(c[m])*kEps;
    const Real ed = amax*den;
    if (kExactQe || (en*en*n2 > kErrLo2*(ed*ed))) {
      const Real qm = en*Kokkos::sqrt(n2)/ed;
      qe = (qm > qe) ? qm : qe;
    }
    const bool member = (gn > 0) && (m >= g0) && (m < g0 + gn);
    if (!member) {
      const Real t = c[m]*(num/den);
      EFL_SRMHD_UNROLL
      for (int n = 0; n < 7; ++n) z[n] = z[n] + t*col[n];
    } else {
      num_s[j] = num;
      den_s[j] = den;
      if (j != 2) gst.store(m - g0, col, rho);
    }
  }
  if (gn < 2) return kSROK;
  const bool first = (g0 == kBase);
  const Real nm0 = first ? num_s[0] : num_s[1];
  const Real nm1 = first ? num_s[1] : num_s[2];
  const Real nm2 = num_s[2];
  const Real dn0 = first ? den_s[0] : den_s[1];
  const Real dn1 = first ? den_s[1] : den_s[2];
  const Real dn2 = den_s[2];
  const Real cm0 = first ? c[kBase] : c[kBase + 1];
  const Real cm1 = first ? c[kBase + 1] : c[kBase + 2];
  const Real cm2 = c[kBase + 2];
  const bool three = (gn == 3);
  Real mc[3][7], mr[3][7];
  gst.load(0, mc[0], mr[0]);
  if (first) {
    gst.load(1, mc[1], mr[1]);
  } else {
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) {
      mc[1][n] = col[n];
      mr[1][n] = rho[n];
    }
  }
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) {
    mc[2][n] = three ? col[n] : 0.0;
    mr[2][n] = three ? rho[n] : 0.0;
  }
  const Real rn0 = 1.0/dn0;
  const Real rn1 = 1.0/dn1;
  const Real rn2 = three ? 1.0/dn2 : 1.0;
  LUN<3> f;
  f.a[0][0] = dn0*rn0;
  f.a[0][1] = Dot7(mr[0], mc[1])*rn0;
  f.a[1][0] = Dot7(mr[1], mc[0])*rn1;
  f.a[1][1] = dn1*rn1;
  f.a[0][2] = three ? Dot7(mr[0], mc[2])*rn0 : 0.0;
  f.a[1][2] = three ? Dot7(mr[1], mc[2])*rn1 : 0.0;
  f.a[2][0] = three ? Dot7(mr[2], mc[0])*rn2 : 0.0;
  f.a[2][1] = three ? Dot7(mr[2], mc[1])*rn2 : 0.0;
  f.a[2][2] = three ? dn2*rn2 : 1.0;
  Real al[3];
  al[0] = nm0*rn0;
  al[1] = nm1*rn1;
  al[2] = three ? nm2*rn2 : 0.0;
  Real q;
  if (Factor<3>(f, q) != kLUOK) return kSRSingular;
  Solve<3>(f, al);
  if (!Kokkos::isfinite(al[0]) || !Kokkos::isfinite(al[1]) ||
      !Kokkos::isfinite(al[2])) {
    return kSRSingular;
  }
  const Real t0 = cm0*al[0];
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) z[n] = z[n] + t0*mc[0][n];
  const Real t1 = cm1*al[1];
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) z[n] = z[n] + t1*mc[1][n];
  if (three) {
    const Real t2 = cm2*al[2];
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) z[n] = z[n] + t2*mc[2][n];
  }
  return kSROK;
}

KOKKOS_FORCEINLINE_FUNCTION
Real SelectSlot(const Real x[7], const int m) {
  return (m == 0) ? x[0] : (m == 1) ? x[1] : (m == 2) ? x[2] : (m == 3) ? x[3] :
         (m == 4) ? x[4] : (m == 5) ? x[5] : x[6];
}

template <class GroupStash, bool kExactQe>
KOKKOS_FORCEINLINE_FUNCTION
int DotDissipationRolled(const LocalState &s, const RFace &rf, const QuarticInv &qf,
                         const Real lam[7], const Real c[7], const Real amax,
                         const DotGroupPlan &gp, const Real w[7], const Real lew,
                         const Real le2, GroupStash &gst, Real z[7], Real &qe,
                         int &flags) {
  constexpr Real kErrLo2 = kErrLo*kErrLo;
  EFL_SRMHD_UNROLL
  for (int n = 0; n < 7; ++n) z[n] = 0.0;
  qe = 0.0;
  Real ns0 = 0.0, ns1 = 0.0, ns2 = 0.0;
  Real ds0 = 1.0, ds1 = 1.0, ds2 = 1.0;
  Real col[7], rho[7];
  EFL_SRMHD_ROLLED
  for (int idx = 0; idx < 6; ++idx) {
    const bool right = (idx >= 3);
    const int j = right ? idx - 3 : idx;
    const int base = right ? 4 : 0;
    const int m = base + j;
    const Real sig = right ? rf.sig5 : rf.sig1;
    const int g0 = right ? gp.r0 : gp.l0;
    const int gn = right ? gp.rn : gp.ln;
    if (j == 0) {
      ns0 = 0.0;  ns1 = 0.0;  ns2 = 0.0;
      ds0 = 1.0;  ds1 = 1.0;  ds2 = 1.0;
    }
    if (((gp.need >> m) & 1u) != 0u) {
      const Real lam_m = SelectSlot(lam, m);
      const Real c_m = SelectSlot(c, m);
      WaveCov cov;
      const int stc = BuildColumn<true>(m, lam_m, (rf.branchA >> m) & 1, sig, rf, s, qf,
                                        col, cov, flags);
      if (stc != kSROK) return kSRColumn;
      Real th;
      WaveRow(s, cov, rho, th);
      const Real num = Dot7(rho, w) - th*lew;
      const Real den = Dot7(rho, col);
      if (!(den > 0.0) || !Kokkos::isfinite(num)) return kSRColumn;
      const Real n2 = Dot7(rho, rho) + th*th*le2;
      const Real en = Kokkos::fabs(c_m)*kEps;
      const Real ed = amax*den;
      if (kExactQe || (en*en*n2 > kErrLo2*(ed*ed))) {
        const Real qm = en*Kokkos::sqrt(n2)/ed;
        qe = (qm > qe) ? qm : qe;
      }
      const bool member = (gn > 0) && (m >= g0) && (m < g0 + gn);
      if (!member) {
        const Real t = c_m*(num/den);
        EFL_SRMHD_UNROLL
        for (int n = 0; n < 7; ++n) z[n] = z[n] + t*col[n];
      } else {
        ns0 = (j == 0) ? num : ns0;
        ns1 = (j == 1) ? num : ns1;
        ns2 = (j == 2) ? num : ns2;
        ds0 = (j == 0) ? den : ds0;
        ds1 = (j == 1) ? den : ds1;
        ds2 = (j == 2) ? den : ds2;
        if (j != 2) gst.store(m - g0, col, rho);
      }
    }
    if (j == 2 && gn >= 2) {
      const bool first = (g0 == base);
      const Real nm0 = first ? ns0 : ns1;
      const Real nm1 = first ? ns1 : ns2;
      const Real nm2 = ns2;
      const Real dn0 = first ? ds0 : ds1;
      const Real dn1 = first ? ds1 : ds2;
      const Real dn2 = ds2;
      const Real cb0 = SelectSlot(c, base);
      const Real cb1 = SelectSlot(c, base + 1);
      const Real cb2 = SelectSlot(c, base + 2);
      const Real cm0 = first ? cb0 : cb1;
      const Real cm1 = first ? cb1 : cb2;
      const Real cm2 = cb2;
      const bool three = (gn == 3);
      Real mc[3][7], mr[3][7];
      gst.load(0, mc[0], mr[0]);
      if (first) {
        gst.load(1, mc[1], mr[1]);
      } else {
        EFL_SRMHD_UNROLL
        for (int n = 0; n < 7; ++n) {
          mc[1][n] = col[n];
          mr[1][n] = rho[n];
        }
      }
      EFL_SRMHD_UNROLL
      for (int n = 0; n < 7; ++n) {
        mc[2][n] = three ? col[n] : 0.0;
        mr[2][n] = three ? rho[n] : 0.0;
      }
      const Real rn0 = 1.0/dn0;
      const Real rn1 = 1.0/dn1;
      const Real rn2 = three ? 1.0/dn2 : 1.0;
      LUN<3> f;
      f.a[0][0] = dn0*rn0;
      f.a[0][1] = Dot7(mr[0], mc[1])*rn0;
      f.a[1][0] = Dot7(mr[1], mc[0])*rn1;
      f.a[1][1] = dn1*rn1;
      f.a[0][2] = three ? Dot7(mr[0], mc[2])*rn0 : 0.0;
      f.a[1][2] = three ? Dot7(mr[1], mc[2])*rn1 : 0.0;
      f.a[2][0] = three ? Dot7(mr[2], mc[0])*rn2 : 0.0;
      f.a[2][1] = three ? Dot7(mr[2], mc[1])*rn2 : 0.0;
      f.a[2][2] = three ? dn2*rn2 : 1.0;
      Real al[3];
      al[0] = nm0*rn0;
      al[1] = nm1*rn1;
      al[2] = three ? nm2*rn2 : 0.0;
      Real q;
      if (Factor<3>(f, q) != kLUOK) return kSRSingular;
      Solve<3>(f, al);
      if (!Kokkos::isfinite(al[0]) || !Kokkos::isfinite(al[1]) ||
          !Kokkos::isfinite(al[2])) {
        return kSRSingular;
      }
      const Real t0 = cm0*al[0];
      EFL_SRMHD_UNROLL
      for (int n = 0; n < 7; ++n) z[n] = z[n] + t0*mc[0][n];
      const Real t1 = cm1*al[1];
      EFL_SRMHD_UNROLL
      for (int n = 0; n < 7; ++n) z[n] = z[n] + t1*mc[1][n];
      if (three) {
        const Real t2 = cm2*al[2];
        EFL_SRMHD_UNROLL
        for (int n = 0; n < 7; ++n) z[n] = z[n] + t2*mc[2][n];
      }
    }
  }
  return kSROK;
}

template <class GroupStash, bool kExactQe = false, bool kRolled = false>
KOKKOS_FORCEINLINE_FUNCTION
int DotDissipation(const LocalState &s, const RFace &rf, const QuarticInv &qf,
                   const Real lam[7], const Real c[7], const Real amax,
                   const DotGroupPlan &gp, const Real w[7], const Real le[7],
                   const Real lew, const Real le2, GroupStash &gst, Real z[7], Real &qe,
                   int &flags) {
  (void)le;
  if constexpr (kRolled) {
    return DotDissipationRolled<GroupStash, kExactQe>(s, rf, qf, lam, c, amax, gp, w, lew,
                                                      le2, gst, z, qe, flags);
  } else {
    EFL_SRMHD_UNROLL
    for (int n = 0; n < 7; ++n) z[n] = 0.0;
    qe = 0.0;
    const int stl = DotSide<GroupStash, kExactQe, 0>(s, rf, qf, lam, c, amax, gp.need,
                                                     gp.l0, gp.ln, w, lew, le2, gst, z,
                                                     qe, flags);
    if (stl != kSROK) return stl;
    return DotSide<GroupStash, kExactQe, 4>(s, rf, qf, lam, c, amax, gp.need, gp.r0,
                                            gp.rn, w, lew, le2, gst, z, qe, flags);
  }
}

} // namespace srmhd
} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EIGEN_SRMHD_DOT_HPP_
