//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ideal_c2p_hlld.cpp
//  \brief Unit test for SingleC2P_IdealMHD/Hyd entropy-floor guard and HLLD wave-fan
//  branches.

#include <float.h>
#include <math.h>
#include <cstdlib>
#include <cstring>
#include <iostream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "eos/ideal_c2p_mhd.hpp"
#include "mhd/rsolvers/hlld_mhd.hpp"

namespace {

// Direct reference C2P with unconditional pow(w.d, gm1) for regression checking.
void RefSingleC2P(MHDCons1D &u, const EOS_Data &eos, bool is_mhd,
                  HydPrim1D &w, bool &df, bool &ef, bool &tf) {
  const Real b2 = is_mhd ? (SQR(u.bx) + SQR(u.by) + SQR(u.bz)) : static_cast<Real>(0.0);
  const Real dfloor_ = is_mhd ? fmax(eos.dfloor, b2/eos.sigma_max) : eos.dfloor;
  Real efloor = eos.pfloor/(eos.gamma - 1.0);
  Real tfloor = eos.tfloor;
  Real sfloor = eos.sfloor;
  Real gm1 = eos.gamma - 1.0;

  if (u.d < dfloor_) {
    u.d = dfloor_;
    df = true;
  }
  w.d = u.d;
  Real di = 1.0/u.d;
  w.vx = di*u.mx;
  w.vy = di*u.my;
  w.vz = di*u.mz;

  Real e_k = 0.5*di*(SQR(u.mx) + SQR(u.my) + SQR(u.mz));
  Real e_m = is_mhd ? static_cast<Real>(0.5)*b2 : static_cast<Real>(0.0);
  w.e = (u.e - e_k - e_m);
  if (w.e < efloor) {
    w.e = efloor;
    u.e = efloor + e_k + e_m;
    ef = true;
  }
  if (gm1*w.e*di < tfloor) {
    w.e = w.d*tfloor/gm1;
    u.e = w.e + e_k + e_m;
    tf = true;
  }
  Real spe_over_eps = gm1/pow(w.d, gm1);
  Real spe = spe_over_eps*w.e*di;
  if (spe <= sfloor) {
    w.e = w.d*sfloor/spe_over_eps;
    ef = true;
  }
}

// Direct eager 4-state reference HLLD solver for regression checking.
void RefHLLDAdiabatic(const EOS_Data &eos,
                      Real wl_idn, Real wl_ivx, Real wl_ivy, Real wl_ivz,
                      Real wl_ipr, Real wl_iby, Real wl_ibz,
                      Real wr_idn, Real wr_ivx, Real wr_ivy, Real wr_ivz,
                      Real wr_ipr, Real wr_iby, Real wr_ibz,
                      Real bxi, MHDCons1D &flxi) {
  Real gm1 = eos.gamma - 1.0;
  Real igm1 = 1.0/gm1;
  Real bxsq = bxi*bxi;
  Real pbl = 0.5*(bxsq + (SQR(wl_iby) + SQR(wl_ibz)));
  Real pbr = 0.5*(bxsq + (SQR(wr_iby) + SQR(wr_ibz)));
  Real kel = 0.5*wl_idn*(SQR(wl_ivx) + (SQR(wl_ivy) + SQR(wl_ivz)));
  Real ker = 0.5*wr_idn*(SQR(wr_ivx) + (SQR(wr_ivy) + SQR(wr_ivz)));

  MHDCons1D ul, ur;
  ul.d = wl_idn; ul.mx = wl_ivx*ul.d; ul.my = wl_ivy*ul.d; ul.mz = wl_ivz*ul.d;
  ul.e = wl_ipr*igm1 + kel + pbl; ul.by = wl_iby; ul.bz = wl_ibz;
  ur.d = wr_idn; ur.mx = wr_ivx*ur.d; ur.my = wr_ivy*ur.d; ur.mz = wr_ivz*ur.d;
  ur.e = wr_ipr*igm1 + ker + pbr; ur.by = wr_iby; ur.bz = wr_ibz;

  Real cfl = eos.IdealMHDFastSpeed(wl_idn, wl_ipr, bxi, wl_iby, wl_ibz);
  Real cfr = eos.IdealMHDFastSpeed(wr_idn, wr_ipr, bxi, wr_iby, wr_ibz);
  Real spd[5];
  spd[0] = fmin(wl_ivx - cfl, wr_ivx - cfr);
  spd[4] = fmax(wl_ivx + cfl, wr_ivx + cfr);

  Real ptl = wl_ipr + pbl;
  Real ptr = wr_ipr + pbr;
  MHDCons1D fl, fr;
  fl.d  = ul.mx;
  fl.mx = ul.mx*wl_ivx + ptl - bxsq;
  fl.my = ul.my*wl_ivx - bxi*ul.by;
  fl.mz = ul.mz*wl_ivx - bxi*ul.bz;
  fl.e  = wl_ivx*(ul.e + ptl - bxsq) - bxi*(wl_ivy*ul.by + wl_ivz*ul.bz);
  fl.by = ul.by*wl_ivx - bxi*wl_ivy;
  fl.bz = ul.bz*wl_ivx - bxi*wl_ivz;

  fr.d  = ur.mx;
  fr.mx = ur.mx*wr_ivx + ptr - bxsq;
  fr.my = ur.my*wr_ivx - bxi*ur.by;
  fr.mz = ur.mz*wr_ivx - bxi*ur.bz;
  fr.e  = wr_ivx*(ur.e + ptr - bxsq) - bxi*(wr_ivy*ur.by + wr_ivz*ur.bz);
  fr.by = ur.by*wr_ivx - bxi*wr_ivy;
  fr.bz = ur.bz*wr_ivx - bxi*wr_ivz;

  Real sdl = spd[0] - wl_ivx;
  Real sdr = spd[4] - wr_ivx;
  spd[2] = (sdr*ur.mx - sdl*ul.mx + (ptl - ptr))/(sdr*ur.d - sdl*ul.d);
  Real sdml = spd[0] - spd[2];
  Real sdmr = spd[4] - spd[2];
  Real sdml_inv = 1.0/sdml;
  Real sdmr_inv = 1.0/sdmr;

  MHDCons1D ulst, uldst, urdst, urst;
  ulst.d = ul.d * sdl * sdml_inv;
  urst.d = ur.d * sdr * sdmr_inv;
  Real ulst_d_inv = 1.0/ulst.d;
  Real urst_d_inv = 1.0/urst.d;
  Real sqrtdl = sqrt(ulst.d);
  Real sqrtdr = sqrt(urst.d);
  spd[1] = spd[2] - fabs(bxi)/sqrtdl;
  spd[3] = spd[2] + fabs(bxi)/sqrtdr;

  Real ptstl = ptl + ul.d*sdl*(spd[2] - wl_ivx);
  Real ptstr = ptr + ur.d*sdr*(spd[2] - wr_ivx);
  Real ptst = 0.5*(ptstr + ptstl);

  ulst.mx = ulst.d * spd[2];
  if (fabs(ul.d*sdl*sdml - bxsq) < (HLLD_SMALL_NUMBER)*ptst) {
    ulst.my = ulst.d * wl_ivy;
    ulst.mz = ulst.d * wl_ivz;
    ulst.by = ul.by;
    ulst.bz = ul.bz;
  } else {
    Real tmp = bxi*(sdl - sdml)/(ul.d*sdl*sdml - bxsq);
    ulst.my = ulst.d * (wl_ivy - ul.by*tmp);
    ulst.mz = ulst.d * (wl_ivz - ul.bz*tmp);
    tmp = (ul.d*SQR(sdl) - bxsq)/(ul.d*sdl*sdml - bxsq);
    ulst.by = ul.by * tmp;
    ulst.bz = ul.bz * tmp;
  }
  Real vbstl = (ulst.mx*bxi + (ulst.my*ulst.by + ulst.mz*ulst.bz))*ulst_d_inv;
  ulst.e = (sdl*ul.e - ptl*wl_ivx + ptst*spd[2] +
            bxi*(wl_ivx*bxi + (wl_ivy*ul.by + wl_ivz*ul.bz) - vbstl))*sdml_inv;

  urst.mx = urst.d * spd[2];
  if (fabs(ur.d*sdr*sdmr - bxsq) < (HLLD_SMALL_NUMBER)*ptst) {
    urst.my = urst.d * wr_ivy;
    urst.mz = urst.d * wr_ivz;
    urst.by = ur.by;
    urst.bz = ur.bz;
  } else {
    Real tmp = bxi*(sdr - sdmr)/(ur.d*sdr*sdmr - bxsq);
    urst.my = urst.d * (wr_ivy - ur.by*tmp);
    urst.mz = urst.d * (wr_ivz - ur.bz*tmp);
    tmp = (ur.d*SQR(sdr) - bxsq)/(ur.d*sdr*sdmr - bxsq);
    urst.by = ur.by * tmp;
    urst.bz = ur.bz * tmp;
  }
  Real vbstr = (urst.mx*bxi + (urst.my*urst.by + urst.mz*urst.bz))*urst_d_inv;
  urst.e = (sdr*ur.e - ptr*wr_ivx + ptst*spd[2] +
            bxi*(wr_ivx*bxi + (wr_ivy*ur.by + wr_ivz*ur.bz) - vbstr))*sdmr_inv;

  if (0.5*bxsq < (HLLD_SMALL_NUMBER)*ptst) {
    uldst = ulst;
    urdst = urst;
  } else {
    Real invsumd = 1.0/(sqrtdl + sqrtdr);
    Real bxsig = (bxi > 0.0 ? 1.0 : -1.0);
    uldst.d = ulst.d; urdst.d = urst.d;
    uldst.mx = ulst.mx; urdst.mx = urst.mx;
    Real tmp = invsumd*(sqrtdl*(ulst.my*ulst_d_inv) + sqrtdr*(urst.my*urst_d_inv) +
                        bxsig*(urst.by - ulst.by));
    uldst.my = uldst.d * tmp; urdst.my = urdst.d * tmp;
    tmp = invsumd*(sqrtdl*(ulst.mz*ulst_d_inv) + sqrtdr*(urst.mz*urst_d_inv) +
                   bxsig*(urst.bz - ulst.bz));
    uldst.mz = uldst.d * tmp; urdst.mz = urdst.d * tmp;
    tmp = invsumd*(sqrtdl*urst.by + sqrtdr*ulst.by +
                   bxsig*sqrtdl*sqrtdr*((urst.my*urst_d_inv) - (ulst.my*ulst_d_inv)));
    uldst.by = urdst.by = tmp;
    tmp = invsumd*(sqrtdl*urst.bz + sqrtdr*ulst.bz +
                   bxsig*sqrtdl*sqrtdr*((urst.mz*urst_d_inv) - (ulst.mz*ulst_d_inv)));
    uldst.bz = urdst.bz = tmp;
    tmp = spd[2]*bxi + (uldst.my*uldst.by + uldst.mz*uldst.bz)/uldst.d;
    uldst.e = ulst.e - sqrtdl*bxsig*(vbstl - tmp);
    urdst.e = urst.e + sqrtdr*bxsig*(vbstr - tmp);
  }

  uldst.d  = spd[1]*(uldst.d  - ulst.d);
  uldst.mx = spd[1]*(uldst.mx - ulst.mx);
  uldst.my = spd[1]*(uldst.my - ulst.my);
  uldst.mz = spd[1]*(uldst.mz - ulst.mz);
  uldst.e  = spd[1]*(uldst.e  - ulst.e);
  uldst.by = spd[1]*(uldst.by - ulst.by);
  uldst.bz = spd[1]*(uldst.bz - ulst.bz);

  ulst.d  = spd[0]*(ulst.d  - ul.d);
  ulst.mx = spd[0]*(ulst.mx - ul.mx);
  ulst.my = spd[0]*(ulst.my - ul.my);
  ulst.mz = spd[0]*(ulst.mz - ul.mz);
  ulst.e  = spd[0]*(ulst.e  - ul.e);
  ulst.by = spd[0]*(ulst.by - ul.by);
  ulst.bz = spd[0]*(ulst.bz - ul.bz);

  urdst.d  = spd[3]*(urdst.d  - urst.d);
  urdst.mx = spd[3]*(urdst.mx - urst.mx);
  urdst.my = spd[3]*(urdst.my - urst.my);
  urdst.mz = spd[3]*(urdst.mz - urst.mz);
  urdst.e  = spd[3]*(urdst.e  - urst.e);
  urdst.by = spd[3]*(urdst.by - urst.by);
  urdst.bz = spd[3]*(urdst.bz - urst.bz);

  urst.d  = spd[4]*(urst.d  - ur.d);
  urst.mx = spd[4]*(urst.mx - ur.mx);
  urst.my = spd[4]*(urst.my - ur.my);
  urst.mz = spd[4]*(urst.mz - ur.mz);
  urst.e  = spd[4]*(urst.e  - ur.e);
  urst.by = spd[4]*(urst.by - ur.by);
  urst.bz = spd[4]*(urst.bz - ur.bz);

  if (spd[0] >= 0.0) {
    flxi = fl;
  } else if (spd[4] <= 0.0) {
    flxi = fr;
  } else if (spd[1] >= 0.0) {
    flxi.d  = fl.d  + ulst.d;   flxi.mx = fl.mx + ulst.mx;
    flxi.my = fl.my + ulst.my;  flxi.mz = fl.mz + ulst.mz;
    flxi.e  = fl.e  + ulst.e;   flxi.by = fl.by + ulst.by;
    flxi.bz = fl.bz + ulst.bz;
  } else if (spd[2] >= 0.0) {
    flxi.d  = fl.d  + ulst.d  + uldst.d;   flxi.mx = fl.mx + ulst.mx + uldst.mx;
    flxi.my = fl.my + ulst.my + uldst.my;  flxi.mz = fl.mz + ulst.mz + uldst.mz;
    flxi.e  = fl.e  + ulst.e  + uldst.e;   flxi.by = fl.by + ulst.by + uldst.by;
    flxi.bz = fl.bz + ulst.bz + uldst.bz;
  } else if (spd[3] > 0.0) {
    flxi.d  = fr.d  + urst.d  + urdst.d;   flxi.mx = fr.mx + urst.mx + urdst.mx;
    flxi.my = fr.my + urst.my + urdst.my;  flxi.mz = fr.mz + urst.mz + urdst.mz;
    flxi.e  = fr.e  + urst.e  + urdst.e;   flxi.by = fr.by + urst.by + urdst.by;
    flxi.bz = fr.bz + urst.bz + urdst.bz;
  } else {
    flxi.d  = fr.d  + urst.d;   flxi.mx = fr.mx + urst.mx;
    flxi.my = fr.my + urst.my;  flxi.mz = fr.mz + urst.mz;
    flxi.e  = fr.e  + urst.e;   flxi.by = fr.by + urst.by;
    flxi.bz = fr.bz + urst.bz;
  }
}

bool NearEqual(Real a, Real b) {
  if (std::memcmp(&a, &b, sizeof(Real)) == 0) return true;
  Real tol = static_cast<Real>(1.0e-12) * fmax(static_cast<Real>(1.0),
                                               fmax(fabs(a), fabs(b)));
  return fabs(a - b) <= tol;
}

}  // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::IdealC2PHLLD()
//! \brief Unit test verifying SingleC2P_IdealMHD/Hyd and HLLD across all branches.

void ProblemGenerator::IdealC2PHLLD(ParameterInput *pin, const bool restart) {
  // 1. Test SingleC2P_IdealMHD and SingleC2P_IdealHyd across gamma, sfloor, d, mult,
  //    and tfloor interactions.
  const double gammas[] = {1.01, 4.0/3.0, 1.4, 5.0/3.0, 2.0, 2.5, 3.0};
  const double sfloors[] = {0.0, static_cast<double>(FLT_MIN), 1.0e-6, 1.0, 10.0};
  const double ds[] = {1.0e-6, 0.25, 1.0, 2.5, 100.0};
  const double mults[] = {0.5, 0.999, 1.001, 1.999, 2.001, 10.0};

  for (double g : gammas) {
    double gm1 = g - 1.0;
    for (double sf : sfloors) {
      EOS_Data eos{};
      eos.gamma = static_cast<Real>(g);
      eos.iso_cs = 0.0;
      eos.is_ideal = true;
      eos.dfloor = static_cast<Real>(FLT_MIN);
      eos.pfloor = static_cast<Real>(FLT_MIN);
      eos.tfloor = static_cast<Real>(FLT_MIN);
      eos.sfloor = static_cast<Real>(sf);
      eos.sigma_max = static_cast<Real>(FLT_MAX);

      for (double d : ds) {
        double exact_e = (sf > 0.0) ? (d * sf * pow(d, gm1) / gm1) : 1.0e-4;
        for (double mult : mults) {
          double eint = exact_e * mult;
          MHDCons1D um{};
          um.d = static_cast<Real>(d);
          um.mx = static_cast<Real>(d * 0.25);
          um.my = static_cast<Real>(d * -0.15);
          um.mz = static_cast<Real>(d * 0.05);
          um.bx = static_cast<Real>(0.2);
          um.by = static_cast<Real>(-0.1);
          um.bz = static_cast<Real>(0.05);
          um.e = static_cast<Real>(eint + 0.5*d*(0.0625 + 0.0225 + 0.0025) +
                                   0.5*(0.04 + 0.01 + 0.0025));
          MHDCons1D um_ref = um;
          HydPrim1D wm{}, wm_ref{};
          bool df1 = false, ef1 = false, tf1 = false;
          bool df2 = false, ef2 = false, tf2 = false;
          SingleC2P_IdealMHD(um, eos, wm, df1, ef1, tf1);
          RefSingleC2P(um_ref, eos, true, wm_ref, df2, ef2, tf2);
          if (!NearEqual(wm.d, wm_ref.d) || !NearEqual(wm.e, wm_ref.e) ||
              !NearEqual(um.e, um_ref.e) || df1 != df2 || ef1 != ef2 || tf1 != tf2) {
            std::cerr << "IdealC2P MHD mismatch g=" << g << " sf=" << sf
                      << " d=" << d << " mult=" << mult << std::endl;
            std::exit(EXIT_FAILURE);
          }

          HydCons1D uh{um.d, um.mx, um.my, um.mz,
                       static_cast<Real>(eint + 0.5*d*(0.0625 + 0.0225 + 0.0025))};
          MHDCons1D uh_ref{uh.d, uh.mx, uh.my, uh.mz, uh.e, 0.0, 0.0, 0.0};
          HydPrim1D wh{}, wh_ref{};
          df1 = ef1 = tf1 = false;
          df2 = ef2 = tf2 = false;
          SingleC2P_IdealHyd(uh, eos, wh, df1, ef1, tf1);
          RefSingleC2P(uh_ref, eos, false, wh_ref, df2, ef2, tf2);
          if (!NearEqual(wh.d, wh_ref.d) || !NearEqual(wh.e, wh_ref.e) ||
              !NearEqual(uh.e, uh_ref.e) || df1 != df2 || ef1 != ef2 || tf1 != tf2) {
            std::cerr << "IdealC2P Hyd mismatch g=" << g << " sf=" << sf
                      << " d=" << d << " mult=" << mult << std::endl;
            std::exit(EXIT_FAILURE);
          }
        }
      }
    }
  }

  // Temperature-floor + entropy-floor interaction check
  {
    EOS_Data eos{};
    eos.gamma = static_cast<Real>(5.0/3.0);
    eos.is_ideal = true;
    eos.dfloor = static_cast<Real>(FLT_MIN);
    eos.pfloor = static_cast<Real>(FLT_MIN);
    eos.tfloor = static_cast<Real>(0.25);
    eos.sfloor = static_cast<Real>(0.5);
    eos.sigma_max = static_cast<Real>(FLT_MAX);
    const double test_ds[] = {0.2, 1.0, 4.0};
    for (double d : test_ds) {
      MHDCons1D um{static_cast<Real>(d), 0.0, 0.0, 0.0, static_cast<Real>(1.0e-20),
                   0.0, 0.0, 0.0};
      MHDCons1D um_ref = um;
      HydPrim1D wm{}, wm_ref{};
      bool df1 = false, ef1 = false, tf1 = false;
      bool df2 = false, ef2 = false, tf2 = false;
      SingleC2P_IdealMHD(um, eos, wm, df1, ef1, tf1);
      RefSingleC2P(um_ref, eos, true, wm_ref, df2, ef2, tf2);
      if (!NearEqual(wm.e, wm_ref.e) || df1 != df2 || ef1 != ef2 || tf1 != tf2) {
        std::cerr << "IdealC2P tfloor/sfloor mismatch d=" << d << std::endl;
        std::exit(EXIT_FAILURE);
      }
    }
  }

  // 2. Test HLLD across all 6 wave-fan regimes + degenerate bx == 0 + symmetry.
  struct HLLDCase {
    double dl, vxl, vyl, vzl, pl, byl, bzl;
    double dr, vxr, vyr, vzr, pr, byr, bzr;
    double bx;
  };
  const HLLDCase cases[] = {
      // Supersonic right (Fl)
      {1.0, 6.0, 0.2, -0.1, 0.5, 0.3, -0.2, 1.2, 5.5, -0.3, 0.4, 0.6, 0.1, 0.2, 0.5},
      // Supersonic left (Fr)
      {1.2, -5.5, 0.3, -0.4, 0.6, 0.1, -0.2, 1.0, -6.0, -0.2, 0.1, 0.5, 0.3, 0.2, 0.5},
      // Subsonic right Alfven > 0 (Fl*)
      {1.0, 1.4, 0.3, -0.2, 1.0, 0.4, 0.2, 0.8, 1.1, -0.2, 0.5, 0.9, -0.3, 0.4, 0.3},
      // Subsonic right Alfven < 0, contact >= 0 (Fl**)
      {1.0, 0.4, 0.3, -0.2, 1.2, 0.5, -0.4, 0.9, 0.2, -0.4, 0.3, 0.9, -0.6, 0.5, 1.2},
      // Subsonic left Alfven > 0, contact < 0 (Fr**)
      {0.9, -0.2, -0.4, 0.3, 0.9, -0.6, 0.5, 1.0, -0.4, 0.3, -0.2, 1.2, 0.5, -0.4, 1.2},
      // Subsonic left Alfven <= 0 (Fr*)
      {0.8, -1.1, -0.2, 0.5, 0.9, -0.3, 0.4, 1.0, -1.4, 0.3, -0.2, 1.0, 0.4, 0.2, 0.3},
      // Degenerate Bx == 0 (left contact)
      {1.0, 0.4, 0.2, -0.1, 1.2, 0.5, -0.3, 0.8, 0.1, -0.2, 0.4, 0.9, -0.4, 0.2, 0.0},
      // Degenerate Bx == 0 (right contact)
      {0.8, -0.1, -0.2, 0.4, 0.9, -0.4, 0.2, 1.0, -0.4, 0.2, -0.1, 1.2, 0.5, -0.3, 0.0},
      // Negative Bx (Fl** and Fr**)
      {1.1, 0.3, 0.5, -0.4, 1.3, 0.7, -0.2, 0.9, 0.1, -0.3, 0.2, 1.0, -0.5, 0.6, -1.1},
      {0.9, -0.1, -0.3, 0.2, 1.0, -0.5, 0.6, 1.1, -0.3, 0.5, -0.4, 1.3, 0.7, -0.2, -1.1},
  };

  EOS_Data eos{};
  eos.gamma = static_cast<Real>(5.0/3.0);
  eos.is_ideal = true;
  Real igm1 = static_cast<Real>(1.0)/(eos.gamma - static_cast<Real>(1.0));

  DvceArray5D<Real> wl("wl", 1, 5, 1, 1, 1), wr("wr", 1, 5, 1, 1, 1);
  DvceArray5D<Real> bl("bl", 1, 3, 1, 1, 1), br("br", 1, 3, 1, 1, 1);
  DvceArray4D<Real> bx("bx", 1, 1, 1, 1);
  DvceArray5D<Real> flx("flx", 1, 5, 1, 1, 1);
  DvceArray4D<Real> ey("ey", 1, 1, 1, 1), ez("ez", 1, 1, 1, 1);

  auto h_wl = Kokkos::create_mirror_view(wl);
  auto h_wr = Kokkos::create_mirror_view(wr);
  auto h_bl = Kokkos::create_mirror_view(bl);
  auto h_br = Kokkos::create_mirror_view(br);
  auto h_bx = Kokkos::create_mirror_view(bx);
  auto h_flx = Kokkos::create_mirror_view(flx);
  auto h_ey = Kokkos::create_mirror_view(ey);
  auto h_ez = Kokkos::create_mirror_view(ez);

  int idx = 0;
  for (const auto &c : cases) {
    h_wl(0, IDN, 0, 0, 0) = static_cast<Real>(c.dl);
    h_wl(0, IVX, 0, 0, 0) = static_cast<Real>(c.vxl);
    h_wl(0, IVY, 0, 0, 0) = static_cast<Real>(c.vyl);
    h_wl(0, IVZ, 0, 0, 0) = static_cast<Real>(c.vzl);
    h_wl(0, IEN, 0, 0, 0) = static_cast<Real>(c.pl) * igm1;
    h_bl(0, IBY, 0, 0, 0) = static_cast<Real>(c.byl);
    h_bl(0, IBZ, 0, 0, 0) = static_cast<Real>(c.bzl);

    h_wr(0, IDN, 0, 0, 0) = static_cast<Real>(c.dr);
    h_wr(0, IVX, 0, 0, 0) = static_cast<Real>(c.vxr);
    h_wr(0, IVY, 0, 0, 0) = static_cast<Real>(c.vyr);
    h_wr(0, IVZ, 0, 0, 0) = static_cast<Real>(c.vzr);
    h_wr(0, IEN, 0, 0, 0) = static_cast<Real>(c.pr) * igm1;
    h_br(0, IBY, 0, 0, 0) = static_cast<Real>(c.byr);
    h_br(0, IBZ, 0, 0, 0) = static_cast<Real>(c.bzr);
    h_bx(0, 0, 0, 0) = static_cast<Real>(c.bx);

    Kokkos::deep_copy(wl, h_wl);
    Kokkos::deep_copy(wr, h_wr);
    Kokkos::deep_copy(bl, h_bl);
    Kokkos::deep_copy(br, h_br);
    Kokkos::deep_copy(bx, h_bx);

    Kokkos::parallel_for("ut_hlld", Kokkos::RangePolicy<>(DevExeSpace(), 0, 1),
    KOKKOS_LAMBDA(const int) {
      mhd::HLLD<IVX>(eos, 0, 0, 0, 0, 0, 0, 0, wl, wr, bl, br, bx, flx, ey, ez);
    });
    Kokkos::fence();
    Kokkos::deep_copy(h_flx, flx);
    Kokkos::deep_copy(h_ey, ey);
    Kokkos::deep_copy(h_ez, ez);

    MHDCons1D ref{};
    RefHLLDAdiabatic(eos,
                     h_wl(0, IDN, 0, 0, 0), h_wl(0, IVX, 0, 0, 0),
                     h_wl(0, IVY, 0, 0, 0), h_wl(0, IVZ, 0, 0, 0),
                     eos.IdealGasPressure(h_wl(0, IEN, 0, 0, 0)),
                     h_bl(0, IBY, 0, 0, 0), h_bl(0, IBZ, 0, 0, 0),
                     h_wr(0, IDN, 0, 0, 0), h_wr(0, IVX, 0, 0, 0),
                     h_wr(0, IVY, 0, 0, 0), h_wr(0, IVZ, 0, 0, 0),
                     eos.IdealGasPressure(h_wr(0, IEN, 0, 0, 0)),
                     h_br(0, IBY, 0, 0, 0), h_br(0, IBZ, 0, 0, 0),
                     h_bx(0, 0, 0, 0), ref);

    if (!NearEqual(h_flx(0, IDN, 0, 0, 0), ref.d) ||
        !NearEqual(h_flx(0, IVX, 0, 0, 0), ref.mx) ||
        !NearEqual(h_flx(0, IVY, 0, 0, 0), ref.my) ||
        !NearEqual(h_flx(0, IVZ, 0, 0, 0), ref.mz) ||
        !NearEqual(h_flx(0, IEN, 0, 0, 0), ref.e) ||
        !NearEqual(h_ey(0, 0, 0, 0), -ref.by) ||
        !NearEqual(h_ez(0, 0, 0, 0), ref.bz)) {
      std::cerr << "HLLD mismatch on case " << idx << std::endl;
      std::exit(EXIT_FAILURE);
    }
    ++idx;
  }

  std::cout << "IdealC2PHLLD unit test passed (" << idx << " HLLD cases)." << std::endl;
}
