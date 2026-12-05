//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyngr_tov.cpp
//  \brief Problem generator for TOV star. Only works when ADM is enabled.

#include <math.h>     // abs(), cos(), exp(), log(), NAN, pow(), sin(), sqrt()

#include <algorithm>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_amr.hpp"
#include "z4c/compact_object_tracker.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "rhine/rhine.hpp"
#include "utils/tov/tov.hpp"
#include "utils/tov/tov_polytrope.hpp"
#include "utils/tov/tov_tabulated.hpp"
#include "utils/tov/tov_piecewise_poly.hpp"

#include <Kokkos_Random.hpp>

//! \struct TOVBFieldSeed
//  \brief Parameters of the magnetic-field seed, selected by problem/bfield_type.
struct TOVBFieldSeed {
  bool dipole;    // current loop (true) or pressure poloidal (false)
  Real pcut;      // pressure cutoff                        (pressure poloidal)
  Real magindex;  // exponent of the (1 - rho/rhoc) taper   (pressure poloidal)
  Real i0;        // loop current                           (current loop)
  Real r0;        // loop radius                            (current loop)
  Real scale;     // overall normalization applied to curl(A)
};

// Prototypes for vector potential
template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A1(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic,
               const TOVBFieldSeed& bf, Real x1, Real x2, Real x3);
template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A2(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic,
               const TOVBFieldSeed& bf, Real x1, Real x2, Real x3);
KOKKOS_INLINE_FUNCTION
static Real DipoleAphi(const TOVBFieldSeed& bf, Real x1, Real x2, Real x3);

struct TOVBoost {
  bool active;
  Real x0[3];
  Real lam[4][4];
  Real ilam[4][4];
};

static TOVBoost ReadTOVBoost(ParameterInput *pin) {
  auto get = [pin](const char *name) -> Real {
    return pin->DoesParameterExist("problem", name) ? pin->GetReal("problem", name) : 0.0;
  };
  TOVBoost b;
  b.x0[0] = get("x_0_x1");
  b.x0[1] = get("x_0_x2");
  b.x0[2] = get("x_0_x3");
  Real v[3];
  v[0] = get("v_b_x1");
  v[1] = get("v_b_x2");
  v[2] = get("v_b_x3");
  const Real v2 = SQR(v[0]) + SQR(v[1]) + SQR(v[2]);
  if (!(v2 < 1.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "The TOV boost velocity problem/v_b_x1..3 must satisfy |v| < 1, but "
              << "|v|^2 = " << v2 << std::endl;
    exit(EXIT_FAILURE);
  }
  b.active = (v2 > 0.0);
  for (int a = 0; a < 4; ++a) {
    for (int c = 0; c < 4; ++c) {
      b.lam[a][c] = (a == c) ? 1.0 : 0.0;
      b.ilam[a][c] = (a == c) ? 1.0 : 0.0;
    }
  }
  if (b.active) {
    const Real gam = 1.0/sqrt(1.0 - v2);
    b.lam[0][0] = gam;
    b.ilam[0][0] = gam;
    for (int a = 0; a < 3; ++a) {
      b.lam[0][a+1] = b.lam[a+1][0] = -gam*v[a];
      b.ilam[0][a+1] = b.ilam[a+1][0] = gam*v[a];
      for (int c = 0; c < 3; ++c) {
        const Real s = gam*gam/(gam + 1.0)*v[a]*v[c];
        b.lam[a+1][c+1] += s;
        b.ilam[a+1][c+1] += s;
      }
    }
  }
  return b;
}

KOKKOS_INLINE_FUNCTION
static void BoostTOVPoint(const TOVBoost &b, const Real y[3], const Real r,
                          const Real alp, const Real dalp, const Real psi4,
                          const Real dpsi4, const Real ut[3], Real &alp_l,
                          Real beta_l[3], Real g_l[3][3], Real k_l[3][3],
                          Real ut_l[3]) {
  const Real g_dd[4] = {-alp*alp, psi4, psi4, psi4};
  const Real g_uu[4] = {-1.0/(alp*alp), 1.0/psi4, 1.0/psi4, 1.0/psi4};

  Real dg[4][4];
  for (int c = 0; c < 4; ++c) {
    for (int a = 0; a < 4; ++a) {
      dg[c][a] = 0.0;
    }
  }
  if (r > 0.0) {
    for (int c = 1; c < 4; ++c) {
      const Real nc = y[c-1]/r;
      dg[c][0] = -2.0*alp*dalp*nc;
      dg[c][1] = dpsi4*nc;
      dg[c][2] = dpsi4*nc;
      dg[c][3] = dpsi4*nc;
    }
  }

  Real chr[4][4][4];
  for (int a = 0; a < 4; ++a) {
    for (int c1 = 0; c1 < 4; ++c1) {
      for (int c2 = 0; c2 < 4; ++c2) {
        Real s = 0.0;
        if (a == c2) s += dg[c1][a];
        if (a == c1) s += dg[c2][a];
        if (c1 == c2) s -= dg[a][c1];
        chr[a][c1][c2] = 0.5*g_uu[a]*s;
      }
    }
  }

  Real gl_dd[4][4], gl_uu[4][4];
  for (int mu = 0; mu < 4; ++mu) {
    for (int nu = 0; nu < 4; ++nu) {
      Real sd = 0.0, su = 0.0;
      for (int a = 0; a < 4; ++a) {
        sd += b.lam[a][mu]*b.lam[a][nu]*g_dd[a];
        su += b.ilam[mu][a]*b.ilam[nu][a]*g_uu[a];
      }
      gl_dd[mu][nu] = sd;
      gl_uu[mu][nu] = su;
    }
  }
  alp_l = 1.0/sqrt(-gl_uu[0][0]);
  for (int i = 0; i < 3; ++i) {
    beta_l[i] = -gl_uu[0][i+1]/gl_uu[0][0];
  }

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      g_l[i][j] = gl_dd[i+1][j+1];
      Real s = 0.0;
      for (int a = 0; a < 4; ++a) {
        for (int c1 = 0; c1 < 4; ++c1) {
          for (int c2 = 0; c2 < 4; ++c2) {
            s += b.ilam[0][a]*b.lam[c1][i+1]*b.lam[c2][j+1]*chr[a][c1][c2];
          }
        }
      }
      k_l[i][j] = -alp_l*s;
    }
  }

  const Real w = sqrt(1.0 + psi4*(SQR(ut[0]) + SQR(ut[1]) + SQR(ut[2])));
  const Real u[4] = {w/alp, ut[0], ut[1], ut[2]};
  Real ul[4];
  for (int mu = 0; mu < 4; ++mu) {
    ul[mu] = 0.0;
    for (int a = 0; a < 4; ++a) {
      ul[mu] += b.ilam[mu][a]*u[a];
    }
  }
  const Real wl = alp_l*ul[0];
  for (int i = 0; i < 3; ++i) {
    ut_l[i] = ul[i+1] + wl*beta_l[i]/alp_l;
  }
}

void TOVHistory(HistoryData *pdata, Mesh *pm);
void TOVRefinementCondition(MeshBlockPack *pmbp);

namespace {
struct TOVParams {
  tov::TOVStar my_tov;
  bool isotropic;
  bool minkowski;
  Real x0[3];

  TOVParams(tov::TOVStar& tov_star, bool isotropic_, bool minkowski_,
            const Real x0_[3]) :
      my_tov(std::move(tov_star)) {
    isotropic = isotropic_;
    minkowski = minkowski_;
    for (int a = 0; a < 3; ++a) {
      x0[a] = x0_[a];
    }
  }
};

TOVParams *ptov_params;
} // namespace

void SetADMVariablesToTOV(MeshBlockPack *pmbp);
void FinalizeTOV(ParameterInput *pin, Mesh *pm);

template<class TOVEOS>
void SolveTOV(ParameterInput *pin, Mesh* pmy_mesh_) {
  bool isotropic = pin->GetOrAddBoolean("problem", "isotropic", false);
  bool minkowski = pin->GetOrAddBoolean("problem", "minkowski", false);

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  // If the metric is adaptive or dynamical ADM is enabled, we need to regenerate the
  // TOV solution, since it is not stored in the restart file.
  if (pmbp->padm->is_dynamic || pmy_mesh_->adaptive) {
    TOVEOS eos{pin};
    auto my_tov = tov::TOVStar::ConstructTOV(pin, eos, false);
    const TOVBoost bst = ReadTOVBoost(pin);
    ptov_params = new TOVParams(my_tov, isotropic, minkowski, bst.x0);
  }
}

template<class TOVEOS>
void SetupTOV(ParameterInput *pin, Mesh* pmy_mesh_) {
  Real v_pert = pin->GetOrAddReal("problem", "v_pert", 0.0);
  Real p_pert = pin->GetOrAddReal("problem", "p_pert", 0.0);
  bool isotropic = pin->GetOrAddBoolean("problem", "isotropic", false);

  bool minkowski = pin->GetOrAddBoolean("problem", "minkowski", false);

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;

  const TOVBoost bst = ReadTOVBoost(pin);
  if (bst.active && (!isotropic || minkowski || pmbp->pz4c == nullptr)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "A boosted TOV star (problem/v_b_x1..3 != 0) needs problem/isotropic = "
              << "true, problem/minkowski = false and a <z4c> block: a moving star "
              << "cannot run on a static metric." << std::endl;
    exit(EXIT_FAILURE);
  }
  for (int d = 0; d < 3; ++d) {
    if ((bst.x0[d] != 0.0 || bst.lam[0][d+1] != 0.0) &&
        (pmy_mesh_->mesh_bcs[2*d] == BoundaryFlag::reflect ||
         pmy_mesh_->mesh_bcs[2*d+1] == BoundaryFlag::reflect)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "problem/x_0_x" << d+1 << " or problem/v_b_x" << d+1
                << " is nonzero, but a boundary normal to x" << d+1 << " reflects: "
                << "its mirror image would be a second star." << std::endl;
      exit(EXIT_FAILURE);
    }
  }

  // Use the TOV solver with the specified EOS.
  TOVEOS eos{pin};
  auto my_tov = tov::TOVStar::ConstructTOV(pin, eos);

  if (global_variable::my_rank == 0 &&
      (bst.active || bst.x0[0] != 0.0 || bst.x0[1] != 0.0 || bst.x0[2] != 0.0)) {
    std::cout << "TOV centre: (" << bst.x0[0] << ", " << bst.x0[1] << ", " << bst.x0[2]
              << ")";
    if (bst.active) {
      std::cout << ", boost v = (" << -bst.lam[0][1]/bst.lam[0][0] << ", "
                << -bst.lam[0][2]/bst.lam[0][0] << ", " << -bst.lam[0][3]/bst.lam[0][0]
                << "), Lorentz factor " << bst.lam[0][0];
    }
    std::cout << std::endl;
  }

  constexpr bool use_ye = tov::UsesYe<TOVEOS>;
  Real ye_atmo = pin->GetOrAddReal("mhd", "s0_atmosphere", 0.5);

  //auto& u0_ = pmbp->pmhd->u0;
  auto& w0_ = pmbp->pmhd->w0;
  int& nvars_ = pmbp->pmhd->nmhd;
  int& nscal_ = pmbp->pmhd->nscalars;

  // Capture variables for kernel
  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;
  int &js = indcs.js;
  int &ks = indcs.ks;
  int &ie = indcs.ie;
  int &je = indcs.je;
  int &ke = indcs.ke;
  int nmb1 = pmbp->nmb_thispack - 1;

  auto &size = pmbp->pmb->mb_size;
  auto &adm = pmbp->padm->adm;
  auto &tov_ = my_tov;
  auto &eos_ = eos;
  Kokkos::Random_XorShift64_Pool<> rand_pool64(pmbp->gids);
  par_for("pgen_tov1", DevExeSpace(), 0, nmb1, 0, (n3-1), 0, (n2-1), 0, (n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    Real y1 = x1v - bst.x0[0];
    Real y2 = x2v - bst.x0[1];
    Real y3 = x3v - bst.x0[2];
    if (bst.active) {
      const Real z1 = bst.lam[1][1]*y1 + bst.lam[1][2]*y2 + bst.lam[1][3]*y3;
      const Real z2 = bst.lam[2][1]*y1 + bst.lam[2][2]*y2 + bst.lam[2][3]*y3;
      const Real z3 = bst.lam[3][1]*y1 + bst.lam[3][2]*y2 + bst.lam[3][3]*y3;
      y1 = z1;
      y2 = z2;
      y3 = z3;
    }

    // Calculate the rest-mass density, pressure, and mass for a specific isotropic
    // radial coordinate.
    Real r = sqrt(SQR(y1) + SQR(y2) + SQR(y3));
    Real rho, p, mass, alp, r_schw;
    Real vr = 0.;
    Real p_pert = 0.;
    Real ye = ye_atmo;
    bool in_star = false;
    auto &use_ye_ = use_ye;
    if (!isotropic) {
      tov_.GetPrimitivesAtPoint(eos_, r, rho, p, mass, alp);
      if (r <= tov_.R_edge) {
        in_star = true;
        Real x = r/tov_.R_edge;
        vr = 0.5*v_pert*(3.0*x - x*x*x);
        auto rand_gen = rand_pool64.get_state();
        p_pert = 2.0*p_pert*(rand_gen.frand() - 0.5);
        rand_pool64.free_state(rand_gen);
        if constexpr (use_ye) {
          ye = eos_.template GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    } else {
      tov_.GetPrimitivesAtIsoPoint(eos_, r, rho, p, mass, alp);
      r_schw = tov_.FindSchwarzschildR(r, mass);
      if (r_schw <= tov_.R_edge) {
        in_star = true;
        Real x = r_schw/tov_.R_edge;
        vr = 0.5*v_pert*(3.0*x - x*x*x);
        auto rand_gen = rand_pool64.get_state();
        p_pert = 2.0*p_pert*(rand_gen.frand() - 0.5);
        rand_pool64.free_state(rand_gen);
        if constexpr (use_ye) {
          ye = eos_.template GetYeFromRho<tov::LocationTag::Device>(rho);
        }
      }
    }

    // Set hydrodynamic quantities
    //w0_(m,IDN,k,j,i) = fmax(rho, tov_.dfloor);
    //w0_(m,IPR,k,j,i) = fmax(p*(1. + p_pert), tov_.pfloor);
    w0_(m,IDN,k,j,i) = rho;
    w0_(m,IPR,k,j,i) = p*(1. + p_pert);
    w0_(m,IVX,k,j,i) = (r > 0.0) ? vr*y1/r : 0.0;
    w0_(m,IVY,k,j,i) = (r > 0.0) ? vr*y2/r : 0.0;
    w0_(m,IVZ,k,j,i) = (r > 0.0) ? vr*y3/r : 0.0;
    auto &nvars = nvars_;
    auto &nscal = nscal_;
    if (use_ye && nscal >= 1) {
      w0_(m,nvars,k,j,i) = ye;
    }
    // Transition-EOS composition seed (Xn, Xp, Xa, Xh, Ah, E_B), as GR-Athena++:
    // from the cold table as a function of rho, renormalized to sum(X) = 1, with
    // E_B = 0 (the most-bound reference of the transition EOS's baryon mass).
    // Free nucleons consistent with Ye outside the star / for tables without it.
    if (nscal >= 7) {
      Real xn = 1.0 - ye, xp = ye, xa = 0.0, xh = 0.0, ah = 1.0;
      if constexpr (tov::UsesComposition<TOVEOS>) {
        Real cn, cp, ca, ch, cah;
        if (in_star && eos_.template GetCompositionFromRho<tov::LocationTag::Device>(
                rho, cn, cp, ca, ch, cah)) {
          Real sumX = cn + cp + ca + ch;
          if (sumX > 0.0) {
            xn = cn/sumX; xp = cp/sumX; xa = ca/sumX; xh = ch/sumX; ah = cah;
          }
        }
      }
      w0_(m,nvars+1,k,j,i) = xn;
      w0_(m,nvars+2,k,j,i) = xp;
      w0_(m,nvars+3,k,j,i) = xa;
      w0_(m,nvars+4,k,j,i) = xh;
      w0_(m,nvars+5,k,j,i) = ah;
      w0_(m,nvars+6,k,j,i) = 0.0;
    }

    // Set ADM variables
    adm.alpha(m,k,j,i) = alp;
    if (minkowski) {
      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = 1.0;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.alpha(m,k,j,i) = 1.0;
    } else if (!isotropic) {
      // Auxiliary metric quantities
      Real fmet = 0.0;
      if (r > 0) {
        fmet = (1./(1. - 2*mass/r) - 1.)/(r*r);
      }

      adm.g_dd(m,0,0,k,j,i) = y1*y1*fmet + 1.0;
      adm.g_dd(m,0,1,k,j,i) = y1*y2*fmet;
      adm.g_dd(m,0,2,k,j,i) = y1*y3*fmet;
      adm.g_dd(m,1,1,k,j,i) = y2*y2*fmet + 1.0;
      adm.g_dd(m,1,2,k,j,i) = y2*y3*fmet;
      adm.g_dd(m,2,2,k,j,i) = y3*y3*fmet + 1.0;
      Real det = adm::SpatialDet(
              adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
              adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
              adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i));
      adm.psi4(m,k,j,i) = pow(det, 1./3.);
    } else {
      Real fmet = tov_.R.d_view(1)/tov_.R_iso.d_view(1);
      if (r > 0) {
        fmet = r_schw/r;
      }
      Real psi4 = fmet*fmet;

      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = psi4;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.psi4(m,k,j,i) = psi4;
    }
    adm.beta_u(m,0,k,j,i) = adm.beta_u(m,1,k,j,i) = adm.beta_u(m,2,k,j,i) = 0.0;
    adm.vK_dd(m,0,0,k,j,i) = adm.vK_dd(m,0,1,k,j,i) = adm.vK_dd(m,0,2,k,j,i) = 0.0;
    adm.vK_dd(m,1,1,k,j,i) = adm.vK_dd(m,1,2,k,j,i) = adm.vK_dd(m,2,2,k,j,i) = 0.0;

    if (bst.active) {
      const Real psi4 = adm.psi4(m,k,j,i);
      Real dalp = 0.0, dpsi4 = 0.0;
      if (r > 0.0) {
        if (r < tov_.R_edge_iso) {
          Real md = mass;
          if (r < tov_.R_iso.d_view(1)) {
            const Real q = r_schw/tov_.R.d_view(1);
            md = tov_.M.d_view(1)*q*q*q;
          }
          const Real f = sqrt(1.0 - 2.0*md/r_schw);
          dalp = alp*(md + 4.0*M_PI*r_schw*r_schw*r_schw*p)/(r_schw*r*f);
          dpsi4 = -4.0*psi4*md/(r_schw*(1.0 + f)*r);
        } else {
          const Real q = 1.0 + 0.5*mass/r;
          dalp = mass/(r*r*q*q);
          dpsi4 = -2.0*mass*q*q*q/(r*r);
        }
      }
      const Real y[3] = {y1, y2, y3};
      const Real ut[3] = {w0_(m,IVX,k,j,i), w0_(m,IVY,k,j,i), w0_(m,IVZ,k,j,i)};
      Real alp_l, beta_l[3], g_l[3][3], k_l[3][3], ut_l[3];
      BoostTOVPoint(bst, y, r, alp, dalp, psi4, dpsi4, ut, alp_l, beta_l, g_l, k_l,
                    ut_l);
      adm.alpha(m,k,j,i) = alp_l;
      for (int a = 0; a < 3; ++a) {
        adm.beta_u(m,a,k,j,i) = beta_l[a];
        w0_(m,IVX+a,k,j,i) = ut_l[a];
        for (int c = a; c < 3; ++c) {
          adm.g_dd(m,a,c,k,j,i) = g_l[a][c];
          adm.vK_dd(m,a,c,k,j,i) = k_l[a][c];
        }
      }
      Real det = adm::SpatialDet(g_l[0][0], g_l[0][1], g_l[0][2],
                                 g_l[1][1], g_l[1][2], g_l[2][2]);
      adm.psi4(m,k,j,i) = pow(det, 1./3.);
    }
  });

  // parse some parameters
  Real b_norm = pin->GetOrAddReal("problem", "b_norm", 0.0);
  Real pcut = pin->GetOrAddReal("problem", "pcut", 1e-6);
  Real magindex = pin->GetOrAddReal("problem", "magindex", 2);

  // If use_pcut_rel = true, we take pcut to be a percentage of pmax rather than
  // an absolute cutoff
  if (pin->GetOrAddBoolean("problem", "use_pcut_rel", false)) {
    Real pmax = eos_.template GetPFromRho<tov::LocationTag::Host>(tov_.rhoc);
    pcut = pcut * pmax;
  }

  // Select the magnetic field seed: the interior pressure-poloidal field
  // or the external current-loop dipole.
  std::string bfield_type = pin->GetOrAddString("problem", "bfield_type",
                                                "pressure_poloidal");
  bool dipole = (bfield_type == "current_loop");
  if (!dipole && bfield_type != "pressure_poloidal") {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Unknown problem/bfield_type '" << bfield_type << "'. "
              << "Valid options are 'pressure_poloidal' and 'current_loop'."
              << std::endl;
    exit(EXIT_FAILURE);
  }
  if (bst.active && (dipole || b_norm != 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "A boosted TOV star must be unmagnetised (problem/b_norm = 0 with "
              << "problem/bfield_type = pressure_poloidal): the seed field is not "
              << "Lorentz-transformed." << std::endl;
    exit(EXIT_FAILURE);
  }

  // Current-loop parameters.
  const Real gauss_cgs_to_geo = 8.3519664583273e+19;
  Real b_max_gauss = pin->GetOrAddReal("problem", "b_max", 1e12);
  Real b_max = b_max_gauss/gauss_cgs_to_geo;
  Real r_0 = pin->GetOrAddReal("problem", "r_0_current",
                               isotropic ? tov_.R_edge_iso : tov_.R_edge);
  Real i_0 = 4.0*r_0*b_max/(23.0*M_PI);

  // The current loop carries its amplitude in i_0; the pressure-poloidal potential is
  // built with unit amplitude and rescaled by b_norm.
  Real b_scale = dipole ? static_cast<Real>(1.0) : b_norm;
  TOVBFieldSeed bfield{dipole, pcut, magindex, i_0, r_0, b_scale};

  if (global_variable::my_rank == 0) {
    std::cout << "TOV magnetic field seed: " << bfield_type << std::endl;
    if (dipole) {
      std::cout << "  current loop: r_0 = " << r_0 << ", I_0 = " << i_0
                << ", central B = " << b_max_gauss << " G = " << b_max
                << " (code)" << std::endl;
    } else {
      std::cout << "  pressure poloidal: b_norm = " << b_norm << ", pcut = " << pcut
                << ", magindex = " << magindex << std::endl;
    }
  }

  // compute vector potential over all faces
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*(indcs.ng)) : 2;
  int ncells3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*(indcs.ng)) : 2;
  int nmb = pmbp->nmb_thispack;
  DvceArray4D<Real> a1, a2, a3;
  Kokkos::realloc(a1, nmb, ncells3, ncells2, ncells1);
  Kokkos::realloc(a2, nmb, ncells3, ncells2, ncells1);
  Kokkos::realloc(a3, nmb, ncells3, ncells2, ncells1);

  auto &nghbr = pmbp->pmb->nghbr;
  auto &mblev = pmbp->pmb->mb_lev;

  par_for("pgen_potential", DevExeSpace(), 0,nmb-1,ks,ke+1,js,je+1,is,ie+1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max) - bst.x0[0];
    Real x1f = LeftEdgeX(i-is,nx1,x1min,x1max) - bst.x0[0];

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max) - bst.x0[1];
    Real x2f = LeftEdgeX(j-js,nx2,x2min,x2max) - bst.x0[1];

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max) - bst.x0[2];
    Real x3f = LeftEdgeX(k-ks,nx3,x3min,x3max) - bst.x0[2];

    Real x1fp1 = LeftEdgeX(i+1-is, nx1, x1min, x1max) - bst.x0[0];
    Real x2fp1 = LeftEdgeX(j+1-js, nx2, x2min, x2max) - bst.x0[1];
    Real x3fp1 = LeftEdgeX(k+1-ks, nx3, x3min, x3max) - bst.x0[2];
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;

    a1(m,k,j,i) = A1(tov_, eos_, isotropic, bfield, x1v, x2f, x3f);
    a2(m,k,j,i) = A2(tov_, eos_, isotropic, bfield, x1f, x2v, x3f);
    a3(m,k,j,i) = 0.0;

    // When neighboring MeshBock is at finer level, compute vector potential as sum of
    // values at fine grid resolution.  This guarantees flux on shared fine/coarse
    // faces is identical.

    // Correct A1 at x2-faces, x3-faces, and x2x3-edges
    if ((indcs.nx2 > 1 &&
        ((nghbr.d_view(m,8 ).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,9 ).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,10).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,11).lev > mblev.d_view(m) && j==js) ||
        (nghbr.d_view(m,12).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,13).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,14).lev > mblev.d_view(m) && j==je+1) ||
        (nghbr.d_view(m,15).lev > mblev.d_view(m) && j==je+1))) ||
        (indcs.nx3 > 1 &&
        ((nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,40).lev > mblev.d_view(m) && j==js && k==ks) ||
        (nghbr.d_view(m,41).lev > mblev.d_view(m) && j==js && k==ks) ||
        (nghbr.d_view(m,42).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
        (nghbr.d_view(m,43).lev > mblev.d_view(m) && j==je+1 && k==ks) ||
        (nghbr.d_view(m,44).lev > mblev.d_view(m) && j==js && k==ke+1) ||
        (nghbr.d_view(m,45).lev > mblev.d_view(m) && j==js && k==ke+1) ||
        (nghbr.d_view(m,46).lev > mblev.d_view(m) && j==je+1 && k==ke+1) ||
        (nghbr.d_view(m,47).lev > mblev.d_view(m) && j==je+1 && k==ke+1)))) {
      Real xl = x1v + 0.25*dx1;
      Real xr = x1v - 0.25*dx1;
      a1(m,k,j,i) = 0.5*(A1(tov_, eos_, isotropic, bfield, xl,x2f,x3f) +
                         A1(tov_, eos_, isotropic, bfield, xr,x2f,x3f));
    }

    // Correct A2 at x1-faces, x3-faces, and x1x3-edges
    if ((nghbr.d_view(m,0 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,1 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,2 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,3 ).lev > mblev.d_view(m) && i==is) ||
        (nghbr.d_view(m,4 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,5 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,6 ).lev > mblev.d_view(m) && i==ie+1) ||
        (nghbr.d_view(m,7 ).lev > mblev.d_view(m) && i==ie+1) ||
        (indcs.nx3 > 1 &&
        ((nghbr.d_view(m,24).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,25).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,26).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,27).lev > mblev.d_view(m) && k==ks) ||
        (nghbr.d_view(m,28).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,29).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,30).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,31).lev > mblev.d_view(m) && k==ke+1) ||
        (nghbr.d_view(m,32).lev > mblev.d_view(m) && i==is && k==ks) ||
        (nghbr.d_view(m,33).lev > mblev.d_view(m) && i==is && k==ks) ||
        (nghbr.d_view(m,34).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
        (nghbr.d_view(m,35).lev > mblev.d_view(m) && i==ie+1 && k==ks) ||
        (nghbr.d_view(m,36).lev > mblev.d_view(m) && i==is && k==ke+1) ||
        (nghbr.d_view(m,37).lev > mblev.d_view(m) && i==is && k==ke+1) ||
        (nghbr.d_view(m,38).lev > mblev.d_view(m) && i==ie+1 && k==ke+1) ||
        (nghbr.d_view(m,39).lev > mblev.d_view(m) && i==ie+1 && k==ke+1)))) {
      Real xl = x2v + 0.25*dx2;
      Real xr = x2v - 0.25*dx2;
      a2(m,k,j,i) = 0.5*(A2(tov_, eos_, isotropic, bfield, x1f,xl,x3f) +
                         A2(tov_, eos_, isotropic, bfield, x1f,xr,x3f));
    }
  });

  auto &b0 = pmbp->pmhd->b0;
  par_for("pgen_Bfc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // Compute face-centered fields from curl(A).
    Real dx1 = size.d_view(m).dx1;
    Real dx2 = size.d_view(m).dx2;
    Real dx3 = size.d_view(m).dx3;

    b0.x1f(m,k,j,i) = b_scale*((a3(m,k,j+1,i) - a3(m,k,j,i))/dx2 -
                       (a2(m,k+1,j,i) - a2(m,k,j,i))/dx3);
    b0.x2f(m,k,j,i) = b_scale*((a1(m,k+1,j,i) - a1(m,k,j,i))/dx3 -
                       (a3(m,k,j,i+1) - a3(m,k,j,i))/dx1);
    b0.x3f(m,k,j,i) = b_scale*((a2(m,k,j,i+1) - a2(m,k,j,i))/dx1 -
                       (a1(m,k,j+1,i) - a1(m,k,j,i))/dx2);

    // Include extra face-component at edge of block in each direction
    if (i==ie) {
      b0.x1f(m,k,j,i+1) = b_scale*((a3(m,k,j+1,i+1) - a3(m,k,j,i+1))/dx2 -
                           (a2(m,k+1,j,i+1) - a2(m,k,j,i+1))/dx3);
    }
    if (j==je) {
      b0.x2f(m,k,j+1,i) = b_scale*((a1(m,k+1,j+1,i) - a1(m,k,j+1,i))/dx3 -
                           (a3(m,k,j+1,i+1) - a3(m,k,j+1,i))/dx1);
    }
    if (k==ke) {
      b0.x3f(m,k+1,j,i) = b_scale*((a2(m,k+1,j,i+1) - a2(m,k+1,j,i))/dx1 -
                           (a1(m,k+1,j+1,i) - a1(m,k+1,j,i))/dx2);
    }
  });

  // Compute cell-centered fields
  auto &bcc_ = pmbp->pmhd->bcc0;
  par_for("pgen_Bcc", DevExeSpace(), 0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // cell-centered fields are simple linear average of face-centered fields
    Real& w_bx = bcc_(m,IBX,k,j,i);
    Real& w_by = bcc_(m,IBY,k,j,i);
    Real& w_bz = bcc_(m,IBZ,k,j,i);
    w_bx = 0.5*(b0.x1f(m,k,j,i) + b0.x1f(m,k,j,i+1));
    w_by = 0.5*(b0.x2f(m,k,j,i) + b0.x2f(m,k,j+1,i));
    w_bz = 0.5*(b0.x3f(m,k,j,i) + b0.x3f(m,k+1,j,i));
  });

  // Copy the TOV to another object for storage if needed.
  if (pmbp->padm->is_dynamic || pmy_mesh_->adaptive == true) {
    ptov_params = new TOVParams(my_tov, isotropic, minkowski, bst.x0);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void ProblemGenerator::UserProblem()
//  \brief Sets initial conditions for TOV star in DynGRMHD
//  Compile with '-D PROBLEM=dyngr_tov' to enroll as user-specific problem generator

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (!pmbp->pcoord->is_dynamical_relativistic) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "TOV star problem can only be run when <adm> block is present"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  user_hist_func = &TOVHistory;
  pgen_final_func = &FinalizeTOV;
  pmbp->padm->SetADMVariables = &SetADMVariablesToTOV;
  if (pmbp->pz4c != nullptr) {
    user_ref_func = &TOVRefinementCondition;
  }
  bool user_amr = false;
  for (auto it = pin->block.begin(); it != pin->block.end(); ++it) {
    if (it->block_name.compare(0, 13, "amr_criterion") == 0 &&
        pin->GetString(it->block_name, "method") == "user") {
      user_amr = true;
    }
  }
  if (user_amr) {
    std::string zm = (pmbp->pz4c == nullptr) ? "" : pin->GetString("z4c_amr", "method");
    if (pmbp->pz4c == nullptr ||
        (zm == "tracker" && pmbp->pz4c->ptracker.size() == 0) ||
        (zm == "trivial" && !pin->DoesParameterExist("z4c_amr", "radius_0_rad"))) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "<amr_criterionN> method = user needs <z4c>, and "
                << "<z4c_amr> must refine something: method = tracker with <z4c> "
                << "co_0_type, chi, dchi, or radius_0_rad." << std::endl;
      exit(EXIT_FAILURE);
    }
  }

  // initialize primitive variables for restart
  if (restart) {
    if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_ideal) {
      SolveTOV<tov::PolytropeEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_compose) {
      SolveTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_hybrid) {
      SolveTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_transition) {
      SolveTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
    } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_piecewise_poly) {
      SolveTOV<tov::PiecewisePolytropeEOS>(pin, pmy_mesh_);
    }
    return;
  }

  // Select the right TOV template based on the EOS we need.
  if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_ideal) {
    SetupTOV<tov::PolytropeEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_compose) {
    SetupTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_hybrid) {
    SetupTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_transition) {
    SetupTOV<tov::TabulatedEOS>(pin, pmy_mesh_);
  } else if (pmbp->pdyngr->eos_policy == DynGRMHD_EOS::eos_piecewise_poly) {
    SetupTOV<tov::PiecewisePolytropeEOS>(pin, pmy_mesh_);
  } else {
    std::cout << "### WARNING in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Unknown EOS requested for TOV star problem" << std::endl
              << "Defaulting to fixed polytropic EOS" << std::endl;
    SetupTOV<tov::PolytropeEOS>(pin, pmy_mesh_);
  }

  if (pmbp->pz4c != nullptr && pmbp->pz4c->ptracker.size() > 0) {
    const TOVBoost bst = ReadTOVBoost(pin);
    if (bst.active || bst.x0[0] != 0.0 || bst.x0[1] != 0.0 || bst.x0[2] != 0.0) {
      Real pos[3] = {bst.x0[0], bst.x0[1], bst.x0[2]};
      pmbp->pz4c->ptracker[0]->SetPos(pos);
      if (global_variable::my_rank == 0) {
        std::cout << "Tracker 0 starts at the TOV centre (<z4c> co_0_x/y/z ignored)"
                  << std::endl;
      }
    }
  }

  // Mesh block info for loop limits
  auto &indcs = pmy_mesh_->mb_indcs;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

  // Convert primitives to conserved
  pmbp->pdyngr->PrimToConInit(0, (n1-1), 0, (n2-1), 0, (n3-1));

  if (pmbp->pz4c != nullptr) {
    switch (indcs.ng) {
      case 2: pmbp->pz4c->ADMToZ4c<2>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<2>(pmbp);
              break;
      case 3: pmbp->pz4c->ADMToZ4c<3>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<3>(pmbp);
              break;
      case 4: pmbp->pz4c->ADMToZ4c<4>(pmbp, pin);
              pmbp->pz4c->ADMConstraints<4>(pmbp);
              break;
    }
  }

  return;
}

//! \fn Real DipoleAphi
//  \brief A_phi/w for a circular current loop of radius r0 carrying current i0.
KOKKOS_INLINE_FUNCTION
static Real DipoleAphi(const TOVBFieldSeed& bf, Real x1, Real x2, Real x3) {
  Real w2 = SQR(x1) + SQR(x2);
  Real r2 = w2 + SQR(x3);
  Real r02 = SQR(bf.r0);
  return M_PI*r02*bf.i0/pow(r02 + r2, 1.5)*
         (1.0 + 15.0/8.0*r02*(r02 + w2)/SQR(r02 + r2));
}

template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A1(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic,
               const TOVBFieldSeed& bf, Real x1, Real x2, Real x3) {
  if (bf.dipole) {
    return -x2*DipoleAphi(bf, x1, x2, x3);
  }
  Real r = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real p, rho;
  if (!isotropic) {
    tov_.GetPandRho(eos, r, rho, p);
  } else {
    tov_.GetPandRhoIso(eos, r, rho, p);
  }
  return -x2*fmax(p - bf.pcut, 0.0)*pow(1.0 - rho/tov_.rhoc,bf.magindex);
}

template<class TOVEOS>
KOKKOS_INLINE_FUNCTION
static Real A2(const tov::TOVStar& tov_, const TOVEOS& eos, bool isotropic,
               const TOVBFieldSeed& bf, Real x1, Real x2, Real x3) {
  if (bf.dipole) {
    return x1*DipoleAphi(bf, x1, x2, x3);
  }
  Real r = sqrt(SQR(x1) + SQR(x2) + SQR(x3));
  Real p, rho;
  if (!isotropic) {
    tov_.GetPandRho(eos, r, rho, p);
  } else {
    tov_.GetPandRhoIso(eos, r, rho, p);
  }
  return x1*fmax(p - bf.pcut, 0.0)*pow(1.0 - rho/tov_.rhoc,bf.magindex);
}

// Metric update function
void SetADMVariablesToTOV(MeshBlockPack *pmbp) {
  auto &adm = pmbp->padm->adm;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pmbp->pmesh->mb_indcs;
  int &ng = indcs.ng;
  int is = indcs.is, js = indcs.js, ks = indcs.ks;
  int nmb = pmbp->nmb_thispack;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng) : 1;

  auto& tov_ = ptov_params->my_tov;
  bool isotropic = ptov_params->isotropic;
  bool minkowski = ptov_params->minkowski;
  const Real x0a = ptov_params->x0[0];
  const Real x0b = ptov_params->x0[1];
  const Real x0c = ptov_params->x0[2];
  par_for("update_adm_vars", DevExeSpace(), 0,nmb-1,0,(n3-1),0,(n2-1),0,(n1-1),
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max) - x0a;

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max) - x0b;

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    int nx3 = indcs.nx3;
    Real x3v = CellCenterX(k-ks, nx3, x3min, x3max) - x0c;

    Real r = sqrt(SQR(x1v) + SQR(x2v) + SQR(x3v));
    Real s = sqrt(SQR(x1v) + SQR(x2v));

    Real mass, alp, r_schw;
    if (isotropic) {
      tov_.GetMandAlphaIso(r, mass, alp);
      r_schw = tov_.FindSchwarzschildR(r, mass);
    } else {
      tov_.GetMandAlpha(r, mass, alp);
    }

    // Set ADM variables
    adm.alpha(m,k,j,i) = alp;
    if (minkowski) {
      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = 1.0;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.alpha(m,k,j,i) = 1.0;
    } else if (!isotropic) {
      // Auxiliary metric quantities
      Real fmet = 0.0;
      if (r > 0) {
        fmet = (1./(1. - 2*mass/r) - 1.)/(r*r);
      }

      adm.g_dd(m,0,0,k,j,i) = x1v*x1v*fmet + 1.0;
      adm.g_dd(m,0,1,k,j,i) = x1v*x2v*fmet;
      adm.g_dd(m,0,2,k,j,i) = x1v*x3v*fmet;
      adm.g_dd(m,1,1,k,j,i) = x2v*x2v*fmet + 1.0;
      adm.g_dd(m,1,2,k,j,i) = x2v*x3v*fmet;
      adm.g_dd(m,2,2,k,j,i) = x3v*x3v*fmet + 1.0;
      Real det = adm::SpatialDet(
              adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
              adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
              adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i));
      adm.psi4(m,k,j,i) = pow(det, 1./3.);
    } else {
      Real fmet = tov_.R.d_view(1)/tov_.R_iso.d_view(1);
      if (r > 0) {
        fmet = r_schw/r;
      }
      Real psi4 = fmet*fmet;

      adm.g_dd(m,0,0,k,j,i) = adm.g_dd(m,1,1,k,j,i) = adm.g_dd(m,2,2,k,j,i) = psi4;
      adm.g_dd(m,0,1,k,j,i) = adm.g_dd(m,0,2,k,j,i) = adm.g_dd(m,1,2,k,j,i) = 0.0;
      adm.psi4(m,k,j,i) = psi4;
    }
    adm.beta_u(m,0,k,j,i) = adm.beta_u(m,1,k,j,i) = adm.beta_u(m,2,k,j,i) = 0.0;
    adm.vK_dd(m,0,0,k,j,i) = adm.vK_dd(m,0,1,k,j,i) = adm.vK_dd(m,0,2,k,j,i) = 0.0;
    adm.vK_dd(m,1,1,k,j,i) = adm.vK_dd(m,1,2,k,j,i) = adm.vK_dd(m,2,2,k,j,i) = 0.0;
  });
}

void TOVRefinementCondition(MeshBlockPack *pmbp) {
  pmbp->pz4c->pamr->Refine(pmbp);
}

// Cleanup at the end of the run
void FinalizeTOV(ParameterInput *pin, Mesh *pm) {
  // This function is only needed to delete the TOV solver data, which is stored inside
  // the dynamically allocated TOVParams object.
  if (ptov_params != nullptr) {
    delete ptov_params;
  }
}

// History function
void TOVHistory(HistoryData *pdata, Mesh *pm) {
  // capture class variables for kernel
  auto &w0_ = pm->pmb_pack->pmhd->w0;
  auto &u0_ = pm->pmb_pack->pmhd->u0;
  auto &adm = pm->pmb_pack->padm->adm;
  auto &size = pm->pmb_pack->pmb->mb_size;
  const int nmhd_ = pm->pmb_pack->pmhd->nmhd;

  // Optional channels: composition needs Ye,Xn,Xp,Xa,Xh; the heating rates need
  // the RHINE module. Runs without either simply do not get those columns.
  const bool has_x = (pm->pmb_pack->pmhd->nscalars >= 5);
  auto *pdyngr = pm->pmb_pack->pdyngr;
  const bool has_T = (pdyngr != nullptr);
  auto temp_ = has_T ? pdyngr->temperature : DvceArray5D<Real>();
  auto *prhine = pm->pmb_pack->prhine;
  const bool has_rhine = (prhine != nullptr);
  auto aux_ = has_rhine ? prhine->aux : DvceArray5D<Real>();

  // Select the number of outputs and create labels for them.
  int nh = 0;
  pdata->label[nh++] = "rho-max";
  pdata->label[nh++] = "alpha-min";
  if (has_T)     { pdata->label[nh++] = "T-max"; }
  if (has_x)     { pdata->label[nh++] = "Xsum-err"; }
  pdata->label[nh++] = "m-ej-bern";
  pdata->label[nh++] = "m-ej-geod";
  if (has_rhine) {
    pdata->label[nh++] = "rhine-qdot";
    pdata->label[nh++] = "rhine-Lfnu";
    pdata->label[nh++] = "rh-qphys";
    pdata->label[nh++] = "rh-qexit";
    pdata->label[nh++] = "rh-qreent";
    pdata->label[nh++] = "nse-qdot";
    pdata->label[nh++] = "m-nonNSE";
  }
  pdata->nhist = nh;

  // loop over all MeshBlocks in this pack
  auto &indcs = pm->pmb_pack->pmesh->mb_indcs;
  int is = indcs.is; int nx1 = indcs.nx1;
  int js = indcs.js; int nx2 = indcs.nx2;
  int ks = indcs.ks; int nx3 = indcs.nx3;
  const int nmkji = (pm->pmb_pack->nmb_thispack)*nx3*nx2*nx1;
  const int nkji = nx3*nx2*nx1;
  const int nji = nx2*nx1;
  Real rho_max = std::numeric_limits<Real>::max();
  Real alpha_min = -rho_max;
  Real T_max = -rho_max;
  Real xerr_max = -rho_max;
  Kokkos::parallel_reduce("TOVHistExtrema",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &mb_max, Real &mb_alp_min, Real &mb_T_max,
                Real &mb_xerr_max) {
    // compute n,k,j,i indices of thread
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;

    mb_max = fmax(mb_max, w0_(m,IDN,k,j,i));
    mb_alp_min = fmin(mb_alp_min, adm.alpha(m, k, j, i));
    if (has_T) {
      mb_T_max = fmax(mb_T_max, temp_(m,0,k,j,i));
    }
    if (has_x) {
      Real xsum = w0_(m,nmhd_+1,k,j,i) + w0_(m,nmhd_+2,k,j,i)
                + w0_(m,nmhd_+3,k,j,i) + w0_(m,nmhd_+4,k,j,i);
      mb_xerr_max = fmax(mb_xerr_max, fabs(xsum - 1.0));
    }
  }, Kokkos::Max<Real>(rho_max), Kokkos::Min<Real>(alpha_min),
     Kokkos::Max<Real>(T_max), Kokkos::Max<Real>(xerr_max));

  // Volume-integrated quantities. These are plain sums, so the history machinery's
  // own MPI_SUM over ranks completes them.
  Real qdot = 0.0, lnu = 0.0, mej_b = 0.0, mej_g = 0.0;
  Kokkos::parallel_reduce("TOVHistSums",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, Real &mb_qdot, Real &mb_lnu, Real &mb_ejb,
                Real &mb_ejg) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/nx1;
    int i = (idx - m*nkji - k*nji - j*nx1) + is;
    k += ks;
    j += js;
    Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;

    if (has_rhine) {
      mb_qdot += vol*aux_(m, rhine::A_QDOT, k, j, i);
      mb_lnu  += vol*aux_(m, rhine::A_LNU,  k, j, i);
    }

    // Unbound-mass criteria. u_i = W v_i, -u_t = alpha W - beta^i u_i, and
    // h W = (tau + D + sqrt(gamma) p)/D since u0 is densitized but w0 is not.
    const Real g11 = adm.g_dd(m,0,0,k,j,i), g12 = adm.g_dd(m,0,1,k,j,i);
    const Real g13 = adm.g_dd(m,0,2,k,j,i), g22 = adm.g_dd(m,1,1,k,j,i);
    const Real g23 = adm.g_dd(m,1,2,k,j,i), g33 = adm.g_dd(m,2,2,k,j,i);
    const Real wv1 = w0_(m,IVX,k,j,i);
    const Real wv2 = w0_(m,IVY,k,j,i);
    const Real wv3 = w0_(m,IVZ,k,j,i);
    const Real Wvsq = g11*wv1*wv1 + g22*wv2*wv2 + g33*wv3*wv3
                    + 2.0*(g12*wv1*wv2 + g13*wv1*wv3 + g23*wv2*wv3);
    const Real W = sqrt(1.0 + Wvsq);
    const Real u_d1 = g11*wv1 + g12*wv2 + g13*wv3;
    const Real u_d2 = g12*wv1 + g22*wv2 + g23*wv3;
    const Real u_d3 = g13*wv1 + g23*wv2 + g33*wv3;
    const Real bu = adm.beta_u(m,0,k,j,i)*u_d1 + adm.beta_u(m,1,k,j,i)*u_d2
                  + adm.beta_u(m,2,k,j,i)*u_d3;
    const Real mut = adm.alpha(m,k,j,i)*W - bu;   // -u_t
    const Real D = u0_(m,IDN,k,j,i);
    const Real sdetg = sqrt(adm::SpatialDet(g11, g12, g13, g22, g23, g33));
    const Real hW = (u0_(m,IEN,k,j,i) + D + w0_(m,IPR,k,j,i)*sdetg)/D;

    if (mut > 1.0) { mb_ejg += vol*D; }
    if (hW*mut/W > 1.0) { mb_ejb += vol*D; }
  }, qdot, lnu, mej_b, mej_g);

  // Heating split: reaction part, NSE exit release, NSE, re-entry take-back,
  // every NSE resync, and the rest mass outside NSE (w < 1).
  Real qphys = 0.0, qexit = 0.0, qreent = 0.0, qnse = 0.0, m_nonnse = 0.0;
  if (has_rhine) {
    Kokkos::parallel_reduce(
      "EllipticaHistRhineSplit", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, Real &mb_qphys, Real &mb_qexit, Real &mb_qreent,
                    Real &mb_qnse, Real &mb_mnon) {
        int m = (idx) / nkji;
        int k = (idx - m * nkji) / nji;
        int j = (idx - m * nkji - k * nji) / nx1;
        int i = (idx - m * nkji - k * nji - j * nx1) + is;
        k += ks;
        j += js;
        Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
        mb_qphys  += vol*aux_(m, rhine::A_QPHYS,  k, j, i);
        mb_qexit  += vol*aux_(m, rhine::A_QEXIT,  k, j, i);
        mb_qreent += vol*aux_(m, rhine::A_QREENT, k, j, i);
        mb_qnse   += vol*aux_(m, rhine::A_QNSE,   k, j, i);
        if (aux_(m, rhine::A_TRANS, k, j, i) < 1.0) { mb_mnon += vol*u0_(m, IDN, k, j, i); }
      },
      qphys, qexit, qreent, qnse, m_nonnse);
  }

  // Currently AthenaK only supports MPI_SUM operations between ranks, but we need MPI_MAX
  // and MPI_MIN operations instead. This is a cheap hack to make it work as intended.
#if MPI_PARALLEL_ENABLED
  if (global_variable::my_rank == 0) {
    MPI_Reduce(MPI_IN_PLACE, &rho_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(MPI_IN_PLACE, &alpha_min, 1, MPI_ATHENA_REAL, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(MPI_IN_PLACE, &T_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(MPI_IN_PLACE, &xerr_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
  } else {
    MPI_Reduce(&rho_max, &rho_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&alpha_min, &alpha_min, 1, MPI_ATHENA_REAL, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&T_max, &T_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&xerr_max, &xerr_max, 1, MPI_ATHENA_REAL, MPI_MAX, 0, MPI_COMM_WORLD);
    rho_max = 0.;
    alpha_min = 0.;
    T_max = 0.;
    xerr_max = 0.;
  }
#endif

  // store data in hdata array
  int n = 0;
  pdata->hdata[n++] = rho_max;
  pdata->hdata[n++] = alpha_min;
  if (has_T)     { pdata->hdata[n++] = T_max; }
  if (has_x)     { pdata->hdata[n++] = xerr_max; }
  pdata->hdata[n++] = mej_b;
  pdata->hdata[n++] = mej_g;
  if (has_rhine) {
    pdata->hdata[n++] = qdot;
    pdata->hdata[n++] = lnu;
    pdata->hdata[n++] = qphys;
    pdata->hdata[n++] = qexit;
    pdata->hdata[n++] = qreent;
    pdata->hdata[n++] = qnse;
    pdata->hdata[n++] = m_nonnse;
  }
}
