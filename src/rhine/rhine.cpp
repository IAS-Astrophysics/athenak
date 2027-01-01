//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rhine.cpp
//! \brief RHINE r-process heating + composition source term coupled to the transition EOS.
//!
//! The composition is the transition EOS's 6 scalars (Ye, Xn, Xp, Xa, Xh, Yh = Xh/Ah).
//! Where the EOS is in full NSE (transition weight w >= 1) the composition is
//! re-synchronized with the table; elsewhere the RHINE network is evaluated and (in
//! apply mode) back-reacts. Heating is implicit: the EOS derives E_B = m(X) from the
//! composition, so the c2p turns the reactions' mass change into heat; only the
//! neutrino loss is an explicit energy/momentum sink.

#include <cstdlib>
#include <iostream>
#include <string>

#include "rhine.hpp"
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "mesh/meshblock_pack.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "driver/driver.hpp"
#include "units/units.hpp"
#include "coordinates/adm.hpp"
#include "eos/primitive_solver_hyd.hpp"
#include "eos/primitive-solver/eos_transition.hpp"
#include "eos/primitive-solver/reset_floor.hpp"
#include "eos/primitive-solver/reset_floor_transition.hpp"
#include "eos/primitive-solver/logs.hpp"

namespace rhine {

namespace {
//----------------------------------------------------------------------------------------
//! \fn Real SqrtGammaAlphaV(...)
//! \brief sqrt(gamma) * alpha * v^dir at cell (m,k,j,i), the flux argument of the exact
//!        expansion rate. v^dir is the Eulerian velocity, w0(IVX+dir)/W.
template<class ADMVars>
KOKKOS_INLINE_FUNCTION
Real SqrtGammaAlphaV(const ADMVars &adm, const DvceArray5D<Real> &w0,
                     int m, int k, int j, int i, int dir) {
  const Real g11 = adm.g_dd(m,0,0,k,j,i), g12 = adm.g_dd(m,0,1,k,j,i);
  const Real g13 = adm.g_dd(m,0,2,k,j,i), g22 = adm.g_dd(m,1,1,k,j,i);
  const Real g23 = adm.g_dd(m,1,2,k,j,i), g33 = adm.g_dd(m,2,2,k,j,i);
  const Real sdetg = Kokkos::sqrt(adm::SpatialDet(g11, g12, g13, g22, g23, g33));

  const Real wv1 = w0(m, IVX, k, j, i);
  const Real wv2 = w0(m, IVY, k, j, i);
  const Real wv3 = w0(m, IVZ, k, j, i);
  const Real Wvsq = g11*wv1*wv1 + g22*wv2*wv2 + g33*wv3*wv3
                  + 2.0*(g12*wv1*wv2 + g13*wv1*wv3 + g23*wv2*wv3);
  const Real iW = 1.0 / Kokkos::sqrt(1.0 + Wvsq);

  const Real wv_dir = (dir == 0) ? wv1 : ((dir == 1) ? wv2 : wv3);
  return sdetg * adm.alpha(m, k, j, i) * (wv_dir * iW);
}

//! Scale a step-averaged rate by wa ahead of this pass's wr*rate; wa = 0 resets it.
KOKKOS_INLINE_FUNCTION
void ScaleRate(Real &a, Real wa) { a = (wa != 0.0) ? wa*a : 0.0; }
}  // namespace

//----------------------------------------------------------------------------------------
//! \fn RHINE::RHINE(MeshBlockPack *ppack, ParameterInput *pin)
//! \brief RHINE constructor: validate the configuration and load the networks.
RHINE::RHINE(MeshBlockPack *ppack, ParameterInput *pin) :
  pmy_pack(ppack) {
  bool is_dynamical_relativistic =
      (pin->DoesBlockExist("adm") || pin->DoesBlockExist("z4c"))
      && pin->DoesBlockExist("mhd");
  if (!is_dynamical_relativistic) {
    std::cout << "### FATAL ERROR in "<< __FILE__ <<" at line " << __LINE__ << std::endl
              << "RHINE requires dyn_grmhd!" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!pin->DoesBlockExist("units")) {
    std::cout << "### FATAL ERROR in "<< __FILE__ <<" at line " << __LINE__ << std::endl
              << "Block <units> required with RHINE!" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  std::string eos_string = pin->GetString("mhd", "dyn_eos");
  if (eos_string.compare("transition") != 0) {
    std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__ << std::endl
              << "RHINE needs the transition EOS (dyn_eos = transition)!" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (pmy_pack->pmhd->nscalars != N_RHINE_SCALARS) {
    std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__ << std::endl
              << "RHINE needs nscalars = " << N_RHINE_SCALARS
              << " (Ye,Xn,Xp,Xa,Xh,Yh), got " << pmy_pack->pmhd->nscalars << "!"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  pmode   = pin->GetOrAddInteger("rhine", "pmode", 1);
  apply   = pin->GetOrAddBoolean("rhine", "apply", true);
  clamp_cold = pin->GetOrAddBoolean("rhine", "clamp_cold", true);
  use_nqt = pin->GetOrAddBoolean("mhd", "use_NQT", false);
  std::string models_path = pin->GetString("rhine", "models_path");
  nets.InitFromFiles(models_path);

  // Diagnostic array.
  int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int nc1 = indcs.nx1 + 2*(indcs.ng);
  int nc2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int nc3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*(indcs.ng)) : 1;
  Kokkos::realloc(aux, nmb, N_RHINE_AUX, nc3, nc2, nc1);
  Kokkos::realloc(r0, nmb, N_RHINE_SCALARS, nc3, nc2, nc1);
}

//----------------------------------------------------------------------------------------
//! \fn RHINE::~RHINE()
RHINE::~RHINE() {}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus RHINE::AddSources(Driver *pdrive, int stage)
//! \brief Per-substep source pass. Freezes the '0' reference at stage 1.
TaskStatus RHINE::AddSources(Driver *pdrive, int stage) {
  if (!apply) { return TaskStatus::complete; }  // diagnostics come from PostStep
  return Dispatch(pdrive, stage, RhinePass::source);
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus RHINE::PostStep(Driver *pdrive, int stage)
//! \brief Once-per-step pass; a no-op except after the final RK stage.
TaskStatus RHINE::PostStep(Driver *pdrive, int stage) {
  if (!post_after_integrator && stage != pdrive->nexp_stages) {
    return TaskStatus::complete;
  }
  return Dispatch(pdrive, stage, RhinePass::poststep);
}

//----------------------------------------------------------------------------------------
//! \fn void RHINE::Diagnostics(Driver *pdrive)
//! \brief Diagnostics-only network evaluation (no resync), for outputs after a step
//! whose PostStep skipped it.
void RHINE::Diagnostics(Driver *pdrive) {
  (void) Dispatch(pdrive, pdrive->nexp_stages, RhinePass::diag);
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus RHINE::Dispatch(Driver *pdrive, int stage, RhinePass pass)
//! \brief Resolve the EOS/error policy template arguments and run the requested pass.
TaskStatus RHINE::Dispatch(Driver *pdrive, int stage, RhinePass pass) {
  using namespace dyngr;      // NOLINT
  using namespace Primitive;  // NOLINT
  ResetCrossingStateOnRegrid();
  // Applied rates are averaged with u0's RK stage weights: aux = wa*aux + wr*rate.
  Real dt_apply = 0.0, wa = 0.0, wr = 1.0;
  if (pass == RhinePass::source) {
    if (stage == 1) { SnapshotReference(); }
    dt_apply = (pdrive->beta[stage-1]) * (pmy_pack->pmesh->dt);
    wa = (stage == 1) ? 0.0 : pdrive->gam0[stage-1];
    wr = pdrive->beta[stage-1];
  }
  if (pmy_pack->pdyngr->error_policy == DynGRMHD_Error::reset_floor) {
    return use_nqt
        ? RunPassEOS<EOSTransition<NQTLogs>, ResetFloor>(pass, dt_apply, wa, wr)
        : RunPassEOS<EOSTransition<NormalLogs>, ResetFloor>(pass, dt_apply, wa, wr);
  }
  return use_nqt
    ? RunPassEOS<EOSTransition<NQTLogs>, ResetFloorTransition>(pass, dt_apply, wa, wr)
    : RunPassEOS<EOSTransition<NormalLogs>, ResetFloorTransition>(pass, dt_apply, wa, wr);
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus RHINE::RunPassEOS(RhinePass pass, Real dt_apply_code, Real wa, Real wr)
//! \brief Resync first, then evaluate the network (GR-Athena++ ordering).
template<class EOSPolicy, class ErrorPolicy>
TaskStatus RHINE::RunPassEOS(RhinePass pass, Real dt_apply_code, Real wa, Real wr) {
  if (pass == RhinePass::poststep) {
    NSEResyncEOS<EOSPolicy, ErrorPolicy>();
    if (!diag_due) {
      diag_fresh = false;
      return TaskStatus::complete;
    }
  }
  diag_fresh = (pass != RhinePass::source);
  return NetworkStepEOS<EOSPolicy, ErrorPolicy>(dt_apply_code, wa, wr);
}

//----------------------------------------------------------------------------------------
//! \fn void RHINE::SnapshotReference()
//! \brief Freeze w0's composition scalars as the network's '0' reference for this step.
void RHINE::SnapshotReference() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  auto &w0 = pmy_pack->pmhd->w0;
  auto &r0_ = r0;

  par_for("rhine_r0", DevExeSpace(), 0, pmy_pack->nmb_thispack-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    for (int l = 0; l < N_RHINE_SCALARS; ++l) {
      r0_(m, l, k, j, i) = w0(m, I_YE + l, k, j, i);
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void RHINE::ResetCrossingStateOnRegrid()
//! \brief AMR/load balancing reorders MeshBlocks but not aux, so the NSE-crossing state
//! no longer belongs to its cells: mark everything unknown.
//! A restart starts from the zero-initialized aux, i.e. unknown as well.
void RHINE::ResetCrossingStateOnRegrid() {
  const int seq = pmy_pack->pmesh->GetAMRLoadBalanceUpdateSeq();
  if (seq == amr_seq) { return; }
  amr_seq = seq;
  Kokkos::deep_copy(Kokkos::subview(aux, Kokkos::ALL,
                                    std::make_pair(static_cast<int>(A_NSEST),
                                                   static_cast<int>(N_RHINE_AUX)),
                                    Kokkos::ALL, Kokkos::ALL, Kokkos::ALL), 0.0);
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus RHINE::NSEResyncEOS()
//! \brief Re-synchronize the advected composition of NSE cells (w >= 1) with the table.
template<class EOSPolicy, class ErrorPolicy>
TaskStatus RHINE::NSEResyncEOS() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int ng = indcs.ng;
  int n1m1 = indcs.nx1 + 2*ng - 1;
  int n2m1 = (indcs.nx2 > 1) ? (indcs.nx2 + 2*ng - 1) : 0;
  int n3m1 = (indcs.nx3 > 1) ? (indcs.nx3 + 2*ng - 1) : 0;

  auto &w0   = pmy_pack->pmhd->w0;
  auto &u0   = pmy_pack->pmhd->u0;
  auto &temp = pmy_pack->pdyngr->temperature;
  auto &adm  = pmy_pack->padm->adm;
  auto &aux_ = aux;
  auto eos = static_cast<dyngr::DynGRMHDPS<EOSPolicy, ErrorPolicy>*>(
                 pmy_pack->pdyngr)->eos.ps.GetEOS();
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const Real dt_code = pmy_pack->pmesh->dt;
  auto &size = pmy_pack->pmb->mb_size;
  auto &flx1 = pmy_pack->pmhd->uflx.x1f;
  auto &flx2 = pmy_pack->pmhd->uflx.x2f;
  auto &flx3 = pmy_pack->pmhd->uflx.x3f;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;

  // Excised cells hold no physical matter (see NetworkStepEOS).
  const bool excise_ = pmy_pack->pcoord->coord_data.bh_excise;
  auto &excision_floor_ = pmy_pack->pcoord->excision_floor;

  par_for("rhine_nse", DevExeSpace(), 0, pmy_pack->nmb_thispack-1,
          0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    aux_(m, A_MEX, k, j, i) = 0.0;
    if (excise_ && excision_floor_(m, k, j, i)) {
      aux_(m, A_DWDT, k, j, i) = 0.0;
      aux_(m, A_QSW, k, j, i) = 0.0;
      return;
    }
    const Real n_fm3 = w0(m, IDN, k, j, i) / eos.GetBaryonMass();
    const Real T = temp(m, 0, k, j, i);
    aux_(m, A_QREENT, k, j, i) = 0.0;
    aux_(m, A_QNSE, k, j, i) = 0.0;

    Real Y[MAX_SPECIES] = {0.0};
    for (int l = 0; l < N_RHINE_SCALARS; ++l) { Y[SCYE + l] = w0(m, I_YE + l, k, j, i); }
    const Real D = u0(m, IDN, k, j, i);

    const Real st = aux_(m, A_NSEST, k, j, i);
    const Real m_old = eos.GetMassExcess(Y);
    aux_(m, A_MEX, k, j, i) = m_old;
    const Real w = eos.GetTransitionFactor(n_fm3, T);
    const Real w_old = aux_(m, A_WOLD, k, j, i);
    aux_(m, A_WOLD, k, j, i) = w;
    aux_(m, A_DWDT, k, j, i) = 0.0;
    aux_(m, A_QSW, k, j, i) = 0.0;

    const bool active = dt_code > 0.0 && k >= ks && k <= ke && j >= js && j <= je
                        && i >= is && i <= ie;
    Real Wlor = 1.0;
    if (active) {
      const Real g11 = adm.g_dd(m,0,0,k,j,i), g12 = adm.g_dd(m,0,1,k,j,i);
      const Real g13 = adm.g_dd(m,0,2,k,j,i), g22 = adm.g_dd(m,1,1,k,j,i);
      const Real g23 = adm.g_dd(m,1,2,k,j,i), g33 = adm.g_dd(m,2,2,k,j,i);
      const Real wv1 = w0(m, IVX, k, j, i);
      const Real wv2 = w0(m, IVY, k, j, i);
      const Real wv3 = w0(m, IVZ, k, j, i);
      Wlor = Kokkos::sqrt(1.0 + g11*wv1*wv1 + g22*wv2*wv2 + g33*wv3*wv3
                          + 2.0*(g12*wv1*wv2 + g13*wv1*wv3 + g23*wv2*wv3));
      // D Dw/Dt = D_old d_t w + mass flux times the face jumps of w (last-stage flux,
      // which sits at the step centre); w_old is unknown after a regrid.
      if (st != 0.0) {
        auto wt = [&](int kk, int jj, int ii) {
          return eos.GetTransitionFactor(w0(m, IDN, kk, jj, ii) / eos.GetBaryonMass(),
                                         temp(m, 0, kk, jj, ii));
        };
        Real fl = flx1(m, IDN, k, j, i), fr = flx1(m, IDN, k, j, i+1);
        Real divf = (fr - fl) / size.d_view(m).dx1;
        Real adv = 0.5*(fr*(wt(k, j, i+1) - w) + fl*(w - wt(k, j, i-1)))
               / size.d_view(m).dx1;
        if (multi_d) {
          fl = flx2(m, IDN, k, j, i), fr = flx2(m, IDN, k, j+1, i);
          divf += (fr - fl) / size.d_view(m).dx2;
          adv += 0.5*(fr*(wt(k, j+1, i) - w) + fl*(w - wt(k, j-1, i)))
                 / size.d_view(m).dx2;
        }
        if (three_d) {
          fl = flx3(m, IDN, k, j, i), fr = flx3(m, IDN, k+1, j, i);
          divf += (fr - fl) / size.d_view(m).dx3;
          adv += 0.5*(fr*(wt(k+1, j, i) - w) + fl*(w - wt(k-1, j, i)))
                 / size.d_view(m).dx3;
        }
        const Real ddw = (D + dt_code*divf) * (w - w_old) / dt_code + adv;
        aux_(m, A_DWDT, k, j, i) = ddw / D;
        if (ddw != 0.0) {
          aux_(m, A_QSW, k, j, i) = -Wlor * eos.GetBranchEnergyGap(n_fm3, T, Y) * ddw;
        }
      }
    }
    if (w < 1.0) {
      if (st == 3.0 || st == 0.0) { aux_(m, A_NSEST, k, j, i) = 1.0; }
      return;
    }
    aux_(m, A_NSEST, k, j, i) = 2.0;

    if (!eos.NSEResync(n_fm3, T, Y)) { return; }
    const Real m_new = eos.GetMassExcess(Y);
    aux_(m, A_MEX, k, j, i) = m_new;

    // Ye (l = 0) is not part of the resync.
    for (int l = 1; l < N_RHINE_SCALARS; ++l) {
      w0(m, I_YE + l, k, j, i) = Y[SCYE + l];
      u0(m, I_YE + l, k, j, i) = Y[SCYE + l] * D;
    }

    if (active) {
      const Real q_nse = -D * Wlor * (m_new - m_old)
                         / (eos.GetBaryonMassMeV() * dt_code);
      aux_(m, A_QNSE, k, j, i) = q_nse;

      if (st == 1.0 || st == 3.0) { aux_(m, A_QREENT, k, j, i) = q_nse; }
    }
  });

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus RHINE::NetworkStepEOS(Real dt_apply_code, Real wa, Real wr)
//! \brief Evaluate RHINE per cell: diagnostics always, back-reaction if dt_apply_code > 0.
template<class EOSPolicy, class ErrorPolicy>
TaskStatus RHINE::NetworkStepEOS(Real dt_apply_code, Real wa, Real wr) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  int nmb = pmy_pack->nmb_thispack;

  auto &w0   = pmy_pack->pmhd->w0;
  auto &u0   = pmy_pack->pmhd->u0;
  auto &temp = pmy_pack->pdyngr->temperature;
  auto &size = pmy_pack->pmb->mb_size;
  auto &adm  = pmy_pack->padm->adm;
  auto &aux_ = aux;
  auto &r0_  = r0;

  // EOS (copy; Kokkos Views inside are device handles).
  auto eos = static_cast<dyngr::DynGRMHDPS<EOSPolicy, ErrorPolicy>*>(
                 pmy_pack->pdyngr)->eos.ps.GetEOS();

  const Real time_cgs = pmy_pack->punit->time_cgs();
  // RHINE's rates are endpoint differences over dt, so the network gets the full
  // step (as in gr-athena) while the sources are applied over the substep.
  const Real dt_code = pmy_pack->pmesh->dt;
  // The rates are endpoint differences over dt, and the QSE branch relaxes toward a
  // target over dt, so both diverge as 1/dt on a step much shorter than the previous
  // one (tlim truncation). Evaluating there yields garbage, so skip it.
  const Real dt_prev = pmy_pack->pmesh->dtold;
  const bool net_on = (dt_code > 0.0) &&
                      (!(dt_prev > 0.0) || dt_code >= 1.0e-3*dt_prev);
  // Back-react only in the source pass; there the frozen r0 is the '0' reference.
  const bool apply_ = apply && (dt_apply_code > 0.0);
  const bool use_r0 = apply_;
  // The deposited heating (A_HEAT, A_QDOT, A_LNU, A_QPHYS) is recorded where it is
  // applied: in the source stages.
  const bool own_rates = apply_ || !apply;

  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;

  // BH excision.
  const bool excise_ = pmy_pack->pcoord->coord_data.bh_excise;
  auto &excision_floor_ = pmy_pack->pcoord->excision_floor;

  RhineNets nets_ = nets;
  const int  pmode_ = pmode;
  const bool clamp_cold_ = clamp_cold;

  constexpr Real MEV_TO_ERG = 1.602176634e-6;    // erg per MeV
  constexpr Real M_U_G      = 1.66053906660e-24; // atomic mass unit [g]
  // RHINE zeroes every rate below T9 = 0.1, which assumes r-process heating keeps
  // ejecta above 0.1 GK until the neutrons are gone. Cold low-entropy tidal matter
  // leaves NSE already below that and then never ignites (X_n ~ 0.7 frozen). Neutron
  // capture is not temperature gated, so while free neutrons remain the networks are
  // evaluated at T9 = 0.1, inside their training range (as GR-Athena++ f811c71b).
  constexpr Real T9_LOW     = 0.1;
  constexpr Real YN_MIN     = 1e-3;
  constexpr Real YE_MAX     = 0.45;
  constexpr Real T9_PER_MEV = 11.604442475978844;

  par_for("rhine_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (own_rates) {
      ScaleRate(aux_(m, A_HEAT,  k, j, i), wa);
      ScaleRate(aux_(m, A_QDOT,  k, j, i), wa);
      ScaleRate(aux_(m, A_LNU,   k, j, i), wa);
      ScaleRate(aux_(m, A_QPHYS, k, j, i), wa);
    }
    if (apply_) {
      ScaleRate(aux_(m, A_QEXIT, k, j, i), wa);
      ScaleRate(aux_(m, A_JEXIT, k, j, i), wa);
    }
    if (excise_ && excision_floor_(m, k, j, i)) {
      for (int l = 0; l < A_NSEST; ++l) {
        if (l != A_HEAT && l != A_QDOT && l != A_LNU && l != A_QPHYS) {
          aux_(m, l, k, j, i) = 0.0;
        }
      }
      return;
    }
    const Real mb_conv = eos.GetBaryonMass();     // combined mass+density factor
    const Real mb_MeV  = eos.GetBaryonMassMeV();   // raw baryon mass [MeV]
    const Real n_fm3   = w0(m, IDN, k, j, i) / mb_conv;
    const Real T       = temp(m, 0, k, j, i);      // MeV

    Real Y[MAX_SPECIES] = {0.0};
    Y[SCYE] = w0(m, I_YE, k, j, i);
    Y[SCXN] = w0(m, I_XN, k, j, i);
    Y[SCXP] = w0(m, I_XP, k, j, i);
    Y[SCXA] = w0(m, I_XA, k, j, i);
    Y[SCXH] = w0(m, I_XH, k, j, i);
    Y[SCYH] = w0(m, I_YH, k, j, i);

    // Always-on diagnostics.
    const Real w = eos.GetTransitionFactor(n_fm3, T);
    aux_(m, A_TRANS, k, j, i) = w;
    aux_(m, A_XERR, k, j, i) = Y[SCXN] + Y[SCXP] + Y[SCXA] + Y[SCXH] - 1.0;

    aux_(m, A_FNU,  k, j, i) = 0.0;
    aux_(m, A_DYE,  k, j, i) = 0.0;
    aux_(m, A_DYN,  k, j, i) = 0.0;
    aux_(m, A_DYP,  k, j, i) = 0.0;
    aux_(m, A_DYA,  k, j, i) = 0.0;
    aux_(m, A_DYH,  k, j, i) = 0.0;
    aux_(m, A_DAH,  k, j, i) = 0.0;
    aux_(m, A_DMA,  k, j, i) = 0.0;

    const Real D = u0(m, IDN, k, j, i);

    // --- Full-NSE interior (w >= 1): no network sources. The table resync runs once
    //     per step in NSEResyncEOS; doing it here would overwrite registers between
    //     stage combinations and invalidate the frozen r0 reference.
    if (w >= 1.0) { return; }
    const Real omw = 1.0 - w;  // share of m(X) in the blended energy

    // --- Out-of-NSE (w < 1): evaluate the network.
    if (!net_on || !(T > 0.0)) { return; }
    // Sanitize + convert mass fractions to the network's per-baryon abundances.
    Real Y_s[MAX_SPECIES];
    eos.GetSanitizedMassFractions(Y, Y_s);
    const Real ye = Y_s[SCYE];
    const Real ah = Primitive::heavy_a(Y_s[SCXH], Y_s[SCYH]);
    // Outside the network's trained domain [4,300]: floored/seeded composition.
    // if (ah < 4.0) { return; }
    Real yn = Y_s[SCXN];
    Real ya = 0.25 * Y_s[SCXA];
    Real yh = (Y_s[SCXH] > 0.0) ? Y_s[SCYH] : 0.0;
    const Real s_max = 1.0 - 1e-12;
    const Real s_b   = yn + 4.0*ya + ah*yh;
    if (s_b > s_max) {
      const Real f = s_max / s_b;
      yn *= f; ya *= f; yh *= f;
    }
    const Real g11 = adm.g_dd(m,0,0,k,j,i), g12 = adm.g_dd(m,0,1,k,j,i);
    const Real g13 = adm.g_dd(m,0,2,k,j,i), g22 = adm.g_dd(m,1,1,k,j,i);
    const Real g23 = adm.g_dd(m,1,2,k,j,i), g33 = adm.g_dd(m,2,2,k,j,i);
    const Real wv1 = w0(m, IVX, k, j, i);
    const Real wv2 = w0(m, IVY, k, j, i);
    const Real wv3 = w0(m, IVZ, k, j, i);
    const Real Wvsq = g11*wv1*wv1 + g22*wv2*wv2 + g33*wv3*wv3
                    + 2.0*(g12*wv1*wv2 + g13*wv1*wv3 + g23*wv2*wv3);
    const Real Wlor = Kokkos::sqrt(1.0 + Wvsq);
    const Real alpha = adm.alpha(m, k, j, i);
    const Real dt_net = dt_code * (alpha / Wlor) * time_cgs;  // full-step proper time [s]
    const Real dt_ap  = dt_apply_code * (alpha / Wlor) * time_cgs;  // substep proper [s]

    // Expansion rate D ln(rho)/Dtau = -div(u) [1/s]. Exact up to O(v^2 d_t):
    //   W*trK - (W/(alpha*sqrt(gamma))) d_i(sqrt(gamma) alpha v^i),
    // obtained by eliminating d_t(sqrt(gamma)) via d_t ln sqrt(gamma) = -alpha trK + D_i
    // beta^i, which also cancels the shift. Reduces to -d_i v^i in flat space at rest, and
    // to trK for static matter. RHINE clamps |drho| to >= 0.3/s internally.
    Real div = (SqrtGammaAlphaV(adm, w0, m, k, j, i+1, 0)
              - SqrtGammaAlphaV(adm, w0, m, k, j, i-1, 0)) * 0.5 / size.d_view(m).dx1;
    if (multi_d) {
      div += (SqrtGammaAlphaV(adm, w0, m, k, j+1, i, 1)
            - SqrtGammaAlphaV(adm, w0, m, k, j-1, i, 1)) * 0.5 / size.d_view(m).dx2;
    }
    if (three_d) {
      div += (SqrtGammaAlphaV(adm, w0, m, k+1, j, i, 2)
            - SqrtGammaAlphaV(adm, w0, m, k-1, j, i, 2)) * 0.5 / size.d_view(m).dx3;
    }
    const Real detg = adm::SpatialDet(g11, g12, g13, g22, g23, g33);
    Real uxx, uxy, uxz, uyy, uyz, uzz;
    adm::SpatialInv(1.0/detg, g11, g12, g13, g22, g23, g33,
                    &uxx, &uxy, &uxz, &uyy, &uyz, &uzz);
    const Real trK = uxx*adm.vK_dd(m,0,0,k,j,i) + uyy*adm.vK_dd(m,1,1,k,j,i)
                   + uzz*adm.vK_dd(m,2,2,k,j,i)
                   + 2.0*(uxy*adm.vK_dd(m,0,1,k,j,i) + uxz*adm.vK_dd(m,0,2,k,j,i)
                        + uyz*adm.vK_dd(m,1,2,k,j,i));
    const Real drho = (Wlor*trK - (Wlor/(alpha*Kokkos::sqrt(detg))) * div) / time_cgs;

    const Real n_cm3   = n_fm3 * 1e39;
    const Real rho_cgs = M_U_G * n_cm3;                  // RHINE input [g/cm^3]

    // Mass excess [MeV/baryon] of the network abundances, from the EOS.
    auto mass_excess = [&](Real ye_, Real yn_, Real ya_, Real yh_, Real ah_) {
      Real Ym[MAX_SPECIES];
      Ym[SCYE] = ye_;
      Ym[SCXN] = yn_;
      Ym[SCXP] = 1.0 - yn_ - 4.0*ya_ - ah_*yh_;
      Ym[SCXA] = 4.0*ya_;
      Ym[SCXH] = ah_*yh_;
      Ym[SCYH] = yh_;
      return eos.GetMassExcess(Ym);
    };
    Real ye0 = ye, yn0 = yn, ya0 = ya, yh0 = yh, ah0 = ah;
    const Real m_now = mass_excess(ye, yn, ya, yh, ah);
    if (use_r0) {
      Real Y0[MAX_SPECIES] = {0.0};
      Real Y0_s[MAX_SPECIES];
      for (int l = 0; l < N_RHINE_SCALARS; ++l) { Y0[SCYE + l] = r0_(m, l, k, j, i); }
      eos.GetSanitizedMassFractions(Y0, Y0_s);
      // Step-start states without heavy nuclei (A_h = 1, the atmosphere) lie outside
      // the network's [4,300]: keep the current-state reference for those cells.
      const Real ah0_s = Primitive::heavy_a(Y0_s[SCXH], Y0_s[SCYH]);
      if (ah0_s >= 4.0) {
        ye0 = Y0_s[SCYE];
        ah0 = ah0_s;
        yn0 = Y0_s[SCXN];
        ya0 = 0.25 * Y0_s[SCXA];
        yh0 = Y0_s[SCYH];
        const Real s_b0 = yn0 + 4.0*ya0 + ah0*yh0;
        if (s_b0 > s_max) {
          const Real f0 = s_max / s_b0;
          yn0 *= f0; ya0 *= f0; yh0 *= f0;
        }
      }
    }

    Real T_net = T;
    if (clamp_cold_ && T*T9_PER_MEV < T9_LOW && yn > YN_MIN && ye < YE_MAX) {
      T_net = 1.0001*T9_LOW/T9_PER_MEV;
    }
    Real dye, dyn, dyp, dya, dyh, dah, dma, fnu;
    nets_.run(rho_cgs, T_net, ye, yn, ya, yh, ah, drho, dt_net,
              ye0, yn0, ya0, yh0, ah0,
              dye, dyn, dyp, dya, dyh, dah, fnu, pmode_);

    if (!(Kokkos::isfinite(dye) && Kokkos::isfinite(dyn) && Kokkos::isfinite(dyp) &&
          Kokkos::isfinite(dya) && Kokkos::isfinite(dyh) && Kokkos::isfinite(dah) &&
          Kokkos::isfinite(fnu))) {
      dye = dyn = dyp = dya = dyh = dah = fnu = 0.0;
    }
    // Release of this call's reaction increments; fnu (model 8) is its neutrino share.
    {
      const Real dxh1 = dah*yh0 + ah0*dyh + dt_net*dah*dyh;
      Real yn1 = Kokkos::fmax(yn + dyn*dt_net, 0.0);
      Real ya1 = Kokkos::fmax(ya + dya*dt_net, 0.0);
      const Real ah1 = Kokkos::fmax(ah + dah*dt_net, 1.0);
      Real yh1 = Kokkos::fmax(ah*yh + dxh1*dt_net, 0.0) / ah1;
      const Real s1 = yn1 + 4.0*ya1 + ah1*yh1;
      if (s1 > s_max) {
        const Real f1 = s_max / s1;
        yn1 *= f1; ya1 *= f1; yh1 *= f1;
      }
      dma = (mass_excess(ye + dye*dt_net, yn1, ya1, yh1, ah1) - m_now) / dt_net;
      if (!Kokkos::isfinite(dma)) { dma = 0.0; }
    }
    if (!(dma < 0.0)) { fnu = 0.0; }

    // Diagnostics.
    if (own_rates) {
      aux_(m, A_HEAT, k, j, i) += wr * (-(1.0 - fnu) * omw * dma * MEV_TO_ERG * n_cm3);
    }
    aux_(m, A_FNU,  k, j, i) = fnu;
    aux_(m, A_DYE,  k, j, i) = dye;
    aux_(m, A_DYN,  k, j, i) = dyn;
    aux_(m, A_DYP,  k, j, i) = dyp;
    aux_(m, A_DYA,  k, j, i) = dya;
    aux_(m, A_DYH,  k, j, i) = dyh;
    aux_(m, A_DAH,  k, j, i) = dah;
    aux_(m, A_DMA,  k, j, i) = dma;
    const Real to_code = D / mb_MeV * alpha * time_cgs;  // densitized code rate
    const Real lnu = -fnu * omw * dma * to_code;
    const Real qdot = -omw * dma * to_code - lnu;
    const bool exiting = apply_ && aux_(m, A_NSEST, k, j, i) >= 2.0;
    if (own_rates) {
      aux_(m, A_QDOT, k, j, i) += wr * qdot;
      aux_(m, A_LNU,  k, j, i) += wr * lnu;
      if (!exiting) { aux_(m, A_QPHYS, k, j, i) += wr * qdot; }
    }

    if (exiting) {
      aux_(m, A_QEXIT, k, j, i) += wr * qdot;
      aux_(m, A_JEXIT, k, j, i) -= wr * dma * to_code;
      aux_(m, A_NSEST, k, j, i) = 3.0;
    }

    if (!apply_) { return; }

    // --- Apply. Heating is implicit ((1-w) m(X) feeds eps via c2p); the neutrino loss
    //     is an explicit tau/momentum sink.
    // (Xh1 - Xh0)/dt_net; must use the '0' reference for the baryon-number identity
    // dyn + dyp + 4 dya + dxh = 0 to hold.
    const Real dxh = dah*yh0 + ah0*dyh + dt_net*dah*dyh;
    u0(m, I_XN, k, j, i) += D * dyn * dt_ap;
    u0(m, I_XP, k, j, i) += D * dyp * dt_ap;
    u0(m, I_XA, k, j, i) += D * 4.0 * dya * dt_ap;
    u0(m, I_XH, k, j, i) += D * dxh * dt_ap;
    u0(m, I_YE, k, j, i) += D * dye * dt_ap;
    u0(m, I_YH, k, j, i) += D * dyh * dt_ap;

    // Neutrino energy sink (no 1/W; four-force tau projection).
    u0(m, IEN, k, j, i) += D * fnu * omw * (dma / mb_MeV)
                           * (dt_apply_code * alpha * time_cgs);
    // Neutrino momentum sink (proper-time factor).
    const Real snu = D * fnu * omw * (dma / mb_MeV) * dt_ap;
    const Real u_d_1 = g11*wv1 + g12*wv2 + g13*wv3;
    const Real u_d_2 = g12*wv1 + g22*wv2 + g23*wv3;
    const Real u_d_3 = g13*wv1 + g23*wv2 + g33*wv3;
    u0(m, IM1, k, j, i) += snu * u_d_1;
    u0(m, IM2, k, j, i) += snu * u_d_2;
    u0(m, IM3, k, j, i) += snu * u_d_3;

    // Conservative repair of any negative species landing (transfer to largest).
    const int sp[4] = {I_XN, I_XP, I_XA, I_XH};
    Real Xs[4];
    int lmax = 0;
    bool neg = false;
    for (int l = 0; l < 4; ++l) {
      Xs[l] = u0(m, sp[l], k, j, i);
      if (Xs[l] < 0.0) { neg = true; }
      if (Xs[l] > Xs[lmax]) { lmax = l; }
    }
    if (neg) {
      for (int l = 0; l < 4; ++l) {
        if (Xs[l] < 0.0) { Xs[lmax] += Xs[l]; Xs[l] = 0.0; }
      }
      for (int l = 0; l < 4; ++l) { u0(m, sp[l], k, j, i) = Xs[l]; }
    }
  });

  if (apply_) {
    pmy_pack->pdyngr->EnforceSpeciesSum(u0, is, ie, js, je, ks, ke);
  }

  return TaskStatus::complete;
}

}  // namespace rhine
