//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <math.h>

#include <cstdlib>

#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "bvals/bvals.hpp"
#include "driver/driver.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/adm.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "dyn_grmhd/efl/efl.hpp"
#include "dyn_grmhd/efl/efl_eos.hpp"
#include "dyn_grmhd/efl/efl_kernels.hpp"
#include "dyn_grmhd/efl/efl_kernels_mhd.hpp"

#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/piecewise_polytrope.hpp"
#include "eos/primitive-solver/eos_compose.hpp"
#include "eos/primitive-solver/eos_hybrid.hpp"
#include "eos/primitive-solver/eos_transition.hpp"
#include "eos/primitive-solver/reset_floor.hpp"
#include "eos/primitive-solver/reset_floor_transition.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace dyngr {

namespace {

Real MaxAbsFaceB(MeshBlockPack *ppack) {
  auto &indcs = ppack->pmesh->mb_indcs;
  const int nmb1 = ppack->nmb_thispack - 1;
  const int n1 = indcs.nx1 + 2*indcs.ng;
  const int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng) : 1;
  const int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng) : 1;
  auto b1 = ppack->pmhd->b0.x1f;
  auto b2 = ppack->pmhd->b0.x2f;
  auto b3 = ppack->pmhd->b0.x3f;

  Real bmax = 0.0, m1 = 0.0, m2 = 0.0, m3 = 0.0;
  Kokkos::parallel_reduce("efl_maxb1", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                          (nmb1+1)*n3*n2*(n1+1)),
  KOKKOS_LAMBDA(const int idx, Real &mx) {
    const int nji = n2*(n1+1);
    const int m = idx/(n3*nji);
    const int r = idx - m*n3*nji;
    const int k = r/nji;
    const int j = (r - k*nji)/(n1+1);
    const int i = r - k*nji - j*(n1+1);
    mx = fmax(mx, fabs(b1(m,k,j,i)));
  }, Kokkos::Max<Real>(m1));
  Kokkos::parallel_reduce("efl_maxb2", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                          (nmb1+1)*n3*(n2+1)*n1),
  KOKKOS_LAMBDA(const int idx, Real &mx) {
    const int nji = (n2+1)*n1;
    const int m = idx/(n3*nji);
    const int r = idx - m*n3*nji;
    const int k = r/nji;
    const int j = (r - k*nji)/n1;
    const int i = r - k*nji - j*n1;
    mx = fmax(mx, fabs(b2(m,k,j,i)));
  }, Kokkos::Max<Real>(m2));
  Kokkos::parallel_reduce("efl_maxb3", Kokkos::RangePolicy<>(DevExeSpace(), 0,
                          (nmb1+1)*(n3+1)*n2*n1),
  KOKKOS_LAMBDA(const int idx, Real &mx) {
    const int nji = n2*n1;
    const int m = idx/((n3+1)*nji);
    const int r = idx - m*(n3+1)*nji;
    const int k = r/nji;
    const int j = (r - k*nji)/n1;
    const int i = r - k*nji - j*n1;
    mx = fmax(mx, fabs(b3(m,k,j,i)));
  }, Kokkos::Max<Real>(m3));
  bmax = fmax(m1, fmax(m2, m3));

#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &bmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  return bmax;
}
} // namespace

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::UpdateEFL(Driver *pdrive, int stage) {
  if (fixed_evolution || stage != 1) {
    return TaskStatus::complete;
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto &eos_ = eos.ps.GetEOS();

  if (!efl_data.initialized) {
    efl_params.rho_thr = efl_params.atm_threshold*eos_.GetDensityFloor()*
                         eos_.GetBaryonMass();

    const Real bmax = MaxAbsFaceB(pmy_pack);
    efl_params.phys = (bmax > 0.0) ? efl::EFLPhys::grmhd : efl::EFLPhys::grhd;
    efl_params.mhd_family = (efl_params.phys == efl::EFLPhys::grmhd);
    if (efl_params.mhd_family) {
      if (pdrive->integrator == "rk4") {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "EFL with a magnetic field (max|B| = " << bmax
                  << ") and <time>/integrator = rk4 is refused: MHD::CopyCons does not "
                  << "update the rk4 registers (the hydro version does), so magnetised "
                  << "rk4 runs are not a consistent time integration upstream.  Use rk2 "
                  << "or rk3." << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (efl_params.prim_amp && efl_params.ho_scheme == efl::EFLHOScheme::cs5) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "efl_acoustic_amp = primitive is implemented for the "
                  << "GRHD characteristic flux only.  This run has "
                  << "a magnetic field (max|B| = " << bmax << ") and uses the GRMHD face "
                  << "kernel: use efl_acoustic_amp = conserved." << std::endl;
        std::exit(EXIT_FAILURE);
      }
      efl_data.AllocateMHD(pmy_pack, efl_params.ho_scheme, efl_params.diag);
      if (global_variable::my_rank == 0) {
        const bool echo = (efl_params.ho_scheme == efl::EFLHOScheme::echo);
        const char *ho_mode = echo ?
            ", HO = echo (MHD wiring test: F_HO = F_LO and E_HO = E_LO, fluxes and EMFs "
            "must equal LO)" :
            ", HO = cs5 (characteristic CS5 in the face frame, DOTs, qe ramp; the "
            "componentwise flux only as its in-kernel fallback)";
        const char *face_rule = (efl_params.face_rule == efl::EFLFaceRule::max) ?
            ", face rule = max(ER_L, ER_R)" : ", face rule = mean (gr-athena++)";
        const char *spacetime =
            (efl_params.spacetime_reason == efl::kSTZ4c) ?
            ", spacetime = dynamical (Z4c)" :
            ((efl_params.spacetime_reason == efl::kSTAdmDynamic) ?
             ", spacetime = dynamical (<adm> dynamic; first order in time upstream, "
             "validated through Z4c)" :
             ", spacetime = stationary (static <adm>)");
        const char *mprep = echo ? ", no metric prep (echo)" :
            (efl::kLoaderUsesMprep ? ", metric prep rebuilt every stage" :
                                     ", metric prep in-thread every stage");
        std::cout << "EFL: enabled, physics = GRMHD, sensor order = "
                  << efl::kSensorOrder << ", rho_thr = " << efl_params.rho_thr
                  << ", atm halo " << (efl_params.atm_halo ? "on" : "off");
        if (efl_params.contrast > 0.0) {
          std::cout << ", contrast gate kc = " << efl_params.contrast;
        } else {
          std::cout << ", contrast gate off";
        }
        if (efl_params.sigma_max > 0.0) {
          std::cout << ", sigma gate on (b^2 > " << efl_params.sigma_max << " rho)";
        } else {
          std::cout << ", sigma gate off";
        }
        std::cout << ", FOFC " << (efl_params.use_fofc ? "on" : "off")
                  << face_rule << ho_mode << spacetime << mprep;
        if (!echo) {
          if constexpr (efl::IsTabulatedEOS<EOSPolicy>::value) {
            std::cout << ", kt per face (table chord, clamped to [0, " << efl::kKtMax
                      << "])";
          } else {
            std::cout << ", kt = " << efl::ThermalKt(eos);
          }
        }
        std::cout << (efl_params.diag ? ", counters on" : "") << std::endl;
      }
    } else if (global_variable::my_rank == 0) {
      const char *ho_mode = (efl_params.ho_scheme == efl::EFLHOScheme::echo) ?
          ", HO = echo (wiring test: F_HO = F_LO, fluxes must equal LO)" :
          ", HO = cs5 (GRHD characteristic CS5)";
      const char *face_rule = (efl_params.face_rule == efl::EFLFaceRule::max) ?
          ", face rule = max(ER_L, ER_R)" : ", face rule = mean (gr-athena++)";
      std::cout << "EFL: enabled, physics = GRHD, sensor order = "
                << efl::kSensorOrder << ", rho_thr = " << efl_params.rho_thr
                << ", atm halo " << (efl_params.atm_halo ? "on" : "off");
      if (efl_params.contrast > 0.0) {
        std::cout << ", contrast gate kc = " << efl_params.contrast;
      } else {
        std::cout << ", contrast gate off";
      }
      std::cout << ", FOFC " << (efl_params.use_fofc ? "on" : "off")
                << face_rule << ho_mode;
      if (efl_params.ho_scheme == efl::EFLHOScheme::cs5) {
        if constexpr (efl::IsTabulatedEOS<EOSPolicy>::value) {
          std::cout << ", kt per face (table chord, clamped to [0, " << efl::kKtMax
                    << "])";
        } else {
          std::cout << ", kt = " << efl::ThermalKt(eos);
        }
        std::cout << ", c2_gate = " << efl::kC2Gate;
        std::cout << (efl_params.prim_amp ?
                      ", acoustic amplitudes from primitive differences" :
                      ", acoustic amplitudes from conserved differences");
      }
      std::cout << (efl_params.diag ? ", counters on" : "") << std::endl;
    }
    efl_data.initialized = true;
  }

  if (efl_data.amr) {
    const int seq = pmy_pack->pmesh->GetAMRLoadBalanceUpdateSeq();
    if (efl_data.mesh_seq >= 0 && seq != efl_data.mesh_seq) {
      efl_data.nregrid += 1;
      Kokkos::deep_copy(efl_data.coarse_er, efl_params.cmax);
    }
    efl_data.mesh_seq = seq;
    auto &ncyc = pmy_pack->pmesh->pmr->ncyc_since_ref;
    const int gids = pmy_pack->gids;
    const int nmb = pmy_pack->nmb_thispack;
    for (int m = 0; m < nmb; ++m) {
      const int full = (ncyc(gids + m) >= efl::kNRing - 1) ? 1 : 0;
      efl_data.ring_full.h_view(m) = full;
      efl_data.nblk_short += 1 - full;
    }
    efl_data.nblk_all += nmb;
    efl_data.ring_full.template modify<HostMemSpace>();
    efl_data.ring_full.template sync<DevExeSpace>();
  }

  efl_data.AdvanceRing(pmy_pack->pmesh->time);
  efl_data.BuildTimeWeights();

  const int nmb1 = pmy_pack->nmb_thispack - 1;
  const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng - 1) : 0;

  const efl::EFLProxyConst pconst = efl::MakeProxyConst(eos);
  const int head = efl_data.head;
  const bool diag = efl_params.diag;
  auto s_ = efl_data.s;
  auto cnt_ = efl_data.cnt;
  auto &w0_ = pmy_pack->pmhd->w0;
  auto &temp_ = temperature;
  auto eos_dev = eos;
  const int nmhd_ = pmy_pack->pmhd->nmhd;
  const int nscal_ = pmy_pack->pmhd->nscalars;

  par_for("efl_entropy", DevExeSpace(), 0, nmb1, 0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real rho = w0_(m,IDN,k,j,i);
    const Real p = w0_(m,IPR,k,j,i);
    const Real T = temp_(m,0,k,j,i);
    Real Y[MAX_SPECIES] = {0.0};
    for (int n = 0; n < nscal_; ++n) {
      Y[n] = w0_(m,nmhd_+n,k,j,i);
    }
    if (diag && pconst.needs_norm && T < 0.0) {
      Kokkos::atomic_inc(&cnt_(efl::kPWPTnegClamp));
    }
    s_(m,head,k,j,i) = efl::EntropyProxy(eos_dev, rho, p, T, Y, pconst);
  });

  efl::ComputeResidual(pmy_pack, efl_data, efl_params, pconst.gamma_th,
                       pconst.needs_norm);

  efl_data.ncycle_since_start += 1;

  if (pmy_pack->pmesh->multilevel) {
    pmy_pack->pmesh->pmr->RestrictCC(efl_data.er, efl_data.coarse_er);
  }
  return pbval_efl->PackAndSendCC(efl_data.er, efl_data.coarse_er);
}

template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLRecvPrep(Driver *pdrive, int stage) {
  if (fixed_evolution || stage != 1) {
    return TaskStatus::complete;
  }
  TaskStatus tstat = pbval_efl->RecvAndUnpackCC(efl_data.er, efl_data.coarse_er);
  if (tstat != TaskStatus::complete) {
    return tstat;
  }
  if (pmy_pack->pmesh->multilevel) {
    pbval_efl->FillCoarseInBndryCC(efl_data.er, efl_data.coarse_er);
    pbval_efl->ProlongateCC(efl_data.er, efl_data.coarse_er);
  }
  efl::FillPhysicalBoundaryER(pmy_pack, efl_data);
  efl::SetBlockFlags(pmy_pack, efl_data, efl_params);
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLCheckEOS(ParameterInput *pin) {
  if (!efl_params.enabled || efl_params.ho_scheme != efl::EFLHOScheme::cs5) {
    return;
  }
  std::string why;
  if constexpr (efl::IsHybridEOS<EOSPolicy>::value ||
                efl::IsTabulatedEOS<EOSPolicy>::value) {
    if (pin->GetOrAddString("mhd", "units", "geometric_solar").compare("cgs") == 0) {
      why = "efl_ho_scheme = cs5 with a hybrid or tabulated EOS needs code units that "
            "share c with the EOS units (<mhd>/units = geometric_solar, "
            "geometric_kilometer or nuclear), not cgs.";
    }
  }
  const int nscal = pin->GetOrAddInteger("mhd", "nscalars", 0);
  if (nscal > 0) {
    if constexpr (std::is_same_v<EOSPolicy, Primitive::PiecewisePolytrope>) {
      why = "efl_ho_scheme = cs5 with the piecewise polytrope does not support passive "
            "scalars (the EOS leaves their primitives uninitialised).";
    } else {
      if (!(efl_params.use_fofc && scalar_pplimiter)) {
        why = "efl_ho_scheme = cs5 with passive scalars needs <mhd>/fofc = true and "
              "<mhd>/scalar_pplimiter = true: the high-order mass flux can otherwise "
              "make D Y negative.";
      }
    }
  }
  if (!why.empty()) {
    std::cout << "### FATAL ERROR in <mhd> EFL parameters" << std::endl << why
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLPrep() {
  if (!efl_params.enabled) {
    return;
  }
  if (efl_params.mhd_family) {
    EFLPrepMHD();
    return;
  }
  const bool cs5 = (efl_params.ho_scheme == efl::EFLHOScheme::cs5);
  if (!(cs5 || efl_params.atm_halo)) {
    return;
  }
  const int nmb = pmy_pack->nmb_thispack;
  auto &hblk = efl_data.blk.h_view;
  bool any_active = false;
  for (int m = 0; m < nmb; ++m) {
    any_active = any_active || (hblk(m) != 0);
  }
  if (!any_active) {
    return;
  }

  if (efl_params.atm_halo) {
    efl::SetAtmHalo(pmy_pack, efl_data, efl_params);
  }
  if (!cs5) {
    return;
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng - 1) : 0;
  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  const int nmhd_ = pmy_pack->pmhd->nmhd;
  const int nscal_ = pmy_pack->pmhd->nscalars;
  auto &w0_ = pmy_pack->pmhd->w0;
  auto &temp_ = temperature;
  auto prep_ = efl_data.prep;
  auto blk_ = efl_data.blk.d_view;
  auto eos_dev = eos;

  par_for("efl_prep", DevExeSpace(), 0, nmb-1, 0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (blk_(m) == 0) {
      return;
    }
    Real Y[MAX_SPECIES] = {0.0};
    for (int s = 0; s < nscal_ && s < MAX_SPECIES; ++s) {
      Y[s] = w0_(m,nmhd_+s,k,j,i);
    }
    const Real cs = eos_dev.ps.GetEOS().GetSoundSpeed(w0_(m,IDN,k,j,i)/mb,
                                                      temp_(m,0,k,j,i), Y);
    prep_(m,0,k,j,i) = cs*cs;
  });
}

template<class EOSPolicy, class ErrorPolicy> template<int Dir>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirection() {
  if (!efl_params.enabled) {
    return;
  }
  if (efl_params.mhd_family) {
    this->template EFLDirectionMHD<Dir>();
    return;
  }

  const int nmb = pmy_pack->nmb_thispack;
  auto &hblk = efl_data.blk.h_view;
  bool any_active = false;
  for (int m = 0; m < nmb; ++m) {
    any_active = any_active || (hblk(m) != 0);
  }
  if (!any_active) {
    return;
  }

  efl::EFLFaceArgs a;
  a.u0 = pmy_pack->pmhd->u0;
  a.w0 = pmy_pack->pmhd->w0;
  a.er = efl_data.er;
  a.adm = pmy_pack->padm->adm;
  a.gate.exc_floor = pmy_pack->pcoord->excision_floor;
  a.gate.exc_flux = pmy_pack->pcoord->excision_flux;
  a.gate.halo = efl_data.halo;
  a.gate.rho_thr = efl_params.rho_thr;
  a.gate.kc = efl_params.contrast;
  a.gate.use_excise = pmy_pack->pcoord->coord_data.bh_excise;
  a.gate.use_halo = efl_params.atm_halo;
  if constexpr (Dir == 0) {
    a.flx = pmy_pack->pmhd->uflx.x1f;
  } else if constexpr (Dir == 1) {
    a.flx = pmy_pack->pmhd->uflx.x2f;
  } else {
    a.flx = pmy_pack->pmhd->uflx.x3f;
  }
  a.blk = efl_data.blk.d_view;
  a.cnt = efl_data.cnt;
  a.scheme = efl_params.ho_scheme;
  a.face_rule = efl_params.face_rule;
  a.diag = efl_params.diag;
  a.prim_amp = efl_params.prim_amp;

  const efl::FaceRange r = efl::HOFaceRange(Dir, efl_params.use_fofc,
                                            pmy_pack->pmesh->mb_indcs,
                                            pmy_pack->pmesh->multi_d,
                                            pmy_pack->pmesh->three_d);

  if (efl_params.ho_scheme == efl::EFLHOScheme::cs5) {
    a.prep = efl_data.prep;
    a.face = efl_data.face;

    const Real mb = eos.ps.GetEOS().GetBaryonMass();
    const Real kt_const = efl::ThermalKt(eos);
    const int nmhd_ = pmy_pack->pmhd->nmhd;
    const int nscal_ = pmy_pack->pmhd->nscalars;
    const bool diag_ = efl_params.diag;
    auto &w0_ = pmy_pack->pmhd->w0;
    auto &temp_ = temperature;
    auto er_ = efl_data.er;
    auto blk_ = efl_data.blk.d_view;
    auto face_ = efl_data.face;
    auto cnt_ = efl_data.cnt;
    const efl::FaceGateArgs gates_ = a.gate;
    const efl::EFLFaceRule face_rule_ = a.face_rule;
    auto eos_dev = eos;
    const char *name = (Dir == 0) ? "efl_face_thermo_x1" :
                       ((Dir == 1) ? "efl_face_thermo_x2" : "efl_face_thermo_x3");
    par_for(name, DevExeSpace(), 0, nmb-1, r.kl, r.ku, r.jl, r.ju, r.il, r.iu,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      constexpr int di = (Dir == 0) ? 1 : 0;
      constexpr int dj = (Dir == 1) ? 1 : 0;
      constexpr int dk = (Dir == 2) ? 1 : 0;
      if (blk_(m) == 0) {
        return;
      }
      if (!(efl::Theta(er_(m,0,k-dk,j-dj,i-di), er_(m,0,k,j,i), face_rule_) > 0.0)) {
        return;
      }
      if (efl::FaceGate<Dir>(w0_, gates_, m, k, j, i) >= 0) {
        return;
      }
      const Real nbar = 0.5*(w0_(m,IDN,k-dk,j-dj,i-di) + w0_(m,IDN,k,j,i))/mb;
      Real tbar = 0.5*(temp_(m,0,k-dk,j-dj,i-di) + temp_(m,0,k,j,i));
      tbar = (tbar < 0.0) ? 0.0 : tbar;
      Real Y[MAX_SPECIES] = {0.0};
      for (int s = 0; s < nscal_ && s < MAX_SPECIES; ++s) {
        Y[s] = 0.5*(w0_(m,nmhd_+s,k-dk,j-dj,i-di) + w0_(m,nmhd_+s,k,j,i));
      }
      const Real h = eos_dev.ps.GetEOS().GetEnthalpy(nbar, tbar, Y);
      const Real cs = eos_dev.ps.GetEOS().GetSoundSpeed(nbar, tbar, Y);
      bool clamped = false;
      const Real kt = efl::FaceKt(eos_dev, nbar, tbar, Y, kt_const, clamped);
      face_(m,0,k,j,i) = h;
      face_(m,1,k,j,i) = cs*cs;
      face_(m,2,k,j,i) = kt;
      if (diag_ && clamped) {
        Kokkos::atomic_inc(&cnt_(efl::kKtClamp));
      }
    });
  }

  efl::LaunchHOFaces<Dir>(a, r, nmb);
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLPrepMHD() {
  const int nmb = pmy_pack->nmb_thispack;
  auto &hblk = efl_data.blk.h_view;
  bool any_active = false;
  for (int m = 0; m < nmb; ++m) {
    any_active = any_active || (hblk(m) != 0);
  }
  if (!any_active) {
    return;
  }

  if (efl_params.atm_halo) {
    efl::SetAtmHalo(pmy_pack, efl_data, efl_params);
  }
  if (efl_params.ho_scheme == efl::EFLHOScheme::echo) {
    return;
  }

  if (efl::kLoaderUsesMprep) {
    efl::BuildMetricPrep(pmy_pack, efl_data, false);
  }

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int n1m1 = indcs.nx1 + 2*indcs.ng - 1;
  const int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*indcs.ng - 1) : 0;
  const int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*indcs.ng - 1) : 0;
  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  const int nmhd_ = pmy_pack->pmhd->nmhd;
  const int nscal_ = pmy_pack->pmhd->nscalars;
  auto &w0_ = pmy_pack->pmhd->w0;
  auto &temp_ = temperature;
  auto prep_ = efl_data.prep;
  auto blk_ = efl_data.blk.d_view;
  auto eos_dev = eos;

  par_for("efl_prep_mhd", DevExeSpace(), 0, nmb-1, 0, n3m1, 0, n2m1, 0, n1m1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    if (blk_(m) == 0) {
      return;
    }
    Real Y[MAX_SPECIES] = {0.0};
    for (int s = 0; s < nscal_ && s < MAX_SPECIES; ++s) {
      Y[s] = w0_(m,nmhd_+s,k,j,i);
    }
    const Real rho = w0_(m,IDN,k,j,i);
    const Real T = temp_(m,0,k,j,i);
    const Real cs = eos_dev.ps.GetEOS().GetSoundSpeed(rho/mb, T, Y);
    const Real h = eos_dev.ps.GetEOS().GetEnthalpy(rho/mb, T, Y);
    prep_(m,0,k,j,i) = cs*cs;
    prep_(m,1,k,j,i) = rho*h;
    prep_(m,2,k,j,i) = 1.0/(cs*cs);
  });
}

template<class EOSPolicy, class ErrorPolicy> template<int Dir>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirectionMHD() {
  const int nmb = pmy_pack->nmb_thispack;
  auto &hblk = efl_data.blk.h_view;
  bool any_active = false;
  for (int m = 0; m < nmb; ++m) {
    any_active = any_active || (hblk(m) != 0);
  }
  if (!any_active) {
    return;
  }

  auto *pmhd = pmy_pack->pmhd;
  auto &cdata = pmy_pack->pcoord->coord_data;
  efl::EFLFaceArgsMHD a;
  a.u0 = pmhd->u0;
  a.w0 = pmhd->w0;
  a.er = efl_data.er;
  a.bcc0 = pmhd->bcc0;
  a.adm = pmy_pack->padm->adm;
  a.gate.base.exc_floor = pmy_pack->pcoord->excision_floor;
  a.gate.base.exc_flux = pmy_pack->pcoord->excision_flux;
  a.gate.base.halo = efl_data.halo;
  a.gate.base.rho_thr = efl_params.rho_thr;
  a.gate.base.kc = efl_params.contrast;
  a.gate.base.use_excise = cdata.bh_excise;
  a.gate.base.use_halo = efl_params.atm_halo;
  a.gate.bcc0 = pmhd->bcc0;
  a.gate.g_dd = pmy_pack->padm->adm.g_dd;
  a.gate.sigma_max = efl_params.sigma_max;
  efl::MHDFaceViews<Dir>(*pmhd, a);
  a.prep = efl_data.prep;
  a.mprep = efl_data.mprep;
  a.face = efl_data.face;
  a.blk = efl_data.blk.d_view;
  a.cnt = efl_data.cnt;
  a.fstat = efl_data.fstat;
  a.face_rule = efl_params.face_rule;
  a.diag = efl_params.diag;
  a.echo = (efl_params.ho_scheme == efl::EFLHOScheme::echo);
  a.lag_lapse = (efl_params.diag && cdata.bh_excise &&
                 cdata.excision_scheme == ExcisionScheme::lapse) ? cdata.excise_lapse
                                                                 : -1.0;

  const efl::FaceRange r = efl::HOFaceRange(Dir, efl_params.use_fofc,
                                            pmy_pack->pmesh->mb_indcs,
                                            pmy_pack->pmesh->multi_d,
                                            pmy_pack->pmesh->three_d, true);

  if (!a.echo) {
    const Real mb = eos.ps.GetEOS().GetBaryonMass();
    const Real kt_const = efl::ThermalKt(eos);
    const int nmhd_ = pmhd->nmhd;
    const int nscal_ = pmhd->nscalars;
    const bool diag_ = efl_params.diag;
    auto &w0_ = pmhd->w0;
    auto &temp_ = temperature;
    auto er_ = efl_data.er;
    auto blk_ = efl_data.blk.d_view;
    auto face_ = efl_data.face;
    auto cnt_ = efl_data.cnt;
    const efl::FaceGateArgs gates_ = a.gate.base;
    const efl::EFLFaceRule face_rule_ = a.face_rule;
    auto eos_dev = eos;
    const char *name = (Dir == 0) ? "efl_face_thermo_mhd_x1" :
                       ((Dir == 1) ? "efl_face_thermo_mhd_x2" : "efl_face_thermo_mhd_x3");
    par_for(name, DevExeSpace(), 0, nmb-1, r.kl, r.ku, r.jl, r.ju, r.il, r.iu,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      constexpr int di = (Dir == 0) ? 1 : 0;
      constexpr int dj = (Dir == 1) ? 1 : 0;
      constexpr int dk = (Dir == 2) ? 1 : 0;
      if (blk_(m) == 0) {
        return;
      }
      if (!(efl::Theta(er_(m,0,k-dk,j-dj,i-di), er_(m,0,k,j,i), face_rule_) > 0.0)) {
        return;
      }
      if (efl::FaceGate<Dir>(w0_, gates_, m, k, j, i) >= 0) {
        return;
      }
      const Real nbar = 0.5*(w0_(m,IDN,k-dk,j-dj,i-di) + w0_(m,IDN,k,j,i))/mb;
      Real tbar = 0.5*(temp_(m,0,k-dk,j-dj,i-di) + temp_(m,0,k,j,i));
      tbar = (tbar < 0.0) ? 0.0 : tbar;
      Real Y[MAX_SPECIES] = {0.0};
      for (int s = 0; s < nscal_ && s < MAX_SPECIES; ++s) {
        Y[s] = 0.5*(w0_(m,nmhd_+s,k-dk,j-dj,i-di) + w0_(m,nmhd_+s,k,j,i));
      }
      const Real h = eos_dev.ps.GetEOS().GetEnthalpy(nbar, tbar, Y);
      const Real cs = eos_dev.ps.GetEOS().GetSoundSpeed(nbar, tbar, Y);
      bool clamped = false;
      const Real kt = efl::FaceKt(eos_dev, nbar, tbar, Y, kt_const, clamped);
      face_(m,0,k,j,i) = h;
      face_(m,1,k,j,i) = cs*cs;
      face_(m,2,k,j,i) = kt;
      if (diag_ && clamped) {
        Kokkos::atomic_inc(&cnt_(efl::kKtClamp));
      }
    });
  }

  efl::LaunchHOFacesMHD<Dir, efl::MHDScheme::kChar>(a, r, nmb);
  if (efl_params.diag) {
    efl::CountFaceStatus<Dir>(efl_data.fstat, efl_data.blk.d_view, r, nmb,
                              efl_data.kc_tmp, efl_data.cnt);
  }
}

#define INSTANTIATE_EFL_TASKS(EOSPolicy, ErrorPolicy)                                \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::UpdateEFL(Driver *d, int s); \
template TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLRecvPrep(Driver *d, int s);\
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLCheckEOS(ParameterInput *pin);  \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLPrep();                          \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirection<0>();                 \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirection<1>();                 \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirection<2>();                 \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLPrepMHD();                       \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirectionMHD<0>();              \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirectionMHD<1>();              \
template void DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLDirectionMHD<2>();

INSTANTIATE_EFL_TASKS(Primitive::IdealGas, Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::PiecewisePolytrope, Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSCompOSE<Primitive::NormalLogs>, Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSCompOSE<Primitive::NQTLogs>, Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSHybrid<Primitive::NormalLogs>, Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSHybrid<Primitive::NQTLogs>, Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSTransition<Primitive::NormalLogs>,
                      Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSTransition<Primitive::NQTLogs>,
                      Primitive::ResetFloor)
INSTANTIATE_EFL_TASKS(Primitive::EOSTransition<Primitive::NormalLogs>,
                      Primitive::ResetFloorTransition)
INSTANTIATE_EFL_TASKS(Primitive::EOSTransition<Primitive::NQTLogs>,
                      Primitive::ResetFloorTransition)

#undef INSTANTIATE_EFL_TASKS

} // namespace dyngr
