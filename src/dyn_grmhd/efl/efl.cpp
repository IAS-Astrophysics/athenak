//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <iostream>
#include <string>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "dyn_grmhd/efl/efl.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace dyngr {
namespace efl {

namespace {

void EFLError(const std::string &msg) {
  std::cout << "### FATAL ERROR in <mhd> EFL parameters" << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}
} // namespace

EFLParams ReadEFLParams(ParameterInput *pin, const std::string &block) {
  EFLParams p;

  p.enabled = pin->GetOrAddBoolean(block, "efl", false);
  if (!p.enabled) {
    return p;
  }

  std::string scheme = pin->GetOrAddString(block, "efl_ho_scheme", "cs5");
  if (scheme.compare("cs5") == 0) {
    p.ho_scheme = EFLHOScheme::cs5;
  } else if (scheme.compare("echo") == 0) {
    p.ho_scheme = EFLHOScheme::echo;
  } else {
    EFLError("efl_ho_scheme = '" + scheme + "' is not one of [cs5, echo]");
  }
  p.cE = pin->GetOrAddReal(block, "efl_cE", 1.0);
  p.cmax = pin->GetOrAddReal(block, "efl_cmax", 1.0);
  p.atm_threshold = pin->GetOrAddReal(block, "efl_atm_threshold", 10.0);
  p.atm_halo = pin->GetOrAddBoolean(block, "efl_atm_halo", false);
  p.contrast = pin->GetOrAddReal(block, "efl_contrast", 100.0);
  std::string rule = pin->GetOrAddString(block, "efl_face_rule", "mean");
  if (rule.compare("mean") == 0) {
    p.face_rule = EFLFaceRule::mean;
  } else if (rule.compare("max") == 0) {
    p.face_rule = EFLFaceRule::max;
  } else {
    EFLError("efl_face_rule = '" + rule + "' is not one of [mean, max]");
  }
  p.buffer_cycles = pin->GetOrAddInteger(block, "efl_buffer_cycles", 3);
  p.diag = pin->GetOrAddBoolean(block, "efl_diag", false);
  p.sigma_max = pin->GetOrAddReal(block, "efl_sigma_max", 0.0);
  std::string amp = pin->GetOrAddString(block, "efl_acoustic_amp", "conserved");
  if (amp.compare("conserved") == 0) {
    p.prim_amp = false;
  } else if (amp.compare("primitive") == 0) {
    p.prim_amp = true;
  } else {
    EFLError("efl_acoustic_amp = '" + amp + "' is not one of [conserved, primitive]");
  }

  if (p.cE < 0.0) {
    EFLError("efl_cE must be >= 0");
  }
  if (!(p.cmax >= 1.0)) {
    EFLError("efl_cmax must be >= 1.  A gated cell is marked with ER = cmax, and a face "
             "between two gated cells has theta = 1 - cmax, so cmax < 1 would hand the "
             "high-order flux a face that every gate meant to keep low order.");
  }
  if (p.buffer_cycles < 0) {
    EFLError("efl_buffer_cycles must be >= 0");
  }
  if (p.atm_threshold < 1.0) {
    EFLError("efl_atm_threshold must be >= 1 (it multiplies the density floor)");
  }
  if (!(p.contrast == 0.0 || p.contrast > 1.0)) {
    EFLError("efl_contrast must be 0 (off) or > 1.  It is the density ratio across the "
             "high-order stencil at which a face keeps the low-order flux; every stencil "
             "has a ratio >= 1, so a value <= 1 would send every face to low order.  "
             "Values below ~10 also catch shocks (compression <= 7) and contacts.");
  }
  if (!(p.sigma_max >= 0.0) || !std::isfinite(p.sigma_max)) {
    EFLError("efl_sigma_max must be 0 (off) or a finite value > 0.  It is the "
             "magnetisation b^2/rho above which a GRMHD face keeps the low-order flux "
             "(cells c-1 and c next to the face).");
  }

  return p;
}

void ResolveEFLModes(EFLParams *p, bool use_fofc, int nghost) {
  if (!p->enabled) {
    return;
  }

  if (nghost < (use_fofc ? 4 : 3)) {
    EFLError("the EFL high-order stencil needs <mesh>/nghost >= "
             + std::to_string(use_fofc ? 4 : 3) + (use_fofc ? " with FOFC" : "")
             + ", but nghost = " + std::to_string(nghost));
  }

  if (p->atm_halo && nghost < (use_fofc ? 5 : 4)) {
    EFLError("efl_atm_halo needs <mesh>/nghost >= 4 and <mhd>/fofc = false: the halo "
             "of a stencil cell includes its face neighbours, one cell beyond the "
             "high-order stencil, and that cell must lie in the block's own ghost zones "
             "so that the two blocks sharing a face decide alike.  With FOFC the face "
             "range is one cell wider, which would need nghost >= 5; dyn_grmhd supports "
             "at most 4.");
  }
}

void ResolveEFLSpacetime(EFLParams *p, bool has_z4c, bool adm_dynamic,
                         bool excise_moving) {
  if (!p->enabled) {
    return;
  }
  if (has_z4c) {
    p->spacetime = EFLSpacetime::dynamical;
    p->spacetime_reason = kSTZ4c;
  } else if (adm_dynamic) {
    p->spacetime = EFLSpacetime::dynamical;
    p->spacetime_reason = kSTAdmDynamic;
  } else {
    p->spacetime = EFLSpacetime::stationary;
    p->spacetime_reason = kSTStatic;
  }

  if (p->spacetime == EFLSpacetime::stationary && excise_moving) {
    EFLError("EFL with a static metric (no Z4c, <adm> dynamic = false) and "
             "<coord> excision_scheme = lapse or horizon is refused: those excision "
             "masks are computed only when the metric evolves (Z4c or <adm> dynamic = "
             "true), so with a static metric they stay empty and the high-order flux "
             "would run inside the intended excision region.  Use excision_scheme = "
             "fixed, evolve the metric, or set <mhd> efl = false.");
  }
}

void EFLData::AllocateArrays(MeshBlockPack *ppack, bool ho_flux, bool atm_halo,
                             Real cmax) {
  auto &indcs = ppack->pmesh->mb_indcs;
  int nmb = std::max((ppack->nmb_thispack), (ppack->pmesh->nmb_maxperrank));
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;

  Kokkos::realloc(s, nmb, kNRing, ncells3, ncells2, ncells1);
  Kokkos::realloc(er, nmb, 1, ncells3, ncells2, ncells1);
  Kokkos::realloc(blk, nmb);
  Kokkos::realloc(cnt, kNCounters);
  if (ho_flux) {
    Kokkos::realloc(prep, nmb, 1, ncells3, ncells2, ncells1);
    Kokkos::realloc(face, nmb, 3, ncells3, ncells2, ncells1);
  }
  if (atm_halo) {
    Kokkos::realloc(halo, nmb, ncells3, ncells2, ncells1);
  }
  if (ppack->pmesh->multilevel) {
    int nccells1 = indcs.cnx1 + 2*(indcs.ng);
    int nccells2 = (indcs.cnx2 > 1)? (indcs.cnx2 + 2*(indcs.ng)) : 1;
    int nccells3 = (indcs.cnx3 > 1)? (indcs.cnx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(coarse_er, nmb, 1, nccells3, nccells2, nccells1);
    Kokkos::deep_copy(coarse_er, cmax);
  }

  Kokkos::deep_copy(s, 0.0);
  Kokkos::deep_copy(er, 0.0);
  Kokkos::deep_copy(cnt, 0);
  Kokkos::deep_copy(blk.d_view, 0);
  blk.template modify<DevExeSpace>();
  blk.template sync<HostMemSpace>();

  Kokkos::realloc(ring_full, nmb);
  for (int m = 0; m < nmb; ++m) {
    ring_full.h_view(m) = 1;
  }
  ring_full.template modify<HostMemSpace>();
  ring_full.template sync<DevExeSpace>();
  amr = ppack->pmesh->adaptive;
  nregrid = 0;
  nblk_short = 0;
  nblk_all = 0;

  head = 0;
  nvalid = 0;
  ncycle_since_start = 0;
  mesh_seq = -1;
  for (int j = 0; j < kNRing; ++j) {
    t_slot[j] = 0.0;
    wtab[j] = 0.0;
  }
  allocated = true;
}

void EFLData::AllocateMHD(MeshBlockPack *ppack, EFLHOScheme scheme, bool diag) {
  auto &indcs = ppack->pmesh->mb_indcs;
  int nmb = std::max((ppack->nmb_thispack), (ppack->pmesh->nmb_maxperrank));
  int ncells1 = indcs.nx1 + 2*(indcs.ng);
  int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
  int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;

  if (scheme == EFLHOScheme::cs5) {
    Kokkos::realloc(prep, nmb, 3, ncells3, ncells2, ncells1);
    Kokkos::deep_copy(prep, 0.0);
    if (kLoaderUsesMprep) {
      Kokkos::realloc(mprep, nmb, 12, ncells3, ncells2, ncells1);
      Kokkos::deep_copy(mprep, 0.0);
    }
  }
  if (diag) {
    Kokkos::realloc(fstat, nmb, ncells3, ncells2, ncells1);
    Kokkos::realloc(kc_tmp, kNCounters);
    Kokkos::deep_copy(fstat, 0);
    Kokkos::deep_copy(kc_tmp, 0);
  }
  mhd_allocated = true;
}

void EFLData::AdvanceRing(Real time) {
  head = (head + 1) % kNRing;
  t_slot[head] = time;
  nvalid = std::min(nvalid + 1, kNRing);
}

void EFLData::BuildTimeWeights() {
  for (int j = 0; j < kNRing; ++j) {
    wtab[j] = 0.0;
  }
  if (nvalid < 2) {
    return;
  }

  const int k = nvalid;
  Real tau[kNRing];
  for (int j = 0; j < k; ++j) {
    tau[j] = t_slot[Slot(j)] - t_slot[Slot(0)];
  }

  for (int j = 1; j < k; ++j) {
    Real num = 1.0;
    Real den = 1.0;
    for (int m = 0; m < k; ++m) {
      if (m != j) {
        den *= (tau[j] - tau[m]);
        if (m != 0) {
          num *= (tau[0] - tau[m]);
        }
      }
    }
    wtab[j] = num/den;
  }

  Real sum = 0.0;
  for (int j = 1; j < k; ++j) {
    sum += wtab[j];
  }
  wtab[0] = -sum;
}

void EFLData::ReportCounters(int ncycle) {
  const int since = last_report_cycle;
  last_report_cycle = ncycle;
  auto hcnt = Kokkos::create_mirror_view_and_copy(HostMemSpace(), cnt);
  EFLCount c[kNCounters];
  for (int n = 0; n < kNCounters; ++n) {
    c[n] = hcnt(n);
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, c, kNCounters, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  Kokkos::deep_copy(cnt, 0);

  std::int64_t amr_cnt[3] = {nregrid, nblk_short, nblk_all};
#if MPI_PARALLEL_ENABLED
  if (amr) {
    MPI_Allreduce(MPI_IN_PLACE, &amr_cnt[1], 2, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
  }
#endif
  nregrid = 0;
  nblk_short = 0;
  nblk_all = 0;

  if (global_variable::my_rank != 0) {
    return;
  }
  const EFLCount att = c[kHOAttempted];
  const EFLCount app = c[kHOApplied];
  const EFLCount lo = c[kLORhoStencil] + c[kLOAtmHalo] + c[kLOExcStencil] +
                      c[kLOContrast] + c[kSigmaGate] + c[kSpeedNonfinite] +
                      c[kLOEigenInvalid] + c[kLOFrameInvalid] + c[kNonfiniteHO];
  const double pct = (att > 0) ? 100.0*static_cast<double>(app)/static_cast<double>(att)
                               : 0.0;
  char spct[32];
  std::snprintf(spct, sizeof(spct), "%.2f", pct);
  std::cout << "EFL diag cycle=" << ncycle
            << ((since < 0) ? std::string(" (since this run started")
                            : " (cycles " + std::to_string(since + 1) + "-"
                              + std::to_string(ncycle))
            << ", all RK stages): faces theta>0 " << att
            << ", HO applied " << app << " (" << spct << "%)"
            << " | LO: rho " << c[kLORhoStencil]
            << ", atm halo " << c[kLOAtmHalo]
            << ", excision " << c[kLOExcStencil]
            << ", contrast " << c[kLOContrast]
            << ", non-finite speed " << c[kSpeedNonfinite]
            << ", eigen invalid " << c[kLOEigenInvalid]
            << ", non-finite HO " << c[kNonfiniteHO];
  if (mhd_allocated) {
    std::cout << ", sigma " << c[kSigmaGate]
              << ", frame " << c[kLOFrameInvalid]
              << " | MHD: CW by quality " << c[kCWByQuality]
              << ", CW by status " << c[kCWByStatus]
              << ", merge " << c[kMergeActive]
              << ", fast>bound " << c[kFastBoundViolation]
              << ", lapse lag " << c[kHOLapseLag]
              << ", large D " << c[kLargeMergedD];
  }
  if (amr) {
    std::cout << " | AMR: regrids " << amr_cnt[0] << ", block-cycles with a short ring "
              << "(start-up included) " << amr_cnt[1] << " of " << amr_cnt[2];
  }
  std::cout << " | sensor: non-finite residual " << c[kNonfiniteResidual]
            << ", T<0 " << c[kPWPTnegClamp]
            << " | kt clamped " << c[kKtClamp]
            << ((att - app != lo) ? "  ### COUNTER MISMATCH" : "")
            << std::endl;
}

} // namespace efl
} // namespace dyngr
