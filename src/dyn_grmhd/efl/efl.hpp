#ifndef DYN_GRMHD_EFL_EFL_HPP_
#define DYN_GRMHD_EFL_EFL_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"

class Mesh;
class MeshBlockPack;

namespace dyngr {
namespace efl {

using EFLCount = std::int64_t;

enum class EFLPhys {grhd, grmhd};

constexpr int kSensorOrder = 6;

enum class EFLHOScheme {cs5, echo};

enum class EFLFaceRule {mean, max};

enum class EFLSpacetime {stationary, dynamical};

enum EFLSpacetimeReason {kSTStatic = 0, kSTZ4c = 1, kSTAdmDynamic = 2};

enum EFLCounter {
  kHOAttempted = 0,
  kHOApplied,
  kNonfiniteResidual,
  kNonfiniteHO,
  kLORhoStencil,
  kLOExcStencil,
  kLOContrast,
  kPWPTnegClamp,
  kComposeToutside,
  kSigmaGate,
  kSpeedNonfinite,
  kCWByQuality,
  kCWByStatus,
  kMergeActive,
  kFastBoundViolation,
  kLOEigenInvalid,
  kLOAtmHalo,
  kKtClamp,
  kLOFrameInvalid,
  kHOLapseLag,
  kLargeMergedD,
  kNCounters = 21
};

constexpr Real kC2Gate = 1.0e-6;

constexpr Real kKtMax = 10.0;

constexpr bool kLoaderUsesMprep = true;

struct EFLParams {
  bool enabled = false;
  EFLHOScheme ho_scheme = EFLHOScheme::cs5;
  Real cE = 1.0;
  Real cmax = 1.0;
  Real atm_threshold = 10.0;
  bool atm_halo = false;
  Real contrast = 100.0;
  EFLFaceRule face_rule = EFLFaceRule::mean;
  int buffer_cycles = 3;
  bool diag = false;
  Real sigma_max = 0.0;
  bool prim_amp = false;

  bool use_fofc = false;
  EFLPhys phys = EFLPhys::grhd;
  bool mhd_family = false;
  EFLSpacetime spacetime = EFLSpacetime::stationary;
  int spacetime_reason = kSTStatic;
  Real rho_thr = 0.0;
};

EFLParams ReadEFLParams(ParameterInput *pin, const std::string &block);

void ResolveEFLModes(EFLParams *p, bool use_fofc, int nghost);

void ResolveEFLSpacetime(EFLParams *p, bool has_z4c, bool adm_dynamic,
                         bool excise_moving);

KOKKOS_INLINE_FUNCTION
Real Theta(const Real er_l, const Real er_r, const EFLFaceRule rule) {
  const Real th = (rule == EFLFaceRule::max)
                ? 1.0 - ((er_l < er_r) ? er_r : er_l)
                : 1.0 - 0.5*(er_l + er_r);
  return (th > 0.0) ? ((th < 1.0) ? th : 1.0) : 0.0;
}

KOKKOS_INLINE_FUNCTION
bool IsFinite(const Real x) {
  return Kokkos::isfinite(x);
}

constexpr int kNRing = 4;

struct EFLData {
  DvceArray5D<Real> s;
  DvceArray5D<Real> er;
  DualArray1D<int> blk;
  DvceArray1D<EFLCount> cnt;
  DvceArray5D<Real> coarse_er;
  DualArray1D<int> ring_full;

  DvceArray5D<Real> prep;
  DvceArray5D<Real> face;

  DvceArray4D<bool> halo;

  DvceArray5D<Real> mprep;
  DvceArray4D<std::uint8_t> fstat;
  DvceArray1D<EFLCount> kc_tmp;
  bool mhd_allocated = false;

  int head = 0;
  int nvalid = 0;
  int ncycle_since_start = 0;
  int mesh_seq = -1;
  Real t_slot[kNRing] = {0.0};
  Real wtab[kNRing] = {0.0};
  bool allocated = false;
  bool initialized = false;
  bool amr = false;
  std::int64_t nregrid = 0;

  std::int64_t nblk_short = 0;
  std::int64_t nblk_all = 0;

  std::vector<int> age;
  std::vector<std::array<std::int32_t, 4>> age_loc;

  void AllocateArrays(MeshBlockPack *ppack, bool ho_flux, bool atm_halo, Real cmax);

  void AllocateMHD(MeshBlockPack *ppack, EFLHOScheme scheme, bool diag);

  void AdvanceRing(Real time);

  void BuildTimeWeights();

  KOKKOS_INLINE_FUNCTION
  int Slot(const int j) const { return (head - j + kNRing) % kNRing; }

  std::vector<int> AgesOnMesh(Mesh *pm) const;

  bool FollowMesh(Mesh *pm);

  void ReportCounters(int ncycle);
  int last_report_cycle = -1;

  void WriteRestartSection(Mesh *pm, IOWrapper &resfile, IOWrapperSizeT offset,
                           bool single_file_per_rank) const;

  bool ReadRestartSection(Mesh *pm, IOWrapper &resfile, IOWrapperSizeT offset,
                          bool single_file_per_rank);
};

} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EFL_HPP_
