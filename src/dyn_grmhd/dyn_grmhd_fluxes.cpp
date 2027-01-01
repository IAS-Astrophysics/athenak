//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyn_grmhd_fluxes.cpp
//! \brief Calculate 3D fluxes (and area-averaged EMFs) for dynamical GRMHD.
//!
//! Uses the split-kernel approach: per direction, (1) a per-cell reconstruction kernel
//! materializes the L/R primitive states (w0) and L/R cell-centered magnetic field (bcc0)
//! into the global pmhd->wl3d/wr3d and bl3d/br3d buffers, followed by
//! (2) a per-face Riemann solve that reads those buffers and writes both the interface
//! conserved flux and the two area-averaged EMF components.  The fluid arrays live in the
//! MHD module, so the same split buffers allocated there are reused here.

#include <algorithm>
#include <iostream>

#include "athena.hpp"
#include "athena_tensor.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/adm.hpp"
#include "dyn_grmhd.hpp"
#include "dyn_grmhd_util.hpp"
#include "eos/eos.hpp"
#include "mhd/mhd.hpp"
#include "reconstruct/recon.hpp"
#include "dyn_grmhd/rsolvers/llf_dyn_grmhd.hpp"
#include "dyn_grmhd/rsolvers/hlle_dyn_grmhd.hpp"
#include "dyn_grmhd/rsolvers/hlld_dyn_grmhd.hpp"
// include PrimitiveSolver stuff
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/reset_floor.hpp"

namespace dyngr {

//----------------------------------------------------------------------------------------
//! \fn SolveFaceDynGR<rsolver,ivx>()
//! \brief Dispatch the (compile-time) dynamical-GRMHD Riemann solver for a single face,
//! writing the conserved flux and the two transverse EMF components.  Keeping the
//! constexpr-if branch inside a function (not the device lambda) avoids the CUDA 11.6+
//! "first-capture in constexpr-if context" restriction.
template <DynGRMHD_RSolver rsolver_method_, int ivx, class EOSPolicy, class ErrorPolicy>
KOKKOS_INLINE_FUNCTION
void SolveFaceDynGR(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy>& eos,
                    const RegionIndcs &indcs, const DualArray1D<RegionSize> &size,
                    const CoordData &coord,
                    const int m, const int k, const int j, const int i,
                    const DvceArray5D<Real> &wl, const DvceArray5D<Real> &wr,
                    const DvceArray5D<Real> &bl, const DvceArray5D<Real> &br,
                    const DvceArray4D<Real> &bx,
                    const int nhyd, const int nscal,
                    const adm::ADM::ADM_vars& adm,
                    const DvceArray5D<Real> &flx, const DvceArray4D<Real> &ey,
                    const DvceArray4D<Real> &ez, const DvceArray4D<size_t> &hlld_fail) {
  if constexpr (rsolver_method_ == DynGRMHD_RSolver::llf_dyngr) {
    LLF_DYNGR<ivx>(eos, indcs, size, coord, m, k, j, i, wl, wr, bl, br, bx,
                   nhyd, nscal, adm, flx, ey, ez);
  } else if constexpr (rsolver_method_ == DynGRMHD_RSolver::hlle_dyngr) {
    HLLE_DYNGR<ivx>(eos, indcs, size, coord, m, k, j, i, wl, wr, bl, br, bx,
                    nhyd, nscal, adm, flx, ey, ez);
  } else if constexpr (rsolver_method_ == DynGRMHD_RSolver::hlld_dyngr) {
    HLLD_DYNGR<ivx>(eos, indcs, size, coord, m, k, j, i, wl, wr, bl, br, bx,
                    nhyd, nscal, adm, flx, ey, ez, hlld_fail);
  }
}

//----------------------------------------------------------------------------------------
//! \fn EFLSaveMassFlux(), EFLCorrectScalarFluxes()
//! \brief Keep the scalar fluxes consistent with the EFL-blended mass flux when the
//! scalars carry the Riemann solver's flux (upwind_scalars = false). EFL blends only
//! D, S_i and tau towards the high-order flux, so without this the species fluxes would
//! still sum to the low-order mass flux at blended faces. The change of the mass flux,
//! dF_D = F_D(blended) - F_D(LO), is added to each scalar weighted by its upwind
//! (sign of the blended mass flux) mass fraction, normalized like in the upwind_scalars
//! path. Faces EFL leaves alone have dF_D = 0 and keep the solver's scalar flux exactly.

inline void EFLSaveMassFlux(DvceArray4D<Real> &fd_lo, const DvceArray5D<Real> &flx,
                            const int nmb1, const int kl, const int ku, const int jl,
                            const int ju, const int il, const int iu) {
  // Grow-only buffer, large enough for the face arrays of every direction; the number
  // of MeshBlocks changes with AMR.
  if (fd_lo.extent_int(0) < flx.extent_int(0) ||
      fd_lo.extent_int(1) < flx.extent_int(2) ||
      fd_lo.extent_int(2) < flx.extent_int(3) ||
      fd_lo.extent_int(3) < flx.extent_int(4)) {
    Kokkos::realloc(fd_lo, std::max(fd_lo.extent_int(0), flx.extent_int(0)),
                    std::max(fd_lo.extent_int(1), flx.extent_int(2)),
                    std::max(fd_lo.extent_int(2), flx.extent_int(3)),
                    std::max(fd_lo.extent_int(3), flx.extent_int(4)));
  }
  auto fd_lo_ = fd_lo;
  par_for("efl_save_mass_flux", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    fd_lo_(m, k, j, i) = flx(m, IDN, k, j, i);
  });
}

template<class EOSPolicy, class ErrorPolicy>
void EFLCorrectScalarFluxes(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &dyn_eos,
                            const DvceArray4D<Real> &fd_lo, const DvceArray5D<Real> &flx,
                            const DvceArray5D<Real> &wl, const DvceArray5D<Real> &wr,
                            const int nhyd, const int nscal, const int nmb1,
                            const int kl, const int ku, const int jl, const int ju,
                            const int il, const int iu) {
  auto dyn_eos_ = dyn_eos;
  par_for("efl_scalar_flux", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real fdn = flx(m, IDN, k, j, i);
    const Real dfd = fdn - fd_lo(m, k, j, i);
    if (dfd == 0.0) {
      return;
    }
    const bool upl = (fdn >= 0.0);
    Real y[MAX_SPECIES];
    for (int n = 0; n < nscal; ++n) {
      y[n] = upl ? wl(m, nhyd + n, k, j, i) : wr(m, nhyd + n, k, j, i);
    }
    dyn_eos_.ps.GetEOS().NormalizeMassFractions(y);
    for (int n = 0; n < nscal; ++n) {
      flx(m, nhyd + n, k, j, i) += dfd*y[n];
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn  void DynGRMHDPS::CalcFluxes
//! \brief Calls reconstruction and Riemann solver functions to compute dynamical GRMHD
//! fluxes.  Templated over the Riemann solver for better GPU performance.

template<class EOSPolicy, class ErrorPolicy> template <DynGRMHD_RSolver rsolver_method_>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes(Driver *pdriver, int stage) {
  RegionIndcs &indcs_ = pmy_pack->pmesh->mb_indcs;
  int is = indcs_.is, ie = indcs_.ie;
  int js = indcs_.js, je = indcs_.je;
  int ks = indcs_.ks, ke = indcs_.ke;

  int nhyd  = pmy_pack->pmhd->nmhd;
  int nvars = pmy_pack->pmhd->nmhd + pmy_pack->pmhd->nscalars;
  const bool upwind_scalars_ = upwind_scalars;  // else keep the solver's species flux
  int nmb1 = pmy_pack->nmb_thispack - 1;
  const auto recon_method_ = pmy_pack->pmhd->recon_method;

  auto &size_  = pmy_pack->pmb->mb_size;
  auto &coord_ = pmy_pack->pcoord->coord_data;
  auto &w0_    = pmy_pack->pmhd->w0;
  auto &bcc0_  = pmy_pack->pmhd->bcc0;
  auto &eos_   = pmy_pack->pmhd->peos->eos_data;   // EOS_Data (recon floors; unused here)
  auto &dyn_eos_ = eos;                            // PrimitiveSolverHydro
  auto &adm_   = pmy_pack->padm->adm;
  bool use_fofc = pmy_pack->pmhd->use_fofc;

  auto wl_ = pmy_pack->pmhd->wl3d;
  auto wr_ = pmy_pack->pmhd->wr3d;
  auto bl_ = pmy_pack->pmhd->bl3d;
  auto br_ = pmy_pack->pmhd->br3d;

  // Short-circuit the flux calculation if everything is to be fixed.
  if (fixed_evolution) {
    return TaskStatus::complete;
  }

  // Optional HLLD failure monitor: zero the per-face failure mask for this call. The
  // mask is a 1-element dummy (size() == 1) when the monitor is off.
  auto hlld_fail_ = hlld_fail;
  if constexpr (rsolver_method_ == DynGRMHD_RSolver::hlld_dyngr) {
    if (monitor_failures) {
      if (hlld_fail.extent_int(0) < nmb1 + 1) {
        Kokkos::realloc(hlld_fail, nmb1 + 1, hlld_fail.extent_int(1),
                        hlld_fail.extent_int(2), hlld_fail.extent_int(3));
        hlld_fail_ = hlld_fail;
      }
      Kokkos::deep_copy(hlld_fail_, 0);
    }
  }

  if (stage == 1 && pmy_pack->pmhd->floor_diag.size() > 0) {
    Kokkos::deep_copy(pmy_pack->pmhd->floor_diag, 0.0);
  }

  if (efl_params.enabled) {
    this->EFLPrep();
  }
  // Scalars carry the solver's flux: follow the EFL mass-flux blend (see above).
  const bool efl_scalars = efl_params.enabled && !upwind_scalars_ && (nvars > nhyd);

  //------------------------------------------------------------------------------------
  // x1 direction
  {
    auto &flx1 = pmy_pack->pmhd->uflx.x1f;
    auto &bx_  = pmy_pack->pmhd->b0.x1f;
    auto &e31  = pmy_pack->pmhd->e3x1;
    auto &e21  = pmy_pack->pmhd->e2x1;

    // CT-extended transverse range
    int jl = js, ju = je, kl = ks, ku = ke;
    if (pmy_pack->pmesh->multi_d) { jl = js-1; ju = je+1; }
    if (pmy_pack->pmesh->three_d) { kl = ks-1; ku = ke+1; }

    // face-normal range (extended by one cell each side when FOFC is enabled)
    int il = is, iu = ie+1;
    if (use_fofc) { il = is-1; iu = ie+2; }

    // Reconstruct W over cells i in [il-1, iu], variables n in [0, nvars-1]
    ReconDispatch<IVX>(recon_method_, "dyngrflux_x1_recon_w", nmb1,
        kl, ku, jl, ju, il-1, iu, eos_, false, nvars, w0_, wl_, wr_);
    // Reconstruct Bcc over cells i in [il-1, iu], components n in [0, 2]
    ReconDispatch<IVX>(recon_method_, "dyngrflux_x1_recon_b", nmb1,
        kl, ku, jl, ju, il-1, iu, eos_, false, 3,     bcc0_, bl_, br_);

    // Riemann solve over faces i in [il, iu]
    par_for("dyngrflux_x1_rsolve", DevExeSpace(),
      0, nmb1, kl, ku, jl, ju, il, iu,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        auto dyn_eos = dyn_eos_;
        auto indcs = indcs_;  auto size = size_;  auto coord = coord_;  auto adm = adm_;
        auto wl = wl_;  auto wr = wr_;  auto bl = bl_;  auto br = br_;
        auto bx = bx_;  auto flx = flx1;  auto eyl = e31;  auto ezl = e21;
        auto hfail = hlld_fail_;
        const int nh = nhyd, ns = nvars - nhyd;
        SolveFaceDynGR<rsolver_method_, IVX>(dyn_eos, indcs, size, coord, m, k, j, i,
                                             wl, wr, bl, br, bx, nh, ns, adm,
                                             flx, eyl, ezl, hfail);
      });

    if (efl_params.enabled) {
      if (efl_scalars) {
        EFLSaveMassFlux(efl_fd_lo, flx1, nmb1, kl, ku, jl, ju, il, iu);
      }
      this->template EFLDirection<0>();
      if (efl_scalars) {
        EFLCorrectScalarFluxes(dyn_eos_, efl_fd_lo, flx1, wl_, wr_, nhyd, nvars - nhyd,
                               nmb1, kl, ku, jl, ju, il, iu);
      }
    }

    // Scalar fluxes upwinded on the mass flux, only if upwind_scalars (else the
    // Riemann solver's flux stands). The upwind state gets the same mass-fraction
    // normalization as the solver states, so the species fluxes sum to the mass flux.
    if (upwind_scalars_ && nvars > nhyd) {
      par_for("dyngrflux_x1_scalars", DevExeSpace(),
        0, nmb1, kl, ku, jl, ju, il, iu,
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          const Real fdn = flx1(m, IDN, k, j, i);
          const bool upl = (fdn >= 0.0);
          Real y[MAX_SPECIES];
          for (int n = 0; n < nvars - nhyd; ++n) {
            y[n] = upl ? wl_(m, nhyd + n, k, j, i) : wr_(m, nhyd + n, k, j, i);
          }
          dyn_eos_.ps.GetEOS().NormalizeMassFractions(y);
          for (int n = 0; n < nvars - nhyd; ++n) {
            flx1(m, nhyd + n, k, j, i) = fdn*y[n];
          }
        });
    }
  }

  //------------------------------------------------------------------------------------
  // x2 direction
  if (pmy_pack->pmesh->multi_d) {
    auto &flx2 = pmy_pack->pmhd->uflx.x2f;
    auto &by_  = pmy_pack->pmhd->b0.x2f;
    auto &e12  = pmy_pack->pmhd->e1x2;
    auto &e32  = pmy_pack->pmhd->e3x2;

    int kl = ks, ku = ke;
    if (pmy_pack->pmesh->three_d) { kl = ks-1; ku = ke+1; }

    // face-normal range (extended by one cell each side when FOFC is enabled)
    int jl = js, ju = je+1;
    if (use_fofc) { jl = js-1; ju = je+2; }

    // Reconstruct W over cells j in [jl-1, ju], i in [is-1, ie+1], n in [0, nvars-1]
    ReconDispatch<IVY>(recon_method_, "dyngrflux_x2_recon_w", nmb1,
        kl, ku, jl-1, ju, is-1, ie+1, eos_, false, nvars, w0_, wl_, wr_);
    // Reconstruct Bcc over cells j in [jl-1, ju], i in [is-1, ie+1], n in [0, 2]
    ReconDispatch<IVY>(recon_method_, "dyngrflux_x2_recon_b", nmb1,
        kl, ku, jl-1, ju, is-1, ie+1, eos_, false, 3,     bcc0_, bl_, br_);

    // Riemann solve over faces j in [jl, ju], i in [is-1, ie+1]
    par_for("dyngrflux_x2_rsolve", DevExeSpace(),
      0, nmb1, kl, ku, jl, ju, is-1, ie+1,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        auto dyn_eos = dyn_eos_;
        auto indcs = indcs_;  auto size = size_;  auto coord = coord_;  auto adm = adm_;
        auto wl = wl_;  auto wr = wr_;  auto bl = bl_;  auto br = br_;
        auto bx = by_;  auto flx = flx2;  auto eyl = e12;  auto ezl = e32;
        auto hfail = hlld_fail_;
        const int nh = nhyd, ns = nvars - nhyd;
        SolveFaceDynGR<rsolver_method_, IVY>(dyn_eos, indcs, size, coord, m, k, j, i,
                                             wl, wr, bl, br, bx, nh, ns, adm,
                                             flx, eyl, ezl, hfail);
      });

    if (efl_params.enabled) {
      if (efl_scalars) {
        EFLSaveMassFlux(efl_fd_lo, flx2, nmb1, kl, ku, jl, ju, is-1, ie+1);
      }
      this->template EFLDirection<1>();
      if (efl_scalars) {
        EFLCorrectScalarFluxes(dyn_eos_, efl_fd_lo, flx2, wl_, wr_, nhyd, nvars - nhyd,
                               nmb1, kl, ku, jl, ju, is-1, ie+1);
      }
    }

    // See the x1 block for why the upwind mass fractions are renormalized to sum(X)=1.
    if (upwind_scalars_ && nvars > nhyd) {
      par_for("dyngrflux_x2_scalars", DevExeSpace(),
        0, nmb1, kl, ku, jl, ju, is-1, ie+1,
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          const Real fdn = flx2(m, IDN, k, j, i);
          const bool upl = (fdn >= 0.0);
          Real y[MAX_SPECIES];
          for (int n = 0; n < nvars - nhyd; ++n) {
            y[n] = upl ? wl_(m, nhyd + n, k, j, i) : wr_(m, nhyd + n, k, j, i);
          }
          dyn_eos_.ps.GetEOS().NormalizeMassFractions(y);
          for (int n = 0; n < nvars - nhyd; ++n) {
            flx2(m, nhyd + n, k, j, i) = fdn*y[n];
          }
        });
    }
  }

  //------------------------------------------------------------------------------------
  // x3 direction
  if (pmy_pack->pmesh->three_d) {
    auto &flx3 = pmy_pack->pmhd->uflx.x3f;
    auto &bz_  = pmy_pack->pmhd->b0.x3f;
    auto &e23  = pmy_pack->pmhd->e2x3;
    auto &e13  = pmy_pack->pmhd->e1x3;

    // face-normal range (extended by one cell each side when FOFC is enabled)
    int kl = ks, ku = ke+1;
    if (use_fofc) { kl = ks-1; ku = ke+2; }

    // Reconstruct W over cells k in [kl-1, ku], j in [js-1, je+1], i in [is-1, ie+1],
    // variables n in [0, nvars-1]
    ReconDispatch<IVZ>(recon_method_, "dyngrflux_x3_recon_w", nmb1,
        kl-1, ku, js-1, je+1, is-1, ie+1, eos_, false, nvars, w0_, wl_, wr_);
    // Reconstruct Bcc over the same cells, components n in [0, 2]
    ReconDispatch<IVZ>(recon_method_, "dyngrflux_x3_recon_b", nmb1,
        kl-1, ku, js-1, je+1, is-1, ie+1, eos_, false, 3,     bcc0_, bl_, br_);

    // Riemann solve over faces k in [kl, ku], j in [js-1, je+1], i in [is-1, ie+1]
    par_for("dyngrflux_x3_rsolve", DevExeSpace(),
      0, nmb1, kl, ku, js-1, je+1, is-1, ie+1,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        auto dyn_eos = dyn_eos_;
        auto indcs = indcs_;  auto size = size_;  auto coord = coord_;  auto adm = adm_;
        auto wl = wl_;  auto wr = wr_;  auto bl = bl_;  auto br = br_;
        auto bx = bz_;  auto flx = flx3;  auto eyl = e23;  auto ezl = e13;
        auto hfail = hlld_fail_;
        const int nh = nhyd, ns = nvars - nhyd;
        SolveFaceDynGR<rsolver_method_, IVZ>(dyn_eos, indcs, size, coord, m, k, j, i,
                                             wl, wr, bl, br, bx, nh, ns, adm,
                                             flx, eyl, ezl, hfail);
      });

    if (efl_params.enabled) {
      if (efl_scalars) {
        EFLSaveMassFlux(efl_fd_lo, flx3, nmb1, kl, ku, js-1, je+1, is-1, ie+1);
      }
      this->template EFLDirection<2>();
      if (efl_scalars) {
        EFLCorrectScalarFluxes(dyn_eos_, efl_fd_lo, flx3, wl_, wr_, nhyd, nvars - nhyd,
                               nmb1, kl, ku, js-1, je+1, is-1, ie+1);
      }
    }

    // See the x1 block for why the upwind mass fractions are renormalized to sum(X)=1.
    if (upwind_scalars_ && nvars > nhyd) {
      par_for("dyngrflux_x3_scalars", DevExeSpace(),
        0, nmb1, kl, ku, js-1, je+1, is-1, ie+1,
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          const Real fdn = flx3(m, IDN, k, j, i);
          const bool upl = (fdn >= 0.0);
          Real y[MAX_SPECIES];
          for (int n = 0; n < nvars - nhyd; ++n) {
            y[n] = upl ? wl_(m, nhyd + n, k, j, i) : wr_(m, nhyd + n, k, j, i);
          }
          dyn_eos_.ps.GetEOS().NormalizeMassFractions(y);
          for (int n = 0; n < nvars - nhyd; ++n) {
            flx3(m, nhyd + n, k, j, i) = fdn*y[n];
          }
        });
    }
  }

  // If the HLLD failure monitor is enabled, count the failed faces (indexed by the
  // cell on their high side) over the active cells.
  if constexpr (rsolver_method_ == DynGRMHD_RSolver::hlld_dyngr) {
    if (monitor_failures) {
      const int nx1 = indcs_.nx1, nx2 = indcs_.nx2, nx3 = indcs_.nx3;
      const int nmkji = (nmb1 + 1)*nx3*nx2*nx1;
      const int nkji = nx3*nx2*nx1;
      const int nji = nx2*nx1;
      size_t sum = 0;
      Kokkos::parallel_reduce("HLLDFailureCount",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, size_t &mb_sum) {
        int m = (idx)/nkji;
        int k = (idx - m*nkji)/nji;
        int j = (idx - m*nkji - k*nji)/nx1;
        int i = (idx - m*nkji - k*nji - j*nx1) + is;
        k += ks;
        j += js;
        mb_sum += hlld_fail_(m, k, j, i);
      }, Kokkos::Sum<size_t>(sum));
      failure_count += sum;
    }
  }

  // Call FOFC if necessary. HLLD has no FOFC kernel of its own; it falls back on HLLE
  // (as in the upstream implementation).
  if (pmy_pack->pmhd->use_fofc || pmy_pack->pcoord->coord_data.bh_excise) {
    if constexpr (rsolver_method_ == DynGRMHD_RSolver::hlld_dyngr) {
      FOFC<DynGRMHD_RSolver::hlle_dyngr>(pdriver, stage);
    } else {
      FOFC<rsolver_method_>(pdriver, stage);
    }
  }

  return TaskStatus::complete;
}

// function definitions for each template parameter
// Macro for instantiating every flux function for each Riemann solver
#define INSTANTIATE_CALC_FLUXES(EOSPolicy, ErrorPolicy) \
template \
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::\
            CalcFluxes<DynGRMHD_RSolver::llf_dyngr>(Driver *pdriver, int stage); \
template \
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::\
            CalcFluxes<DynGRMHD_RSolver::hlle_dyngr>(Driver *pdriver, int stage); \
template \
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::\
            CalcFluxes<DynGRMHD_RSolver::hlld_dyngr>(Driver *pdriver, int stage);

INSTANTIATE_CALC_FLUXES(Primitive::IdealGas, Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::PiecewisePolytrope, Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::EOSCompOSE<Primitive::NormalLogs>,
                        Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::EOSCompOSE<Primitive::NQTLogs>,
                        Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::EOSTransition<Primitive::NormalLogs>,
                        Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::EOSTransition<Primitive::NQTLogs>,
                        Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::EOSTransition<Primitive::NormalLogs>,
                        Primitive::ResetFloorTransition)
INSTANTIATE_CALC_FLUXES(Primitive::EOSTransition<Primitive::NQTLogs>,
                        Primitive::ResetFloorTransition)
INSTANTIATE_CALC_FLUXES(Primitive::EOSHybrid<Primitive::NormalLogs>,
                        Primitive::ResetFloor)
INSTANTIATE_CALC_FLUXES(Primitive::EOSHybrid<Primitive::NQTLogs>,
                        Primitive::ResetFloor)

} // namespace dyngr
