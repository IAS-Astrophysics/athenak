//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyngr.cpp
//! \brief implementation of functions for DynGRMHD and DynGRMHDPS controlling the task
//! list

#include <math.h>

#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <limits>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "bvals/bvals.hpp"
#include "mhd/mhd.hpp"
#include "z4c/z4c.hpp"
#include "radiation_m1/radiation_m1.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/cell_locations.hpp"
#include "z4c/tmunu.hpp"
#include "dyn_grmhd.hpp"
#include "tasklist/numerical_relativity.hpp"
#include "rhine/rhine.hpp"

#include "eos/primitive_solver_hyd.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/eos_compose.hpp"
#include "eos/primitive-solver/eos_hybrid.hpp"
#include "eos/primitive-solver/piecewise_polytrope.hpp"
#include "eos/primitive-solver/reset_floor.hpp"

namespace dyngr {

// A dumb template function containing the switch statement needed to select an EOS.
template<class ErrorPolicy>
DynGRMHD* SelectDynGRMHDEOS(MeshBlockPack *ppack, ParameterInput *pin,
                            DynGRMHD_EOS eos_policy) {
  DynGRMHD* dyn_gr = nullptr;
  bool use_NQT = false;
  switch(eos_policy) {
    case DynGRMHD_EOS::eos_ideal:
      dyn_gr = new DynGRMHDPS<Primitive::IdealGas, ErrorPolicy>(ppack, pin);
      break;
    case DynGRMHD_EOS::eos_piecewise_poly:
      dyn_gr = new DynGRMHDPS<Primitive::PiecewisePolytrope, ErrorPolicy>(ppack, pin);
      break;
    case DynGRMHD_EOS::eos_compose:
      use_NQT = pin->GetOrAddBoolean("mhd", "use_NQT",false);
      if (use_NQT) {
        dyn_gr = new DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                                ErrorPolicy>(ppack, pin);
      } else {
        dyn_gr = new DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NormalLogs>,
                                ErrorPolicy>(ppack, pin);
      }
      break;
    case DynGRMHD_EOS::eos_hybrid:
      use_NQT = pin->GetOrAddBoolean("mhd", "use_NQT",false);
      if (use_NQT) {
        dyn_gr = new DynGRMHDPS<Primitive::EOSHybrid<Primitive::NQTLogs>,
                                ErrorPolicy>(ppack, pin);
      } else {
        dyn_gr = new DynGRMHDPS<Primitive::EOSHybrid<Primitive::NormalLogs>,
                                ErrorPolicy>(ppack, pin);
      }
      break;
    case DynGRMHD_EOS::eos_transition:
      use_NQT = pin->GetOrAddBoolean("mhd", "use_NQT",false);
      if (use_NQT) {
        dyn_gr = new DynGRMHDPS<Primitive::EOSTransition<Primitive::NQTLogs>,
                                ErrorPolicy>(ppack, pin);
      } else {
        dyn_gr = new DynGRMHDPS<Primitive::EOSTransition<Primitive::NormalLogs>,
                                ErrorPolicy>(ppack, pin);
      }
      break;
  }
  return dyn_gr;
}

DynGRMHD* BuildDynGRMHD(MeshBlockPack *ppack, ParameterInput *pin) {
  std::string eos_string = pin->GetString("mhd", "dyn_eos");
  std::string error_string = pin->GetString("mhd", "dyn_error");
  DynGRMHD_EOS eos_policy;
  DynGRMHD_Error error_policy;

  if (eos_string.compare("ideal") == 0) {
    eos_policy = DynGRMHD_EOS::eos_ideal;
  } else if (eos_string.compare("piecewise_poly") == 0) {
    eos_policy = DynGRMHD_EOS::eos_piecewise_poly;
  } else if (eos_string.compare("compose") == 0) {
    eos_policy = DynGRMHD_EOS::eos_compose;
  } else if (eos_string.compare("hybrid") == 0) {
    eos_policy = DynGRMHD_EOS::eos_hybrid;
  } else if (eos_string.compare("transition") == 0) {
    eos_policy = DynGRMHD_EOS::eos_transition;
  } else {
    std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> dyn_eos = '" << eos_string
              << "' not implemented for GR dynamics" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (error_string.compare("reset_floor") == 0) {
    error_policy = DynGRMHD_Error::reset_floor;
  } else if (error_string.compare("reset_floor_transition") == 0) {
    error_policy = DynGRMHD_Error::reset_floor_transition;
  } else {
    std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> dyn_error = '" << error_string
              << "' not implemented for GR dynamics" << std::endl;
    std::exit(EXIT_FAILURE);
  }

  DynGRMHD* dyn_gr = nullptr;

  switch (error_policy) {
    case DynGRMHD_Error::reset_floor:
      dyn_gr = SelectDynGRMHDEOS<Primitive::ResetFloor>(ppack, pin, eos_policy);
      break;
    case DynGRMHD_Error::reset_floor_transition:
      // The transition error policy is only meaningful with the transition EOS,
      // so instantiate that combination directly instead of the full matrix.
      if (eos_policy != DynGRMHD_EOS::eos_transition) {
        std::cout << "### FATAL ERROR in " <<__FILE__ << " at line " << __LINE__
                  << std::endl << "<mhd> dyn_error = 'reset_floor_transition' requires "
                  << "dyn_eos = 'transition'" << std::endl;
        std::exit(EXIT_FAILURE);
      }
      if (pin->GetOrAddBoolean("mhd", "use_NQT", false)) {
        dyn_gr = new DynGRMHDPS<Primitive::EOSTransition<Primitive::NQTLogs>,
                                Primitive::ResetFloorTransition>(ppack, pin);
      } else {
        dyn_gr = new DynGRMHDPS<Primitive::EOSTransition<Primitive::NormalLogs>,
                                Primitive::ResetFloorTransition>(ppack, pin);
      }
      break;
  }

  dyn_gr->eos_policy = eos_policy;
  dyn_gr->error_policy = error_policy;

  return dyn_gr;
}

DynGRMHD::DynGRMHD(MeshBlockPack *pp, ParameterInput *pin) :
    temperature("temperature",1,1,1,1,1),
    pmy_pack(pp) {
  std::string rsolver = pin->GetString("mhd", "rsolver");
  if (rsolver.compare("llf") == 0) {
    rsolver_method = DynGRMHD_RSolver::llf_dyngr;
  } else if (rsolver.compare("hlle") == 0) {
    rsolver_method = DynGRMHD_RSolver::hlle_dyngr;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> rsolver = '" << rsolver
              << "' not implemented for GR dynamics" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  std::string fofc = pin->GetOrAddString("mhd", "fofc_method", "llf");
  if (fofc.compare("llf") == 0) {
    fofc_method = DynGRMHD_RSolver::llf_dyngr;
  } else if (fofc.compare("hlle") == 0) {
    fofc_method = DynGRMHD_RSolver::hlle_dyngr;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "<mhd> fofc_method = '" << fofc
              << "' not implemented for FOFC" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  scratch_level = pin->GetOrAddInteger("mhd", "dyn_scratch", 0);
  enforce_maximum = pin->GetOrAddBoolean("mhd", "enforce_maximum", true);
  dmp_M = pin->GetOrAddReal("mhd", "dmp_M", 1.2);
  scalar_pplimiter = pin->GetOrAddBoolean("mhd", "scalar_pplimiter", true);
  flux_corr_fallback = pin->GetOrAddBoolean("mhd", "flux_corr_fallback", false);
  // Upwinding the species on the mass flux leaves them sharp but lets tau's dissipative
  // flux carry composition-dependent rest mass across a contact without the species
  // following (gr-athena: time/xorder_upwind_scalars). Off: the solver's flux.
  upwind_scalars = pin->GetOrAddBoolean("mhd", "upwind_scalars", false);

  fixed_evolution = pin->GetOrAddBoolean("mhd", "fixed", false);

  efl_params = efl::ReadEFLParams(pin, "mhd");
  if (efl_params.enabled) {
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    efl_params.use_fofc = pin->GetOrAddBoolean("mhd", "fofc", false);
    efl::ResolveEFLModes(&efl_params, efl_params.use_fofc, indcs.ng);
    {
      const auto &cdata = pmy_pack->pcoord->coord_data;
      const bool excise_moving = cdata.bh_excise &&
                                 (cdata.excision_scheme != ExcisionScheme::fixed);
      efl::ResolveEFLSpacetime(&efl_params, pmy_pack->pz4c != nullptr,
                               (pmy_pack->padm != nullptr) && pmy_pack->padm->is_dynamic,
                               excise_moving);
    }

    if (sizeof(Real) < 8) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "EFL requires double precision: the entropy history "
                << "differences and the fifth difference of the conserved variables "
                << "cancel catastrophically in single precision." << std::endl;
      std::exit(EXIT_FAILURE);
    }
    if (pmy_pack->pmesh->pzoom != nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "EFL and cyclic zoom cannot be used together: both "
                << "append a trailing section to the restart file." << std::endl;
      std::exit(EXIT_FAILURE);
    }

    efl_data.AllocateArrays(pmy_pack, efl_params.ho_scheme == efl::EFLHOScheme::cs5,
                            efl_params.atm_halo, efl_params.cmax);
    pbval_efl = new MeshBoundaryValuesCC(pmy_pack, pin, false);
    pbval_efl->InitializeBuffers(1);
  }

  // allocate memory for temperature
  {
    int nmb = std::max((pmy_pack->nmb_thispack), (pmy_pack->pmesh->nmb_maxperrank));
    auto &indcs = pmy_pack->pmesh->mb_indcs;
    int ncells1 = indcs.nx1 + 2*(indcs.ng);
    int ncells2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*(indcs.ng)) : 1;
    int ncells3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*(indcs.ng)) : 1;
    Kokkos::realloc(temperature, nmb, 1, ncells3, ncells2, ncells1);
  }
}

DynGRMHD::~DynGRMHD() {
  delete pbval_efl;
}

DvceArray5D<Real> *DynGRMHD::EFLRingForAMR() {
  if (efl_params.enabled && pmy_pack->pmesh->adaptive) {
    return &efl_data.s;
  }
  return nullptr;
}

namespace {
// Indices of point (b,a) on MeshBlock face f = 0..5 (inner/outer x1, x2, x3), and of the
// active cell next to it.
struct BoundaryFace {
  int dir;
  int k, j, i;
  int kc, jc, ic;
  bool valid;

  KOKKOS_INLINE_FUNCTION
  BoundaryFace(const RegionIndcs &indcs, const int f, const int b, const int a) {
    const bool outer = (f % 2 == 1);
    dir = f/2;
    if (dir == 0) {
      valid = (a < indcs.nx2) && (b < indcs.nx3);
      kc = indcs.ks + b; jc = indcs.js + a; ic = outer ? indcs.ie : indcs.is;
    } else if (dir == 1) {
      valid = (a < indcs.nx1) && (b < indcs.nx3);
      kc = indcs.ks + b; jc = outer ? indcs.je : indcs.js; ic = indcs.is + a;
    } else {
      valid = (a < indcs.nx1) && (b < indcs.nx2);
      kc = outer ? indcs.ke : indcs.ks; jc = indcs.js + b; ic = indcs.is + a;
    }
    k = kc + (outer && dir == 2);
    j = jc + (outer && dir == 1);
    i = ic + (outer && dir == 0);
  }

  KOKKOS_INLINE_FUNCTION
  Real &Flux(const DvceArray5D<Real> &f1, const DvceArray5D<Real> &f2,
             const DvceArray5D<Real> &f3, const int m, const int n) const {
    return (dir == 0) ? f1(m,n,k,j,i) : ((dir == 1) ? f2(m,n,k,j,i) : f3(m,n,k,j,i));
  }
};
} // namespace

//----------------------------------------------------------------------------------------
//! \fn TaskStatus DynGRMHD::SendFlux
//! \brief Wrapper for MHD::SendFlux that first saves the fluxes to be corrected
TaskStatus DynGRMHD::SendFlux(Driver *pdrive, int stage) {
  if (flux_corr_fallback && pmy_pack->pmesh->multilevel) {
    SaveBoundaryFluxes();
  }
  return pmy_pack->pmhd->SendFlux(pdrive, stage);
}

//----------------------------------------------------------------------------------------
//! \fn TaskStatus DynGRMHD::RecvFlux
//! \brief Wrapper for MHD::RecvFlux that undoes unsafe flux corrections
TaskStatus DynGRMHD::RecvFlux(Driver *pdrive, int stage) {
  TaskStatus tstat = pmy_pack->pmhd->RecvFlux(pdrive, stage);
  if (tstat == TaskStatus::complete && flux_corr_fallback &&
      pmy_pack->pmesh->multilevel) {
    RestoreUnsafeFluxes(pdrive, stage);
  }
  return tstat;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHD::SaveBoundaryFluxes
//! \brief Save the fluxes on all MeshBlock boundaries
void DynGRMHD::SaveBoundaryFluxes() {
  auto indcs = pmy_pack->pmesh->mb_indcs;
  auto flx1 = pmy_pack->pmhd->uflx.x1f;
  auto flx2 = pmy_pack->pmhd->uflx.x2f;
  auto flx3 = pmy_pack->pmhd->uflx.x3f;
  const int nmb = pmy_pack->nmb_thispack;
  const int nvar = pmy_pack->pmhd->nmhd + pmy_pack->pmhd->nscalars;
  const int nface = pmy_pack->pmesh->three_d ? 6 : (pmy_pack->pmesh->multi_d ? 4 : 2);
  const int nc = std::max(indcs.nx1, std::max(indcs.nx2, indcs.nx3));
  if (bface_flx.extent_int(0) < nmb) {
    Kokkos::realloc(bface_flx, std::max(nmb, pmy_pack->pmesh->nmb_maxperrank), nvar,
                    nface, nc, nc);
  }
  auto saved = bface_flx;
  par_for("save_bface_flx", DevExeSpace(), 0, nmb-1, 0, nvar-1, 0, nface-1, 0, nc-1,
          0, nc-1, KOKKOS_LAMBDA(int m, int n, int f, int b, int a) {
    const BoundaryFace bf(indcs, f, b, a);
    if (bf.valid) {
      saved(m,n,f,b,a) = bf.Flux(flx1, flx2, flx3, m, n);
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHD::EnforceSpeciesSum
//! \brief Rescale the mass-fraction species of u0 over [il,iu]x[jl,ju]x[kl,ku] so that
//! they sum to u0(IDN) exactly, i.e. so that sum(X) = 1 after conversion to primitives.
void DynGRMHD::EnforceSpeciesSum(DvceArray5D<Real> &u, int il, int iu,
                                 int jl, int ju, int kl, int ku) {
  if (nmfrac <= 0) {
    return;
  }
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int imf = nmhd + imfrac;
  const int nmf = nmfrac;
  const int iye = (iyefrac >= 0) ? (nmhd + iyefrac) : -1;
  const int nmb1 = pmy_pack->nmb_thispack - 1;

  par_for("dyngr_species_sum", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real dens = u(m,IDN,k,j,i);
    Real ssum = 0.0;
    for (int n=imf; n<imf+nmf; ++n) {
      ssum += u(m,n,k,j,i);
    }
    constexpr Real eps = 1.0e-30;
    if (fabs(ssum) > eps) {
      const Real ratio = dens/ssum;
      for (int n=imf; n<imf+nmf; ++n) {
        u(m,n,k,j,i) *= ratio;
      }
    } else if ((fabs(dens) > eps) && (iye >= 0) && (nmf >= 2)
               && (u(m,iye,k,j,i) > 0.0)) {
      // Degenerate landing: split into free nucleons consistent with Ye, as the
      // q_h fallback of EOSTransition::SanitizeMassFractions does.  Assumes the
      // first two constrained species are Xn and Xp, which holds for every policy
      // that declares n_massfrac > 0 (currently only EOSTransition).
      const Real sye = fmin(fmax(u(m,iye,k,j,i), 0.0), dens);
      u(m,imf  ,k,j,i) = dens - sye;   // Xn
      u(m,imf+1,k,j,i) = sye;          // Xp
      for (int n=imf+2; n<imf+nmf; ++n) {
        u(m,n,k,j,i) = 0.0;
      }
    }
  });
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::ChemicalPotentials
//! \brief Evaluate mu_b, mu_q and mu_le (code units) from the current w0 and
//! temperature into dv(m, i_dv + {0,1,2}, ...).
//!
//! These are the inputs the weak rates are built from -- nurates takes
//! mu_n = mu_b, mu_p = mu_b + mu_q, mu_e = mu_le - mu_q -- so dumping them makes
//! the compose and transition halves of the blend directly comparable across the
//! transition ramp. Policies without chemical potentials yield NaN.
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ChemicalPotentials(DvceArray5D<Real> &dv,
                                                            int i_dv) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &ie = indcs.ie;
  int &js = indcs.js, &je = indcs.je;
  int &ks = indcs.ks, &ke = indcs.ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;

  auto &w0_ = pmy_pack->pmhd->w0;
  auto &temp_ = temperature;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto eos_ = eos.ps.GetEOS();   // by value: captured into a device lambda
  const Real mb = eos_.GetBaryonMass();

  par_for("dyngr_chemical_potentials", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // Y must carry every species the EOS indexes; w0 is (m, var, k, j, i), so the
    // species are not contiguous and have to be gathered (cf. the M1 opacity
    // kernel).
    Real Y[MAX_SPECIES] = {0.0};
    for (int s = 0; s < nscal; ++s) {
      Y[s] = w0_(m, nmhd + s, k, j, i);
    }
    const Real nb = w0_(m, IDN, k, j, i)/mb;
    const Real T = temp_(m, 0, k, j, i);
    if (T > 0.0) {
      dv(m, i_dv + 0, k, j, i) = eos_.GetBaryonChemicalPotential(nb, T, Y);
      dv(m, i_dv + 1, k, j, i) = eos_.GetChargeChemicalPotential(nb, T, Y);
      dv(m, i_dv + 2, k, j, i) = eos_.GetElectronLeptonChemicalPotential(nb, T, Y);
    } else {
      // T = 0 has no chemical potential to speak of and would send the
      // Sackur-Tetrode logs to -inf; report 0 rather than pollute the dump.
      dv(m, i_dv + 0, k, j, i) = 0.0;
      dv(m, i_dv + 1, k, j, i) = 0.0;
      dv(m, i_dv + 2, k, j, i) = 0.0;
    }
  });
  return;
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::StabilityCriteria(DvceArray5D<Real> &dv,
                                                            int i_dv) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  const int jl = multi_d ? js - 1 : js, ju = multi_d ? je + 1 : je;
  const int kl = three_d ? ks - 1 : ks, ku = three_d ? ke + 1 : ke;
  const int nmb1 = pmy_pack->nmb_thispack - 1;

  auto &size = pmy_pack->pmb->mb_size;
  auto &w0_ = pmy_pack->pmhd->w0;
  auto &temp_ = temperature;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  auto eos_ = eos.ps.GetEOS();
  const Real mb = eos_.GetBaryonMass();
  const Real nan = std::numeric_limits<Real>::quiet_NaN();
  constexpr Real h = 1.0e-4;

  par_for("dyngr_stability_thermo", DevExeSpace(), 0, nmb1, kl, ku, jl, ju, is-1, ie+1,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real Y[MAX_SPECIES] = {0.0};
    for (int s = 0; s < nscal; ++s) {
      Y[s] = w0_(m, nmhd + s, k, j, i);
    }
    const Real nb = w0_(m, IDN, k, j, i)/mb;
    const Real T = temp_(m, 0, k, j, i);
    dv(m, i_dv + 0, k, j, i) = nb*mb*(1.0 + eos_.GetSpecificInternalEnergy(nb, T, Y));
    dv(m, i_dv + 1, k, j, i) = eos_.GetEntropyPerBaryon(nb, T, Y);
    dv(m, i_dv + 4, k, j, i) = eos_.GetTransitionWeight(nb, T);
    if (!(nb > 0.0) || !(T > 0.0)) {
      dv(m, i_dv + 2, k, j, i) = nan;
      dv(m, i_dv + 3, k, j, i) = nan;
      return;
    }
    const Real np = nb*(1.0 + h), nm = nb*(1.0 - h);
    const Real tp = T*(1.0 + h), tm = T*(1.0 - h);
    const Real dn = 2.0*h*nb, dt = 2.0*h*T;
    const Real p0 = eos_.GetPressure(nb, T, Y);
    const Real pn = (eos_.GetPressure(np, T, Y) - eos_.GetPressure(nm, T, Y))/dn;
    const Real pt = (eos_.GetPressure(nb, tp, Y) - eos_.GetPressure(nb, tm, Y))/dt;
    const Real sn = (eos_.GetEntropyPerBaryon(np, T, Y) -
                     eos_.GetEntropyPerBaryon(nm, T, Y))/dn;
    const Real st = (eos_.GetEntropyPerBaryon(nb, tp, Y) -
                     eos_.GetEntropyPerBaryon(nb, tm, Y))/dt;
    const Real en = mb*(np*(1.0 + eos_.GetSpecificInternalEnergy(np, T, Y)) -
                        nm*(1.0 + eos_.GetSpecificInternalEnergy(nm, T, Y)))/dn;
    const Real et = nb*mb*(eos_.GetSpecificInternalEnergy(nb, tp, Y) -
                           eos_.GetSpecificInternalEnergy(nb, tm, Y))/dt;
    dv(m, i_dv + 2, k, j, i) = nb/p0*(pn - pt*sn/st);
    dv(m, i_dv + 3, k, j, i) = (en*pt - et*pn)/(sn*pt - st*pn);
  });

  par_for("dyngr_stability_criteria", DevExeSpace(), 0, nmb1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    const Real r = sqrt(x*x + y*y + z*z);
    const Real i2dx = 0.5/size.d_view(m).dx1;
    const Real i2dy = 0.5/size.d_view(m).dx2;
    const Real i2dz = 0.5/size.d_view(m).dx3;
    Real g[3][3] = {{0.0}};
    for (int q = 0; q < 3; ++q) {
      const int iq = (q == 2) ? IPR : i_dv + q;
      const DvceArray5D<Real> &f = (q == 2) ? w0_ : dv;
      g[q][0] = (f(m, iq, k, j, i+1) - f(m, iq, k, j, i-1))*i2dx;
      if (multi_d) {
        g[q][1] = (f(m, iq, k, j+1, i) - f(m, iq, k, j-1, i))*i2dy;
      }
      if (three_d) {
        g[q][2] = (f(m, iq, k+1, j, i) - f(m, iq, k-1, j, i))*i2dz;
      }
    }
    if (!(r > 0.0)) {
      for (int q = 5; q < 9; ++q) {
        dv(m, i_dv + q, k, j, i) = nan;
      }
      return;
    }
    const Real de_dr = (x*g[0][0] + y*g[0][1] + z*g[0][2])/r;
    const Real ds_dr = (x*g[1][0] + y*g[1][1] + z*g[1][2])/r;
    const Real dp_dr = (x*g[2][0] + y*g[2][1] + z*g[2][2])/r;
    const Real e = dv(m, i_dv + 0, k, j, i);
    const Real p = w0_(m, IPR, k, j, i);
    const Real gam1 = dv(m, i_dv + 2, k, j, i);
    const Real deds = dv(m, i_dv + 3, k, j, i);
    const Real a_s = deds*ds_dr/(e + p);
    const Real a_l = de_dr/(e + p) - dp_dr/(gam1*p);
    dv(m, i_dv + 5, k, j, i) = a_s;
    dv(m, i_dv + 6, k, j, i) = a_l;
    dv(m, i_dv + 7, k, j, i) = dp_dr/(e + p)*a_s;
    dv(m, i_dv + 8, k, j, i) = dp_dr/(e + p)*a_l;
  });
}

template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::QueueDynGRMHDTasks() {
  using namespace mhd;  // NOLINT(build/namespaces)
  using namespace z4c;  // NOLINT(build/namespaces)
  using namespace numrel; // NOLINT(build/namespaces))
  using namespace radiationm1; // NOLINT(build/namespaces)
  Z4c *pz4c = pmy_pack->pz4c;
  adm::ADM *padm = pmy_pack->padm;
  MHD *pmhd = pmy_pack->pmhd;
  RadiationM1 *pradm1 = pmy_pack->pradm1;
  NumericalRelativity *pnr = pmy_pack->pnr;

  // Start task list
  pnr->QueueTask(&MHD::InitRecv, pmhd, MHD_Recv, "MHD_Recv", Task_Start);

  // Run task list
  pnr->QueueTask(&MHD::CopyCons, pmhd, MHD_CopyU, "MHD_CopyU", Task_Run);

  std::vector<TaskName> flux_deps = {MHD_CopyU};
  if (efl_params.enabled) {
    pnr->QueueTask(&DynGRMHD::EFLInitRecv, this, MHD_EFLIRecv, "MHD_EFLIRecv",
                   Task_Start);
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::UpdateEFL, this,
                   MHD_EFL, "MHD_EFL", Task_Run, {MHD_CopyU});
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::EFLRecvPrep, this,
                   MHD_EFLRecv, "MHD_EFLRecv", Task_Run, {MHD_EFL});
    pnr->QueueTask(&DynGRMHD::EFLClear, this, MHD_EFLClear, "MHD_EFLClear", Task_End);
    flux_deps.push_back(MHD_EFLRecv);
  }

  // Select which CalculateFlux function to add based on rsolver_method.
  // CalcFlux requires metric in flux - must happen before z4ctoadm updates the metric
  if (rsolver_method == DynGRMHD_RSolver::llf_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::llf_dyngr>,
           this, MHD_Flux, "MHD_Flux", Task_Run, flux_deps);
  } else if (rsolver_method == DynGRMHD_RSolver::hlle_dyngr) {
    pnr->QueueTask(
           &DynGRMHDPS<EOSPolicy, ErrorPolicy>::CalcFluxes<DynGRMHD_RSolver::hlle_dyngr>,
           this, MHD_Flux, "MHD_Flux", Task_Run, flux_deps);
  } else { // put more rsolvers here
    abort();
  }

  // Now the rest of the MHD run tasks
  if (pz4c != nullptr) {
    pnr->QueueTask(&DynGRMHD::SetTmunu, this, MHD_SetTmunu, "MHD_SetTmunu",
                   Task_Run, {MHD_CopyU});
    if (pradm1 != nullptr) {
      pnr->QueueTask(&RadiationM1::FloorAndCalcClosure, pradm1, M1_Closure, "M1_Closure",
                     Task_Run);
      pnr->QueueTask(&RadiationM1::SetTmunu, pradm1, M1_SetTmunu, "M1_SetTmunu",
                     Task_Run, {MHD_SetTmunu});
    }
  }
  pnr->QueueTask(&DynGRMHD::SendFlux, this, MHD_SendFlux, "MHD_SendFlux",
                 Task_Run, {MHD_Flux});
  pnr->QueueTask(&DynGRMHD::RecvFlux, this, MHD_RecvFlux, "MHD_RecvFlux",
                 Task_Run, {MHD_SendFlux});
  if (pz4c != nullptr) {
    pnr->QueueTask(&MHD::RKUpdate, pmhd, MHD_ExplRK, "MHD_ExplRK", Task_Run,
                   {MHD_RecvFlux, MHD_SetTmunu});
  } else {
    pnr->QueueTask(&MHD::RKUpdate, pmhd, MHD_ExplRK, "MHD_ExplRK", Task_Run,
                   {MHD_RecvFlux});
  }
  TaskName src_dep = MHD_ExplRK;
  if (pmy_pack->prhine != nullptr) {
    pnr->QueueTask(&rhine::RHINE::AddSources, pmy_pack->prhine, MHD_RhineSrc,
                   "MHD_RhineSrc", Task_Run, {MHD_ExplRK});
    src_dep = MHD_RhineSrc;
  }
  pnr->QueueTask(&MHD::MHDSrcTerms, pmhd, MHD_AddSrc, "MHD_AddSrc", Task_Run,
                 {src_dep});
  pnr->QueueTask(&MHD::RestrictU, pmhd, MHD_RestU, "MHD_RestU", Task_Run, {MHD_AddSrc});
  pnr->QueueTask(&MHD::SendU, pmhd, MHD_SendU, "MHD_SendU", Task_Run, {MHD_RestU});
  pnr->QueueTask(&MHD::RecvU, pmhd, MHD_RecvU, "MHD_RecvU", Task_Run, {MHD_SendU});
  pnr->QueueTask(&MHD::CornerE, pmhd, MHD_EField, "MHD_EField", Task_Run, {MHD_RecvU});
  pnr->QueueTask(&MHD::SendE, pmhd, MHD_SendE, "MHD_SendE", Task_Run, {MHD_EField});
  pnr->QueueTask(&MHD::RecvE, pmhd, MHD_RecvE, "MHD_RecvE", Task_Run, {MHD_SendE});
  pnr->QueueTask(&MHD::CT, pmhd, MHD_CT, "MHD_CT", Task_Run, {MHD_RecvE});
  pnr->QueueTask(&MHD::RestrictB, pmhd, MHD_RestB, "MHD_RestB", Task_Run, {MHD_CT});
  pnr->QueueTask(&MHD::SendB, pmhd, MHD_SendB, "MHD_SendB", Task_Run, {MHD_RestB});
  pnr->QueueTask(&MHD::RecvB, pmhd, MHD_RecvB, "MHD_RecvB", Task_Run, {MHD_SendB});
  pnr->QueueTask(&MHD::Prolongate, pmhd, MHD_Prolong, "MHD_Prolong", Task_Run,
                 {MHD_RecvB});
  pnr->QueueTask(&MHD::ApplyPhysicalBCs, pmhd, MHD_BCS, "MHD_BCS", Task_Run,
                 {MHD_Prolong});
  //pnr->QueueTask(&DynGRMHD::ApplyPhysicalBCs, this, MHD_BCS, "MHD_BCS", Task_Run,
  //                 {MHD_RecvB});
  if (pz4c == nullptr && padm->is_dynamic == true) {
    pnr->QueueTask(&DynGRMHD::SetADMVariables, this, MHD_SetADM, "MHD_SetADM", Task_Run,
                    {MHD_ExplRK});
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_Run, {MHD_BCS, MHD_SetADM}, {Z4c_Excise});
    pnr->QueueTask(&DynGRMHD::UpdateExcisionMasks, this, MHD_Excise, "MHD_Excise",
                   Task_Run, {MHD_SetADM});
  } else {
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_Run, {MHD_BCS}, {Z4c_Excise});
  }
  pnr->QueueTask(&MHD::NewTimeStep, pmhd, MHD_Newdt, "MHD_Newdt", Task_Run, {MHD_C2P});

  // End task list
  // With M1 the poststep pass has to wait for the operator-split radiation step:
  // the NSE resync rewrites the composition and E_B at the current Ye, so running
  // it before M1 updates Ye leaves the two inconsistent for a full step. It is
  // queued in Task_AfterTimeIntegrator below instead.
  if (pmy_pack->prhine != nullptr && pmy_pack->pradm1 == nullptr) {
    pnr->QueueTask(&rhine::RHINE::PostStep, pmy_pack->prhine, MHD_RhinePost,
                   "MHD_RhinePost", Task_End);
  }
  pnr->QueueTask(&MHD::ClearSend, pmhd, MHD_ClearS, "MHD_ClearS", Task_End);
  pnr->QueueTask(&MHD::ClearRecv, pmhd, MHD_ClearR, "MHD_ClearR", Task_End);

  // After time integrator task list
  if (pmy_pack->pradm1 != nullptr) {
    pnr->QueueTask(&MHD::InitRecvU, pmhd, MHD_URecv, "MHD_URecv",
                   Task_AfterTimeIntegrator);
    pnr->QueueTask(&MHD::RestrictU, pmhd, MHD_RestU, "MHD_RestU",
                   Task_AfterTimeIntegrator);
    pnr->QueueTask(&MHD::SendU, pmhd, MHD_SendU, "MHD_SendU",
                   Task_AfterTimeIntegrator, {MHD_RestU});
    pnr->QueueTask(&MHD::RecvU, pmhd, MHD_RecvU, "MHD_RecvU",
                   Task_AfterTimeIntegrator, {MHD_SendU});
    pnr->QueueTask(&MHD::Prolongate, pmhd, MHD_Prolong, "MHD_Prolong",
                   Task_AfterTimeIntegrator, {MHD_RecvU});
    pnr->QueueTask(&MHD::ApplyPhysicalBCs, pmhd, MHD_BCS, "MHD_BCS",
                   Task_AfterTimeIntegrator, {MHD_Prolong});
    pnr->QueueTask(&DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim, this, MHD_C2P,
                   "MHD_C2P", Task_AfterTimeIntegrator, {MHD_BCS});
    pnr->QueueTask(&MHD::ClearSendU, pmhd, MHD_ClearSU, "MHD_ClearSU",
                   Task_AfterTimeIntegrator, {MHD_C2P});
    pnr->QueueTask(&MHD::ClearRecvU, pmhd, MHD_ClearRU, "MHD_ClearRU",
                   Task_AfterTimeIntegrator, {MHD_C2P});
    if (pmy_pack->prhine != nullptr) {
      pmy_pack->prhine->post_after_integrator = true;
      pnr->QueueTask(&rhine::RHINE::PostStep, pmy_pack->prhine, MHD_RhinePost,
                     "MHD_RhinePost", Task_AfterTimeIntegrator, {MHD_C2P});
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::PrimToConInit(int is, int ie, int js, int je,
                                                    int ks, int ke) {
  eos.PrimToCons(pmy_pack->pmhd->w0, pmy_pack->pmhd->bcc0, pmy_pack->pmhd->u0,
                 is, ie, js, je, ks, ke);
  if (pmy_pack->ptmunu != nullptr) {
    bool fixed = fixed_evolution;
    fixed_evolution = false;
    SetTmunu(nullptr, 0);
    fixed_evolution = fixed;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  void DynGRMHD::ConvertInternalEnergyToPressure
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConvertInternalEnergyToPressure(int is, int ie,
    int js, int je, int ks, int ke) {
  int nmb = pmy_pack->nmb_thispack;
  auto &prim = pmy_pack->pmhd->w0;
  auto &eos_ = eos.ps.GetEOS();
  int &nmhd  = pmy_pack->pmhd->nmhd;
  int &nscal = pmy_pack->pmhd->nscalars;

  const Real mb = eos_.GetBaryonMass();

  par_for("coord_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    Real n = prim(m, IDN, k, j, i) / mb;
    Real egas = mb*n + prim(m, IEN, k, j, i);
    Real Y[MAX_SPECIES] = {0.};
    for (int s = 0; s < nscal; s++) {
      Y[s] = prim(m, nmhd + s, k, j, i);
    }
    Real T;
    // Note that this is done explicitly rather than with a flooring policy because we
    // don't have the temperature yet, and it's probable that the energy is bunk if the
    // density is. There may be a cleaner way to do this elsewhere.
    if (n < eos_.GetMinimumDensity()) {
      n = eos_.GetMinimumDensity();
      T = eos_.GetMinimumTemperature();
    } else {
      T = eos_.GetTemperatureFromE(n, egas, Y);
    }
    prim(m, IPR, k, j, i) = eos_.GetPressure(n, T, Y);
  });
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
TaskStatus DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrim(Driver *pdrive, int stage) {
  if (fixed_evolution) {
    return TaskStatus::complete;
  }

  // Extract the indices
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &ng = indcs.ng;
  int n1m1 = indcs.nx1 + 2*ng - 1;
  int n2m1 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng - 1) : 0;
  int n3m1 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng - 1) : 0;
  eos.ConsToPrim(pmy_pack->pmhd->u0, pmy_pack->pmhd->b0, pmy_pack->pmhd->bcc0,
                 pmy_pack->pmhd->w0, temperature, 0, n1m1, 0, n2m1, 0, n3m1, false);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::RestoreUnsafeFluxes
//! \brief FOFC and the scalar limiter run before flux correction, so a corrected flux can
//! still make the adjacent coarse cell unphysical. Restore the original flux there, at
//! the cost of conservation at that face.
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::RestoreUnsafeFluxes(Driver *pdrive, int stage) {
  auto indcs = pmy_pack->pmesh->mb_indcs;
  auto flx1 = pmy_pack->pmhd->uflx.x1f;
  auto flx2 = pmy_pack->pmhd->uflx.x2f;
  auto flx3 = pmy_pack->pmhd->uflx.x3f;
  auto u0 = pmy_pack->pmhd->u0;
  auto u1 = pmy_pack->pmhd->u1;
  auto adm = pmy_pack->padm->adm;
  auto size = pmy_pack->pmb->mb_size;
  auto saved = bface_flx;
  auto eos_ = eos.ps.GetEOS();
  const int nmb = pmy_pack->nmb_thispack;
  const int nmhd = pmy_pack->pmhd->nmhd;
  const int nscal = pmy_pack->pmhd->nscalars;
  const int nvar = nmhd + nscal;
  const bool multi_d = pmy_pack->pmesh->multi_d;
  const bool three_d = pmy_pack->pmesh->three_d;
  const int nface = saved.extent_int(2);
  const int nc = saved.extent_int(3);
  const Real gam0 = pdrive->gam0[stage-1];
  const Real gam1 = pdrive->gam1[stage-1];
  const Real beta_dt = (pdrive->beta[stage-1])*(pmy_pack->pmesh->dt);
  // tolerance on the species limits, to ignore round-off
  constexpr Real ytol = 1.0e-10;

  // Flag all faces first: a cell on a MeshBlock edge has several of them.
  DvceArray4D<bool> unsafe("unsafe_flx", nmb, nface, nc, nc);
  par_for("flag_unsafe_flx", DevExeSpace(), 0, nmb-1, 0, nface-1, 0, nc-1, 0, nc-1,
  KOKKOS_LAMBDA(int m, int f, int b, int a) {
    const BoundaryFace bf(indcs, f, b, a);
    if (!bf.valid) {return;}
    bool corrected = false;
    for (int n = 0; n < nvar; ++n) {
      corrected = corrected || (bf.Flux(flx1, flx2, flx3, m, n) != saved(m,n,f,b,a));
    }
    if (!corrected) {return;}

    // Predict the update of the adjacent cell
    const int k = bf.kc, j = bf.jc, i = bf.ic;
    Real ut[NCONS];
    for (int n = 0; n < nvar; ++n) {
      Real divf = (flx1(m,n,k,j,i+1) - flx1(m,n,k,j,i))/size.d_view(m).dx1;
      if (multi_d) {
        divf += (flx2(m,n,k,j+1,i) - flx2(m,n,k,j,i))/size.d_view(m).dx2;
      }
      if (three_d) {
        divf += (flx3(m,n,k+1,j,i) - flx3(m,n,k,j,i))/size.d_view(m).dx3;
      }
      ut[n] = gam0*u0(m,n,k,j,i) + gam1*u1(m,n,k,j,i) - beta_dt*divf;
    }

    const Real &D = ut[IDN];
    const Real &tau = ut[IEN];
    bool bad = !(D > 0.0) || !(tau > 0.0);
    for (int n = 0; n < nscal; ++n) {
      bad = bad || (ut[nmhd+n] < (eos_.GetMinimumSpeciesFraction(n) - ytol)*D) ||
                   (ut[nmhd+n] > (eos_.GetMaximumSpeciesFraction(n) + ytol)*D);
    }
    if (!bad) {
      const Real gxx = adm.g_dd(m,0,0,k,j,i), gxy = adm.g_dd(m,0,1,k,j,i);
      const Real gxz = adm.g_dd(m,0,2,k,j,i), gyy = adm.g_dd(m,1,1,k,j,i);
      const Real gyz = adm.g_dd(m,1,2,k,j,i), gzz = adm.g_dd(m,2,2,k,j,i);
      const Real detg = adm::SpatialDet(gxx, gxy, gxz, gyy, gyz, gzz);
      Real uxx, uxy, uxz, uyy, uyz, uzz;
      adm::SpatialInv(1.0/detg, gxx, gxy, gxz, gyy, gyz, gzz,
                      &uxx, &uxy, &uxz, &uyy, &uyz, &uzz);
      const Real &Sx = ut[IM1], &Sy = ut[IM2], &Sz = ut[IM3];
      const Real Ssq = uxx*Sx*Sx + uyy*Sy*Sy + uzz*Sz*Sz
                     + 2.0*(uxy*Sx*Sy + uxz*Sx*Sz + uyz*Sy*Sz);
      // limit for zero pressure and internal energy
      bad = (Ssq >= tau*(tau + 2.0*D));
    }
    unsafe(m,f,b,a) = bad;
  });

  par_for("restore_flx", DevExeSpace(), 0, nmb-1, 0, nvar-1, 0, nface-1, 0, nc-1,
          0, nc-1, KOKKOS_LAMBDA(int m, int n, int f, int b, int a) {
    if (unsafe(m,f,b,a)) {
      const BoundaryFace bf(indcs, f, b, a);
      bf.Flux(flx1, flx2, flx3, m, n) = saved(m,n,f,b,a);
    }
  });
}

//----------------------------------------------------------------------------------------
//! \fn void DynGRMHDPS::ConToPrimBC(int is, int ie, int js, int je, int ks, int ke)
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::ConToPrimBC(int is, int ie, int js, int je,
                                                int ks, int ke) {
  if (fixed_evolution) {
    return;
  }
  eos.ConsToPrim(pmy_pack->pmhd->u0, pmy_pack->pmhd->b0, pmy_pack->pmhd->bcc0,
                 pmy_pack->pmhd->w0, temperature, is, ie, js, je, ks, ke, false);
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ADMMatterSource_(Driver *pdrive, int stage) {
//  \brief
template<class EOSPolicy, class ErrorPolicy>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTerms(const DvceArray5D<Real> &prim,
    const DvceArray5D<Real> &bcc,
    const Real dt, DvceArray5D<Real> &rhs, int nghost) {
  switch (nghost) {
    case 2: AddCoordTermsEOS<2>(prim, bcc, dt, rhs);
            break;
    case 3: AddCoordTermsEOS<3>(prim, bcc, dt, rhs);
            break;
    case 4: AddCoordTermsEOS<4>(prim, bcc, dt, rhs);
            break;
  }
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::ApplyPhysicalBCs(Driver *pdrive, int stage)
//  \brief
TaskStatus DynGRMHD::ApplyPhysicalBCs(Driver *pdrive, int stage) {
  // do not apply BCs if domain is strictly periodic
  if (pmy_pack->pmesh->strictly_periodic) return TaskStatus::complete;

  // We need the first physical point on all the boundaries in order to calculate
  // the boundaries. So, we need to perform a ConToPrim at these points.
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto pm = pmy_pack->pmesh;
  auto pmhd = pmy_pack->pmhd;
  int &ng = indcs.ng;
  int n1 = indcs.nx1 + 2*ng;
  int n2 = (indcs.nx2 > 1)? (indcs.nx2 + 2*ng) : 1;
  int n3 = (indcs.nx3 > 1)? (indcs.nx3 + 2*ng) : 1;
  int &is = indcs.is;  int &ie  = indcs.ie;
  int &js = indcs.js;  int &je  = indcs.je;
  int &ks = indcs.ks;  int &ke  = indcs.ke;
  // X1-boundary
  ConToPrimBC(is-ng, is+ng, 0, (n2-1), 0, (n3-1));
  ConToPrimBC(ie-ng, ie+ng, 0, (n2-1), 0, (n3-1));
  // X2-boundary
  if (pm->multi_d) {
    ConToPrimBC(0, (n1-1), js-ng, js+ng, 0, (n3-1));
    ConToPrimBC(0, (n1-1), je-ng, je+ng, 0, (n3-1));
  }
  // X3-boundary
  if (pm->three_d) {
    ConToPrimBC(0, (n1-1), 0, (n2-1), ks-ng, ks+ng);
    ConToPrimBC(0, (n1-1), 0, (n2-1), ke-ng, ke+ng);
  }

  // Physical boundaries
  pmhd->pbval_u->HydroBCs((pmy_pack), (pmhd->pbval_u->u_in), pmhd->w0);
  pmhd->pbval_b->BFieldBCs((pmy_pack), (pmhd->pbval_b->b_in), pmhd->b0);

  // User BCs
  if (pmy_pack->pmesh->pgen->user_bcs) {
    (pmy_pack->pmesh->pgen->user_bcs_func)(pmy_pack->pmesh);
  }

  // We now need to do a PrimToCon on all these boundary points.
  // X1-boundary
  PrimToConInit(is-ng, is, 0, (n2-1), 0, (n3-1));
  PrimToConInit(ie, ie+ng, 0, (n2-1), 0, (n3-1));
  // X2-boundary
  if (pm->multi_d) {
    PrimToConInit(0, (n1-1), js-ng, js, 0, (n3-1));
    PrimToConInit(0, (n1-1), je, je+ng, 0, (n3-1));
  }
  // X3-boundary
  if (pm->three_d) {
    PrimToConInit(0, (n1-1), 0, (n2-1), ks-ng, ks);
    PrimToConInit(0, (n1-1), 0, (n2-1), ke, ke+ng);
  }

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn  TaskStatus DynGRMHD::SetTmunu(Driver *pdrive, int stage)
//! \brief Add the perfect fluid contribution to the stress-energy tensor. This is assumed
//!  to be the first contribution, so it sets the values rather than adding.
TaskStatus DynGRMHD::SetTmunu(Driver *pdrive, int stage) {
  if (fixed_evolution) {
    return TaskStatus::complete;
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  //auto &size  = pmy_pack->pmb->mb_size;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;

  int nmb = pmy_pack->nmb_thispack;

  auto &adm = pmy_pack->padm->adm;
  auto &tmunu = pmy_pack->ptmunu->tmunu;
  //auto &nhyd = pmy_pack->pmhd->nmhd;
  //int &nscal = pmy_pack->pmhd->nscalars;
  auto &prim = pmy_pack->pmhd->w0;
  // TODO(JMF): double-check that this needs to be u1, not u0!
  auto &cons = pmy_pack->pmhd->u0;
  auto &bcc = pmy_pack->pmhd->bcc0;

  par_for("dyngr_tmunu_loop",DevExeSpace(),0,nmb-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // Calculate the determinant/volume form
    Real detg = adm::SpatialDet(adm.g_dd(m,0,0,k,j,i),adm.g_dd(m,0,1,k,j,i),
                                adm.g_dd(m,0,2,k,j,i),adm.g_dd(m,1,1,k,j,i),
                                adm.g_dd(m,1,2,k,j,i),adm.g_dd(m,2,2,k,j,i));
    Real ivol = 1.0/sqrt(detg);

    // Calculate the lower velocity components
    Real v_d[3] = {0.0};
    Real iW = 0.;
    Real B_d[3] = {0.0};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        v_d[a] += prim(m, IVX + b, k, j, i)*adm.g_dd(m, a, b, k, j, i);
        iW += prim(m, IVX + a, k, j, i)*prim(m, IVX + b, k, j, i) *
                adm.g_dd(m, a, b, k, j, i);
        B_d[a] += bcc(m, b, k, j, i)*adm.g_dd(m, a, b, k, j, i)*ivol;
      }
    }
    iW = 1.0/sqrt(1. + iW);
    Real Bv = 0.;
    Real Bsq = 0.;
    for (int a = 0; a < 3; ++a) {
      Bv += bcc(m, a, k, j, i) * v_d[a]*ivol;
      Bsq += bcc(m, a, k, j, i) * B_d[a]*ivol;
    }
    Real bsq = (Bsq + Bv*Bv)*(iW*iW);

    tmunu.E(m, k, j, i) = (cons(m, IEN, k, j, i) + cons(m, IDN, k, j, i))*ivol;
    for (int a = 0; a < 3; ++a) {
      tmunu.S_d(m, a, k, j, i) = cons(m, IM1 + a, k, j, i)*ivol;
      for (int b = a; b < 3; ++b) {
        tmunu.S_dd(m, a, b, k, j, i) =
              cons(m, IM1 + a, k, j, i)*ivol*v_d[b]*iW
              - (B_d[a] + Bv*v_d[a])*SQR(iW)*B_d[b]
              + (prim(m, IPR, k, j, i) + 0.5*bsq)*adm.g_dd(m, a, b, k, j, i);
      }
    }
  });
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------

TaskStatus DynGRMHD::EFLInitRecv(Driver *pdrive, int stage) {
  if (fixed_evolution || stage != 1) {
    return TaskStatus::complete;
  }
  return pbval_efl->InitRecv(1);
}

TaskStatus DynGRMHD::EFLClear(Driver *pdrive, int stage) {
  if (fixed_evolution) {
    return TaskStatus::complete;
  }
  if (stage == 1) {
    TaskStatus tstat = pbval_efl->ClearSend();
    if (tstat != TaskStatus::complete) return tstat;
    tstat = pbval_efl->ClearRecv();
    if (tstat != TaskStatus::complete) return tstat;
  }
  if (efl_params.diag && stage == pdrive->nexp_stages &&
      (pmy_pack->pmesh->ncycle % pdrive->ndiag) == 0) {
    efl_data.ReportCounters(pmy_pack->pmesh->ncycle);
  }
  return TaskStatus::complete;
}

//! \fn void DynGRMHD::SetADMVariables
//! \brief

TaskStatus DynGRMHD::SetADMVariables(Driver *pdrive, int stage) {
  pmy_pack->padm->SetADMVariables(pmy_pack);
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void Z4c::UpdateExcisionMasks
//! \brief

TaskStatus DynGRMHD::UpdateExcisionMasks(Driver *pdrive, int stage) {
  if (pmy_pack->pcoord->coord_data.bh_excise && stage == pdrive->nexp_stages) {
    pmy_pack->pcoord->UpdateExcisionMasks();
  }
  return TaskStatus::complete;
}

template<class EOSPolicy, class ErrorPolicy> template<int NGHOST>
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS(const DvceArray5D<Real> &prim,
    const DvceArray5D<Real> &bcc,
    const Real dt, DvceArray5D<Real> &rhs) {
  if (fixed_evolution) {
    return;
  }
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto &size  = pmy_pack->pmb->mb_size;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;

  int nmb = pmy_pack->nmb_thispack;

  auto &adm = pmy_pack->padm->adm;
  auto &eos_ = eos.ps.GetEOS();
  auto &temperature_ = temperature;
  //auto &tmunu = pmy_pack->ptmunu->tmunu;

  // fetch flag for smooth excision and
  // excision mask, and target values
  bool smoothing = pmy_pack->pcoord->coord_data.smooth_excision;
  auto &floor = pmy_pack->pcoord->excision_floor;
  Real &dexcise = pmy_pack->pcoord->coord_data.dexcise;
  // Real &pexcise = pmy_pack->pcoord->coord_data.pexcise;
  Real &texcise = pmy_pack->pcoord->coord_data.texcise;
  Real &tdamp = pmy_pack->pcoord->coord_data.tdamp;

  int &nhyd  = pmy_pack->pmhd->nmhd;
  int &nscal = pmy_pack->pmhd->nscalars;

  const Real mb = eos.ps.GetEOS().GetBaryonMass();
  const int imap[3][3] = {
    {S11, S12, S13},
    {S12, S22, S23},
    {S13, S23, S33}
  };

  // Check the number of dimensions to determine which derivatives we need.
  int ndim;
  if (pmy_pack->pmesh->one_d) {
    ndim = 1;
  } else if (pmy_pack->pmesh->two_d) {
    ndim = 2;
  } else {
    ndim = 3;
  }

  par_for("coord_src", DevExeSpace(), 0, nmb-1, ks, ke, js, je, is, ie,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // Extract the metric and coordinate quantities.
    Real g3d[NSPMETRIC] = {adm.g_dd(m,0,0,k,j,i), adm.g_dd(m,0,1,k,j,i),
                           adm.g_dd(m,0,2,k,j,i), adm.g_dd(m,1,1,k,j,i),
                           adm.g_dd(m,1,2,k,j,i), adm.g_dd(m,2,2,k,j,i)};
    const Real& alpha = adm.alpha(m, k, j, i);
    Real detg = adm::SpatialDet(g3d[S11], g3d[S12], g3d[S13],
                                g3d[S22], g3d[S23], g3d[S33]);
    Real vol = sqrt(detg);
    Real g3u[NSPMETRIC] = {0.};
    adm::SpatialInv(1.0/detg, g3d[S11], g3d[S12], g3d[S13], g3d[S22], g3d[S23], g3d[S33],
                    &g3u[S11], &g3u[S12], &g3u[S13], &g3u[S22], &g3u[S23], &g3u[S33]);

    // Calculate the metric derivatives
    Real idx[] = {1./size.d_view(m).dx1, 1./size.d_view(m).dx2, 1./size.d_view(m).dx3};
    Real dalpha_d[3] = {0.};
    for (int a = 0; a < ndim; a++) {
      dalpha_d[a] = Dx<NGHOST>(a, idx, adm.alpha, m, k, j, i);
    }
    Real dbeta_du[3][3] = {};
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < ndim; b++) {
        dbeta_du[b][a] = Dx<NGHOST>(b, idx, adm.beta_u, m, a, k, j, i);
      }
    }
    Real dg_ddd[3][3][3] = {};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        for (int c = 0; c < ndim; ++c) {
          dg_ddd[c][a][b] = Dx<NGHOST>(c, idx, adm.g_dd, m, a, b, k, j, i);
        }
      }
    }

    // Fluid quantities
    Real prim_pt[NPRIM] = {0.0};
    prim_pt[PRH] = prim(m, IDN, k, j, i)/mb;
    prim_pt[PVX] = prim(m, IVX, k, j, i);
    prim_pt[PVY] = prim(m, IVY, k, j, i);
    prim_pt[PVZ] = prim(m, IVZ, k, j, i);
    for (int s = 0; s < nscal; s++) {
      prim_pt[PYF + s] = prim(m, nhyd + s, k, j, i);
    }
    prim_pt[PPR] = prim(m, IPR, k, j, i);
    // Full C2P publishes this temperature with the cell-centered primitive
    // state.
    prim_pt[PTM] = temperature_(m, 0, k, j, i);

    // Get the conserved variables. Note that we don't use PrimitiveSolver here --
    // that's because we would need to recalculate quantities used in E and S_d in order
    // to get S_dd.
    Real H =
      prim(m, IDN, k, j, i)*eos_.GetEnthalpy(prim_pt[PRH], prim_pt[PTM], &prim_pt[PYF]);
    Real usq = Primitive::SquareVector(&prim_pt[PVX], g3d);
    Real const Wsq = 1.0 + usq;
    Real const W = sqrt(Wsq);
    Real B_u[NMAG] = {bcc(m, IBX, k, j, i)/vol,
                      bcc(m, IBY, k, j, i)/vol,
                      bcc(m, IBZ, k, j, i)/vol};
    Real Bv = 0.0;
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        Bv += adm.g_dd(m,a,b,k,j,i)*prim_pt[PVX + a]*B_u[b];
      }
    }
    Real Bsq = Primitive::SquareVector(B_u, g3d);
    Bv = Bv/W;
    Real bsq = Bv*Bv + Bsq/Wsq;

    Real E = (H*Wsq + Bsq) - prim_pt[PPR] - 0.5*bsq;
    //Real E = tmunu.E(m,k,j,i);

    Real S_d[3] = {0.0};
    for (int a = 0; a < 3; a++) {
      //S_d[a] = tmunu.S_d(m,a,k,j,i);
      for (int b = 0; b < 3; b++) {
        S_d[a] += ((H*Wsq + Bsq)*prim_pt[PVX + b]/W - Bv*B_u[b])*g3d[imap[a][b]];
      }
    }

    Real S_uu[3][3];
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b <= a; b++) {
        S_uu[a][b] = (H + Bsq/Wsq)*prim_pt[PVX + a]*prim_pt[PVX + b]
                      - B_u[a]*B_u[b]/Wsq
                      - Bv*(B_u[a]*prim_pt[PVX + b] + B_u[b]*prim_pt[PVX + a])/W
                      + (prim_pt[PPR] + 0.5*bsq)*g3u[imap[a][b]];
        /*S_uu[a][b] = 0.0;
        for (int c = 0; c < 3; c++) {
          for (int d = 0; d < 3; d++) {
            S_uu[a][b] += tmunu.S_dd(m,c,d,k,j,i)*g3u[imap[a][c]]*g3u[imap[b][d]];
          }
        }*/
        S_uu[b][a] = S_uu[a][b];
      }
    }

    // Assemble energy RHS
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        rhs(m, IEN, k, j, i) += dt*vol*(alpha*adm.vK_dd(m, a, b, k, j, i)*S_uu[a][b] -
            g3u[imap[a][b]] * S_d[a]*dalpha_d[b]);
      }
    }

    // Assemble momentum RHS
    for (int a = 0; a < 3; a++) {
      for (int b = 0; b < 3; b++) {
        for (int c = 0; c < 3; c++) {
          rhs(m,IM1+a, k, j, i) += 0.5*dt*alpha*vol*S_uu[b][c]*dg_ddd[a][b][c];
        }
        rhs(m, IM1+a, k, j, i) += dt*vol*S_d[b]*dbeta_du[a][b];
      }
      rhs(m, IM1+a, k, j, i) -= dt*vol*E*dalpha_d[a];
    }

    // Assemble damping source terms. Only where the excision mask is set: tau_ex
    // evaluates the EOS at (dexcise, texcise) with this cell's composition, and a
    // non-finite result would otherwise poison IEN everywhere via 0*NaN.
    if (smoothing && floor(m,k,j,i)) {
      // D = rho*W and tau = E-D are needed for the smooth damping terms
      // inside excised regions, if existing.
      Real D = prim(m, IDN, k, j, i) * W;
      Real tau = E - D;

      // Compute the excised value for the energy.
      // Real tau_ex = (dexcise*eos_.GetEnthalpy(dexcise/mb, texcise, &prim_pt[PYF]))
      //               + Bsq - pexcise - 0.5*bsq - dexcise;
      Real tau_ex = eos_.GetEnergy(dexcise/mb, texcise, &prim_pt[PYF])
                                    + 0.5*Bsq - dexcise;

      rhs(m, IDN, k, j, i) -= (dt*vol*floor(m,k,j,i)*(D-dexcise))/tdamp;
      rhs(m, IM1, k, j, i) -= (dt*floor(m,k,j,i)*vol*S_d[0])/tdamp;
      rhs(m, IM2, k, j, i) -= (dt*floor(m,k,j,i)*vol*S_d[1])/tdamp;
      rhs(m, IM3, k, j, i) -= (dt*floor(m,k,j,i)*vol*S_d[2])/tdamp;
      rhs(m, IEN, k, j, i) -= dt*vol*floor(m,k,j,i)*(tau - tau_ex)/tdamp;
      for (int s = 0; s < nscal; s++) {
        rhs(m, IYF+s, k, j, i) -= (dt*vol*floor(m,k,j,i)*(D-dexcise)*prim_pt[PYF+s])
                                      /tdamp;
      }
    }
  });
}

// Instantiated templates
template class DynGRMHDPS<Primitive::IdealGas, Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::PiecewisePolytrope, Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NormalLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSCompOSE<Primitive::NQTLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSHybrid<Primitive::NormalLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSHybrid<Primitive::NQTLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSTransition<Primitive::NormalLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSTransition<Primitive::NQTLogs>,
                          Primitive::ResetFloor>;
template class DynGRMHDPS<Primitive::EOSTransition<Primitive::NormalLogs>,
                          Primitive::ResetFloorTransition>;
template class DynGRMHDPS<Primitive::EOSTransition<Primitive::NQTLogs>,
                          Primitive::ResetFloorTransition>;

// Macro for defining CoordTerms templates
#define INSTANTIATE_COORD_TERMS(EOSPolicy, ErrorPolicy) \
template \
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS<2>( \
      const DvceArray5D<Real> &prim, \
      const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs); \
template \
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS<3>( \
      const DvceArray5D<Real> &prim, \
      const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs); \
template \
void DynGRMHDPS<EOSPolicy, ErrorPolicy>::AddCoordTermsEOS<4>( \
      const DvceArray5D<Real> &prim, \
      const DvceArray5D<Real> &bcc, const Real dt, DvceArray5D<Real> &rhs);

INSTANTIATE_COORD_TERMS(Primitive::IdealGas, Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::PiecewisePolytrope, Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSCompOSE<Primitive::NormalLogs>,
                        Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSCompOSE<Primitive::NQTLogs>, Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSTransition<Primitive::NormalLogs>,
                        Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSTransition<Primitive::NQTLogs>,
                        Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSTransition<Primitive::NormalLogs>,
                        Primitive::ResetFloorTransition);
INSTANTIATE_COORD_TERMS(Primitive::EOSTransition<Primitive::NQTLogs>,
                        Primitive::ResetFloorTransition);
INSTANTIATE_COORD_TERMS(Primitive::EOSHybrid<Primitive::NormalLogs>,
                        Primitive::ResetFloor);
INSTANTIATE_COORD_TERMS(Primitive::EOSHybrid<Primitive::NQTLogs>, Primitive::ResetFloor);

#undef INSTANTIATE_COORD_TERMS

} // namespace dyngr
