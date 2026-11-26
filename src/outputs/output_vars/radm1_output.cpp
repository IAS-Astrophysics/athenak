//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radm1_output.cpp
//! \brief Declarative catalog of grey M1 radiation output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits; see outputs.hpp for the table format. Every M1 field exists once per species,
//! so the components are listed per species with labels "<field>:<species>" (e.g.
//! "E:0", "Fx:1", "eta_0:2"). The number of species is only known at run time, which is
//! why the lists are built in loops rather than written out.
//!
//! Lab-frame evolved moments (u0, species-major: E, Fx, Fy, Fz[, N] per species):
//!   - rad_m1_E, rad_m1_F, rad_m1_N (N only when more than one species is evolved)
//!   - rad_m1_moments: E, N, F of every species in one file
//! Closure and opacities:
//!   - rad_m1_chi (Eddington factor)
//!   - rad_m1_eta_0, rad_m1_abs_0, rad_m1_eta_1, rad_m1_abs_1, rad_m1_scat_1
//!   - rad_m1_opacities: all five opacity arrays of every species in one file
//! The grouped outputs keep the labels of the individual ones, so a reader that selects
//! by label works on either; they reduce the number of files per output event.
//! Fluid-frame quantities (derived, computed from the moments and the closure; they need
//! the ADM metric):
//!   - rad_m1_J (energy density), rad_m1_H (flux Hx, Hy, Hz), rad_m1_n (number density),
//!     rad_m1_fnu (number-current direction fnu_t .. fnu_z), rad_m1_e (mean energy J/n),
//!     rad_m1_absF (|F| = n sqrt(H^i H_i)/J/sqrt(gamma))
//!   - rad_m1_fluid_frame: undensitized J, n and chi of every species, exactly the
//!     inputs of the opacity calculation
//! J and H are in EOS energy density units (MeV/fm^3 for a nuclear EOS), n in EOS number
//! density units (fm^-3), so <e> comes out in MeV.
//!
//! When M1 is not active the array pointers are nullptr and no species are listed; the
//! table is then used only to recognize M1 names and report that the module is missing.

#include <string>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "radiation_m1/radiation_m1.hpp"
#include "radiation_m1/radiation_m1_macro.hpp"
#include "outputs/outputs.hpp"

namespace {
bool HasAdm(MeshBlockPack* p) { return p->padm != nullptr; }
} // namespace

std::vector<VarSpec> RadM1OutputVars(MeshBlockPack* p) {
  auto* pm1 = p->pradm1;
  const bool on = (pm1 != nullptr);
  const int nspec = on ? pm1->nspecies : 0;
  const int nvars = on ? pm1->nvars : 0;
  const bool has_N = on && (nvars > M1_N_IDX);  // N is evolved only with >1 species

  auto* u0     = on ? &(pm1->u0)     : nullptr;   // evolved lab-frame moments
  auto* chi    = on ? &(pm1->chi)    : nullptr;   // Eddington factor
  auto* eta_0  = on ? &(pm1->eta_0)  : nullptr;   // number emissivity
  auto* abs_0  = on ? &(pm1->abs_0)  : nullptr;   // number absorptivity
  auto* eta_1  = on ? &(pm1->eta_1)  : nullptr;   // energy emissivity
  auto* abs_1  = on ? &(pm1->abs_1)  : nullptr;   // energy absorptivity
  auto* scat_1 = on ? &(pm1->scat_1) : nullptr;   // energy scattering

  // one component of u0 per species, at variable index 'var' within each species
  auto moment = [&](const std::string& label, int var) {
    std::vector<FieldSpec> f;
    for (int s = 0; s < nspec; ++s) {
      f.push_back({label + ":" + std::to_string(s), var + s*nvars});
    }
    return f;
  };
  // the three flux components of every species, interleaved per species
  auto flux = [&]() {
    std::vector<FieldSpec> f;
    for (int s = 0; s < nspec; ++s) {
      f.push_back({"Fx:" + std::to_string(s), M1_FX_IDX + s*nvars});
      f.push_back({"Fy:" + std::to_string(s), M1_FY_IDX + s*nvars});
      f.push_back({"Fz:" + std::to_string(s), M1_FZ_IDX + s*nvars});
    }
    return f;
  };
  // an array indexed by species alone
  auto per_species = [&](const std::string& label) {
    std::vector<FieldSpec> f;
    for (int s = 0; s < nspec; ++s) { f.push_back({label + ":" + std::to_string(s), s}); }
    return f;
  };
  const std::vector<FieldSpec> none;
  const VarRequirement adm{HasAdm, "ADM", "an <adm> or <z4c> block"};

  // derived groups: per-species fields in local slots, layout as written by the kernels
  // in derived_variables.cpp (one slot per species, or ncomp consecutive slots)
  auto derived = [&](const std::vector<std::string>& comps) {
    std::vector<FieldSpec> f;
    const int nc = static_cast<int>(comps.size());
    for (int s = 0; s < nspec; ++s) {
      for (int c = 0; c < nc; ++c) {
        f.push_back({comps[c] + ":" + std::to_string(s), nc*s + c});
      }
    }
    return f;
  };
  // J, n and chi of every species, grouped by quantity
  auto fluid_frame = [&]() {
    std::vector<FieldSpec> f;
    const char* q[3] = {"J", "n", "chi"};
    for (int c = 0; c < 3; ++c) {
      for (int s = 0; s < nspec; ++s) {
        f.push_back({std::string(q[c]) + ":" + std::to_string(s), c*nspec + s});
      }
    }
    return f;
  };

  return {
    // --- lab-frame evolved moments (u0) ---
    { "rad_m1_E", { { u0, moment("E", M1_E_IDX) } } },
    { "rad_m1_N", { { u0, has_N ? moment("N", M1_N_IDX) : none } } },
    { "rad_m1_F", { { u0, flux() } } },
    { "rad_m1_moments", { { u0, moment("E", M1_E_IDX) },
                          { u0, has_N ? moment("N", M1_N_IDX) : none },
                          { u0, flux() } } },

    // --- closure ---
    { "rad_m1_chi", { { chi, per_species("chi") } } },

    // --- opacities ---
    { "rad_m1_eta_0",  { { eta_0,  per_species("eta_0") } } },
    { "rad_m1_abs_0",  { { abs_0,  per_species("abs_0") } } },
    { "rad_m1_eta_1",  { { eta_1,  per_species("eta_1") } } },
    { "rad_m1_abs_1",  { { abs_1,  per_species("abs_1") } } },
    { "rad_m1_scat_1", { { scat_1, per_species("scat_1") } } },
    { "rad_m1_opacities", { { eta_0,  per_species("eta_0") },
                            { abs_0,  per_species("abs_0") },
                            { eta_1,  per_species("eta_1") },
                            { abs_1,  per_species("abs_1") },
                            { scat_1, per_species("scat_1") } } },

    // --- fluid-frame quantities (derived) ---
    { "rad_m1_J",    { { nullptr, derived({"J"}), ComputeRadM1J } }, adm },
    { "rad_m1_H",    { { nullptr, derived({"Hx", "Hy", "Hz"}), ComputeRadM1H } }, adm },
    { "rad_m1_n",    { { nullptr, derived({"n"}), ComputeRadM1n } }, adm },
    { "rad_m1_fnu",  { { nullptr, derived({"fnu_t", "fnu_x", "fnu_y", "fnu_z"}),
                         ComputeRadM1Fnu } }, adm },
    { "rad_m1_e",    { { nullptr, derived({"e"}), ComputeRadM1e } }, adm },
    { "rad_m1_absF", { { nullptr, derived({"|F|"}), ComputeRadM1AbsF } }, adm },
    { "rad_m1_fluid_frame", { { nullptr, fluid_frame(), ComputeRadM1FluidFrameGroup } },
      adm },
  };
}
