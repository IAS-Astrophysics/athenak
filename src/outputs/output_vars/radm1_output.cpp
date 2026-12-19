//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file radm1_output.cpp
//! \brief Declarative catalog of Radiation M1 output variables.
//!
//! Each entry maps an input-file "variable=" choice to the components it emits. Every
//! field is per neutrino species, labeled "<name>:<species>" (e.g. "E:0", "Fx:1"), so
//! the tables are built from the number of species of the constructed M1 object.
//!   - rad_m1_E/N/F, rad_m1_chi, rad_m1_{eta,abs}_{0,1}, rad_m1_scat_1: stored arrays.
//!     N is only evolved (and output) when nvars > M1_N_IDX.
//!   - rad_m1_moments   -> E, N, Fx, Fy, Fz                    (all species)
//!   - rad_m1_opacities -> eta_0, abs_0, eta_1, abs_1, scat_1  (all species)
//!     These grouped outputs write several M1 fields into ONE file, to cut the number
//!     of files per output event (file count, not volume, dominates output cost on a
//!     contended parallel filesystem). The per-variable labels are the same as for the
//!     single-field outputs, so readers selecting by label keep working.
//!   - rad_m1_J/H/n/fnu/e/absF, rad_m1_fluid_frame: fluid-frame quantities computed into
//!     derived_var (see ComputeRadM1FluidFrameMode in derived_variables.cpp).
//!
//! When Radiation M1 is not active the tables carry no fields; they are then used only
//! to recognize M1 names and report that the module is missing.

#include <string>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "radiation_m1/radiation_m1.hpp"
#include "radiation_m1/radiation_m1_helpers.hpp"
#include "radiation_m1/radiation_m1_macro.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> RadM1OutputVars(MeshBlockPack* p) {
  auto* m1 = p->pradm1;
  const int ns = (m1 != nullptr) ? m1->nspecies : 0;
  const int nvars = (m1 != nullptr) ? m1->nvars : 0;
  auto* u0     = (m1 != nullptr) ? &(m1->u0)     : nullptr;
  auto* chi    = (m1 != nullptr) ? &(m1->chi)    : nullptr;
  auto* eta_0  = (m1 != nullptr) ? &(m1->eta_0)  : nullptr;
  auto* abs_0  = (m1 != nullptr) ? &(m1->abs_0)  : nullptr;
  auto* eta_1  = (m1 != nullptr) ? &(m1->eta_1)  : nullptr;
  auto* abs_1  = (m1 != nullptr) ? &(m1->abs_1)  : nullptr;
  auto* scat_1 = (m1 != nullptr) ? &(m1->scat_1) : nullptr;

  auto sp = [](const std::string& name, int nu) {
    return name + ":" + std::to_string(nu);
  };

  // components of u0, one per species
  auto moment = [&](const std::string& name, int comp) {
    std::vector<FieldSpec> f;
    for (int nu = 0; nu < ns; ++nu) {
      f.push_back({sp(name, nu), radiationm1::CombinedIdx(nu, comp, nvars)});
    }
    return GroupSpec{u0, f};
  };
  // N is only evolved when there is a number-density variable
  auto number = [&]() {
    return (nvars > M1_N_IDX) ? moment("N", M1_N_IDX)
                            : GroupSpec{u0, std::vector<FieldSpec>()};
  };
  auto flux = [&]() {
    std::vector<FieldSpec> f;
    for (int nu = 0; nu < ns; ++nu) {
      f.push_back({sp("Fx", nu), radiationm1::CombinedIdx(nu, 1, nvars)});
      f.push_back({sp("Fy", nu), radiationm1::CombinedIdx(nu, 2, nvars)});
      f.push_back({sp("Fz", nu), radiationm1::CombinedIdx(nu, 3, nvars)});
    }
    return GroupSpec{u0, f};
  };
  // per-species stored array (component index = species)
  auto per_species = [&](DvceArray5D<Real>* arr, const std::string& name) {
    std::vector<FieldSpec> f;
    for (int nu = 0; nu < ns; ++nu) f.push_back({sp(name, nu), nu});
    return GroupSpec{arr, f};
  };
  // derived group: for each listed name, one slot per species, name-major
  auto derived = [&](std::vector<std::string> names, DerivedFn fn) {
    std::vector<FieldSpec> f;
    for (int nu = 0; nu < ns; ++nu) {
      for (std::size_t c = 0; c < names.size(); ++c) {
        f.push_back({sp(names[c], nu), static_cast<int>(names.size())*nu
                                       + static_cast<int>(c)});
      }
    }
    return GroupSpec{nullptr, f, fn};
  };
  // fluid frame: all species of J, then of n, then of chi
  auto fluid_frame = [&]() {
    std::vector<FieldSpec> f;
    const char* names[3] = {"J", "n", "chi"};
    for (int c = 0; c < 3; ++c) {
      for (int nu = 0; nu < ns; ++nu) f.push_back({sp(names[c], nu), c*ns + nu});
    }
    return GroupSpec{nullptr, f, ComputeRadM1FluidFrame};
  };

  return {
    // --- evolved lab-frame moments ---
    { "rad_m1_E", { moment("E", 0) } },
    { "rad_m1_N", { number() } },
    { "rad_m1_F", { flux() } },
    { "rad_m1_moments", { moment("E", 0), number(), flux() } },

    // --- closure and opacities ---
    { "rad_m1_chi",    { per_species(chi, "chi") } },
    { "rad_m1_eta_0",  { per_species(eta_0, "eta_0") } },
    { "rad_m1_abs_0",  { per_species(abs_0, "abs_0") } },
    { "rad_m1_eta_1",  { per_species(eta_1, "eta_1") } },
    { "rad_m1_abs_1",  { per_species(abs_1, "abs_1") } },
    { "rad_m1_scat_1", { per_species(scat_1, "scat_1") } },
    { "rad_m1_opacities", {
        per_species(eta_0, "eta_0"), per_species(abs_0, "abs_0"),
        per_species(eta_1, "eta_1"), per_species(abs_1, "abs_1"),
        per_species(scat_1, "scat_1"),
    } },

    // --- fluid-frame derived quantities ---
    // J [EOS energy density, MeV/fm^3 for a nuclear EOS]
    { "rad_m1_J",    { derived({"J"}, ComputeRadM1J) } },
    // H^i [EOS energy density]
    { "rad_m1_H",    { derived({"Hx", "Hy", "Hz"}, ComputeRadM1H) } },
    // n = N/Gamma [EOS number density, fm^-3]
    { "rad_m1_n",    { derived({"n"}, ComputeRadM1n) } },
    // number-current direction fnu^a = u^a + H^a/J
    { "rad_m1_fnu",  { derived({"fnu_t", "fnu_x", "fnu_y", "fnu_z"}, ComputeRadM1Fnu) } },
    // average energy <e> = J/n [EOS energy, MeV]
    { "rad_m1_e",    { derived({"e"}, ComputeRadM1e) } },
    // absolute number flux |F| = n sqrt(H^i H_i)/J/sqrt(gamma) [EOS number density]
    { "rad_m1_absF", { derived({"|F|"}, ComputeRadM1AbsF) } },
    // undensitized J, n and chi, exactly as passed to the opacity calculation
    { "rad_m1_fluid_frame", { fluid_frame() } },
  };
}
