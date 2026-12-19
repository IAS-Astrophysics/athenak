//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_m1_output.cpp
//! \brief Declarative catalog of grey M1 neutrino radiation output variables. See
//! outputs.hpp for the table format.
//!
//! Every field is per species and labeled "<name>:<species>" (e.g. "E:0", "eta_0:2"), so
//! the lists are built from the run's number of species. Evolved moments are stored as
//! u0(CombinedIdx(species, var, nvars)); N is only evolved with more than one variable
//! per species beyond E, F_i, and its entries emit no fields otherwise.
//!
//! The grouped outputs rad_m1_moments (E, N, Fx, Fy, Fz) and rad_m1_opacities (eta_0,
//! abs_0, eta_1, abs_1, scat_1) write several M1 fields into ONE file, to cut the number
//! of files per output event (file count, not volume, dominates output cost on a
//! contended parallel filesystem). The per-variable labels inside the file are unchanged,
//! so a reader that selects by label keeps working; only the filename differs.
//!
//! When M1 is not active the array pointers are nullptr and the lists are empty; the
//! table is then used only to recognize M1 names and report that the module is missing.

#include <string>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "radiation_m1/radiation_m1.hpp"
#include "radiation_m1/radiation_m1_helpers.hpp"
#include "outputs/outputs.hpp"

namespace {
bool HasAdm(MeshBlockPack* p) { return p->padm != nullptr; }
} // namespace

std::vector<VarSpec> RadM1OutputVars(MeshBlockPack* p) {
  auto* m1 = p->pradm1;
  const int nspec = (m1 != nullptr) ? m1->nspecies : 0;
  const int nvars = (m1 != nullptr) ? m1->nvars : 0;
  auto* u0     = (m1 != nullptr) ? &(m1->u0)     : nullptr;
  auto* chi    = (m1 != nullptr) ? &(m1->chi)    : nullptr;
  auto* eta_0  = (m1 != nullptr) ? &(m1->eta_0)  : nullptr;
  auto* abs_0  = (m1 != nullptr) ? &(m1->abs_0)  : nullptr;
  auto* eta_1  = (m1 != nullptr) ? &(m1->eta_1)  : nullptr;
  auto* abs_1  = (m1 != nullptr) ? &(m1->abs_1)  : nullptr;
  auto* scat_1 = (m1 != nullptr) ? &(m1->scat_1) : nullptr;
  auto sp = [](const char* name, int nu) {
    return std::string(name) + std::to_string(nu);
  };

  // --- evolved lab-frame moments (u0) ---
  std::vector<FieldSpec> E, N, F;
  for (int nu = 0; nu < nspec; ++nu) {
    E.push_back({sp("E:", nu), radiationm1::CombinedIdx(nu, 0, nvars)});
    if (nvars > M1_N_IDX) {
      N.push_back({sp("N:", nu), radiationm1::CombinedIdx(nu, M1_N_IDX, nvars)});
    }
    F.push_back({sp("Fx:", nu), radiationm1::CombinedIdx(nu, 1, nvars)});
    F.push_back({sp("Fy:", nu), radiationm1::CombinedIdx(nu, 2, nvars)});
    F.push_back({sp("Fz:", nu), radiationm1::CombinedIdx(nu, 3, nvars)});
  }
  std::vector<FieldSpec> moments = E;
  moments.insert(moments.end(), N.begin(), N.end());
  moments.insert(moments.end(), F.begin(), F.end());

  // one field per species in slot nu, labeled <prefix><nu>
  auto per_species = [&](const char* prefix) {
    std::vector<FieldSpec> f;
    for (int nu = 0; nu < nspec; ++nu) { f.push_back({sp(prefix, nu), nu}); }
    return f;
  };
  // ncomp components per species in slots ncomp*nu + c, labeled <comp[c]><nu>
  auto per_species_comp = [&](std::vector<const char*> comp) {
    std::vector<FieldSpec> f;
    const int nc = static_cast<int>(comp.size());
    for (int nu = 0; nu < nspec; ++nu) {
      for (int c = 0; c < nc; ++c) { f.push_back({sp(comp[c], nu), nc*nu + c}); }
    }
    return f;
  };
  // rad_m1_fluid_frame: J (slots 0..nspec-1), n (nspec..), chi (2 nspec..)
  std::vector<FieldSpec> fluid_frame;
  for (int nu = 0; nu < nspec; ++nu) { fluid_frame.push_back({sp("J:", nu), nu}); }
  for (int nu = 0; nu < nspec; ++nu) {
    fluid_frame.push_back({sp("n:", nu), nspec + nu});
  }
  for (int nu = 0; nu < nspec; ++nu) {
    fluid_frame.push_back({sp("chi:", nu), 2*nspec + nu});
  }

  const VarRequirement adm = { HasAdm, "ADM", "an <adm> or <z4c> block" };
  return {
    { "rad_m1_E", { { u0, E } } },
    { "rad_m1_N", { { u0, N } } },
    { "rad_m1_F", { { u0, F } } },
    { "rad_m1_moments", { { u0, moments } } },

    // --- closure and opacities ---
    { "rad_m1_chi",    { { chi,    per_species("chi:") } } },
    { "rad_m1_eta_0",  { { eta_0,  per_species("eta_0:") } } },
    { "rad_m1_abs_0",  { { abs_0,  per_species("abs_0:") } } },
    { "rad_m1_eta_1",  { { eta_1,  per_species("eta_1:") } } },
    { "rad_m1_abs_1",  { { abs_1,  per_species("abs_1:") } } },
    { "rad_m1_scat_1", { { scat_1, per_species("scat_1:") } } },
    { "rad_m1_opacities", {
        { eta_0,  per_species("eta_0:") },
        { abs_0,  per_species("abs_0:") },
        { eta_1,  per_species("eta_1:") },
        { abs_1,  per_species("abs_1:") },
        { scat_1, per_species("scat_1:") },
    } },

    // --- fluid-frame derived quantities (closure recomputed, ghost zones included).
    // J and H in EOS energy density units (MeV/fm^3 for a nuclear EOS), n and |F| in
    // EOS number density units (fm^-3), <e> = J/n in EOS energy units (MeV) ---
    // J = u_a u_b T^{ab}
    { "rad_m1_J", { { nullptr, per_species("J:"), ComputeRadM1J } }, adm },
    // H^i = -proj^i_a u_b T^{ab}
    { "rad_m1_H", { { nullptr, per_species_comp({"Hx:", "Hy:", "Hz:"}),
                      ComputeRadM1H } }, adm },
    // n = N/Gamma
    { "rad_m1_n", { { nullptr, per_species("n:"), ComputeRadM1n } }, adm },
    // number-current direction fnu^a = u^a + H^a/J
    { "rad_m1_fnu", { { nullptr,
                        per_species_comp({"fnu_t:", "fnu_x:", "fnu_y:", "fnu_z:"}),
                        ComputeRadM1Fnu } }, adm },
    // average energy <e> = J/n
    { "rad_m1_e", { { nullptr, per_species("e:"), ComputeRadM1e } }, adm },
    // absolute number flux |F| = n sqrt(H^i H_i)/J/sqrt(gamma)
    { "rad_m1_absF", { { nullptr, per_species("|F|:"), ComputeRadM1AbsF } }, adm },
    // undensitized J, n and chi per species, exactly as passed to the opacity
    // calculation (radiation_m1_calc_opacities_nurates.cpp)
    { "rad_m1_fluid_frame", { { nullptr, fluid_frame, ComputeRadM1FluidFrameGroup } },
      adm },
  };
}
