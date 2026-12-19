//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file output_vars.cpp
//! \brief Shared infrastructure for table-driven output variables: the module registry,
//! lookup, expansion of a VarSpec into outvars, and the post-steps that add dynamic or
//! conditional fields (passive scalars, dynamical-GR adjustments). Module catalogs live
//! in <module>_output.cpp in this directory; see outputs.hpp for the table format.

#include <cstdio>   // snprintf
#include <cstdlib>  // exit
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "outputs/outputs.hpp"

namespace {

//----------------------------------------------------------------------------------------
//! \fn IsIdeal
//! \brief whether the EOS owning array 'a' is ideal. Raw pointers carry no module
//! identity, so compare against the known fluid arrays.
bool IsIdeal(const DvceArray5D<Real>* a, MeshBlockPack* p) {
  if (p->phydro != nullptr && (a == &p->phydro->u0 || a == &p->phydro->w0)) {
    return p->phydro->peos->eos_data.is_ideal;
  }
  if (p->pmhd != nullptr && (a == &p->pmhd->u0 || a == &p->pmhd->w0)) {
    return p->pmhd->peos->eos_data.is_ideal;
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn AppendScalars
//! \brief passive scalars (dynamic count) added OUTSIDE the table. Conserved-type
//! outputs get r_NN from u0; primitive-type outputs get s_NN from w0. Scalars are
//! inserted directly after the last field already drawn from the same array (so for
//! mhd_u_bcc they precede bcc1..3). If there is none (e.g. hydro_u_s, rad_hydro_u_s)
//! they go before the first derived field (e.g. radiation moments), else at the end.
//! Only entries at positions >= 'start' (i.e. added for this variable) are considered.
void AppendScalars(std::vector<OutputVariableInfo>& outvars, std::size_t start,
                   const std::string& variable, MeshBlockPack* p,
                   const DvceArray5D<Real>* derived) {
  // rad_hydro_<x> / rad_mhd_<x> carry the same scalars as hydro_<x> / mhd_<x>
  const bool rad_fluid = variable.compare(0, 9, "rad_hydro") == 0 ||
                         variable.compare(0, 7, "rad_mhd") == 0;
  const std::string var = rad_fluid ? variable.substr(4) : variable;
  DvceArray5D<Real>* arr = nullptr;
  const char* prefix = nullptr;
  int nbase = 0, nscal = 0;
  if (var == "hydro_u" || var == "hydro_u_s") {
    arr = &p->phydro->u0; prefix = "r_";
    nbase = p->phydro->nhydro; nscal = p->phydro->nscalars;
  } else if (var == "hydro_w" || var == "hydro_w_s") {
    arr = &p->phydro->w0; prefix = "s_";
    nbase = p->phydro->nhydro; nscal = p->phydro->nscalars;
  } else if (var == "mhd_u" || var == "mhd_u_s" || var == "mhd_u_bcc") {
    arr = &p->pmhd->u0; prefix = "r_";
    nbase = p->pmhd->nmhd; nscal = p->pmhd->nscalars;
  } else if (var == "mhd_w" || var == "mhd_w_s" || var == "mhd_w_bcc") {
    arr = &p->pmhd->w0; prefix = "s_";
    nbase = p->pmhd->nmhd; nscal = p->pmhd->nscalars;
  } else {
    return;  // this variable carries no passive scalars
  }

  std::size_t pos = outvars.size();
  bool found = false;
  for (std::size_t i = start; i < outvars.size(); ++i) {
    if (outvars[i].data_ptr == arr) { pos = i + 1; found = true; }
  }
  if (!found) {
    for (std::size_t i = start; i < outvars.size(); ++i) {
      if (outvars[i].data_ptr == derived) { pos = i; break; }
    }
  }
  std::vector<OutputVariableInfo> scalars;
  for (int n = nbase; n < nbase + nscal; ++n) {
    char number[3];
    std::snprintf(number, sizeof(number), "%02d", (n - nbase)%100);
    scalars.emplace_back(std::string(prefix) + number, n, arr);
  }
  outvars.insert(outvars.begin() + pos, scalars.begin(), scalars.end());
}

//----------------------------------------------------------------------------------------
//! \fn ApplyDynGR
//! \brief dynamical-GR adjustments applied OUTSIDE the table: rename eint->press, and
//! append temperature for primitive-based MHD outputs. Only entries at positions
//! >= 'start' (added for this variable) are touched. 'var' is the input-file name.
void ApplyDynGR(std::vector<OutputVariableInfo>& outvars, std::size_t start,
                const std::string& var, MeshBlockPack* p) {
  if (p->pdyngr == nullptr) return;
  for (std::size_t i = start; i < outvars.size(); ++i) {
    if (outvars[i].label == "eint") outvars[i].label = "press";
  }
  if (var == "mhd_w" || var == "mhd_w_bcc" || var == "mhd_t") {
    outvars.emplace_back("temperature", 0, &(p->pdyngr->temperature));
  }
}

// --- registry: activeness tests ---
bool HydroActive(MeshBlockPack* p) { return p->phydro != nullptr; }
bool MhdActive(MeshBlockPack* p)   { return p->pmhd   != nullptr; }
bool RadActive(MeshBlockPack* p)   { return p->prad   != nullptr; }
bool AdmActive(MeshBlockPack* p)   { return p->padm   != nullptr; }
bool Z4cActive(MeshBlockPack* p)   { return p->pz4c   != nullptr; }
bool TmunuActive(MeshBlockPack* p) { return p->ptmunu != nullptr; }
bool GravActive(MeshBlockPack* p)  { return p->pgrav  != nullptr; }
bool TurbActive(MeshBlockPack* p)  { return p->pturb  != nullptr; }
bool PartActive(MeshBlockPack* p)  { return p->ppart  != nullptr; }
bool RadM1Active(MeshBlockPack* p) { return p->pradm1 != nullptr; }
bool RhineActive(MeshBlockPack* p) { return p->prhine != nullptr; }
bool MeshActive(MeshBlockPack*)    { return true; }

} // namespace

//----------------------------------------------------------------------------------------
//! \fn NumberedFields
//! \brief fields for a derived group labeled <prefix>1 .. <prefix>n in local slots
//! 0 .. n-1 (e.g. hydro_sgs_1 .. hydro_sgs_23).
std::vector<FieldSpec> NumberedFields(const std::string& prefix, int n) {
  std::vector<FieldSpec> f;
  for (int i = 0; i < n; ++i) { f.push_back({prefix + std::to_string(i+1), i}); }
  return f;
}

//----------------------------------------------------------------------------------------
//! \fn AllModuleTables
//! \brief registry of every migrated module's output catalog.
//! TO ADD A MODULE: write output_vars/<module>_output.cpp with a builder, declare it in
//! outputs.hpp, add the file to src/CMakeLists.txt, and add a row here.
const std::vector<ModuleOutputTable>& AllModuleTables() {
  static const std::vector<ModuleOutputTable> tables = {
    { "Hydro", "<hydro>", HydroActive, HydroOutputVars },
    { "MHD",   "<mhd>",   MhdActive,   MhdOutputVars   },
    { "Radiation", "<radiation>", RadActive, RadOutputVars },
    { "ADM", "<adm> or <z4c>", AdmActive, AdmOutputVars },
    { "Z4c", "<z4c>", Z4cActive, Z4cOutputVars },
    { "Tmunu", "<z4c> or <adm> block together with an <mhd>",
      TmunuActive, DynGROutputVars },
    { "Gravity", "<gravity>", GravActive, GravOutputVars },
    { "turbulence driver", "<turb_driving>", TurbActive, TurbOutputVars },
    { "Particles", "<particles>", PartActive, ParticleOutputVars },
    { "Radiation M1", "<radiation_m1>", RadM1Active, RadM1OutputVars },
    { "RHINE", "<rhine>", RhineActive, RhineOutputVars },
    { "Mesh", "<mesh>", MeshActive, MeshOutputVars },
  };
  return tables;
}

//----------------------------------------------------------------------------------------
//! \fn FindVarSpec
//! \brief find 'name' in the catalog of ANY module (active or not; an inactive module's
//! catalog has nullptr arrays and is used only for diagnostics). Returns true and fills
//! 'out' and 'owner' (the module's registry row) if found.
bool FindVarSpec(const std::string& name, MeshBlockPack* p, VarSpec& out,
                 const ModuleOutputTable** owner) {
  for (const auto& m : AllModuleTables()) {
    for (auto& v : m.get_vars(p)) {
      if (name == v.name) {
        out = v;
        if (owner != nullptr) *owner = &m;
        return true;
      }
    }
  }
  return false;
}

//----------------------------------------------------------------------------------------
//! \fn OutputType::BuildOutvars
//! \brief expand one VarSpec's fixed fields into outvars and register derived kernels.
//! Derived groups are assigned consecutive slots of derived_var after any already used
//! by this output (e.g. by the first variable of a 2D PDF).
void OutputType::BuildOutvars(const VarSpec& spec, Mesh *pm) {
  MeshBlockPack* p = pm->pmb_pack;
  for (const auto& g : spec.groups) {
    if (g.on_select != nullptr) g.on_select(pm);
    if (g.compute != nullptr) {
      int base = out_params.n_derived;
      for (const auto& f : g.fields) {
        outvars.emplace_back(f.label, base + f.index, &derived_var);
      }
      derived_kernels.push_back({g.compute, base});
      out_params.n_derived += static_cast<int>(g.fields.size());
      out_params.contains_derived = true;
    } else {
      for (const auto& f : g.fields) {
        if (f.rule == FieldRule::IfIdealEos && !IsIdeal(g.array, p)) continue;
        outvars.emplace_back(f.label, f.index, g.array);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn OutputType::AddTableVariable
//! \brief table lookup + physics checks + fixed fields + post-steps for one requested
//! variable. Exits with a module-specific error if the variable's module (or an extra
//! requirement such as dynamical GR) is missing.
bool OutputType::AddTableVariable(const std::string& variable, Mesh *pm) {
  VarSpec spec;
  const ModuleOutputTable* owner = nullptr;
  if (!FindVarSpec(variable, pm->pmb_pack, spec, &owner)) return false;

  // physics checks: owning module must be constructed, plus any extra requirement
  if (!owner->is_active(pm->pmb_pack)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Output of " << owner->module_name << " variable '" << variable
              << "' requested in <output> block '" << out_params.block_name
              << "' but no " << owner->module_name << " object has been constructed."
              << std::endl << "Input file is likely missing a " << owner->input_block
              << " block" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (spec.require.met != nullptr && !spec.require.met(pm->pmb_pack)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "Output of variable '" << variable << "' requested in <output> block '"
              << out_params.block_name << "' but no " << spec.require.module
              << " object has been constructed." << std::endl
              << "Input file is likely missing " << spec.require.hint << std::endl;
    std::exit(EXIT_FAILURE);
  }

  std::size_t start = outvars.size();
  BuildOutvars(spec, pm);                                    // fixed fields
  AppendScalars(outvars, start, variable, pm->pmb_pack, &derived_var);  // scalars
  ApplyDynGR(outvars, start, variable, pm->pmb_pack);        // eint->press, temperature
  return true;
}
