//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_output.cpp
//! \brief Declarative catalog of Radiation output variables. See outputs.hpp for the
//! table format.
//!
//! Radiation moments are derived quantities (computed into derived_var):
//!   - rad_coord:       coordinate-frame moments r00 .. r33          (10 components)
//!   - rad_fluid:       fluid-frame moments r00_ff .. r33_ff         (10 components)
//!   - rad_coord_fluid: both                                         (20 components)
//! rad_hydro_<x> and rad_mhd_<x> are the Hydro/MHD table entries hydro_<x> / mhd_<x>
//! (their fluid fields, plus passive scalars and dynamical-GR adjustments from the
//! post-steps in output_vars.cpp) followed by both sets of radiation moments.
//!
//! When Radiation is not active nothing here is dereferenced; the table is then used
//! only to recognize radiation names and report that the module is missing.

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "outputs.hpp"

namespace {
bool HasFluid(MeshBlockPack* p) { return p->phydro != nullptr || p->pmhd != nullptr; }
bool HasHydro(MeshBlockPack* p) { return p->phydro != nullptr; }
bool HasMhd(MeshBlockPack* p)   { return p->pmhd != nullptr; }

// coordinate-frame (suffix "") or fluid-frame (suffix "_ff") moment labels, starting
// at local slot 'first'
std::vector<FieldSpec> MomentFields(const std::string& suffix, int first) {
  static const char* comps[10] = {"00","01","02","03","11","12","13","22","23","33"};
  std::vector<FieldSpec> f;
  for (int i = 0; i < 10; ++i) { f.push_back({"r" + std::string(comps[i]) + suffix,
                                              first + i}); }
  return f;
}

// fields of one table entry, followed by coordinate- and fluid-frame moments
VarSpec WithMoments(const VarSpec& fluid, const GroupSpec& moments,
                    VarRequirement require) {
  VarSpec v{"rad_" + fluid.name, fluid.groups, require};
  v.groups.push_back(moments);
  return v;
}

// look up 'name' in a module's list (it must be there; a missing name is a coding error)
const VarSpec& Lookup(const std::vector<VarSpec>& vars, const std::string& name) {
  for (const auto& v : vars) { if (v.name == name) return v; }
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
            << "Output table entry '" << name << "' needed by a rad_* output "
            << "variable was not found" << std::endl;
  std::exit(EXIT_FAILURE);
}
} // namespace

std::vector<VarSpec> RadOutputVars(MeshBlockPack* p) {
  // both sets of moments in one pass: coordinate frame in slots 0-9, fluid frame 10-19
  std::vector<FieldSpec> both = MomentFields("", 0);
  for (auto& f : MomentFields("_ff", 10)) { both.push_back(f); }
  GroupSpec coord_fluid{nullptr, both, ComputeRadCoordFluid};

  std::vector<VarSpec> vars = {
    { "rad_coord", { { nullptr, MomentFields("", 0), ComputeRadCoord } } },
    { "rad_fluid", { { nullptr, MomentFields("_ff", 0), ComputeRadFluid } },
      { HasFluid, "Hydro or MHD", "a <hydro> or <mhd> block" } },
    { "rad_coord_fluid", { coord_fluid },
      { HasFluid, "Hydro or MHD", "a <hydro> or <mhd> block" } },
  };

  // fluid fields + moments: the hydro_<x> / mhd_<x> entries with radiation appended
  static const char* hydro_names[] = {
    "hydro_u_d", "hydro_u_m1", "hydro_u_m2", "hydro_u_m3", "hydro_u_e", "hydro_u",
    "hydro_w_d", "hydro_w_vx", "hydro_w_vy", "hydro_w_vz", "hydro_w_e", "hydro_w",
    "hydro_u_s", "hydro_w_s"};
  static const char* mhd_names[] = {
    "mhd_u_d",   "mhd_u_m1",   "mhd_u_m2",   "mhd_u_m3",   "mhd_u_e",   "mhd_u",
    "mhd_w_d",   "mhd_w_vx",   "mhd_w_vy",   "mhd_w_vz",   "mhd_w_e",   "mhd_w",
    "mhd_u_s",   "mhd_w_s",    "mhd_bcc1",   "mhd_bcc2",   "mhd_bcc3",  "mhd_bcc",
    "mhd_u_bcc", "mhd_w_bcc"};
  std::vector<VarSpec> hydro = HydroOutputVars(p);
  std::vector<VarSpec> mhd = MhdOutputVars(p);
  for (const char* n : hydro_names) {
    vars.push_back(WithMoments(Lookup(hydro, n), coord_fluid,
                               {HasHydro, "Hydro", "a <hydro> block"}));
  }
  for (const char* n : mhd_names) {
    vars.push_back(WithMoments(Lookup(mhd, n), coord_fluid,
                               {HasMhd, "MHD", "a <mhd> block"}));
  }
  return vars;
}
