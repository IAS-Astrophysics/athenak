//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file z4c_output.cpp
//! \brief Declarative catalog of Z4c output variables. See outputs.hpp for the format.
//!
//!   - z4c_<x> / "z4c":   evolved Z4c variables in u0 (names from Z4c::Z4c_names)
//!   - con_<x> / "con":   constraints in u_con (names from Z4c::Constraint_names)
//!   - weyl_rpsi4, weyl_ipsi4 / "weyl": real/imaginary parts of Psi4 in u_weyl
//! Component index = position of the name in its list.
//!
//! When Z4c is not active the array pointers are nullptr; the table is then used only to
//! recognize Z4c names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"
#include "outputs.hpp"

namespace {
// one entry per name (component index = position), plus 'all_name' for all of them
void AddNamedComponents(std::vector<VarSpec>& vars, DvceArray5D<Real>* array,
                        char const * const * names, int n, const char* all_name) {
  GroupSpec all{array, {}};
  for (int v = 0; v < n; ++v) {
    vars.push_back({names[v], { { array, { {names[v], v} } } }});
    all.fields.push_back({names[v], v});
  }
  vars.push_back({all_name, {all}});
}
} // namespace

std::vector<VarSpec> Z4cOutputVars(MeshBlockPack* p) {
  const bool on = (p->pz4c != nullptr);
  static char const * const weyl_names[2] = {"weyl_rpsi4", "weyl_ipsi4"};
  std::vector<VarSpec> vars;
  AddNamedComponents(vars, on ? &(p->pz4c->u0) : nullptr,
                     z4c::Z4c::Z4c_names, z4c::Z4c::nz4c, "z4c");
  AddNamedComponents(vars, on ? &(p->pz4c->u_con) : nullptr,
                     z4c::Z4c::Constraint_names, z4c::Z4c::ncon, "con");
  AddNamedComponents(vars, on ? &(p->pz4c->u_weyl) : nullptr,
                     weyl_names, 2, "weyl");
  return vars;
}
