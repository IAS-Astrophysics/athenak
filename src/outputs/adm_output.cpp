//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file adm_output.cpp
//! \brief Declarative catalog of ADM output variables. See outputs.hpp for the format.
//!
//! One entry per ADM variable (names from adm::ADM::ADM_names, component index = its
//! position in u_adm), plus "adm" for all of them. When Z4c is enabled the four gauge
//! variables (alpha, beta^i) belong to Z4c and are not stored in u_adm: their names stay
//! valid choices but emit no fields, and "adm" omits them.
//!
//! When ADM is not active the array pointer is nullptr; the table is then used only to
//! recognize ADM names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "outputs.hpp"

std::vector<VarSpec> AdmOutputVars(MeshBlockPack* p) {
  auto* u_adm = (p->padm != nullptr) ? &(p->padm->u_adm) : nullptr;
  const int nadm = adm::ADM::nadm;
  const int nstored = (p->pz4c == nullptr) ? nadm : nadm - 4;  // gauge owned by Z4c
  std::vector<VarSpec> vars;
  GroupSpec all{u_adm, {}};
  for (int v = 0; v < nadm; ++v) {
    const char* name = adm::ADM::ADM_names[v];
    if (v < nstored) {
      vars.push_back({name, { { u_adm, { {name, v} } } }});
      all.fields.push_back({name, v});
    } else {
      vars.push_back({name, {}});
    }
  }
  vars.push_back({"adm", {all}});
  return vars;
}
