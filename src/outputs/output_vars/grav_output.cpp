//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file grav_output.cpp
//! \brief Declarative catalog of self-gravity output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits. See outputs.hpp for the table format.
//!
//! When Gravity is not active the array pointer is nullptr; the table is then used only
//! to recognize gravity names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "gravity/gravity.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> GravOutputVars(MeshBlockPack* p) {
  auto* phi = (p->pgrav != nullptr) ? &(p->pgrav->phi) : nullptr;   // potential
  return {
    // --- gravitational potential (phi) ---
    { "grav_phi", { { phi, { {"grav_phi",0} } } } },
  };
}
