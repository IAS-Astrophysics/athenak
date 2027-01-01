//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file turb_output.cpp
//! \brief Declarative catalog of turbulence-driver output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits. See outputs.hpp for the table format.
//!
//! When the turbulence driver is not active the array pointer is nullptr; the table is
//! then used only to recognize its names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "srcterms/turb_driver.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> TurbOutputVars(MeshBlockPack* p) {
  auto* force = (p->pturb != nullptr) ? &(p->pturb->force) : nullptr;   // forcing
  return {
    // --- turbulent forcing, three components (force) ---
    { "turb_force", { { force, { {"force1",0}, {"force2",1}, {"force3",2} } } } },
  };
}
