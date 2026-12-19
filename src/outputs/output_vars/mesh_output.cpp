//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mesh_output.cpp
//! \brief Declarative catalog of output variables that depend only on the mesh
//! (always available). See outputs.hpp for the table format.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> MeshOutputVars(MeshBlockPack* /*p*/) {
  return {
    // spherical coordinate radius r = sqrt(x^2 + y^2 + z^2) of cell centers
    { "r_sph", { { nullptr, { {"r_sph", 0} }, ComputeRSph } } },
  };
}
