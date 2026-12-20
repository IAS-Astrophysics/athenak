//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mesh_output.cpp
//! \brief Declarative catalog of output variables that depend only on the mesh
//! (coordinates), and so are available with any physics.
//!
//! Each entry maps an input-file "variable=" choice to the components it emits. See
//! outputs.hpp for the table format.
//!   - r_sph: spherical radius sqrt(x^2 + y^2 + z^2) of the cell centers, e.g. as the
//!     second variable of a 2D PDF

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> MeshOutputVars(MeshBlockPack* /*p*/) {
  return {
    { "r_sph", { { nullptr, { {"r_sph", 0} }, ComputeRSph } } },
  };
}
