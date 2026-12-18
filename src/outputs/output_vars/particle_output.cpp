//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particle_output.cpp
//! \brief Declarative catalog of particle output variables.
//!
//! Each entry maps an input-file "variable=" choice to the components it emits. See
//! outputs.hpp for the table format.
//!   - prtcl_all: all particle data; written by the particle output types (pvtk, trk),
//!                which read the particle arrays directly, so it has no mesh fields
//!   - prtcl_d:   number of particles in each cell, binned to the mesh (derived)
//!
//! When Particles are not active nothing here is dereferenced; the table is then used
//! only to recognize particle names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> ParticleOutputVars(MeshBlockPack* p) {
  return {
    // --- particle data (read directly by pvtk/trk outputs; no mesh fields) ---
    { "prtcl_all", { } },

    // --- particle density binned to the mesh (computed into derived_var) ---
    { "prtcl_d",   { { nullptr, { {"pdens",0} }, ComputePrtclDens } } },
  };
}
