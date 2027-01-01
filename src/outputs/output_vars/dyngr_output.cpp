//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyngr_output.cpp
//! \brief Declarative catalog of dynamical-GR output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits. Currently these are the matter source terms (stress-energy tensor) in
//! Tmunu::u_tmunu; component indices use the Tmunu::I_Tmunu_* enums from z4c/tmunu.hpp.
//! "tmunu" outputs every component. See outputs.hpp for the table format.
//!
//! When Tmunu is not active the array pointer is nullptr; the table is then used only to
//! recognize Tmunu names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "z4c/tmunu.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> DynGROutputVars(MeshBlockPack* p) {
  using T = Tmunu;
  auto* u_tmunu = (p->ptmunu != nullptr) ? &(p->ptmunu->u_tmunu) : nullptr;
  return {
    // --- stress tensor S_ij ---
    { "tmunu_Sxx", { { u_tmunu, { {"tmunu_Sxx", T::I_Tmunu_Sxx} } } } },
    { "tmunu_Sxy", { { u_tmunu, { {"tmunu_Sxy", T::I_Tmunu_Sxy} } } } },
    { "tmunu_Sxz", { { u_tmunu, { {"tmunu_Sxz", T::I_Tmunu_Sxz} } } } },
    { "tmunu_Syy", { { u_tmunu, { {"tmunu_Syy", T::I_Tmunu_Syy} } } } },
    { "tmunu_Syz", { { u_tmunu, { {"tmunu_Syz", T::I_Tmunu_Syz} } } } },
    { "tmunu_Szz", { { u_tmunu, { {"tmunu_Szz", T::I_Tmunu_Szz} } } } },

    // --- energy density E ---
    { "tmunu_E",   { { u_tmunu, { {"tmunu_E",   T::I_Tmunu_E} } } } },

    // --- momentum density S_i ---
    { "tmunu_Sx",  { { u_tmunu, { {"tmunu_Sx",  T::I_Tmunu_Sx} } } } },
    { "tmunu_Sy",  { { u_tmunu, { {"tmunu_Sy",  T::I_Tmunu_Sy} } } } },
    { "tmunu_Sz",  { { u_tmunu, { {"tmunu_Sz",  T::I_Tmunu_Sz} } } } },

    // --- all components ---
    { "tmunu",     { { u_tmunu, {
        {"tmunu_Sxx", T::I_Tmunu_Sxx}, {"tmunu_Sxy", T::I_Tmunu_Sxy},
        {"tmunu_Sxz", T::I_Tmunu_Sxz}, {"tmunu_Syy", T::I_Tmunu_Syy},
        {"tmunu_Syz", T::I_Tmunu_Syz}, {"tmunu_Szz", T::I_Tmunu_Szz},
        {"tmunu_E",   T::I_Tmunu_E},
        {"tmunu_Sx",  T::I_Tmunu_Sx},  {"tmunu_Sy",  T::I_Tmunu_Sy},
        {"tmunu_Sz",  T::I_Tmunu_Sz},
    } } } },
  };
}
