//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rad_output.cpp
//! \brief Declarative catalog of Radiation output variables.
//!
//! Each entry maps an input-file "variable=" choice to the components it emits. See
//! outputs.hpp for the table format. Radiation moments are derived quantities (computed
//! into derived_var):
//!   - rad_coord:       coordinate-frame moments r00 .. r33          (10 components)
//!   - rad_fluid:       fluid-frame moments r00_ff .. r33_ff         (10 components)
//!   - rad_coord_fluid: both                                         (20 components)
//! rad_hydro_<x> and rad_mhd_<x> emit the same fluid fields as hydro_<x> / mhd_<x>
//! followed by both sets of radiation moments. Passive scalars and dynamical-GR
//! adjustments are added to them by the post-steps in output_vars.cpp, as for
//! hydro_<x> / mhd_<x>.
//!
//! When Radiation is not active the moment kernels are never run, and when Hydro or MHD
//! is not active its array pointers are nullptr; the table is then used only to
//! recognize radiation names and report that a module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "outputs/outputs.hpp"

namespace {
bool HasFluid(MeshBlockPack* p) { return p->phydro != nullptr || p->pmhd != nullptr; }
bool HasHydro(MeshBlockPack* p) { return p->phydro != nullptr; }
bool HasMhd(MeshBlockPack* p)   { return p->pmhd != nullptr; }
} // namespace

std::vector<VarSpec> RadOutputVars(MeshBlockPack* p) {
  // fluid arrays (nullptr when the module is not active)
  auto* hu0  = (p->phydro != nullptr) ? &(p->phydro->u0) : nullptr;   // hydro conserved
  auto* hw0  = (p->phydro != nullptr) ? &(p->phydro->w0) : nullptr;   // hydro primitive
  auto* mu0  = (p->pmhd != nullptr) ? &(p->pmhd->u0) : nullptr;       // MHD conserved
  auto* mw0  = (p->pmhd != nullptr) ? &(p->pmhd->w0) : nullptr;       // MHD primitive
  auto* bcc0 = (p->pmhd != nullptr) ? &(p->pmhd->bcc0) : nullptr;     // cell-centered B

  // requirements beyond Radiation itself
  const VarRequirement fluid{HasFluid, "Hydro or MHD", "a <hydro> or <mhd> block"};
  const VarRequirement hydro{HasHydro, "Hydro", "a <hydro> block"};
  const VarRequirement mhd{HasMhd, "MHD", "a <mhd> block"};

  // coordinate-frame moments in slots 0-9, fluid-frame moments in slots 10-19
  const GroupSpec moments{nullptr, {
    {"r00",0},  {"r01",1},  {"r02",2},  {"r03",3},  {"r11",4},
    {"r12",5},  {"r13",6},  {"r22",7},  {"r23",8},  {"r33",9},
    {"r00_ff",10}, {"r01_ff",11}, {"r02_ff",12}, {"r03_ff",13}, {"r11_ff",14},
    {"r12_ff",15}, {"r13_ff",16}, {"r22_ff",17}, {"r23_ff",18}, {"r33_ff",19},
  }, ComputeRadCoordFluid};

  return {
    // --- radiation moments only ---
    { "rad_coord", { { nullptr, {
        {"r00",0}, {"r01",1}, {"r02",2}, {"r03",3}, {"r11",4},
        {"r12",5}, {"r13",6}, {"r22",7}, {"r23",8}, {"r33",9},
    }, ComputeRadCoord } } },
    { "rad_fluid", { { nullptr, {
        {"r00_ff",0}, {"r01_ff",1}, {"r02_ff",2}, {"r03_ff",3}, {"r11_ff",4},
        {"r12_ff",5}, {"r13_ff",6}, {"r22_ff",7}, {"r23_ff",8}, {"r33_ff",9},
    }, ComputeRadFluid } }, fluid },
    { "rad_coord_fluid", { moments }, fluid },

    // --- Hydro conserved (u0) + moments; rad_hydro_u also gets r_NN scalars ---
    { "rad_hydro_u_d",  { { hu0, { {"dens",IDN} } }, moments }, hydro },
    { "rad_hydro_u_m1", { { hu0, { {"mom1",IM1} } }, moments }, hydro },
    { "rad_hydro_u_m2", { { hu0, { {"mom2",IM2} } }, moments }, hydro },
    { "rad_hydro_u_m3", { { hu0, { {"mom3",IM3} } }, moments }, hydro },
    { "rad_hydro_u_e",  { { hu0, { {"ener",IEN, FieldRule::IfIdealEos} } }, moments },
      hydro },
    { "rad_hydro_u",    { { hu0, {
        {"dens",IDN}, {"mom1",IM1}, {"mom2",IM2}, {"mom3",IM3},
        {"ener",IEN, FieldRule::IfIdealEos},
    } }, moments }, hydro },

    // --- Hydro primitive (w0) + moments; rad_hydro_w also gets s_NN scalars ---
    { "rad_hydro_w_d",  { { hw0, { {"dens",IDN} } }, moments }, hydro },
    { "rad_hydro_w_vx", { { hw0, { {"velx",IVX} } }, moments }, hydro },
    { "rad_hydro_w_vy", { { hw0, { {"vely",IVY} } }, moments }, hydro },
    { "rad_hydro_w_vz", { { hw0, { {"velz",IVZ} } }, moments }, hydro },
    { "rad_hydro_w_e",  { { hw0, { {"eint",IEN, FieldRule::IfIdealEos} } }, moments },
      hydro },
    { "rad_hydro_w",    { { hw0, {
        {"dens",IDN}, {"velx",IVX}, {"vely",IVY}, {"velz",IVZ},
        {"eint",IEN, FieldRule::IfIdealEos},
    } }, moments }, hydro },

    // --- Hydro passive scalars (from AppendScalars) + moments ---
    { "rad_hydro_u_s",  { moments }, hydro },
    { "rad_hydro_w_s",  { moments }, hydro },

    // --- MHD conserved (u0) + moments; rad_mhd_u also gets r_NN scalars ---
    { "rad_mhd_u_d",  { { mu0, { {"dens",IDN} } }, moments }, mhd },
    { "rad_mhd_u_m1", { { mu0, { {"mom1",IM1} } }, moments }, mhd },
    { "rad_mhd_u_m2", { { mu0, { {"mom2",IM2} } }, moments }, mhd },
    { "rad_mhd_u_m3", { { mu0, { {"mom3",IM3} } }, moments }, mhd },
    { "rad_mhd_u_e",  { { mu0, { {"ener",IEN, FieldRule::IfIdealEos} } }, moments },
      mhd },
    { "rad_mhd_u",    { { mu0, {
        {"dens",IDN}, {"mom1",IM1}, {"mom2",IM2}, {"mom3",IM3},
        {"ener",IEN, FieldRule::IfIdealEos},
    } }, moments }, mhd },

    // --- MHD primitive (w0) + moments; rad_mhd_w also gets s_NN scalars ---
    { "rad_mhd_w_d",  { { mw0, { {"dens",IDN} } }, moments }, mhd },
    { "rad_mhd_w_vx", { { mw0, { {"velx",IVX} } }, moments }, mhd },
    { "rad_mhd_w_vy", { { mw0, { {"vely",IVY} } }, moments }, mhd },
    { "rad_mhd_w_vz", { { mw0, { {"velz",IVZ} } }, moments }, mhd },
    { "rad_mhd_w_e",  { { mw0, { {"eint",IEN, FieldRule::IfIdealEos} } }, moments },
      mhd },
    { "rad_mhd_w",    { { mw0, {
        {"dens",IDN}, {"velx",IVX}, {"vely",IVY}, {"velz",IVZ},
        {"eint",IEN, FieldRule::IfIdealEos},
    } }, moments }, mhd },

    // --- MHD passive scalars (from AppendScalars) + moments ---
    { "rad_mhd_u_s",  { moments }, mhd },
    { "rad_mhd_w_s",  { moments }, mhd },

    // --- MHD cell-centered magnetic field (bcc0) + moments ---
    { "rad_mhd_bcc1", { { bcc0, { {"bcc1",IBX} } }, moments }, mhd },
    { "rad_mhd_bcc2", { { bcc0, { {"bcc2",IBY} } }, moments }, mhd },
    { "rad_mhd_bcc3", { { bcc0, { {"bcc3",IBZ} } }, moments }, mhd },
    { "rad_mhd_bcc",  { { bcc0, { {"bcc1",IBX}, {"bcc2",IBY}, {"bcc3",IBZ} } }, moments },
      mhd },

    // --- MHD conserved + B + moments (r_NN scalars inserted after the u0 group) ---
    { "rad_mhd_u_bcc", {
        { mu0, {
            {"dens",IDN}, {"mom1",IM1}, {"mom2",IM2}, {"mom3",IM3},
            {"ener",IEN, FieldRule::IfIdealEos},
        } },
        { bcc0, { {"bcc1",IBX}, {"bcc2",IBY}, {"bcc3",IBZ} } },
        moments,
    }, mhd },

    // --- MHD primitive + B + moments (s_NN scalars after the w0 group) ---
    { "rad_mhd_w_bcc", {
        { mw0, {
            {"dens",IDN}, {"velx",IVX}, {"vely",IVY}, {"velz",IVZ},
            {"eint",IEN, FieldRule::IfIdealEos},
        } },
        { bcc0, { {"bcc1",IBX}, {"bcc2",IBY}, {"bcc3",IBZ} } },
        moments,
    }, mhd },
  };
}
