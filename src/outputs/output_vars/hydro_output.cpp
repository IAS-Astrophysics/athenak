//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hydro_output.cpp
//! \brief Declarative catalog of Hydro output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits. Component indices use the VariableIndex enums from athena.hpp. The energy
//! component is tagged IfIdealEos (emitted only for an ideal EOS). Passive scalars,
//! eint->press, and dynamical-GR temperature are added by post-steps in output_vars.cpp,
//! not here (they are dynamic / conditional). See outputs.hpp for the table format.
//!
//! When Hydro is not active the array pointers are nullptr; the table is then used
//! only to recognize hydro names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> HydroOutputVars(MeshBlockPack* p) {
  auto* u0 = (p->phydro != nullptr) ? &(p->phydro->u0) : nullptr;   // conserved
  auto* w0 = (p->phydro != nullptr) ? &(p->phydro->w0) : nullptr;   // primitive
  return {
    // --- conserved (u0); hydro_u also gets r_NN scalars via AppendScalars ---
    { "hydro_u_d",  { { u0, { {"dens",IDN} } } } },
    { "hydro_u_m1", { { u0, { {"mom1",IM1} } } } },
    { "hydro_u_m2", { { u0, { {"mom2",IM2} } } } },
    { "hydro_u_m3", { { u0, { {"mom3",IM3} } } } },
    { "hydro_u_e",  { { u0, { {"ener",IEN, FieldRule::IfIdealEos} } } } },
    { "hydro_u",    { { u0, {
        {"dens",IDN}, {"mom1",IM1}, {"mom2",IM2}, {"mom3",IM3},
        {"ener",IEN, FieldRule::IfIdealEos},
    } } } },

    // --- primitive (w0); hydro_w also gets s_NN scalars via AppendScalars ---
    // "eint" is renamed to "press" by ApplyDynGR when dynamical GR is enabled
    { "hydro_w_d",  { { w0, { {"dens",IDN} } } } },
    { "hydro_w_vx", { { w0, { {"velx",IVX} } } } },
    { "hydro_w_vy", { { w0, { {"vely",IVY} } } } },
    { "hydro_w_vz", { { w0, { {"velz",IVZ} } } } },
    { "hydro_w_e",  { { w0, { {"eint",IEN, FieldRule::IfIdealEos} } } } },
    { "hydro_w",    { { w0, {
        {"dens",IDN}, {"velx",IVX}, {"vely",IVY}, {"velz",IVZ},
        {"eint",IEN, FieldRule::IfIdealEos},
    } } } },

    // --- passive scalars only (fields come entirely from AppendScalars) ---
    { "hydro_u_s",  { } },
    { "hydro_w_s",  { } },

    // --- derived quantities (computed into derived_var) ---
    { "hydro_wz",   { { nullptr, { {"vorz",0} }, ComputeHydroVorz } } },
    { "hydro_w2",   { { nullptr, { {"vor2",0} }, ComputeHydroVor2 } } },
    // angular momentum density L = r x rho*v about the origin, and |L|^2
    { "hydro_angmom", { { nullptr, {
        {"angmom_x",0}, {"angmom_y",1}, {"angmom_z",2}, {"angmom2",3},
    }, ComputeHydroAngmom } } },
    // all 23 SGS terms of the Hydro equations (labels hydro_sgs_1 .. hydro_sgs_23)
    { "hydro_sgs",  { { nullptr, NumberedFields("hydro_sgs_", 23), ComputeHydroSgs } } },
  };
}
