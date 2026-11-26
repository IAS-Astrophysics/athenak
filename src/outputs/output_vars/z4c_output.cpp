//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file z4c_output.cpp
//! \brief Declarative catalog of Z4c output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits. Component indices use the Z4c::I_Z4C_* and Z4c::I_CON_* enums from z4c.hpp;
//! the two Weyl components (real/imaginary Psi4) are 0 and 1 of u_weyl. "z4c", "con"
//! and "weyl" output every component of their array; "z4c_gauge" outputs the lapse and
//! shift only. See outputs.hpp for the format.
//!
//! When Z4c is not active the array pointers are nullptr; the table is then used only to
//! recognize Z4c names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> Z4cOutputVars(MeshBlockPack* p) {
  using Z = z4c::Z4c;
  const bool on = (p->pz4c != nullptr);
  auto* u0     = on ? &(p->pz4c->u0)     : nullptr;   // evolved variables
  auto* u_con  = on ? &(p->pz4c->u_con)  : nullptr;   // constraints
  auto* u_weyl = on ? &(p->pz4c->u_weyl) : nullptr;   // Weyl scalar Psi4
  return {
    // --- evolved Z4c variables (u0) ---
    { "z4c_chi",   { { u0, { {"z4c_chi",   Z::I_Z4C_CHI} } } } },
    { "z4c_gxx",   { { u0, { {"z4c_gxx",   Z::I_Z4C_GXX} } } } },
    { "z4c_gxy",   { { u0, { {"z4c_gxy",   Z::I_Z4C_GXY} } } } },
    { "z4c_gxz",   { { u0, { {"z4c_gxz",   Z::I_Z4C_GXZ} } } } },
    { "z4c_gyy",   { { u0, { {"z4c_gyy",   Z::I_Z4C_GYY} } } } },
    { "z4c_gyz",   { { u0, { {"z4c_gyz",   Z::I_Z4C_GYZ} } } } },
    { "z4c_gzz",   { { u0, { {"z4c_gzz",   Z::I_Z4C_GZZ} } } } },
    { "z4c_Khat",  { { u0, { {"z4c_Khat",  Z::I_Z4C_KHAT} } } } },
    { "z4c_Axx",   { { u0, { {"z4c_Axx",   Z::I_Z4C_AXX} } } } },
    { "z4c_Axy",   { { u0, { {"z4c_Axy",   Z::I_Z4C_AXY} } } } },
    { "z4c_Axz",   { { u0, { {"z4c_Axz",   Z::I_Z4C_AXZ} } } } },
    { "z4c_Ayy",   { { u0, { {"z4c_Ayy",   Z::I_Z4C_AYY} } } } },
    { "z4c_Ayz",   { { u0, { {"z4c_Ayz",   Z::I_Z4C_AYZ} } } } },
    { "z4c_Azz",   { { u0, { {"z4c_Azz",   Z::I_Z4C_AZZ} } } } },
    { "z4c_Gamx",  { { u0, { {"z4c_Gamx",  Z::I_Z4C_GAMX} } } } },
    { "z4c_Gamy",  { { u0, { {"z4c_Gamy",  Z::I_Z4C_GAMY} } } } },
    { "z4c_Gamz",  { { u0, { {"z4c_Gamz",  Z::I_Z4C_GAMZ} } } } },
    { "z4c_Theta", { { u0, { {"z4c_Theta", Z::I_Z4C_THETA} } } } },
    { "z4c_alpha", { { u0, { {"z4c_alpha", Z::I_Z4C_ALPHA} } } } },
    { "z4c_betax", { { u0, { {"z4c_betax", Z::I_Z4C_BETAX} } } } },
    { "z4c_betay", { { u0, { {"z4c_betay", Z::I_Z4C_BETAY} } } } },
    { "z4c_betaz", { { u0, { {"z4c_betaz", Z::I_Z4C_BETAZ} } } } },
    { "z4c",       { { u0, {
        {"z4c_chi",   Z::I_Z4C_CHI},
        {"z4c_gxx",   Z::I_Z4C_GXX},  {"z4c_gxy",  Z::I_Z4C_GXY},
        {"z4c_gxz",   Z::I_Z4C_GXZ},  {"z4c_gyy",  Z::I_Z4C_GYY},
        {"z4c_gyz",   Z::I_Z4C_GYZ},  {"z4c_gzz",  Z::I_Z4C_GZZ},
        {"z4c_Khat",  Z::I_Z4C_KHAT},
        {"z4c_Axx",   Z::I_Z4C_AXX},  {"z4c_Axy",  Z::I_Z4C_AXY},
        {"z4c_Axz",   Z::I_Z4C_AXZ},  {"z4c_Ayy",  Z::I_Z4C_AYY},
        {"z4c_Ayz",   Z::I_Z4C_AYZ},  {"z4c_Azz",  Z::I_Z4C_AZZ},
        {"z4c_Gamx",  Z::I_Z4C_GAMX}, {"z4c_Gamy", Z::I_Z4C_GAMY},
        {"z4c_Gamz",  Z::I_Z4C_GAMZ},
        {"z4c_Theta", Z::I_Z4C_THETA},
        {"z4c_alpha", Z::I_Z4C_ALPHA},
        {"z4c_betax", Z::I_Z4C_BETAX}, {"z4c_betay", Z::I_Z4C_BETAY},
        {"z4c_betaz", Z::I_Z4C_BETAZ},
    } } } },
    // gauge only: lapse and shift, without the other evolved fields
    { "z4c_gauge", { { u0, {
        {"z4c_alpha", Z::I_Z4C_ALPHA},
        {"z4c_betax", Z::I_Z4C_BETAX}, {"z4c_betay", Z::I_Z4C_BETAY},
        {"z4c_betaz", Z::I_Z4C_BETAZ},
    } } } },

    // --- constraints (u_con) ---
    { "con_C",  { { u_con, { {"con_C",  Z::I_CON_C} } } } },
    { "con_H",  { { u_con, { {"con_H",  Z::I_CON_H} } } } },
    { "con_M",  { { u_con, { {"con_M",  Z::I_CON_M} } } } },
    { "con_Z",  { { u_con, { {"con_Z",  Z::I_CON_Z} } } } },
    { "con_Mx", { { u_con, { {"con_Mx", Z::I_CON_MX} } } } },
    { "con_My", { { u_con, { {"con_My", Z::I_CON_MY} } } } },
    { "con_Mz", { { u_con, { {"con_Mz", Z::I_CON_MZ} } } } },
    { "con",    { { u_con, {
        {"con_C", Z::I_CON_C}, {"con_H", Z::I_CON_H},
        {"con_M", Z::I_CON_M}, {"con_Z", Z::I_CON_Z},
        {"con_Mx", Z::I_CON_MX}, {"con_My", Z::I_CON_MY}, {"con_Mz", Z::I_CON_MZ},
    } } } },

    // --- Weyl scalar Psi4 (u_weyl) ---
    { "weyl_rpsi4", { { u_weyl, { {"weyl_rpsi4", 0} } } } },
    { "weyl_ipsi4", { { u_weyl, { {"weyl_ipsi4", 1} } } } },
    { "weyl",       { { u_weyl, { {"weyl_rpsi4", 0}, {"weyl_ipsi4", 1} } } } },
  };
}
