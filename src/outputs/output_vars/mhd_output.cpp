//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file mhd_output.cpp
//! \brief Declarative catalog of MHD output variables. See hydro_output.cpp and
//! outputs.hpp for the format. Cell-centered B uses BFieldIndex enums (IBX, IBY, IBZ).
//! Passive scalars, eint->press, and dynamical-GR temperature (mhd_w, mhd_w_bcc, mhd_t)
//! are added by post-steps in output_vars.cpp.
//!
//! When MHD is not active the array pointers are nullptr; the table is then used
//! only to recognize MHD names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "mhd/mhd.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "outputs/outputs.hpp"

namespace {
bool HasDynGR(MeshBlockPack* p) { return p->pdyngr != nullptr; }
bool HasEFL(MeshBlockPack* p) {
  return p->pdyngr != nullptr && p->pdyngr->efl_params.enabled;
}
} // namespace

std::vector<VarSpec> MhdOutputVars(MeshBlockPack* p) {
  auto* u0   = (p->pmhd != nullptr) ? &(p->pmhd->u0) : nullptr;     // conserved
  auto* w0   = (p->pmhd != nullptr) ? &(p->pmhd->w0) : nullptr;     // primitive
  auto* bcc0 = (p->pmhd != nullptr) ? &(p->pmhd->bcc0) : nullptr;   // cell-centered B
  auto* efl_er = (p->pdyngr != nullptr) ? &(p->pdyngr->efl_data.er) : nullptr;
  return {
    // --- conserved (u0); mhd_u also gets r_NN scalars ---
    { "mhd_u_d",  { { u0, { {"dens",IDN} } } } },
    { "mhd_u_m1", { { u0, { {"mom1",IM1} } } } },
    { "mhd_u_m2", { { u0, { {"mom2",IM2} } } } },
    { "mhd_u_m3", { { u0, { {"mom3",IM3} } } } },
    { "mhd_u_e",  { { u0, { {"ener",IEN, FieldRule::IfIdealEos} } } } },
    { "mhd_u",    { { u0, {
        {"dens",IDN}, {"mom1",IM1}, {"mom2",IM2}, {"mom3",IM3},
        {"ener",IEN, FieldRule::IfIdealEos},
    } } } },

    // --- primitive (w0); mhd_w also gets s_NN scalars, + temperature (dyngr) ---
    { "mhd_w_d",  { { w0, { {"dens",IDN} } } } },
    { "mhd_w_vx", { { w0, { {"velx",IVX} } } } },
    { "mhd_w_vy", { { w0, { {"vely",IVY} } } } },
    { "mhd_w_vz", { { w0, { {"velz",IVZ} } } } },
    { "mhd_w_e",  { { w0, { {"eint",IEN, FieldRule::IfIdealEos} } } } },
    { "mhd_w",    { { w0, {
        {"dens",IDN}, {"velx",IVX}, {"vely",IVY}, {"velz",IVZ},
        {"eint",IEN, FieldRule::IfIdealEos},
    } } } },

    // --- passive scalars only ---
    { "mhd_u_s",  { } },
    { "mhd_w_s",  { } },

    // --- cell-centered magnetic field (bcc0) ---
    { "mhd_bcc1", { { bcc0, { {"bcc1",IBX} } } } },
    { "mhd_bcc2", { { bcc0, { {"bcc2",IBY} } } } },
    { "mhd_bcc3", { { bcc0, { {"bcc3",IBZ} } } } },
    { "mhd_bcc",  { { bcc0, { {"bcc1",IBX}, {"bcc2",IBY}, {"bcc3",IBZ} } } } },

    // --- combined conserved + B (r_NN scalars inserted after the u0 group) ---
    { "mhd_u_bcc", {
        { u0, {
            {"dens",IDN}, {"mom1",IM1}, {"mom2",IM2}, {"mom3",IM3},
            {"ener",IEN, FieldRule::IfIdealEos},
        } },
        { bcc0, { {"bcc1",IBX}, {"bcc2",IBY}, {"bcc3",IBZ} } },
    } },

    // --- combined primitive + B (s_NN scalars after w0 group; + temperature) ---
    { "mhd_w_bcc", {
        { w0, {
            {"dens",IDN}, {"velx",IVX}, {"vely",IVY}, {"velz",IVZ},
            {"eint",IEN, FieldRule::IfIdealEos},
        } },
        { bcc0, { {"bcc1",IBX}, {"bcc2",IBY}, {"bcc3",IBZ} } },
    } },

    // --- dynamical-GR temperature only (added by ApplyDynGR) ---
    { "mhd_t", { }, { HasDynGR, "DynGRMHD", "an <adm> or <z4c> block" } },

    // --- dynamical-GR EOS diagnostics ---
    // chemical potentials (code units). mu_n = mu_b, mu_p = mu_b + mu_q and
    // mu_e = mu_le - mu_q are what the weak rates consume, so these three make the
    // compose and transition halves of a blended EOS comparable.
    { "mhd_mu", { { nullptr, { {"mu_b",0}, {"mu_q",1}, {"mu_le",2} }, ComputeMhdMu } },
      { HasDynGR, "DynGRMHD", "an <adm> or <z4c> block" } },
    { "mhd_stability", { { nullptr, {
        {"stab_e",0}, {"stab_s",1}, {"stab_gamma1",2}, {"stab_deds_P",3},
        {"stab_w",4}, {"stab_A_S",5}, {"stab_A_L",6}, {"stab_N2_S",7},
        {"stab_N2_L",8},
    }, ComputeMhdStability } }, { HasDynGR, "DynGRMHD", "an <adm> or <z4c> block" } },
    // FOFC/floor activity over the last step; tclamp_e in EOS energy per baryon
    { "mhd_floor_diag", { { nullptr, {
        {"fofc_dmp",0}, {"fofc_c2p",1}, {"fofc_scal",2}, {"tclamp_e",3},
    }, ComputeMhdFloorDiag, SelectMhdFloorDiag } },
      { HasDynGR, "DynGRMHD", "an <adm> or <z4c> block" } },
    // entropy flux limiter sensor
    { "mhd_efl_er", { { efl_er, { {"efl_er",0} } } },
      { HasEFL, "active entropy flux limiter",
        "<mhd>/efl = true in a dynamical-GR MHD run" } },

    // --- derived quantities (computed into derived_var) ---
    { "mhd_wz",   { { nullptr, { {"vorz",0} }, ComputeMhdVorz } } },
    { "mhd_w2",   { { nullptr, { {"vor2",0} }, ComputeMhdVor2 } } },
    { "mhd_jz",   { { nullptr, { {"jz",0} },   ComputeMhdJz } } },
    { "mhd_j2",   { { nullptr, { {"j2",0} },   ComputeMhdJ2 } } },
    { "mhd_bmag", { { nullptr, { {"bmag",0} }, ComputeMhdBmag } } },
    { "mhd_divb", { { nullptr, { {"divb",0} }, ComputeMhdDivb } } },
    { "mhd_curv",      { { nullptr, { {"curv",0} },      ComputeMhdCurv } } },
    { "mhd_k_jxb",     { { nullptr, { {"k_jxb",0} },     ComputeMhdKJxB } } },
    { "mhd_curv_perp", { { nullptr, { {"curv_perp",0} }, ComputeMhdCurvPerp } } },
    // contravariant four-current; SelectMhdJcon makes MHD save w0/bcc0 every step
    { "mhd_jcon", { { nullptr, {
        {"jcon0",0}, {"jcon1",1}, {"jcon2",2}, {"jcon3",3},
    }, ComputeMhdJcon, SelectMhdJcon } } },
    // all 59 SGS terms of the MHD equations (labels mhd_sgs_1 .. mhd_sgs_59)
    { "mhd_sgs", { { nullptr, NumberedFields("mhd_sgs_", 59), ComputeMhdSgs } } },
    // quantities used to compute dynamo wavenumber scales
    { "mhd_dynamo_ks", { { nullptr, {
        {"mhd_dynamo_B^2",0},     {"mhd_dynamo_B^4",1},
        {"mhd_dynamo_dB^2",2},    {"mhd_dynamo_BdB^2",3},
        {"mhd_dynamo_|BxJ|^2",4}, {"mhd_dynamo_|B.J|^2",5},
        {"mhd_dynamo_U^2",6},     {"mhd_dynamo_dU",7},
    }, ComputeMhdDynamoKs } } },
  };
}
