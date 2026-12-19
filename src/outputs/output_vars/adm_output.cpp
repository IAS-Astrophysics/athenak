//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file adm_output.cpp
//! \brief Declarative catalog of ADM output variables.
//!
//! Each entry maps an input-file "variable=" choice to the device-array components it
//! emits. Component indices use the ADM::I_ADM_* enums from coordinates/adm.hpp. "adm"
//! outputs every stored component of u_adm. See outputs.hpp for the format.
//!
//! When Z4c is enabled the four gauge variables (alpha, beta^i) belong to Z4c and are not
//! stored in u_adm: their names stay valid choices but emit no fields, and "adm" omits
//! them.
//!
//! u_t and win_Vi are derived from the ADM metric and the fluid velocity, so they also
//! need Hydro or MHD.
//!
//! When ADM is not active the array pointer is nullptr; the table is then used only to
//! recognize ADM names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/adm.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "outputs/outputs.hpp"

namespace {
bool HasFluid(MeshBlockPack* p) { return p->phydro != nullptr || p->pmhd != nullptr; }
} // namespace

std::vector<VarSpec> AdmOutputVars(MeshBlockPack* p) {
  using A = adm::ADM;
  auto* u_adm = (p->padm != nullptr) ? &(p->padm->u_adm) : nullptr;
  const bool gauge = (p->pz4c == nullptr);   // gauge stored in u_adm only without Z4c

  // gauge entries emit no fields when Z4c owns the gauge
  auto gauge_groups = [&](std::vector<FieldSpec> f) {
    return gauge ? std::vector<GroupSpec>{ {u_adm, f} } : std::vector<GroupSpec>{};
  };

  std::vector<FieldSpec> all = {
    {"adm_gxx", A::I_ADM_GXX}, {"adm_gxy", A::I_ADM_GXY}, {"adm_gxz", A::I_ADM_GXZ},
    {"adm_gyy", A::I_ADM_GYY}, {"adm_gyz", A::I_ADM_GYZ}, {"adm_gzz", A::I_ADM_GZZ},
    {"adm_Kxx", A::I_ADM_KXX}, {"adm_Kxy", A::I_ADM_KXY}, {"adm_Kxz", A::I_ADM_KXZ},
    {"adm_Kyy", A::I_ADM_KYY}, {"adm_Kyz", A::I_ADM_KYZ}, {"adm_Kzz", A::I_ADM_KZZ},
    {"adm_psi4", A::I_ADM_PSI4},
  };
  if (gauge) {
    all.insert(all.end(), {
      {"adm_alpha", A::I_ADM_ALPHA},
      {"adm_betax", A::I_ADM_BETAX}, {"adm_betay", A::I_ADM_BETAY},
      {"adm_betaz", A::I_ADM_BETAZ},
    });
  }

  const VarRequirement fluid{HasFluid, "Hydro or MHD", "a <hydro> or <mhd> block"};

  return {
    // --- spatial metric g_ij ---
    { "adm_gxx",   { { u_adm, { {"adm_gxx",  A::I_ADM_GXX} } } } },
    { "adm_gxy",   { { u_adm, { {"adm_gxy",  A::I_ADM_GXY} } } } },
    { "adm_gxz",   { { u_adm, { {"adm_gxz",  A::I_ADM_GXZ} } } } },
    { "adm_gyy",   { { u_adm, { {"adm_gyy",  A::I_ADM_GYY} } } } },
    { "adm_gyz",   { { u_adm, { {"adm_gyz",  A::I_ADM_GYZ} } } } },
    { "adm_gzz",   { { u_adm, { {"adm_gzz",  A::I_ADM_GZZ} } } } },

    // --- extrinsic curvature K_ij ---
    { "adm_Kxx",   { { u_adm, { {"adm_Kxx",  A::I_ADM_KXX} } } } },
    { "adm_Kxy",   { { u_adm, { {"adm_Kxy",  A::I_ADM_KXY} } } } },
    { "adm_Kxz",   { { u_adm, { {"adm_Kxz",  A::I_ADM_KXZ} } } } },
    { "adm_Kyy",   { { u_adm, { {"adm_Kyy",  A::I_ADM_KYY} } } } },
    { "adm_Kyz",   { { u_adm, { {"adm_Kyz",  A::I_ADM_KYZ} } } } },
    { "adm_Kzz",   { { u_adm, { {"adm_Kzz",  A::I_ADM_KZZ} } } } },

    // --- conformal factor ---
    { "adm_psi4",  { { u_adm, { {"adm_psi4", A::I_ADM_PSI4} } } } },

    // --- gauge: lapse and shift (no fields when Z4c is enabled) ---
    { "adm_alpha", gauge_groups({ {"adm_alpha", A::I_ADM_ALPHA} }) },
    { "adm_betax", gauge_groups({ {"adm_betax", A::I_ADM_BETAX} }) },
    { "adm_betay", gauge_groups({ {"adm_betay", A::I_ADM_BETAY} }) },
    { "adm_betaz", gauge_groups({ {"adm_betaz", A::I_ADM_BETAZ} }) },

    // --- all stored ADM variables ---
    { "adm",       { { u_adm, all } } },

    // --- derived from metric + fluid velocity (pointwise, includes ghost zones) ---
    // lower time-component of the fluid four-velocity
    { "u_t",    { { nullptr, { {"u_t", 0} }, ComputeUt } }, fluid },
    // WinNet velocity V^i = alpha v^i - beta^i
    { "win_Vi", { { nullptr, { {"win_Vx", 0}, {"win_Vy", 1}, {"win_Vz", 2} },
                    ComputeWinVi } }, fluid },
  };
}
