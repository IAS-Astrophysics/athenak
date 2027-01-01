//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rhine_output.cpp
//! \brief Declarative catalog of RHINE / transition-EOS diagnostic output variables,
//! drawn from RHINE::aux with the rhine::A_* indices. See outputs.hpp for the format.
//!
//! When RHINE is not active the array pointer is nullptr; the table is then used only to
//! recognize RHINE names and report that the module is missing.

#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "rhine/rhine.hpp"
#include "outputs/outputs.hpp"

std::vector<VarSpec> RhineOutputVars(MeshBlockPack* p) {
  auto* aux = (p->prhine != nullptr) ? &(p->prhine->aux) : nullptr;
  return {
    { "rhine_aux", { { aux, {
        {"rhine_heating_rate", rhine::A_HEAT},
        {"rhine_transition_w", rhine::A_TRANS},
        {"rhine_X_err",        rhine::A_XERR},
        {"rhine_fnu",          rhine::A_FNU},
        {"rhine_qdot_code",    rhine::A_QDOT},
        {"rhine_fnu_lum",      rhine::A_LNU},
        {"rhine_dye",          rhine::A_DYE},
        {"rhine_dyn",          rhine::A_DYN},
        {"rhine_dyp",          rhine::A_DYP},
        {"rhine_dya",          rhine::A_DYA},
        {"rhine_dyh",          rhine::A_DYH},
        {"rhine_dah",          rhine::A_DAH},
        {"rhine_dma",          rhine::A_DMA},
        {"rhine_qphys",        rhine::A_QPHYS},
        {"rhine_nse_state",    rhine::A_NSEST},
        {"rhine_qexit",        rhine::A_QEXIT},
        {"rhine_qreent",       rhine::A_QREENT},
        {"rhine_qnse",         rhine::A_QNSE},
        {"rhine_mex",          rhine::A_MEX},
        {"rhine_dwdt",         rhine::A_DWDT},
        {"rhine_qswitch",      rhine::A_QSW},
        {"rhine_jexit",        rhine::A_JEXIT},
    } } } },
  };
}
