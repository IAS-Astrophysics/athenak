#ifndef DYN_GRMHD_DYN_GRMHD_HPP_
#define DYN_GRMHD_DYN_GRMHD_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dyn_grmhd.hpp
//  \brief definitions for DynGRMHD class

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "driver/driver.hpp"
#include "eos/primitive-solver/unit_system.hpp"
#include "eos/primitive_solver_hyd.hpp"
#include "dyn_grmhd/efl/efl.hpp"

// Riemann solvers for dynamical GR
enum class DynGRMHD_RSolver {llf_dyngr, hlle_dyngr, hlld_dyngr};
enum class DynGRMHD_EOS {eos_ideal, eos_piecewise_poly,
                      eos_compose, eos_hybrid,
                      eos_transition};                 // EOS policies for dynamical GR
enum class DynGRMHD_Error {reset_floor,
                      reset_floor_transition};         // Error policies for dynamical GR

//----------------------------------------------------------------------------------------
//! \struct DynGRMHDTaskIDs
//  \brief container to hold TaskIDs of all dyngr tasks

struct DynGRMHDTaskIDs {
  TaskID irecv;
  TaskID copyu;
  TaskID flux;
  TaskID settmunu;
  TaskID sendf;
  TaskID recvf;
  TaskID expl;
  TaskID restu;
  TaskID sendu;
  TaskID recvu;
  TaskID efld;
  TaskID sende;
  TaskID recve;
  TaskID ct;
  TaskID restb;
  TaskID sendb;
  TaskID recvb;
  TaskID bcs;
  TaskID c2p;
  TaskID newdt;
  TaskID clear;
  TaskID zrecv;
  TaskID zcopyu;
  TaskID zmattersrc;
  TaskID zcrhsdep;
  TaskID zcrhs;
  TaskID zsombc;
  TaskID zexpl;
  TaskID zsendu;
  TaskID zrecvu;
  TaskID znewdt;
  TaskID zbcs;
  TaskID zalgc;
  TaskID z4tad;
  TaskID zadmc;
  TaskID zclear;
  TaskID zrestu;
  TaskID zadep;
  TaskID c2pdep;
  TaskID rkdep;

  TaskID postrad_restu;
  TaskID postrad_sendu;
  TaskID postrad_recvu;
  TaskID postrad_bcs;
  TaskID postrad_prol;
  TaskID postrad_c2p;
  TaskID postrad_clear;
};

class MeshBoundaryValuesCC;

namespace dyngr {

class DynGRMHD {
 public:
  DynGRMHD(MeshBlockPack *ppack, ParameterInput *pin);
  virtual ~DynGRMHD();

  // container to hold names of TaskIDs
  DynGRMHDTaskIDs id;

  TaskStatus SetTmunu(Driver *d, int stage);
  TaskStatus SetADMVariables(Driver *d, int stage);
  TaskStatus UpdateExcisionMasks(Driver *d, int stage);
  TaskStatus ApplyPhysicalBCs(Driver *d, int stage);

  TaskStatus EFLInitRecv(Driver *d, int stage);
  TaskStatus EFLClear(Driver *d, int stage);

  // functions

  virtual void QueueDynGRMHDTasks() = 0;

  virtual TaskStatus ConToPrim(Driver* pdrive, int stage) = 0;
  virtual TaskStatus NSEResync(Driver* pdrive, int stage) = 0;
  virtual void ConToPrimBC(int is, int ie, int js, int je, int ks, int ke) = 0;
  virtual void PrimToConInit(int is, int ie, int js, int je, int ks, int ke) = 0;
  virtual void SetPressureFromTemperature(Real T) = 0;
  virtual void ConvertInternalEnergyToPressure(int is, int ie,
                                               int js, int je, int ks, int ke) = 0;

  virtual void AddCoordTerms(const DvceArray5D<Real> &w0, const DvceArray5D<Real> &bcc0,
                             const Real dt, DvceArray5D<Real> &u0, int nghost) = 0;

  // Fill dv(m, i_dv+{0,1,2}, k, j, i) with the baryon, charge and
  // electron-lepton chemical potentials in code units, evaluated from the
  // current w0 and temperature.
  virtual void ChemicalPotentials(DvceArray5D<Real> &dv, int i_dv) = 0;
  virtual void StabilityCriteria(DvceArray5D<Real> &dv, int i_dv) = 0;

  // Rescale the mass-fraction species in u0 so that they sum to u0(IDN) exactly.
  void EnforceSpeciesSum(DvceArray5D<Real> &u, int il, int iu, int jl, int ju,
                         int kl, int ku);

  // Full C2P, including temperature publication, is skipped in fixed mode.
  bool IsFixedEvolution() const { return fixed_evolution; }

  // Unit systems of the EOS, exposed on the non-templated base so that code
  // which cannot see the EOS policies (e.g. derived output variables) can still
  // convert between code units and EOS (nuclear) units.
  virtual Primitive::UnitSystem GetCodeUnitSystem() = 0;
  virtual Primitive::UnitSystem GetEOSUnitSystem() = 0;
  virtual Real GetBaryonMass() = 0;

  // DynGRMHD policies
  DynGRMHD_RSolver rsolver_method;
  DynGRMHD_RSolver fofc_method;
  DynGRMHD_EOS eos_policy;
  DynGRMHD_Error error_policy;

  // Storage for temperature
  DvceArray5D<Real> temperature;

  // Monitor for HLLD failures (faces that fell back to HLLE), enabled by
  // <mhd>/monitor_failures. failure_count is the running total on this rank.
  DvceArray4D<size_t> hlld_fail;
  size_t failure_count = 0;
  bool monitor_failures = false;

  // Species that the EOS policy constrains by sum(X) = 1, as indices into the scalar
  // block (add nmhd to index u0/w0), plus the index of the charge fraction (-1 if the
  // policy has none).
  int imfrac = 0;
  int nmfrac = 0;
  int iyefrac = -1;
  efl::EFLParams efl_params;

  efl::EFLData efl_data;

  MeshBoundaryValuesCC *pbval_efl = nullptr;

  DvceArray5D<Real> *EFLRingForAMR();

 protected:
  MeshBlockPack *pmy_pack;  // ptr to MeshBlockPack containing this Hydro
  int scratch_level;        // GPU scratch level for flux and source calculations
  bool enforce_maximum;     // enforce local maximum principle during FOFC
  bool enforce_maximum_scalar;  // include the scalars in that test
  Real dmp_M;               // threshold multiplier for discrete maximum principle.
  bool fixed_evolution;     // Disable mhd evolution
  bool nse_resync_after_integrator = false;  // NSEResync runs after the integrator
  bool scalar_pplimiter;    // Apply positivity preserving limiter on scalar
  bool upwind_scalars;      // species flux = mass flux x upwind X (sharper) instead of
                            // the Riemann solver's own flux (consistent with tau)
  DvceArray4D<Real> efl_fd_lo;  // low-order mass flux before the EFL blend; used to
                                // carry the blend's mass-flux change into the scalars
};

template<class EOSPolicy, class ErrorPolicy>
class DynGRMHDPS : public DynGRMHD {
 public:
  DynGRMHDPS(MeshBlockPack *ppack, ParameterInput *pin) :
      DynGRMHD(ppack, pin), eos("mhd", ppack, pin) {
    // Copy the sum(X) = 1 species layout out of the EOS policy for non-templated use.
    nmfrac = eos.ps.GetEOS().GetNMassFractions();
    imfrac = eos.ps.GetEOS().GetMassFractionIndex();
    iyefrac = eos.ps.GetEOS().GetYeFractionIndex();
    EFLCheckEOS(pin);
  }
  virtual ~DynGRMHDPS() {}

  // Dynamical EOS
  PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> eos;

  // CalculateFluxes function templated over Riemann Solvers
  template<DynGRMHD_RSolver T>
  TaskStatus CalcFluxes(Driver *d, int stage);

  TaskStatus UpdateEFL(Driver *d, int stage);
  TaskStatus EFLRecvPrep(Driver *d, int stage);

  template<int Dir>
  void EFLDirection();

  void EFLPrep();
  void EFLCheckEOS(ParameterInput *pin);

  void EFLPrepMHD();
  template<int Dir>
  void EFLDirectionMHD();

  template<DynGRMHD_RSolver T>
  void FOFC(Driver *d, int stage);

  // functions
  virtual void QueueDynGRMHDTasks();

  virtual TaskStatus ConToPrim(Driver* pdrive, int stage);
  // C2P outside the RK stages (after the operator-split update)
  TaskStatus ConToPrimPostStep(Driver* pdrive, int stage) { return ConToPrim(pdrive, 0); }
  virtual TaskStatus NSEResync(Driver* pdrive, int stage);
  virtual void ConToPrimBC(int is, int ie, int js, int je, int ks, int ke);
  virtual void PrimToConInit(int is, int ie, int js, int je, int ks, int ke);
  virtual void SetPressureFromTemperature(Real T);
  virtual void ConvertInternalEnergyToPressure(int is, int ie,
                                               int js, int je, int ks, int ke);

  virtual void AddCoordTerms(const DvceArray5D<Real> &w0, const DvceArray5D<Real> &bcc0,
                             const Real dt, DvceArray5D<Real> &u0, int nghost);

  virtual void ChemicalPotentials(DvceArray5D<Real> &dv, int i_dv);
  virtual void StabilityCriteria(DvceArray5D<Real> &dv, int i_dv);

  virtual Primitive::UnitSystem GetCodeUnitSystem() {
    return eos.ps.GetEOSMutable().GetCodeUnitSystem();
  }

  virtual Primitive::UnitSystem GetEOSUnitSystem() {
    return eos.ps.GetEOSMutable().GetEOSUnitSystem();
  }

  virtual Real GetBaryonMass() { return eos.ps.GetEOS().GetBaryonMass(); }

  template<int NGHOST>
  void AddCoordTermsEOS(const DvceArray5D<Real> &w0, const DvceArray5D<Real> &bcc0,
                        const Real dt, DvceArray5D<Real> &u0);
};

// Factory function for generating DynGRMHD based on parameter input.
// Used to make the MeshBlockPack creation a little bit cleaner.
DynGRMHD* BuildDynGRMHD(MeshBlockPack *ppack, ParameterInput *pin);

} // namespace dyngr

#endif  // DYN_GRMHD_DYN_GRMHD_HPP_
