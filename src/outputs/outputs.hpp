#ifndef OUTPUTS_OUTPUTS_HPP_
#define OUTPUTS_OUTPUTS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file outputs.hpp
//  \brief provides classes to handle ALL types of data output

#include <memory>
#include <string>
#include <vector>

#include "Kokkos_ScatterView.hpp"

#include "athena.hpp"
#include "io_wrapper.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "utils/spherical_surface.hpp"

#define NHISTORY_VARIABLES 20
#if NHISTORY_VARIABLES > NREDUCTION_VARIABLES
    #error NHISTORY > NREDUCTION in outputs.hpp
#endif

// forward declarations
class Mesh;
class MeshBlockPack;
class ParameterInput;

//========================================================================================
// Table-driven output variables
//
// Each physics module provides a builder function (in its own file
// src/outputs/output_vars/<module>_output.cpp) returning a list of VarSpec entries.
// Each VarSpec maps one input-file "variable=" choice to the device-array components
// it emits.
// The tables hold only fixed, statically-known fields; dynamic or conditional extras
// (passive scalars, dynamical-GR eint->press and temperature) are added by post-steps
// in output_vars/output_vars.cpp.
//
// The tables are also the list of valid "variable=" choices: a name that is in no
// module's table is rejected with a fatal error. To add an output variable, add an
// entry to the owning module's table (e.g. output_vars/hydro_output.cpp).
//
// Table format reference:
//   { "name", { group, group, ... } }                       -- one VarSpec
//   normal group:  { &pmbp->MODULE->ARRAY, { {"label", INDEX, rule?}, ... } }
//     INDEX is a VariableIndex/BFieldIndex enum (IDN, IM1, IEN, IBX, ...).
//     rule defaults to FieldRule::Always; use FieldRule::IfIdealEos on energy.
//   derived group: { nullptr, { {"label", localSlot}, ... }, ComputeFn, on_select? }
//     localSlot runs 0..n-1 within the group; ComputeFn fills those slots of derived_var.
//   name-only entry (fields come only from post-steps): { "name", {} }
//   extra requirement: { "name", { groups }, { TestFn, "Module", "missing block" } }
//
// Physics checks: every module's table is built, active or not (an inactive module's
// builder gets nullptr array pointers). A name found in the table of a module that is
// not constructed, or whose extra requirement is not met, is a fatal error reported
// with a module-specific message.
//========================================================================================

//! \enum FieldRule
//! \brief when to include a component. Only the energy component needs a rule; all other
//! components are Always. (Dynamical-GR and scalars are handled outside the table.)
enum class FieldRule { Always, IfIdealEos };

//! \brief kernel that fills derived_var components [base_slot, base_slot+nfields) on all
//! MeshBlocks of this rank. derived_var is already allocated when it is called.
using DerivedFn = void (*)(DvceArray5D<Real>& derived_var, int base_slot, Mesh* pm);

//! \struct FieldSpec
//! \brief one output component: its file-header label and its index in the array.
struct FieldSpec {
  std::string label;                  // name written to the file header, e.g. "dens"
  int index;                          // component index (VariableIndex/BFieldIndex enum);
                                      //   for a derived group, a LOCAL slot 0..n-1
  FieldRule rule = FieldRule::Always; // include condition (default: always)
};

//! \struct GroupSpec
//! \brief components drawn from a single device array (or computed, for a derived group).
struct GroupSpec {
  DvceArray5D<Real>* array;            // live device array (e.g. &pmbp->pmhd->u0);
                                       //   nullptr for a derived group (uses derived_var)
  std::vector<FieldSpec> fields;       // components to emit
  DerivedFn compute = nullptr;         // set ONLY for derived groups
  void (*on_select)(Mesh*) = nullptr;  // optional one-time setup when variable is chosen
};

//! \struct VarSpec
//! \brief one <output> "variable=" choice and everything it expands to.
//! \struct VarRequirement
//! \brief an extra condition (beyond the owning module being active) that must hold for
//! a variable to be output, e.g. mhd_t needs dynamical GR.
struct VarRequirement {
  bool (*met)(MeshBlockPack*) = nullptr;  // nullptr => no extra requirement
  const char* module = nullptr;           // error text: object that is not constructed
  const char* hint = nullptr;             // error text: likely missing input block(s)
};

struct VarSpec {
  std::string name;                // input-file choice, e.g. "mhd_u_bcc"
  std::vector<GroupSpec> groups;   // empty => fields come only from post-steps
  VarRequirement require = {};     // optional extra requirement
};

//! \struct ModuleOutputTable
//! \brief registry row: a physics module, an activeness test, and its list builder.
struct ModuleOutputTable {
  const char* module_name;                           // e.g. "Hydro" (for diagnostics)
  const char* input_block;                           // e.g. "<hydro>" (for diagnostics)
  bool (*is_active)(MeshBlockPack*);                 // is this module constructed?
  std::vector<VarSpec> (*get_vars)(MeshBlockPack*);  // build list (nullptr arrays if
                                                     //   the module is not active)
};

// Per-module builders (each defined in output_vars/<module>_output.cpp)
std::vector<VarSpec> HydroOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> MhdOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> RadOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> AdmOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> Z4cOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> DynGROutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> GravOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> TurbOutputVars(MeshBlockPack* pmbp);
std::vector<VarSpec> ParticleOutputVars(MeshBlockPack* pmbp);

// Helper for tables: derived-group fields <prefix>1..<prefix>n in local slots 0..n-1
std::vector<FieldSpec> NumberedFields(const std::string& prefix, int n);

// Registry and lookup (defined in output_vars/output_vars.cpp)
const std::vector<ModuleOutputTable>& AllModuleTables();
// find 'name' in any module's table; also returns the owning module's registry row
bool FindVarSpec(const std::string& name, MeshBlockPack* pmbp, VarSpec& out,
                 const ModuleOutputTable** owner);

// Derived-variable kernels referenced from module tables (in derived_variables.cpp)
void ComputeHydroVorz(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdVorz(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeHydroVor2(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeHydroSgs(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdVor2(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdJz(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdJ2(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdBmag(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdDivb(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdCurv(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdKJxB(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdCurvPerp(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdJcon(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void SelectMhdJcon(Mesh* pm);   // on_select hook for mhd_jcon
void ComputeMhdSgs(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdDynamoKs(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeHydroAngmom(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdAngmom(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeMhdCartToSph(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeRadCoord(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeRadFluid(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputeRadCoordFluid(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);
void ComputePrtclDens(DvceArray5D<Real>& dv, int base_slot, Mesh* pm);

//----------------------------------------------------------------------------------------
//! \struct OutputParameters
//  \brief container for parameters read from <output> block in the input file by the
//  Outputs constructor.

struct OutputParameters {
  int block_number;
  std::string block_name;
  Real last_time, dt;
  int dcycle;                 // enables outputs every 'dcycle'
  int file_number;
  std::string file_basename;
  std::string file_type;
  std::string file_id;
  std::string variable;
  bool include_gzs;
  int gid;
  bool slice1, slice2, slice3;
  Real slice_x1, slice_x2, slice_x3;
  bool user_hist_only;
  std::string data_format;
  bool contains_derived=false;
  // DBF parameters for coarsened binary:
  // cannot be less than 2 and must be a power of 2 and
  // cannot be greater than shortest meshblock dimension
  int coarsen_factor;
  bool compute_moments; // if true then will compute
  // <q>, <q^2>, <q^3>, <q^4> for each variable q
  // DBF parameters for PDF:
  // number of derived variables (slots in derived_var)
  int n_derived=0;
  std::string variable_2; // DBF: for 2d PDFs
  Real bin_min, bin_max;
  Real bin2_min, bin2_max;
  int nbin=0, nbin2=0;
  bool logscale=true, logscale2=true;
  bool mass_weighted=false;
  bool single_file_per_rank=false; // DBF: parameter for single file per rank
};

//----------------------------------------------------------------------------------------
//! \struct OutputVariableInfo
//  \brief  container for various properties of each output variable

struct OutputVariableInfo {
  std::string label;             // "name" of variable
  int data_index;                // index of variable in device array
  DvceArray5D<Real> *data_ptr;   // ptr to device array containing variable
  // constructor(s)
  OutputVariableInfo(std::string lab, int indx, DvceArray5D<Real> *ptr) :
    label(lab), data_index(indx), data_ptr(ptr) {}
};

//----------------------------------------------------------------------------------------
//! \struct OutputMeshBlockInfo
//  \brief  container for various properties of each output MeshBlock

struct OutputMeshBlockInfo {
  int mb_gid;                        // gid of output MB
  int ois, oie, ojs, oje, oks, oke;  // start/end indices of data to be output on MB
  Real x1min, x1max;  // physical X1 size of output MB
  Real x2min, x2max;  // physical X2 size of output MB
  Real x3min, x3max;  // physical X3 size of output MB
  // constructor
  OutputMeshBlockInfo(int id, int is, int ie, int js, int je, int ks, int ke,
    Real x1min, Real x1max, Real x2min, Real x2max, Real x3min, Real x3max) :
    mb_gid(id), ois(is), oie(ie), ojs(js), oje(je), oks(ks), oke(ke),
    x1min(x1min), x1max(x1max), x2min(x2min), x2max(x2max), x3min(x3min), x3max(x3max) {}
};

//----------------------------------------------------------------------------------------
//! \struct HistoryData
//  \brief  container for history data for different physics modules

struct HistoryData {
  int nhist;
  PhysicsModule physics;
  std::string label[NHISTORY_VARIABLES];
  Real hdata[NHISTORY_VARIABLES];
  bool header_written;
  // constructor
  explicit HistoryData(PhysicsModule name) : physics(name), header_written(false) {}
};

//----------------------------------------------------------------------------------------
//! \struct TrackedParticleData
//! \brief data (tag, pos, vel) output for tracked particles

struct TrackedParticleData {
  int tag;
  Real x,y,z;
  Real vx,vy,vz;
};

//----------------------------------------------------------------------------------------
// \brief abstract base class for different output types (modes/formats); node in
//        std::list of OutputType created & stored in the Outputs class

class OutputType {
 public:
  OutputType(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  virtual ~OutputType() = default;
  // copy constructor and assignment operator
  OutputType(const OutputType& copy_other) = default;
  OutputType& operator=(const OutputType& copy_other) = default;
  // move constructor and assignment operator
  OutputType(OutputType&&) = default;
  OutputType& operator=(OutputType&&) = default;

  // data
  OutputParameters out_params;   // params read from <output> block for this type
  DvceArray5D<Real> derived_var; // array to store output variables computed from u0/b0

  // computes all derived variables (vorticity, current density, ...) for this output by
  // running the kernels registered from module tables. Call this from LoadOutputData().
  void ComputeDerivedOutputs(Mesh *pm);

  // virtual functions may be over-ridden in derived classes
  virtual void LoadOutputData(Mesh *pm);
  virtual void WriteOutputFile(Mesh *pm, ParameterInput *pin) = 0;

  // Functions to detect big endian machine, and to byte-swap 32-bit words.  The vtk
  // legacy format requires data to be stored as big-endian.
  int IsBigEndian() {
    std::int32_t n = 1;
    char *ep = reinterpret_cast<char *>(&n);
    return (*ep == 0); // Returns 1 (true) on a big endian machine
  }
  inline void Swap4Bytes(void *vdat) {
    char tmp, *dat = static_cast<char *>(vdat);
    tmp = dat[0];  dat[0] = dat[3];  dat[3] = tmp;
    tmp = dat[1];  dat[1] = dat[2];  dat[2] = tmp;
  }

 protected:
  // CC output data on host with dims (n,m,k,j,i) except
  // for restarts, where dims are (m,n,k,j,i)
  HostArray5D<Real> outarray;
  HostArray5D<Real> outarray_hyd, outarray_mhd, outarray_rad,
                    outarray_force, outarray_z4c, outarray_adm;
  HostFaceFld4D<Real> outfield;  // FC output field on host
  std::vector<int> noutmbs;   // with MPI, number of output MBs across all ranks
  int noutmbs_min;            // with MPI, minimum number of output MBs across all ranks
  int noutmbs_max;            // with MPI, maximum number of output MBs across all ranks

  // Following vector will be of length (# output MeshBlocks)
  // With slicing, this may not be same as # of MeshBlocks in calculation
  std::vector<OutputMeshBlockInfo> outmbs;

  // Following vector will be of length (# output variables)
  std::vector<OutputVariableInfo> outvars;

 private:
  // derived kernel registered from a module table, writing slots [base_slot, ...)
  struct DerivedKernel { DerivedFn compute; int base_slot; };
  std::vector<DerivedKernel> derived_kernels;
  // expand one VarSpec's fixed fields into outvars (+ register derived kernels)
  void BuildOutvars(const VarSpec& spec, Mesh *pm);
  // look up 'variable' in the module output tables; if found, check its physics
  // requirements, add its fields plus the scalar / dynamical-GR post-steps to outvars
  // and return true
  bool AddTableVariable(const std::string& variable, Mesh *pm);
};


//----------------------------------------------------------------------------------------
//! \class FormattedTableOutput
//  \brief derived OutputType class for formatted table (tabular) data

class FormattedTableOutput : public OutputType {
 public:
  FormattedTableOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \class HistoryOutput
//  \brief derived OutputType class for history data

class HistoryOutput : public OutputType {
 public:
  HistoryOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);

  // vector of length [# of physics modules] containing hdata arrays
  std::vector<HistoryData> hist_data;

  void LoadOutputData(Mesh *pm) override;
  void LoadHydroHistoryData(HistoryData *pdata, Mesh *pm);
  void LoadMHDHistoryData(HistoryData *pdata, Mesh *pm);
  void LoadZ4cHistoryData(HistoryData *pdata, Mesh *pm);
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \class CoarsenedBinaryOutput
//  \brief derived OutputType class for coarsened binary grid data

class CoarsenedBinaryOutput : public OutputType {
 public:
  CoarsenedBinaryOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);

  // void CoarsenVariable(const DvceArray3D<Real>& full_data,
  //                            DvceArray3D<Real>& coarsen_data,
  //                            const int coarsen_factor);
  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \struct PDFData
//  \brief  container for PDF data

struct PDFData {
  int pdf_dimension;
  int nbin, nbin2;
  Kokkos::View<Real*> bins;
  Kokkos::View<Real*> bins2;
  bool bins_written;
  // if logscale is true then this step is the log10 of the step size
  Real step_size, step_size2;
  bool mass_weighted;
  bool logscale, logscale2;

  DvceArray2D<Real> result_; // resulting histogram
  Kokkos::Experimental::ScatterView<Real **, LayoutWrapper> scatter_result;

  PDFData(int dim, int nbinVal, int nbin2Val)
    : pdf_dimension(dim), nbin(nbinVal), nbin2(nbin2Val),
      bins("bins", nbin + 1), bins2("bins2", nbin2 + 1),
      bins_written(false), mass_weighted(false), logscale(false), logscale2(false) {
  }
};

//----------------------------------------------------------------------------------------
//! \class PDFOutput
//  \brief derived OutputType class for pdf data

class PDFOutput : public OutputType {
 public:
  PDFOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);

  PDFData pdf_data;

  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \class MeshVTKOutput
//  \brief derived OutputType class for mesh data in VTK (legacy) format

class MeshVTKOutput : public OutputType {
 public:
  MeshVTKOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \class ParticleVTKOutput
//  \brief derived OutputType class for particle data in VTK (legacy) format

class ParticleVTKOutput : public OutputType {
 public:
  ParticleVTKOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
 protected:
  int npout_thisrank;
  int npout_total;
  HostArray2D<Real> outpart_rdata;
  HostArray2D<int>  outpart_idata;
};

//----------------------------------------------------------------------------------------
//! \class MeshBinaryOutput
//  \brief derived OutputType class for binary mesh data (nbf format in pegasus++)
class MeshBinaryOutput : public OutputType {
 public:
  MeshBinaryOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \class RestartOutput
//  \brief derived OutputType class for restarts

class RestartOutput : public OutputType {
 public:
  RestartOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

// Forward declaration
class CartesianGrid;

//----------------------------------------------------------------------------------------
//! \class CartesianGridOutput
//  \brief derived OutputType class for output on a Cartesian grid
class CartesianGridOutput : public OutputType {
  struct MetaData {
    int cycle;
    float time;
    float center[3];
    float extent[3];
    int numpoints[3];
    bool is_cheb;
    int noutvars;
  };
 public:
  CartesianGridOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  ~CartesianGridOutput();
  //! Interpolate the data on the Cartesian grid and handle MPI communication
  void LoadOutputData(Mesh *pm) override;
  //! Write the data to file
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
 private:
  CartesianGrid *pcart;
  MetaData md;
};

// Forward declaration
class SphericalSurface;

//----------------------------------------------------------------------------------------
//! \class SphericalSurfaceOutput
//  \brief derived OutputType class for output on a spherical surface
class SphericalSurfaceOutput : public OutputType {
 public:
  SphericalSurfaceOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  ~SphericalSurfaceOutput();
  //! Interpolate mesh data onto the spherical surface and handle MPI communication
  void LoadOutputData(Mesh *pm) override;
  //! Write the data to file
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
 private:
  SphericalSurface *psurf;
  int center_tracker;  // compact object to follow, or -1 to stay at a fixed center
  Real xc_off, yc_off, zc_off;  // center offset from the tracked object's position
  bool dump_weights;  // write the quadrature weight of each point to file
};

//----------------------------------------------------------------------------------------
//! \class SphericalShellsOutput
//  \brief derived OutputType class for spherically integrated output over shells
class SphericalShellsOutput : public OutputType {
 public:
  SphericalShellsOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  ~SphericalShellsOutput();
  //! Interpolate and integrate data over spherical shells
  void LoadOutputData(Mesh *pm) override;
  //! Write the integrated data to file
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
 private:
  int nr;                                           // number of radial shells
  Real rmin, rmax;                                  // min and max radii
  bool log_spacing;                                 // use logarithmic spacing
  // if true, r0^2 dOmega; else shell volume weight
  bool surface_integral;
  // interpolation points per axis (1=nearest-cell, -1=full mesh default)
  int ninterp_;
  std::vector<Real> radii;                          // array of shell center radii
  // array of shell face radii (nr+1 values)
  std::vector<Real> radii_faces;
  std::vector<std::unique_ptr<SphericalGrid>> spheres;  // grid for each shell
};

//----------------------------------------------------------------------------------------
//! \class AzimuthalAverageOutput
//  \brief derived OutputType class for phi-averaged output on (r, theta) grid
class AzimuthalAverageOutput : public OutputType {
 public:
  AzimuthalAverageOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  ~AzimuthalAverageOutput();
  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;

 private:
  int nr, ntheta, nphi;
  Real rmin, rmax;
  bool log_spacing;
  bool uniform_theta_;  // true → uniform θ spacing; false → uniform cos(θ)
  std::vector<Real> radii;
  std::vector<Real> theta_grid;
  // SphericalSurface objects are kept only when adaptive=true; otherwise freed
  // after their interpolation tables are copied into the fused arrays below.
  std::vector<std::unique_ptr<SphericalSurface>> surfaces;

  // Fused interpolation tables (all radii concatenated).
  // Layout: flat index = ir * nphi * ntheta + ip * ntheta + it
  // Reduces nr*nout_vars Kokkos kernel launches to nout_vars launches.
  DualArray2D<int>  fused_indcs;   // (total_angles, 4)
  DualArray3D<Real> fused_wghts;   // (total_angles, ninterp, 3)
  int ng_, ninterp_;               // mesh ghost-zone depth; points per axis
  int is_, js_, ks_;               // active-zone start indices (= ng_)
  bool adaptive_;                  // true when AMR is active

  void BuildFusedArrays();          // copy surface tables → fused arrays
};

//----------------------------------------------------------------------------------------
//! \class GeodesicSurfaceOutput
//  \brief derived OutputType class for output on a geodesic grid at a given radius
class GeodesicSurfaceOutput : public OutputType {
 public:
  GeodesicSurfaceOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  ~GeodesicSurfaceOutput();
  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
 private:
  SphericalGrid *pgrid;
  int ninterp_;   // interpolation points per axis (1=nearest-cell, -1=full mesh default)
};

//----------------------------------------------------------------------------------------
//! \class EventLogOutput
//  \brief derived OutputType class for event counter data

class EventLogOutput : public OutputType {
 public:
  EventLogOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);

  // various flags to denote output status
  bool header_written=false;
  bool no_output=true;

  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
};

//----------------------------------------------------------------------------------------
//! \class TrackedParticleOutput
//  \brief derived OutputType class for tracked particle data in binary format

class TrackedParticleOutput : public OutputType {
 public:
  TrackedParticleOutput(ParameterInput *pin, Mesh *pm, OutputParameters oparams);
  void LoadOutputData(Mesh *pm) override;
  void WriteOutputFile(Mesh *pm, ParameterInput *pin) override;
 protected:
  int ntrack;           // total number of tracked particles across all ranks
  int ntrack_thisrank;  // number of tracked particles this rank (guess)
  int npout;            // number of tracked particles to be written this rank
  bool header_written;
  std::vector<int> npout_eachrank;
  HostArray1D<TrackedParticleData> outpart;
};

//----------------------------------------------------------------------------------------
//! \class Outputs
//  \brief root class for all Athena++ outputs. Provides a std::vector of OutputTypes,
//   with each element representing one mode/format of output to be made.

class Outputs {
 public:
  Outputs(ParameterInput *pin, Mesh *pm);
  ~Outputs();

  // use vector of pointers to OutputTypes since it is an abstract base class
  std::vector<OutputType*> pout_list;
};

#endif // OUTPUTS_OUTPUTS_HPP_
