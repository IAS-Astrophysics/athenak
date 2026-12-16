//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file fastflow.cpp
//! \brief Implementation of the apparent horizon finder class
//!        based on the fast-flow algorithm of Gundlach:1997us and Alcubierre:1998rq

#include <math.h> // NAN
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

#include "fastflow.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "compact_object_tracker.hpp"
#include "utils/spherical_harm.hpp"
#include "utils/lagrange_interpolator.hpp"
#include "z4c.hpp"
#include "driver/driver.hpp"
#include "coordinates/cell_locations.hpp"
#include "utils/inline_interpolator.hpp"

//----------------------------------------------------------------------------------------
//! \fn FastFlow::FastFlow(MeshBlockPack *pmbp, ParameterInput * pin, int n)
//! \brief Constructor for FastFlow class.
FastFlow::FastFlow(MeshBlockPack *pmbp, ParameterInput *pin, int n):
  Y0("Y0",1,1), Yc("Yc",1,1), Ys("Ys",1,1),
  dY0dth("dY0dth",1,1), dYcdth("dYcdth",1,1),
  dYsdth("dYsdth",1,1), dYcdph("dYcdph",1,1),
  dYsdph("dYsdph",1,1), dY0dth2("dY0dth2",1,1),
  dYcdth2("dYcdth2",1,1), dYcdthdph("dYcdthdph",1,1),
  dYsdth2("dYsdth2",1,1), dYsdthdph("dYsdthdph",1,1),
  dYcdph2("dYcdph2",1,1), dYsdph2("dYsdph2",1,1),
  a0("a0",1), ac("ac",1), as("as",1),
  rr("rr",1), rr_dth("rr_dth",1), rr_dph("rr_dph",1),
  rho("rho",1), g_interp("g_interp",1,1),
  K_interp("K_interp",1,1), dg_interp("dg_interp",1,1),
  pmbp(pmbp), pin(pin) {
  nh = n; // The n-th horizon
  std::string n_str = std::to_string(nh);

  // Read parameter input variables.
  nhorizon = pin->GetOrAddInteger("fastflow", "num_horizons", 1); // Number of horizons
  ntheta = pin->GetOrAddInteger("fastflow", "ntheta", 5); // Number of points theta

  lmax = pin->GetOrAddInteger("fastflow", "lmax", 4);
  lmax1 = lmax + 1;

  // Flow parameters
  flow_iterations = pin->GetOrAddInteger("fastflow", "flow_iterations_" + n_str, 100);
  flow_alpha_beta_const = pin->GetOrAddReal("fastflow",
                                            "flow_alpha_beta_const_" + n_str, 1.0);
  flow_function = pin->GetOrAddString("fastflow", "flow", "standard");
  if (flow_function.compare("expansion") == 0) {
    flowflag = 1;
  } else if (flow_function.compare("standard") == 0) {
    flowflag = 2;
  } else if (flow_function.compare("shear") == 0) {
    flowflag = 3;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << "Invalid flow function specified!\n"
                 "(Options are expansion, standard, shear)" << std::endl;
    exit(EXIT_FAILURE);
  }

  // Convergence parameters
  hmean_max = pin->GetOrAddReal("fastflow", "hmean_max_" + n_str, 100.);
  mass_tol = pin->GetOrAddReal("fastflow", "mass_tol_" + n_str, 1e-3);
  spec_tol = pin->GetOrAddReal("fastflow", "spec_tol_" + n_str, 1e-5);
  hrms_tol = pin->GetOrAddReal("fastflow", "hrms_tol_" + n_str, 1e-1);
  hrms_rel_tol = pin->GetOrAddReal("fastflow", "hrms_rel_tol_" + n_str, 1e-3);
  hrms_rel_skip = pin->GetOrAddReal("fastflow", "hrms_rel_skip_" + n_str, 1e-4);

  // Step size control
  std::string sr = pin->GetOrAddString("fastflow", "step_rule_" + n_str, "monotone");
  if (sr == "fixed") {
    step_rule = StepRule::fixed;
  } else if (sr == "monotone") {
    step_rule = StepRule::monotone;
  } else if (sr == "bb1") {
    step_rule = StepRule::bb1;
  } else if (sr == "bb2") {
    step_rule = StepRule::bb2;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Unknown fastflow/step_rule_" << n_str << " = '" << sr
              << "' (fixed, monotone, bb1, bb2)" << std::endl;
    exit(EXIT_FAILURE);
  }
  alpha_min = pin->GetOrAddReal("fastflow", "alpha_min_" + n_str, 0.1);
  alpha_max = pin->GetOrAddReal("fastflow", "alpha_max_" + n_str, 4.0);
  alpha_grow = pin->GetOrAddReal("fastflow", "alpha_grow_" + n_str, 1.1);
  alpha_shrink = pin->GetOrAddReal("fastflow", "alpha_shrink_" + n_str, 0.5);

  // Stagnation detection
  stagnation_detect = pin->GetOrAddBoolean("fastflow", "stagnation_detect_" + n_str,
                                           true);
  stagnation_window = pin->GetOrAddInteger("fastflow", "stagnation_window_" + n_str, 8);
  stagnation_improvement_frac = pin->GetOrAddReal("fastflow",
                                "stagnation_improvement_frac_" + n_str, 0.1);
  stagnation_warmup = pin->GetOrAddInteger("fastflow", "stagnation_warmup_" + n_str, 5);

  // Mode ramp (continuation in lmax), -1 disables
  mode_ramp_lmin = pin->GetOrAddInteger("fastflow", "mode_ramp_lmin_" + n_str, -1);
  mode_ramp_iters_per_step = pin->GetOrAddInteger("fastflow",
                             "mode_ramp_iters_per_step_" + n_str, 2);
  mode_ramp_modes_per_step = pin->GetOrAddInteger("fastflow",
                             "mode_ramp_modes_per_step_" + n_str, 2);
  if (mode_ramp_lmin < 0 || mode_ramp_lmin > lmax) mode_ramp_lmin = lmax;
  if (mode_ramp_iters_per_step < 1) mode_ramp_iters_per_step = 1;
  if (mode_ramp_modes_per_step < 1) mode_ramp_modes_per_step = 1;

  // Retries with rescaled initial radius
  auto_retry = pin->GetOrAddBoolean("fastflow", "auto_retry_" + n_str, true);
  max_retries = pin->GetOrAddInteger("fastflow", "max_retries_" + n_str, 5);
  retry_shrink = pin->GetOrAddReal("fastflow", "retry_shrink_" + n_str, 0.5);
  retry_grow = pin->GetOrAddReal("fastflow", "retry_grow_" + n_str, 2.0);
  if (!(retry_shrink > 0.0 && retry_shrink < 1.0) || !(retry_grow > 1.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "fastflow/retry_shrink_" << n_str << " must be in (0,1)"
              << " and retry_grow_" << n_str << " > 1" << std::endl;
    exit(EXIT_FAILURE);
  }
  max_retries = std::min(std::max(max_retries, 0), 32);

  propagate_iter_coefficients = pin->GetOrAddBoolean("fastflow",
                                "propagate_iter_coefficients", true);

  // Output booleans
  verbose = pin->GetOrAddBoolean("fastflow", "verbose", false);
  output_ylm = pin->GetOrAddBoolean("fastflow", "output_ylm", false);
  output_grid = pin->GetOrAddBoolean("fastflow", "output_grid", false);

  root = pin->GetOrAddInteger("fastflow", "mpi_root", 0);
  merger_distance = pin->GetOrAddReal("fastflow", "merger_distance", 0.1);

  // Initial guess
  initial_radius = pin->GetOrAddReal("fastflow", "initial_radius_" + n_str, 1.0);
  rr_min = -1.0;

  expand_guess = pin->GetOrAddReal("fastflow", "expand_guess", 1.0);

  // If surface was found prior to checkpoint, read it as warm-up guess
  last_a0 = pin->GetOrAddReal("fastflow", "last_a0_" + n_str, -1.0);
  ah_found = pin->GetOrAddBoolean("fastflow", "ah_found_a0_" + n_str, false);
  time_first_found = pin->GetOrAddReal("fastflow", "time_first_found_" + n_str, -1.0);

  // Auto excision trigger.  The latch is per-horizon runtime state and is persisted
  // here alongside the other horizon state; the knobs driving it are excision policy
  // and live in <coord> next to excision_scheme and freeze_excision.
  ah_excise_ready = pin->GetOrAddBoolean("fastflow", "ah_excise_ready_"+n_str, false);

  // These knobs used to live in <fastflow>.  Reject the old spelling rather than let it
  // silently fall back to the defaults: excise_auto would revert to false, starting
  // excision at the first horizon find -- and, with coord/freeze_excision, latching the
  // region there.  Old restart files carry the parfile, so this also catches restarts.
  const char *moved[] = {"excise_auto", "excise_settle_rrate",
                         "excise_settle_hrms", "excise_settle_count"};
  for (const char *par : moved) {
    if (pin->DoesParameterExist("fastflow", par)) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "fastflow/" << par << " has moved to coord/" << par
                << std::endl;
      exit(EXIT_FAILURE);
    }
  }

  excise_settle_rrate = pin->GetOrAddReal("coord", "excise_settle_rrate", 1.0e-3);
  excise_settle_hrms  = pin->GetOrAddReal("coord", "excise_settle_hrms", 5.0e-3);
  excise_settle_count = pin->GetOrAddInteger("coord", "excise_settle_count", 5);
  settle_prev_time = -1.0;
  settle_prev_radius = -1.0;
  settle_streak = 0;
  // excise_auto=false (default) disables the settle-based trigger: the horizon
  // is marked excise-ready from the start, so excision begins as soon as it is
  // found. Set excise_auto=true to wait until the horizon has settled.
  excise_auto = pin->GetOrAddBoolean("coord", "excise_auto", false);
  if (!excise_auto) { ah_excise_ready = true; }

  // Frozen excision region: latch and snapshot, both persisted across restarts.
  ah_frozen = pin->GetOrAddBoolean("fastflow", "ah_frozen_" + n_str, false);
  frozen_center[0] = pin->GetOrAddReal("fastflow", "frozen_center_x_" + n_str, 0.0);
  frozen_center[1] = pin->GetOrAddReal("fastflow", "frozen_center_y_" + n_str, 0.0);
  frozen_center[2] = pin->GetOrAddReal("fastflow", "frozen_center_z_" + n_str, 0.0);
  frozen_radius = pin->GetOrAddReal("fastflow", "frozen_radius_" + n_str, -1.0);

  // Center
  center[0] = pin->GetOrAddReal("fastflow", "center_x_" + n_str, 0.0);
  center[1] = pin->GetOrAddReal("fastflow", "center_y_" + n_str, 0.0);
  center[2] = pin->GetOrAddReal("fastflow", "center_z_" + n_str, 0.0);

  // Punctures
  npunct = pin->GetOrAddInteger("fastflow", "npunct", 0); // Number of punctures
  use_puncture = pin->GetOrAddInteger("fastflow", "use_puncture_" + n_str, -1);

  if (use_puncture >= 0) {
    // Center is determined on the fly during the initial guess
    // to follow the chosen puncture.
    if (use_puncture >= npunct) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl
              << " : punc = " << use_puncture << " > npunct = " << npunct << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  wait_until_punc_are_close = pin->GetOrAddBoolean("fastflow",
                                            "wait_until_punc_are_close_" + n_str, 0);
  use_puncture_massweighted_center = pin->GetOrAddBoolean("fastflow",
                                     "use_puncture_massweighted_center_" + n_str, 0);

  // Timer
  start_time = pin->GetOrAddReal("fastflow", "start_time_" + n_str,
                                                 std::numeric_limits<double>::max());
  stop_time = pin->GetOrAddReal("fastflow", "stop_time_" + n_str, -1.0);

  // Grid and quadrature weights.
  gl_grid = new GaussLegendreGrid(pmbp, ntheta, 1.0); // unit-sphere
  nangles = gl_grid->nangles;

  // Points for spherical harmonics l >= 1.
  lmpoints = lmax1 * lmax1;

  // Reallocate for the coefficients.
  Kokkos::realloc(a0, lmax1);
  Kokkos::realloc(ac, lmpoints);
  Kokkos::realloc(as, lmpoints);

  // Reallocate for the spherical harmonics.
  // The spherical grid is the same for all surfaces.
  Kokkos::realloc(Y0, nangles, lmax1);
  Kokkos::realloc(Yc, nangles, lmpoints);
  Kokkos::realloc(Ys, nangles, lmpoints);

  Kokkos::realloc(dY0dth, nangles, lmax1);
  Kokkos::realloc(dYcdth, nangles, lmpoints);
  Kokkos::realloc(dYsdth, nangles, lmpoints);
  Kokkos::realloc(dYcdph, nangles, lmpoints);
  Kokkos::realloc(dYsdph, nangles, lmpoints);

  Kokkos::realloc(dY0dth2, nangles, lmax1);
  Kokkos::realloc(dYcdth2, nangles, lmpoints);
  Kokkos::realloc(dYcdthdph, nangles, lmpoints);
  Kokkos::realloc(dYsdth2, nangles, lmpoints);
  Kokkos::realloc(dYsdthdph, nangles, lmpoints);
  Kokkos::realloc(dYcdph2, nangles, lmpoints);
  Kokkos::realloc(dYsdph2, nangles, lmpoints);

  ComputeSphericalHarmonics();

  // Fields on the sphere.
  Kokkos::realloc(rr, nangles);
  Kokkos::realloc(rr_dth, nangles);
  Kokkos::realloc(rr_dph, nangles);

  // Allocate the arrays holding the interpolated values.
  Kokkos::realloc(g_interp, (NSPMETRIC), nangles);
  Kokkos::realloc(K_interp, (NEXCURV), nangles);
  Kokkos::realloc(dg_interp, (NDRVSSPMETRIC), nangles);

  // Array computed in surface integrals.
  Kokkos::realloc(rho, nangles);

  // Flag points existing on this mesh.
  Kokkos::realloc(havepoint, nangles);

  last_shape.assign(lmax1 + 2*lmpoints, 0.0);
  LoadShape();

  // Initialize horizon properties to NAN.
  for (int v = 0; v < hnvar; ++v) {
    ah_prop[v] = NAN;
  }

  // Prepare output
  ofname_summary = pin->GetString("job", "basename") + ".";
  ofname_summary += pin->GetOrAddString("fastflow", "horizon_file_summary_" + n_str,
                                                          "horizon_summary_" + n_str);
  ofname_summary += ".txt";

  ofname_shape = pin->GetString("job", "basename") + ".";
  ofname_shape += pin->GetOrAddString("fastflow", "horizon_file_shape_" + n_str,
                                                            "horizon_shape_" + n_str);
  ofname_shape += ".txt";

  if (verbose) {
    ofname_verbose = pin->GetString("job", "basename") + ".";
    ofname_verbose += pin->GetOrAddString("fastflow", "horizon_verbose_" + n_str,
                                                          "horizon_verbose_" + n_str);
    ofname_verbose += ".txt";
  }

  if (output_ylm) {
    ofname_ylm = pin->GetString("job", "basename") + ".";
    ofname_ylm += pin->GetOrAddString("fastflow", "horizon_ylm_" + n_str,
                                                              "horizon_ylm_" + n_str);
    ofname_ylm += ".txt";
  }

  if (output_grid) {
    ofname_grid = pin->GetString("job", "basename") + ".";
    ofname_grid += pin->GetOrAddString("fastflow", "horizon_grid_" + n_str,
                                                             "horizon_grid_" + n_str);
    ofname_grid += ".txt";
  }

  #if MPI_PARALLEL_ENABLED
    ioproc = (root == global_variable::my_rank);
  #else
    ioproc = true;
  #endif

  if (ioproc) {
    // Summary file
    bool new_file = true;
    if (access(ofname_summary.c_str(), F_OK) == 0) {
      new_file = false;
    }
    pofile_summary = fopen(ofname_summary.c_str(), "a");
    if (NULL == pofile_summary) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_summary << "' for writing!" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (new_file) {
      fprintf(pofile_summary, "# 1:iter 2:time 3:mass 4:Sx 5:Sy 6:Sz 7:S 8:area "
                               "9:hrms 10:hmean 11:meanradius 12:minradius "
                               "13:mass_irr 14:chi 15:exit_code 16:num_iters "
                               "17:spec_resid\n");
      fflush(pofile_summary);
    }

    // Shape file: open once and keep open (closed in the destructor), like the
    // summary/verbose files. Opening in append mode ("a") preserves existing
    // contents on restart. This avoids a per-write fopen(), which can fail
    // transiently on a busy parallel filesystem and abort a long run.
    pofile_shape = fopen(ofname_shape.c_str(), "a");
    if (NULL == pofile_shape) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << ofname_shape << "' for writing! "
            << std::strerror(errno) << std::endl;
      exit(EXIT_FAILURE);
    }

    if (output_grid) {
      pofile_grid = fopen(ofname_grid.c_str(), "w");
      if (NULL == pofile_grid) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_grid << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }

      // Header
      fprintf(pofile_grid, "# 1:Theta\t2:Phi\t3:Weight\n");

      // Print grid to the output file.
      for (int p = 0; p < nangles; ++p) {
        const Real theta = gl_grid->polar_pos.h_view(p,0);
        const Real phi   = gl_grid->polar_pos.h_view(p,1);
        const Real weight = gl_grid->int_weights.h_view(p);
        fprintf(pofile_grid, "%.15e %.15e %.15e\n", theta, phi, weight);
      }
      fclose(pofile_grid);
    }

    if (output_ylm) {
      pofile_ylm = fopen(ofname_ylm.c_str(), "w");
      if (NULL == pofile_ylm) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
          << std::endl
          << "Could not open file '" << pofile_ylm << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }

      // Header
      fprintf(pofile_ylm, "# 1:Theta\t2:Phi\t3:l\t4:m\t5:Y0\t6:Yc\t7:Ys\t8:dY0dth\t"
                   "9:dYcdth\t10:dYsdth\t11:dYcdphi\t12:dYsdphi\t13:dY0dth2\t"
                   "14:dYcdth2\t15:dYsdth2\t16:dYcdph2\t17:dYsdph2\t18:dYcdthdphi\t"
                   "19:dYsdthdphi\n");

      for (int l = 0; l <= lmax; ++l) {
        for (int m = 0; m <= l; ++m) {
          for (int p = 0; p < nangles; ++p) {
            const Real theta = gl_grid->polar_pos.h_view(p,0);
            const Real phi   = gl_grid->polar_pos.h_view(p,1);

            if (m == 0) {
              fprintf(pofile_ylm, "%.15e %.15e %d %d %.15e %.15e %.15e %.15e %.15e %.15e"
                                "%.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e\n",
                      theta, phi, l, m, Y0.h_view(p,l), 0.0, 0.0,
                      dY0dth.h_view(p,l), 0.0, 0.0, 0.0, 0.0,
                      dY0dth2.h_view(p,l), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            } else {
              const int l1 = lmindex(l,m,lmax);
              fprintf(pofile_ylm, "%.15e %.15e %d %d %.15e %.15e %.15e %.15e %.15e %.15e"
                                "%.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e\n",
                      theta, phi, l, m,
                      0.0,
                      Yc.h_view(p,l1),
                      Ys.h_view(p,l1),
                      0.0,
                      dYcdth.h_view(p,l1),
                      dYsdth.h_view(p,l1),
                      dYcdph.h_view(p,l1),
                      dYsdph.h_view(p,l1),
                      0.0,
                      dYcdth2.h_view(p,l1),
                      dYsdth2.h_view(p,l1),
                      dYcdph2.h_view(p,l1),
                      dYsdph2.h_view(p,l1),
                      dYcdthdph.h_view(p,l1),
                      dYsdthdph.h_view(p,l1)
                      );
            }
          }
        }
      }
      fclose(pofile_ylm);
    }

    if (verbose) {
      pofile_verbose = fopen(ofname_verbose.c_str(), "a");
      if (NULL == pofile_verbose) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
            << std::endl
            << "Could not open file '" << pofile_verbose << "' for writing!" << std::endl;
        exit(EXIT_FAILURE);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::FastFlow()
//! \brief Destructor for FastFlow class
FastFlow::~FastFlow() {
  // Delete Gauss-Legendre grid
  delete gl_grid;

  // Close files
  if (ioproc) {
    fclose(pofile_summary);
    fclose(pofile_shape);
    if (verbose) {
      fclose(pofile_verbose);
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::Write(int iter, Real time)
//! \brief Output summary and shape file, for each horizon.
void FastFlow::Write(int iter, Real time) {
  if (ioproc) {
    if ((time < start_time) || (time > stop_time)) return;
    if (wait_until_punc_are_close && !(PuncAreClose())) return;

    // Summary file
    fprintf(pofile_summary, "%d %g ", iter, time);
    fprintf(pofile_summary, "%.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e %.15e",
        ah_prop[hmass],
        ah_prop[hSx],
        ah_prop[hSy],
        ah_prop[hSz],
        ah_prop[hS],
        ah_prop[harea],
        ah_prop[hhrms],
        ah_prop[hhmean],
        ah_prop[hmeanradius],
        ah_prop[hminradius]);
    fprintf(pofile_summary, " %.15e %.15e %d %d %.15e\n",
        ah_prop[hmass_irr], ah_prop[hchi], static_cast<int>(last_exit),
        fastflow_iter + 1, spec_resid_last);
    fflush(pofile_summary);

    if (ah_found) {
      // Shape file (coefficients). File is opened once in the constructor and
      // kept open, so here we only append and flush.
      fprintf(pofile_shape, "# iter = %d, Time = %g\n",iter,time);
      for (int l = 0; l <= lmax; l++) {
        fprintf(pofile_shape,"%e ", a0.h_view(l));

        for (int m = 1; m <= l; m++) {
          int l1 = lmindex(l,m,lmax);
          fprintf(pofile_shape,"%e ",ac.h_view(l1));
          fprintf(pofile_shape,"%e ",as.h_view(l1));
        }
      }
      fprintf(pofile_shape,"\n");
      fflush(pofile_shape);
    }
  }

  // This is needed on all ranks.
  if (ah_found && (time_first_found < 0)) {
    std::string parname {"time_first_found_" + std::to_string(nh)};
    time_first_found = time;
    pin->SetReal("fastflow", parname, time_first_found);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::Find(int iter, Real time)
//! \brief Search for the horizons, retrying with a rescaled initial radius on failure.
void FastFlow::Find(int iter, Real time) {
  if ((time < start_time) || (time > stop_time)) return;
  if (wait_until_punc_are_close && !(PuncAreClose())) return;
  if (verbose && ioproc) {
    fprintf(pofile_verbose, "time=%.4f, cycle=%d\n", time, iter);
  }

  static constexpr int alt_dir[3] = {-1, +1, -1};
  Real factor = 1.0;
  int alt_idx = 0;
  bool was_warm = false;
  const int max_attempts = (auto_retry ? max_retries : 0) + 1;

  for (int attempt = 0; attempt < max_attempts; ++attempt) {
    // A failed warm start is first retried from the unscaled cold guess.
    if (attempt > 0 && !was_warm) {
      // Sign of the mean expansion tells on which side of the horizon we were.
      int dir;
      if (last_exit == ExitCode::mass_collapse) {
        dir = +1;
      } else if (Kokkos::isfinite(hmean_last) && hmean_last != 0.0) {
        dir = (hmean_last < 0.0) ? +1 : -1;
      } else if (last_exit == ExitCode::not_finite ||
                 last_exit == ExitCode::hmean_diverged) {
        dir = -1;
      } else {
        dir = alt_dir[alt_idx++ % 3];
      }
      factor *= (dir < 0) ? retry_shrink : retry_grow;
    }
    if (attempt > 0 && verbose && ioproc) {
      fprintf(pofile_verbose, "Retry %d/%d (last exit %d, radius factor %.4e)\n",
              attempt, max_retries, static_cast<int>(last_exit), factor);
    }

    was_warm = InitialGuess(attempt > 0, factor);
    FastFlowLoop(was_warm && propagate_iter_coefficients);
    if (last_exit == ExitCode::success) break;
  }

  // Retain the found shape in restart: this serves as primary ini. guess.
  pin->SetBoolean("fastflow", "ah_found_a0_" + std::to_string(nh), ah_found);
  if (ah_found) {
    pin->SetReal("fastflow", "last_a0_" + std::to_string(nh), last_a0);
    SaveShape();

    // Auto-detect when the black hole has finished forming: the horizon must
    // have stopped growing (small relative change of the mean coordinate radius)
    // and be smooth (low hrms) for excise_settle_count consecutive finds. Once
    // that holds, latch ah_excise_ready so horizon excision may begin. All
    // quantities used here (ah_prop, time) are consistent across MPI ranks, and
    // the latch is persisted into restarts. It never un-latches.
    if (!ah_excise_ready) {
      Real R = ah_prop[hmeanradius];
      bool smooth = (ah_prop[hhrms] < excise_settle_hrms);
      bool slow = false;
      if (settle_prev_radius > 0.0 && R > 0.0 && time > settle_prev_time) {
        Real rrate = fabs(R - settle_prev_radius)
                     / ((time - settle_prev_time) * R);
        slow = (rrate < excise_settle_rrate);
      }
      settle_streak = (slow && smooth) ? (settle_streak + 1) : 0;
      settle_prev_time = time;
      settle_prev_radius = R;
      if (settle_streak >= excise_settle_count) {
        ah_excise_ready = true;
        pin->SetBoolean("fastflow", "ah_excise_ready_" + std::to_string(nh),
                        ah_excise_ready);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::FreezeExcisionRegion(Real time)
//! \brief Latch the excision region at the current horizon center and minimum radius.
//! Called from Coordinates::UpdateExcisionMasks when coord/freeze_excision is set.  The
//! snapshot is persisted into restarts and never re-taken.  All quantities used are
//! identical across MPI ranks, so every rank latches the same values in the same cycle.
void FastFlow::FreezeExcisionRegion(Real latch_time) {
  if (ah_frozen) return;

  frozen_center[0] = center[0];
  frozen_center[1] = center[1];
  frozen_center[2] = center[2];
  frozen_radius = rr_min;
  ah_frozen = true;

  std::string n_str = std::to_string(nh);
  pin->SetBoolean("fastflow", "ah_frozen_" + n_str, ah_frozen);
  pin->SetReal("fastflow", "frozen_center_x_" + n_str, frozen_center[0]);
  pin->SetReal("fastflow", "frozen_center_y_" + n_str, frozen_center[1]);
  pin->SetReal("fastflow", "frozen_center_z_" + n_str, frozen_center[2]);
  pin->SetReal("fastflow", "frozen_radius_" + n_str, frozen_radius);

  if (global_variable::my_rank == 0) {
    std::cout << "### Excision region frozen for horizon " << nh
              << " at time = " << latch_time
              << ": center = (" << frozen_center[0] << ", " << frozen_center[1] << ", "
              << frozen_center[2] << "), radius = " << frozen_radius << std::endl;
  }
}

//----------------------------------------------------------------------------------------
//! \fn bool FastFlow::InitialGuess(bool cold, Real radius_factor)
//! \brief Initial guess for spectral coefs of horizon n. Returns true on a warm start.
bool FastFlow::InitialGuess(bool cold, Real radius_factor) {
  if (use_puncture >= 0) {
    center[0] = pmbp->pz4c->ptracker[use_puncture]->GetPos(0);
    center[1] = pmbp->pz4c->ptracker[use_puncture]->GetPos(1);
    center[2] = pmbp->pz4c->ptracker[use_puncture]->GetPos(2);
  }
  if (use_puncture_massweighted_center) {
    PuncWeightedMassCentralPoint(&center[0], &center[1], &center[2]);
  }

  Kokkos::deep_copy(a0.h_view, 0.0);
  Kokkos::deep_copy(ac.h_view, 0.0);
  Kokkos::deep_copy(as.h_view, 0.0);

  const bool warm = !cold && ah_found && last_a0 > 0;
  if (warm) {
    if (propagate_iter_coefficients) {
      UnpackCoefficients(last_shape);
    } else {
      a0.h_view(0) = last_a0;
    }
    a0.h_view(0) *= expand_guess;
  } else if (use_puncture >= 0) {
    // For single BH in isotropic coordinates: horizon radius=m/2
    // but make sure it can surround all punctures comfortably, i.e.
    // make radius a bit larger than half the distance between any of the punctures
    Real largedist = PuncMaxDistance(use_puncture);
    Real mass = pmbp->pz4c->ptracker[use_puncture]->GetMass();
    a0.h_view(0) = Kokkos::sqrt(4.0 * M_PI) * radius_factor *
                   Kokkos::fmax(0.5 * mass, Kokkos::fmin(mass, 0.5 * largedist));
  } else {
    a0.h_view(0) = Kokkos::sqrt(4.0 * M_PI) * radius_factor * initial_radius;
  }

  a0.template modify<HostMemSpace>();
  a0.template sync<DevExeSpace>();
  ac.template modify<HostMemSpace>();
  ac.template sync<DevExeSpace>();
  as.template modify<HostMemSpace>();
  as.template sync<DevExeSpace>();
  return warm;
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::PackCoefficients / UnpackCoefficients
//! \brief Flat coefficient layout [a0 | ac | as], matching the projection buffer.
void FastFlow::PackCoefficients(std::vector<Real> &v) const {
  for (int l = 0; l < lmax1; ++l) v[l] = a0.h_view(l);
  for (int i = 0; i < lmpoints; ++i) {
    v[lmax1 + i] = ac.h_view(i);
    v[lmax1 + lmpoints + i] = as.h_view(i);
  }
}

void FastFlow::UnpackCoefficients(const std::vector<Real> &v) {
  for (int l = 0; l < lmax1; ++l) a0.h_view(l) = v[l];
  for (int i = 0; i < lmpoints; ++i) {
    ac.h_view(i) = v[lmax1 + i];
    as.h_view(i) = v[lmax1 + lmpoints + i];
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::SaveShape / LoadShape
//! \brief Store the last found shape in the parameter file (and thus in restarts).
void FastFlow::SaveShape() {
  std::ostringstream os;
  os.precision(12);
  os << std::scientific;
  for (int l = 0; l <= lmax; ++l) {
    os << (l ? "," : "") << last_shape[l];
  }
  for (int l = 1; l <= lmax; ++l) {
    for (int m = 1; m <= l; ++m) {
      const int l1 = lmindex(l, m, lmax);
      os << "," << last_shape[lmax1 + l1] << "," << last_shape[lmax1 + lmpoints + l1];
    }
  }
  pin->SetString("fastflow", "last_shape_" + std::to_string(nh), os.str());
}

void FastFlow::LoadShape() {
  std::string str = pin->GetOrAddString("fastflow", "last_shape_" + std::to_string(nh),
                                        "");
  std::vector<Real> vals;
  std::istringstream is(str);
  std::string tok;
  while (std::getline(is, tok, ',')) vals.push_back(std::stod(tok));

  std::fill(last_shape.begin(), last_shape.end(), 0.0);
  if (static_cast<int>(vals.size()) == lmax1 + lmax * lmax1) {
    int n = 0;
    for (int l = 0; l <= lmax; ++l) last_shape[l] = vals[n++];
    for (int l = 1; l <= lmax; ++l) {
      for (int m = 1; m <= l; ++m) {
        const int l1 = lmindex(l, m, lmax);
        last_shape[lmax1 + l1] = vals[n++];
        last_shape[lmax1 + lmpoints + l1] = vals[n++];
      }
    }
  } else if (last_a0 > 0) {
    last_shape[0] = last_a0;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::MetricInterp(MeshBlock *pmb)
//! \brief Interpolate metric, extrinsic curvature and metric derivatives on surface n.
//!        Flag here the surface points contained (on this rank).
//!
//!        The metric derivatives are taken analytically from the Lagrange interpolant of
//!        the ADM metric rather than from a finite-differenced grid array. The latter can
//!        only be evaluated on MeshBlock interiors (a centred stencil does not fit in the
//!        ghosts), while the interpolation stencil of a surface point sitting close to a
//!        MeshBlock face reaches up to NGHOST cells into the ghost zones -- which for
//!        such an array are never filled by any exchange. u_adm, by contrast, is set
//!        over the full ghosted range by Z4cToADM(), so every value read here is valid.
template <int NGHOST>
void FastFlow::MetricInterp() {
  // In MetricInterp() we'll flag the surface points on this mesh
  // default to 0 (no points).
  Kokkos::deep_copy(havepoint.d_view, 0.0);

  // Set metric interpolated on the surface to 0.0.
  Kokkos::deep_copy(g_interp, 0.0);
  Kokkos::deep_copy(K_interp, 0.0);
  Kokkos::deep_copy(dg_interp, 0.0);

  // Set some necessary variables used
  // for the interpolation.
  int nmb = pmbp->nmb_thispack;
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  const Real xc = center[0];
  const Real yc = center[1];
  const Real zc = center[2];

  // Explicitely capture the variables for the Kokkos kernel.
  auto &polar_pos = gl_grid->polar_pos;
  auto &u_adm = pmbp->padm->u_adm;
  auto &gi_ = g_interp;
  auto &Ki_ = K_interp;
  auto &dgi_ = dg_interp;
  auto &havepoint_ = havepoint;
  auto &rr_ = rr;

  // Resolve the host pointers on the
  // ADM indices.
  int gind[NSPMETRIC] = {
    pmbp->padm->I_ADM_GXX,
    pmbp->padm->I_ADM_GXY,
    pmbp->padm->I_ADM_GXZ,
    pmbp->padm->I_ADM_GYY,
    pmbp->padm->I_ADM_GYZ,
    pmbp->padm->I_ADM_GZZ
  };

  int Kind[NEXCURV] = {
    pmbp->padm->I_ADM_KXX,
    pmbp->padm->I_ADM_KXY,
    pmbp->padm->I_ADM_KXZ,
    pmbp->padm->I_ADM_KYY,
    pmbp->padm->I_ADM_KYZ,
    pmbp->padm->I_ADM_KZZ
  };

  par_for("FastFlow_interpolate", DevExeSpace(), 0, nangles-1,
  KOKKOS_LAMBDA(int p) {
    Real theta = polar_pos.d_view(p,0);
    Real phi = polar_pos.d_view(p,1);

    // Global coordinates of the surface.
    Real pos[3];
    Real x = xc + rr_(p) * Kokkos::sin(theta) * Kokkos::cos(phi);
    Real y = yc + rr_(p) * Kokkos::sin(theta) * Kokkos::sin(phi);
    Real z = zc + rr_(p) * Kokkos::cos(theta);
    pos[0] = x;
    pos[1] = y;
    pos[2] = z;

    // Compute interpolation indices and weights (inline).
    auto ind_and_wghts = IndicesAndWeights<NGHOST>(indcs, size, pos, nmb);

    // Set havepoint flag.
    havepoint_.d_view(p) = ind_and_wghts.point_exist;
    if (ind_and_wghts.point_exist) {
      // Metric
      for (int a = 0; a < NSPMETRIC; ++a) {
        gi_(a,p) = InterpolateLagrange<NGHOST>(u_adm, gind[a], indcs, ind_and_wghts);
      }

      // Extrinsic curvature
      for (int b = 0; b < NEXCURV; ++b) {
        Ki_(b,p) = InterpolateLagrange<NGHOST>(u_adm, Kind[b], indcs, ind_and_wghts);
      }

      // Metric derivatives, obtained by differentiating the same Lagrange
      // interpolant used above. Ordering matches SpatialMetricDrvsIndex:
      // component `a` of the derivative along `d` sits at d*NSPMETRIC + a.
      for (int d = 0; d < 3; ++d) {
        for (int a = 0; a < NSPMETRIC; ++a) {
          dgi_(d*NSPMETRIC + a,p) = InterpolateLagrangeDeriv<NGHOST>(u_adm, gind[a],
                                                                    indcs, ind_and_wghts,
                                                                    d);
        }
      }
    }
  });

  // Sync back to host.
  havepoint.template modify<DevExeSpace>();
  havepoint.template sync<HostMemSpace>();
}
template void FastFlow::MetricInterp<2>();
template void FastFlow::MetricInterp<3>();
template void FastFlow::MetricInterp<4>();

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::RecomputeABfac(Real alpha, Real *ABfac)
//! \brief Flow weights A/(1 + B l(l+1)) with beta = alpha/2.
void FastFlow::RecomputeABfac(Real alpha, Real *ABfac) const {
  const Real beta = 0.5 * alpha;
  const Real A = alpha / (lmax * lmax1) + beta;
  const Real B = beta / alpha;
  for (int l = 0; l <= lmax; l++) {
    ABfac[l] = A / (1.0 + B * l * (l + 1));
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::ProjectExpansion(Real *spec0, Real *specc, Real *specs)
//! \brief Local (this rank) projection of rho onto the spherical harmonics.
void FastFlow::ProjectExpansion(Real *spec0, Real *specc, Real *specs) {
  for (int p = 0; p < nangles; p++) {
    if (!havepoint.h_view(p)) continue;

    const Real drho = gl_grid->int_weights.h_view(p) * rho.h_view(p);

    for (int l = 0; l <= lmax; l++) {
      spec0[l] += drho * Y0.h_view(p,l);

      for (int m = 1; m <= l; m++) {
        int l1 = lmindex(l,m,lmax);
        specc[l1] += drho * Yc.h_view(p,l1);
        specs[l1] += drho * Ys.h_view(p,l1);
      }
    }
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::FastFlowLoop(bool warm)
//! \brief Fast Flow loop for horizon n.
void FastFlow::FastFlowLoop(bool warm) {
  ah_found = false;
  spec_resid_last = -1.0;
  last_exit = ExitCode::max_iters;

  Real meanradius = a0.h_view(0) / Kokkos::sqrt(4.0*M_PI);
  Real mass = 0;
  Real mass_prev = 0;
  Real area = 0;
  Real hrms = 0;
  Real hrms_prev = -1.0;
  Real hrms_best = std::numeric_limits<Real>::infinity();
  Real spec_best = std::numeric_limits<Real>::infinity();
  int iters_no_improve = 0;
  Real hmean = 0;
  hmean_last = 0.0;
  Real Sx = 0;
  Real Sy = 0;
  Real Sz = 0;
  Real S = 0;
  bool failed = false;

  if (verbose && ioproc) {
    fprintf(pofile_verbose, "\nSearching for horizon %d\n", nh);
    fprintf(pofile_verbose, "center = (%f, %f, %f)\n", center[0], center[1], center[2]);
    fprintf(pofile_verbose, "r_mean = %f\n", meanradius);
    fprintf(pofile_verbose, " iter      area            mass         meanradius"
                   "       minradius        hmean            hrms             Sx"
                   "              Sy              Sz             S"
                   "              spec_resid       alpha   lmax_act\n");
  }

  const int ntotal = lmax1 + 2 * lmpoints;
  std::vector<int> ell(ntotal);
  for (int l = 0; l < lmax1; ++l) ell[l] = l;
  for (int i = 0; i < lmpoints; ++i) {
    ell[lmax1 + i] = i / lmax1;
    ell[lmax1 + lmpoints + i] = i / lmax1;
  }

  Real alpha = (warm && step_rule != StepRule::fixed && alpha_last > 0.0)
               ? alpha_last : flow_alpha_beta_const;
  std::vector<Real> ABfac(lmax1);
  RecomputeABfac(alpha, ABfac.data());

  std::vector<Real> acoef(ntotal), acoef_prev(ntotal), grad_prev(ntotal);
  Real spec_prev = -1.0;
  const bool use_bb = (step_rule == StepRule::bb1 || step_rule == StepRule::bb2);

  // Single reduction buffer: [integrals | spec0 | specc | specs]
  std::vector<Real> buf(invar + ntotal);
  Real *grad = buf.data() + invar;

  const int ramp_lmin = warm ? lmax : mode_ramp_lmin;
  auto lmax_active_at = [&](int k) {
    return std::min(ramp_lmin + (k / mode_ramp_iters_per_step) * mode_ramp_modes_per_step,
                    lmax);
  };
  int lmax_active = lmax_active_at(0);

  if (ramp_lmin < lmax) {
    PackCoefficients(acoef);
    for (int i = 0; i < ntotal; ++i) {
      if (ell[i] > ramp_lmin) acoef[i] = 0.0;
    }
    UnpackCoefficients(acoef);
    a0.template modify<HostMemSpace>();
    a0.template sync<DevExeSpace>();
    ac.template modify<HostMemSpace>();
    ac.template sync<DevExeSpace>();
    as.template modify<HostMemSpace>();
    as.template sync<DevExeSpace>();
  }

  for (int k = 0; k < flow_iterations; k++) {
    fastflow_iter = k;

    const int lmax_active_prev = lmax_active;
    lmax_active = lmax_active_at(k);
    const bool ramp_in_progress = (lmax_active < lmax);
    const bool ramp_transition = (k > 0 && lmax_active != lmax_active_prev);
    const bool ramp_just_finished = (lmax_active_prev < lmax && lmax_active >= lmax);

    // Step 1: Compute radius r = a_lm Y_lm.
    RadiiFromSphericalHarmonics();

    // Step 2: Interpolate metric onto the surface.
    auto &indcs = pmbp->pmesh->mb_indcs;
    switch (indcs.ng) {
      case 2: MetricInterp<2>();
              break;
      case 3: MetricInterp<3>();
              break;
      case 4: MetricInterp<4>();
              break;
    }

    // Step 3: Local surface integrals and spectral projection, one reduction.
    SurfaceIntegrals();
    std::fill(buf.begin(), buf.end(), 0.0);
    std::copy(integrals, integrals + invar, buf.begin());
    ProjectExpansion(grad, grad + lmax1, grad + lmax1 + lmpoints);
    #if MPI_PARALLEL_ENABLED
      MPI_Allreduce(MPI_IN_PLACE, buf.data(), invar + ntotal, MPI_ATHENA_REAL, MPI_SUM,
                    MPI_COMM_WORLD);
    #endif
    std::copy(buf.begin(), buf.begin() + invar, integrals);

    for (int i = 0; i < ntotal; ++i) {
      if (ell[i] > lmax_active) grad[i] = 0.0;
    }

    area  = integrals[iarea];
    hrms  = Kokkos::sqrt(integrals[ihrms]/area);
    hmean = integrals[ihmean];
    hmean_last = hmean;
    Sx = integrals[iSx] / (8 * M_PI);
    Sy = integrals[iSy] / (8 * M_PI);
    Sz = integrals[iSz] / (8 * M_PI);
    S  = Kokkos::sqrt(SQR(Sx) + SQR(Sy) + SQR(Sz));

    meanradius = a0.h_view(0) / Kokkos::sqrt(4.0 * M_PI);

    // Spectral residual: norm of the bare projection relative to the coefficients.
    PackCoefficients(acoef);
    Real gnorm2 = 0.0, anorm2 = 0.0;
    for (int i = 0; i < ntotal; ++i) {
      gnorm2 += SQR(grad[i]);
      anorm2 += SQR(acoef[i]);
    }
    const Real gnorm = Kokkos::sqrt(gnorm2);
    const Real spec_resid = gnorm / Kokkos::fmax(Kokkos::sqrt(anorm2), 1e-10);
    spec_resid_last = spec_resid;

    // Step size update
    if (k >= 1 && step_rule == StepRule::monotone) {
      alpha = (spec_resid < spec_prev) ? Kokkos::fmin(alpha * alpha_grow, alpha_max)
                                   : Kokkos::fmax(alpha * alpha_shrink, alpha_min);
      RecomputeABfac(alpha, ABfac.data());
    } else if (k >= 1 && use_bb && !ramp_transition) {
      Real ss = 0.0, sy = 0.0, yy = 0.0;
      for (int i = 0; i < ntotal; ++i) {
        const Real ds = acoef[i] - acoef_prev[i];
        const Real dy = grad[i] - grad_prev[i];
        ss += ds * ds;
        sy += ds * dy;
        yy += dy * dy;
      }
      Real alpha_bb = alpha;
      if (step_rule == StepRule::bb1) {
        if (Kokkos::isfinite(sy) && Kokkos::fabs(sy) > 0.0) alpha_bb = ss / sy;
      } else {
        if (Kokkos::isfinite(yy) && yy > 0.0) alpha_bb = sy / yy;
      }
      if (Kokkos::isfinite(alpha_bb) && alpha_bb > 0.0) {
        alpha = Kokkos::fmin(Kokkos::fmax(alpha_bb, alpha_min), alpha_max);
        RecomputeABfac(alpha, ABfac.data());
      }
    }
    spec_prev = spec_resid;
    if (use_bb) {
      acoef_prev = acoef;
      std::copy(grad, grad + ntotal, grad_prev.begin());
    }

    // Step 4: Check that we get a finite result.
    if (!(Kokkos::isfinite(area)) || !(Kokkos::isfinite(hmean))) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, area or hmean not finite\n");
        fflush(pofile_verbose);
      }
      last_exit = ExitCode::not_finite;
      failed = true;
      break;
    }

    // Irreducible mass
    mass_prev = mass;
    mass = Kokkos::sqrt(area / (16.0 * M_PI));

    if (verbose && ioproc) {
      fprintf(pofile_verbose, "%3d %15.7e %15.7e %15.7e %15.7e %15.7e %15.7e"
                              " %15.7e %15.7e %15.7e %15.7e %15.7e %10.4e %3d\n",
              k, area, mass, meanradius, rr_min, hmean, hrms, Sx, Sy, Sz, S,
              spec_resid, alpha, lmax_active);
      fflush(pofile_verbose);
    }

    if (Kokkos::fabs(hmean) > hmean_max) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, hmean > %f\n", hmean_max);
        fflush(pofile_verbose);
      }
      last_exit = ExitCode::hmean_diverged;
      failed = true;
      break;
    }

    if ((meanradius < 0.) || (rr_min < 0.)) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed, meanradius < 0\n");
        fflush(pofile_verbose);
      }
      last_exit = ExitCode::meanradius_neg;
      failed = true;
      break;
    }

    // Check to prevent horizon radius blow up and mass = 0
    if (mass < 1.0e-10) {
      if (verbose && ioproc) {
        fprintf(pofile_verbose, "Failed mass < 1e-10\n");
        fflush(pofile_verbose);
      }
      last_exit = ExitCode::mass_collapse;
      failed = true;
      break;
    }

    const bool hrms_abs_ok = (hrms * mass < hrms_tol);
    const bool hrms_rel_ok =
        (hrms * mass < hrms_rel_skip) ||
        ((k >= 2) && (hrms_prev > 0.0) &&
         (Kokkos::fabs(hrms - hrms_prev) < hrms_rel_tol * hrms_prev));
    if ((k >= 1) && (Kokkos::fabs(mass_prev - mass) < mass_tol) && hrms_abs_ok &&
        hrms_rel_ok && (spec_resid < spec_tol) && !ramp_in_progress) {
      ah_found = true;
      last_exit = ExitCode::success;
      break;
    }

    // Stagnation detection, suppressed while the mode ramp is active.
    if (ramp_just_finished) {
      hrms_best = std::numeric_limits<Real>::infinity();
      spec_best = std::numeric_limits<Real>::infinity();
      iters_no_improve = 0;
    }
    if (!ramp_in_progress) {
      const Real keep = 1.0 - stagnation_improvement_frac;
      if (hrms < hrms_best * keep || spec_resid < spec_best * keep) {
        hrms_best = Kokkos::fmin(hrms, hrms_best);
        spec_best = Kokkos::fmin(spec_resid, spec_best);
        iters_no_improve = 0;
      } else {
        ++iters_no_improve;
      }
      if (stagnation_detect && k >= stagnation_warmup && !hrms_abs_ok &&
          iters_no_improve >= stagnation_window) {
        if (verbose && ioproc) {
          fprintf(pofile_verbose, "Stagnated, hrms %.3e (best %.3e) for %d iters\n",
                  hrms, hrms_best, iters_no_improve);
          fflush(pofile_verbose);
        }
        last_exit = ExitCode::stagnated;
        failed = true;
        break;
      }
    }

    hrms_prev = hrms;

    // Step 5: Update the spectral coefficients.
    for (int i = 0; i < ntotal; ++i) {
      acoef[i] -= ABfac[ell[i]] * grad[i];
    }
    UnpackCoefficients(acoef);
    a0.template modify<HostMemSpace>();
    a0.template sync<DevExeSpace>();
    ac.template modify<HostMemSpace>();
    ac.template sync<DevExeSpace>();
    as.template modify<HostMemSpace>();
    as.template sync<DevExeSpace>();
  }

  if (ah_found) {
    last_a0 = a0.h_view(0);
    alpha_last = alpha;
    PackCoefficients(last_shape);

    const Real mass_chr = Kokkos::sqrt(SQR(mass) + 0.25*SQR(S/mass));
    ah_prop[harea] = area;
    ah_prop[hcoarea] = integrals[icoarea];
    ah_prop[hhrms] = hrms;
    ah_prop[hhmean] = hmean;
    ah_prop[hmeanradius] = meanradius;
    ah_prop[hminradius] = rr_min;
    ah_prop[hSx] = Sx;
    ah_prop[hSy] = Sy;
    ah_prop[hSz] = Sz;
    ah_prop[hS]  = S;
    ah_prop[hmass] = mass_chr; // Christodoulu mass
    ah_prop[hmass_irr] = mass;
    ah_prop[hchi] = (mass_chr > 1e-10) ? S / SQR(mass_chr) : 0.0;
  }

  if (verbose && ioproc) {
    if (ah_found) {
      fprintf(pofile_verbose, "Found horizon %d\n", nh);
      fprintf(pofile_verbose, " mass = %f\n", ah_prop[hmass]);
      fprintf(pofile_verbose, " mass_irr = %f\n", mass);
      fprintf(pofile_verbose, " meanradius = %f\n", meanradius);
      fprintf(pofile_verbose, " minradius = %f\n", rr_min);
      fprintf(pofile_verbose, " hrms = %f\n", hrms);
      fprintf(pofile_verbose, " hmean = %f\n", hmean);
      fprintf(pofile_verbose, " Sx = %f\n", Sx);
      fprintf(pofile_verbose, " Sy = %f\n", Sy);
      fprintf(pofile_verbose, " Sz = %f\n", Sz);
      fprintf(pofile_verbose, " S  = %f\n", S);
      fprintf(pofile_verbose, " chi = %f\n", ah_prop[hchi]);
    } else if (!failed) {
      fprintf(pofile_verbose, "Failed, reached max iterations %d\n", flow_iterations);
    }
    fflush(pofile_verbose);
  }
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::RadiiFromSphericalHarmonics()
//! \brief Compute the radius of the surface.
void FastFlow::RadiiFromSphericalHarmonics() {
  // Reset the radii on the surface to zero.
  Kokkos::deep_copy(rr, 0.0);
  Kokkos::deep_copy(rr_dth, 0.0);
  Kokkos::deep_copy(rr_dph, 0.0);

  // Explicitely capture the variables for the Kokkos kernel.
  auto &rr_ = rr;
  auto &rr_dth_ = rr_dth;
  auto &rr_dph_ = rr_dph;
  auto &lmax_ = lmax;
  auto &a0_ = a0;
  auto &ac_ = ac;
  auto &as_ = as;
  auto &Y0_ = Y0;
  auto &Yc_ = Yc;
  auto &Ys_ = Ys;
  auto &dY0dth_ = dY0dth;
  auto &dYcdth_ = dYcdth;
  auto &dYsdth_ = dYsdth;
  auto &dYcdph_ = dYcdph;
  auto &dYsdph_ = dYsdph;

  // Step 1: Compute the radii from the spherical harmonics.
  par_for("FastFlow_sphradii_compute", DevExeSpace(), 0, nangles-1,
  KOKKOS_LAMBDA(int p) {
    for (int l = 0; l <= lmax_; l++){
      rr_(p) += a0_.d_view(l) * Y0_.d_view(p,l);
      rr_dth_(p) += a0_.d_view(l) * dY0dth_.d_view(p,l);

      for (int m = 1; m <= l; m++){
        int l1 = lmindex(l,m,lmax_);
        rr_(p) += ac_.d_view(l1) * Yc_.d_view(p,l1) + as_.d_view(l1) * Ys_.d_view(p,l1);
        rr_dth_(p) += ac_.d_view(l1) * dYcdth_.d_view(p,l1) +
                      as_.d_view(l1) * dYsdth_.d_view(p,l1);
        rr_dph_(p) += ac_.d_view(l1) * dYcdph_.d_view(p,l1) +
                      as_.d_view(l1) * dYsdph_.d_view(p,l1);
      }
    }
  });

  // Step 2: Compute the global minimum.
  rr_min = std::numeric_limits<Real>::infinity();
  Kokkos::parallel_reduce("FastFlow_sphradii",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles),
  KOKKOS_LAMBDA(const int &p, Real &lmin) {
    lmin = Kokkos::min(lmin, rr_(p));
  }, Kokkos::Min<Real>(rr_min));
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::SurfaceIntegrals()
//! \brief Compute expansion, surface element and spin integrand on surface n.
//!        Needs metric and extr. curv. interpolated on the surface.
//!        Performs local sums only, reduced in FastFlowLoop().
void FastFlow::SurfaceIntegrals() {
  const Real min_rp = 1e-10;

  // Initialize integrals
  for (int v = 0; v < invar; v++) {
    integrals[v] = 0.0;
  }

  Kokkos::deep_copy(rho.d_view, 0.0); // Initialize rho

  // Explicitely capture the variables for the Kokkos kernel.
  auto &polar_pos = gl_grid->polar_pos;
  auto &int_weights = gl_grid->int_weights;
  auto &havepoint_ = havepoint;
  auto &lmax_ = lmax;
  auto &flowflag_ = flowflag;

  // **INTERPOLATED SPACETIME**
  auto &gi_ = g_interp;
  auto &Ki_ = K_interp;
  auto &dgi_ = dg_interp;

  // **RADII ON THE SPHERE**
  auto &rr_ = rr;
  auto &rr_dth_ = rr_dth;
  auto &rr_dph_ = rr_dph;

  auto &rho_ = rho;

  // **EXPANSION COEFFICIENTS**
  auto &a0_ = a0;
  auto &as_ = as;
  auto &ac_ = ac;

  // **FIRST DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth_ = dY0dth;
  auto &dYcdth_ = dYcdth;
  auto &dYsdth_ = dYsdth;
  auto &dYcdph_ = dYcdph;
  auto &dYsdph_ = dYsdph;

  // **SECOND DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth2_ = dY0dth2;
  auto &dYcdth2_ = dYcdth2;
  auto &dYsdth2_ = dYsdth2;
  auto &dYcdph2_ = dYcdph2;
  auto &dYsdph2_ = dYsdph2;
  auto &dYcdthdph_ = dYcdthdph;
  auto &dYsdthdph_ = dYsdthdph;

  // Indices mapping
  int gmap[3][3] = {
    {S11, S12, S13},
    {S12, S22, S23},
    {S13, S23, S33}
  };

  int Kmap[3][3] = {
    {K11, K12, K13},
    {K12, K22, K23},
    {K13, K23, K33}
  };

  int dgmap[3][3][3] = {
    // Derivative in x1.
    {
     {D1S11, D1S12, D1S13},
     {D1S12, D1S22, D1S23},
     {D1S13, D1S23, D1S33}
    },

     // Derivative in x2.
    {
     {D2S11, D2S12, D2S13},
     {D2S12, D2S22, D2S23},
     {D2S13, D2S23, D2S33}
    },

     // Derivative in x3.
    {
     {D3S11, D3S12, D3S13},
     {D3S12, D3S22, D3S23},
     {D3S13, D3S23, D3S33}
    }
  };

  // Loop over surface points
  Kokkos::parallel_reduce("FastFlow_surfintegrals",
  Kokkos::RangePolicy<>(DevExeSpace(), 0, nangles),
  KOKKOS_LAMBDA(const int &p,
                Real& area,
                Real& coarea,
                Real& hrms,
                Real& hmean,
                Real& Sx,
                Real& Sy,
                Real& Sz) {
    // Derivatives of (r,theta,phi) w.r.t (x,y,z)
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> drdi;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dthetadi;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dphidi;

    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> drdidj;
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> dthetadidj;
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> dphididj;

    // Derivatives of F
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dFdi;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dFdi_u; // upper index
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> dFdidj;

    // Inverse metric
    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> ginv;

    // Normal
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> R;

    // dx^adth , dx^a/dph
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dXdth;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> dXdph;

    // Flat-space coordinate rotational KV
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> phix;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> phiy;
    AthenaPointTensor<Real, TensorSymm::NONE, NDIM, 1> phiz;

    AthenaPointTensor<Real, TensorSymm::SYM2, NDIM, 2> nnF;

    if (havepoint_.d_view(p)) {
      Real const theta = polar_pos.d_view(p,0);
      Real const sinth = Kokkos::sin(theta);
      Real const costh = Kokkos::cos(theta);

      Real const phi = polar_pos.d_view(p,1);
      Real const sinph = Kokkos::sin(phi);
      Real const cosph = Kokkos::cos(phi);

      // -----------------------
      // Calculate the expansion
      // -----------------------

      // Determinant of 3-metric
      Real detg = adm::SpatialDet(
        gi_(gmap[0][0],p), gi_(gmap[0][1],p), gi_(gmap[0][2],p),
        gi_(gmap[1][1],p), gi_(gmap[1][2],p), gi_(gmap[2][2],p)
      );

      // Inverse metric
      adm::SpatialInv(
        1.0/detg,
        gi_(gmap[0][0],p), gi_(gmap[0][1],p), gi_(gmap[0][2],p),
        gi_(gmap[1][1],p), gi_(gmap[1][2],p), gi_(gmap[2][2],p),
        &ginv(0,0), &ginv(0,1),  &ginv(0,2),
        &ginv(1,1), &ginv(1,2) , &ginv(2,2)
      );

      // Trace of K
      Real TrK = adm::Trace(1.0/detg,
            gi_(gmap[0][0],p), gi_(gmap[0][1],p), gi_(gmap[0][2],p),
            gi_(gmap[1][1],p), gi_(gmap[1][2],p), gi_(gmap[2][2],p),
            Ki_(Kmap[0][0],p), Ki_(Kmap[0][1],p), Ki_(Kmap[0][2],p),
            Ki_(Kmap[1][1],p), Ki_(Kmap[1][2],p), Ki_(Kmap[2][2],p));

      // Local coordinates of the surface (re-used below)
      Real const xp = rr_(p) * sinth * cosph;
      Real const yp = rr_(p) * sinth * sinph;
      Real const zp = rr_(p) * costh;

      Real const rp   = Kokkos::sqrt(xp * xp + yp * yp + zp * zp);
      Real const rhop = Kokkos::sqrt(xp * xp + yp * yp);

      if (rp < min_rp) {
        // Do not stop the code, just FastFlow failing.
        // Stop the thread and catch the NANs in FastFlow later.
        return;
      }

      Real const _divrp = 1.0 / rp;
      Real const _divrp3 = SQR(_divrp) * _divrp;
      Real const _divrhop = 1.0 / rhop;

      // First derivatives of (r,theta,phi) with respect to (x,y,z)
      drdi(0) = xp * _divrp;
      drdi(1) = yp * _divrp;
      drdi(2) = zp * _divrp;

      dthetadi(0) = zp * xp * (SQR(_divrp) * _divrhop);
      dthetadi(1) = zp * yp * (SQR(_divrp) * _divrhop);
      dthetadi(2) = -rhop * SQR(_divrp);

      dphidi(0) = -yp * SQR(_divrhop);
      dphidi(1) = xp * SQR(_divrhop);
      dphidi(2) = 0.0;

      // Second derivatives of (r,theta,phi) with respect to (x,y,z)
      drdidj(0,0) = _divrp - xp * xp * _divrp3;
      drdidj(0,1) = - xp * yp * _divrp3;
      drdidj(0,2) = - xp * zp * _divrp3;
      drdidj(1,1) = _divrp - yp * yp * _divrp3;
      drdidj(1,2) = - yp * zp * _divrp3;
      drdidj(2,2) = _divrp - zp * zp * _divrp3;

      dthetadidj(0,0) = zp*(-2.0*xp*xp*xp*xp-xp*xp*yp*yp+yp*yp*yp*yp+zp*zp*yp*yp)
                          *(SQR(_divrp)*SQR(_divrp)*SQR(_divrhop)*_divrhop);
      dthetadidj(0,1) = -xp*yp*zp*(3.0*xp*xp+3.0*yp*yp+zp*zp)*(SQR(_divrp)
                           *SQR(_divrp)*SQR(_divrhop)*_divrhop);
      dthetadidj(0,2) = xp*(xp*xp+yp*yp-zp*zp)*(SQR(_divrp)*(SQR(_divrp)*_divrhop));
      dthetadidj(1,1) = zp*(-2.0*yp*yp*yp*yp-yp*yp*xp*xp+xp*xp*xp*xp+zp*zp*xp*xp)
                          *(SQR(_divrp)*SQR(_divrp)*SQR(_divrhop)*_divrhop);
      dthetadidj(1,2) = yp*(xp*xp+yp*yp-zp*zp)*(SQR(_divrp)*(SQR(_divrp)*_divrhop));
      dthetadidj(2,2) = 2.0*zp*rhop/(rp*rp*rp*rp);

      dphididj(0,0) = 2.0 * yp * xp * (SQR(_divrhop) * SQR(_divrhop));
      dphididj(0,1) = (yp * yp - xp * xp) * (SQR(_divrhop) * SQR(_divrhop));
      dphididj(0,2) = 0.0;
      dphididj(1,1) = - 2.0 * yp * xp * (SQR(_divrhop) * SQR(_divrhop));
      dphididj(1,2) = 0.0;
      dphididj(2,2) = 0.0;

      // Compute first and second derivatives of F.
      for (int a = 0; a < NDIM; ++a) {
        // First derivative of F.
        dFdi(a) = drdi(a);

        for (int l = 0; l <= lmax_; l++) {
          dFdi(a) -= a0_.d_view(l) * dthetadi(a) * dY0dth_.d_view(p,l);

          for (int m = 1; m <= l; m++) {
            const int l1 = lmindex(l,m,lmax_);
            dFdi(a) -=
              ac_.d_view(l1) * (dthetadi(a) * dYcdth_.d_view(p,l1) +
              dphidi(a) * dYcdph_.d_view(p,l1)) +
              as_.d_view(l1) * (dthetadi(a) * dYsdth_.d_view(p,l1) +
              dphidi(a) * dYsdph_.d_view(p,l1));
          }
        }

        // Second derivative of F.
        for (int b = 0; b < NDIM; ++b) {
          dFdidj(a,b) = drdidj(a,b);

          for (int l = 0; l <= lmax_; l++) {
            dFdidj(a,b) -= a0_.d_view(l)*(dthetadidj(a,b) * dY0dth_.d_view(p,l)
                            + dthetadi(a) * dthetadi(b) * dY0dth2_.d_view(p,l));

            for (int m = 1; m <= l; m++) {
              int l1 = lmindex(l,m,lmax_);
              dFdidj(a,b) -= ac_.d_view(l1) * (dthetadidj(a,b) * dYcdth_.d_view(p,l1)
                + dthetadi(a) * (dthetadi(b) * dYcdth2_.d_view(p,l1)
                + dphidi(b) * dYcdthdph_.d_view(p,l1))
                + dphididj(a,b) * dYcdph_.d_view(p,l1)
                + dphidi(a) * (dthetadi(b) * dYcdthdph_.d_view(p,l1)
                + dphidi(b) * dYcdph2_.d_view(p,l1)))
                + as_.d_view(l1) * (dthetadidj(a,b) * dYsdth_.d_view(p,l1)
                + dthetadi(a) * (dthetadi(b) * dYsdth2_.d_view(p,l1)
                + dphidi(b) * dYsdthdph_.d_view(p,l1))
                + dphididj(a,b) * dYsdph_.d_view(p,l1)
                + dphidi(a) * (dthetadi(b) * dYsdthdph_.d_view(p,l1)
                + dphidi(b) * dYsdph2_.d_view(p,l1)));
            }
          }
        }
      }

      // Compute dFdi with the index up.
      for (int a = 0; a < NDIM; ++a) {
        dFdi_u(a) = 0;

        for (int b = 0; b < NDIM; ++b) {
          dFdi_u(a) += ginv(a,b) * dFdi(b);
        }
      }

      // Compute norm of dFdi.
      Real norm = 0;
      for (int a = 0; a < NDIM; ++a) {
        norm += dFdi_u(a) * dFdi(a);
      }

      Real u = (norm > 0) ? Kokkos::sqrt(norm) : 0.0;

      // Covariant Hessian: nabla_a nabla_b F = d_a d_b F - Gamma^c_{ab} d_c F.
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          nnF(a,b) = dFdidj(a,b);
          for (int d = 0; d < NDIM; ++d) {
            nnF(a,b) -= 0.5 * dFdi_u(d) *
                        (dgi_(dgmap[a][b][d],p) + dgi_(dgmap[b][a][d],p)
                          - dgi_(dgmap[d][a][b],p));
          }
          nnF(b,a) = nnF(a,b);
        }
      }

      // Compute symmetric tensor for expansion.
      Real d2F = 0.0, dFdadFdbKab = 0.0, dFdadFdbFdadb = 0.0;
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          d2F += ginv(a,b) * nnF(a,b);
          dFdadFdbFdadb += dFdi_u(a) * dFdi_u(b) * nnF(a,b);
          dFdadFdbKab += dFdi_u(a) * dFdi_u(b) * Ki_(Kmap[a][b],p);
        }
      }

      // Expansion: Theta = div(s) = (1/u) nabla^2 F + (1/u^3) dF^a dF^b K_ab
      //                            - (1/u^3) dF^a dF^b nabla_a nabla_b F - K
      Real divu = (norm > 0) ? 1.0 / u : 0.0;
      Real H = d2F * divu + dFdadFdbKab * (divu * divu)
               - dFdadFdbFdadb * (divu * divu * divu) - TrK;

      // Normal vector.
      for (int a = 0; a < NDIM; ++a) {
        R(a) = dFdi_u(a) * divu;
      }

      if (flowflag_ == 1) {
        rho_.d_view(p) = H;
      } else if (flowflag_ == 2) {
        rho_.d_view(p) = H * u;
      } else {
        // Compute the shear for the flow function.
        Real sigma_para = (
          ginv(0,0) + ginv(1,1) + ginv(2,2)
          - ginv(0,0) * SQR(drdi(0))
          - ginv(1,1) * SQR(drdi(1))
          - ginv(2,2) * SQR(drdi(2))
          - 2 * (ginv(0,1) * drdi(0) * drdi(1)
              + ginv(0,2) * drdi(0) * drdi(2)
              + ginv(1,2) * drdi(1) * drdi(2))
          - SQR(R(0)) - SQR(R(1)) - SQR(R(2))
          + SQR(R(0)) * SQR(drdi(0))
          + SQR(R(1)) * SQR(drdi(1))
          + SQR(R(2)) * SQR(drdi(2))
          + 2 * (R(0) * R(1) * drdi(0) * drdi(1)
              + R(0) * R(2) * drdi(0) * drdi(2)
              + R(1) * R(2) * drdi(1) * drdi(2)));

        Real sigma = 2 * SQR(rp) * (1 / sigma_para);
        rho_.d_view(p) = H * u * sigma;
      }

      // ---------------
      // Surface Element
      // ---------------

      // Derivatives of (x,y,z) vs (thetas, phi)

      // dr/dtheta, dr/dphi
      Real const drdt = rr_dth_(p);
      Real const drdp = rr_dph_(p);

      // Derivatives of (x,y,z) with respect to theta
      dXdth(0) = (drdt * sinth + rr_(p) * costh) * cosph;
      dXdth(1) = (drdt * sinth + rr_(p) * costh) * sinph;
      dXdth(2) = drdt * costh - rr_(p) * sinth;

      // Derivatives of (x,y,z) with respect to phi
      dXdph(0) = (drdp * cosph - rr_(p) * sinph) * sinth;
      dXdph(1) = (drdp * sinph + rr_(p) * cosph) * sinth;
      dXdph(2) = drdp * costh;

      // Induced metric on the horizon
      Real h11 = 0.;
      Real h12 = 0.;
      Real h22 = 0.;
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          h11 += dXdth(a) * dXdth(b) * gi_(gmap[a][b],p);
          h12 += dXdth(a) * dXdph(b) * gi_(gmap[a][b],p);
          h22 += dXdph(a) * dXdph(b) * gi_(gmap[a][b],p);
        }
      }

      // Determinant of the induced metric
      Real deth = h11 * h22 - h12 * h12;
      if (deth < 0.) deth = 0.0;

      // --------------
      // Spin integrand
      // --------------

      // Flat-space coordinate rotational KV
      phix(0) =  0;
      phix(1) = -zp; // -(z-zc);
      phix(2) =  yp; // (y-yc);
      phiy(0) =  zp; // (z-zc);
      phiy(1) =  0;
      phiy(2) = -xp; // -(x-xc);
      phiz(0) = -yp; // -(y-yc);
      phiz(1) =  xp; // (x-xc);
      phiz(2) =  0;

      // Integrand of spin
      Real intSx = 0;
      Real intSy = 0;
      Real intSz = 0;
      for (int a = 0; a < NDIM; ++a) {
        for (int b = 0; b < NDIM; ++b) {
          intSx += phix(a) * R(b) * Ki_(Kmap[a][b],p);
          intSy += phiy(a) * R(b) * Ki_(Kmap[a][b],p);
          intSz += phiz(a) * R(b) * Ki_(Kmap[a][b],p);
        }
      }

      // ----------
      // Local sums
      // ----------
      const Real wght = int_weights.d_view(p);
      const Real da = wght * Kokkos::sqrt(deth) / sinth;

      area   += da;
      coarea += wght * rr_(p) * rr_(p);
      hrms   += da * H * H;
      hmean  += da * H;
      Sx     += da * intSx;
      Sy     += da * intSy;
      Sz     += da * intSz;
    }
  }, Kokkos::Sum<Real>(integrals[iarea]),
     Kokkos::Sum<Real>(integrals[icoarea]),
     Kokkos::Sum<Real>(integrals[ihrms]),
     Kokkos::Sum<Real>(integrals[ihmean]),
     Kokkos::Sum<Real>(integrals[iSx]),
     Kokkos::Sum<Real>(integrals[iSy]),
     Kokkos::Sum<Real>(integrals[iSz]));

  // Sync rho back to host.
  rho.template modify<DevExeSpace>();
  rho.template sync<HostMemSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::ComputeSphericalHarmonics()
//! \brief Compute spherical harmonics for grid of size ntheta*nphi.
//!        Results are used for all horizons.
void FastFlow::ComputeSphericalHarmonics() {
  const Real sqrt2 = Kokkos::sqrt(2.0);

  // Explicitely capture the variables for the Kokkos kernel.
  auto &polar_pos = gl_grid->polar_pos;
  auto &lmax_ = lmax;

  // **SCALAR SPHERICAL HARMONICS**
  auto &Y0_ = Y0;
  auto &Ys_ = Ys;
  auto &Yc_ = Yc;

  // **FIRST DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth_ = dY0dth;
  auto &dYcdth_ = dYcdth;
  auto &dYsdth_ = dYsdth;
  auto &dYcdph_ = dYcdph;
  auto &dYsdph_ = dYsdph;

  // **SECOND DERIVATIVES SPHERICAL HARMONICS**
  auto &dY0dth2_ = dY0dth2;
  auto &dYcdth2_ = dYcdth2;
  auto &dYsdth2_ = dYsdth2;
  auto &dYcdph2_ = dYcdph2;
  auto &dYsdph2_ = dYsdph2;
  auto &dYcdthdph_ = dYcdthdph;
  auto &dYsdthdph_ = dYsdthdph;

  // Loop over all angles.
  par_for("FastFlow_sphharmonics", DevExeSpace(), 0, nangles-1,
  KOKKOS_LAMBDA(int p) {
    const Real theta = polar_pos.d_view(p,0);
    const Real phi   = polar_pos.d_view(p,1);

    for (int l = 0; l <= lmax_; ++l) {
      for (int m = 0; m <= l; ++m) {
        Real YlmR, YlmI;
        Real YlmRdth, YlmIdth, YlmRdphi, YlmIdphi;
        Real YlmRdth2, YlmIdth2, YlmRdphi2, YlmIdphi2, YlmRdthdphi, YlmIdthdphi;

        SphericalHarmSecondDerivs(&YlmR, &YlmI,
                                  &YlmRdth, &YlmIdth, &YlmRdphi, &YlmIdphi,
                                  &YlmRdth2, &YlmIdth2, &YlmRdphi2, &YlmIdphi2,
                                  &YlmRdthdphi, &YlmIdthdphi, l, m, theta, phi);

        if (m == 0) { // m = 0 spherical harmonics
          Y0_.d_view(p,l) = YlmR;
          dY0dth_.d_view(p,l) = YlmRdth;
          dY0dth2_.d_view(p,l) = YlmRdth2;
        } else { // m > 0 spherical harmonics
          const int l1 = lmindex(l,m,lmax_);
          Yc_.d_view(p,l1) = sqrt2 * YlmR;
          Ys_.d_view(p,l1) = sqrt2 * YlmI;

          dYcdth_.d_view(p,l1) = sqrt2 * YlmRdth;
          dYsdth_.d_view(p,l1) = sqrt2 * YlmIdth;
          dYcdph_.d_view(p,l1) = sqrt2 * YlmRdphi;
          dYsdph_.d_view(p,l1) = sqrt2 * YlmIdphi;

          dYcdth2_.d_view(p,l1) = sqrt2 * YlmRdth2;
          dYsdth2_.d_view(p,l1) = sqrt2 * YlmIdth2;
          dYcdph2_.d_view(p,l1) = sqrt2 * YlmRdphi2;
          dYsdph2_.d_view(p,l1) = sqrt2 * YlmIdphi2;
          dYsdthdph_.d_view(p,l1) = sqrt2 * YlmIdthdphi;
          dYcdthdph_.d_view(p,l1) = sqrt2 * YlmRdthdphi;
        }
      }
    }
  });

  // Sync the spherical harmonics to Host.
  // (OS): Although there is a lot to sync, this
  //       is okay, since the function is only called
  //       once, when the constructor is instantiated.
  //       This will come in handy to speed up the rest
  //       of the code.
  // **SCALARS**
  Y0.template modify<DevExeSpace>();
  Y0.template sync<HostMemSpace>();
  Yc.template modify<DevExeSpace>();
  Yc.template sync<HostMemSpace>();
  Ys.template modify<DevExeSpace>();
  Ys.template sync<HostMemSpace>();

  // **FIRST DERIVATIVES**
  dY0dth.template modify<DevExeSpace>();
  dY0dth.template sync<HostMemSpace>();
  dYcdth.template modify<DevExeSpace>();
  dYcdth.template sync<HostMemSpace>();
  dYsdth.template modify<DevExeSpace>();
  dYsdth.template sync<HostMemSpace>();
  dYcdph.template modify<DevExeSpace>();
  dYcdph.template sync<HostMemSpace>();
  dYsdph.template modify<DevExeSpace>();
  dYsdph.template sync<HostMemSpace>();

  // **SECOND DERIVATIVES**
  dY0dth2.template modify<DevExeSpace>();
  dY0dth2.template sync<HostMemSpace>();
  dYcdth2.template modify<DevExeSpace>();
  dYcdth2.template sync<HostMemSpace>();
  dYsdth2.template modify<DevExeSpace>();
  dYsdth2.template sync<HostMemSpace>();
  dYcdph2.template modify<DevExeSpace>();
  dYcdph2.template sync<HostMemSpace>();
  dYsdph2.template modify<DevExeSpace>();
  dYsdph2.template sync<HostMemSpace>();
  dYcdthdph.template modify<DevExeSpace>();
  dYcdthdph.template sync<HostMemSpace>();
  dYsdthdph.template modify<DevExeSpace>();
  dYsdthdph.template sync<HostMemSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::PuncMaxDistance()
//! \brief Max Euclidean distance between punctures.
Real FastFlow::PuncMaxDistance() {
  Real maxdist = 0.0;
  for (int pix = 0; pix < npunct; ++pix) {
    Real xp = pmbp->pz4c->ptracker[pix]->GetPos(0);
    Real yp = pmbp->pz4c->ptracker[pix]->GetPos(1);
    Real zp = pmbp->pz4c->ptracker[pix]->GetPos(2);

    for (int p = pix+1; p < npunct; ++p) {
      Real x = pmbp->pz4c->ptracker[p]->GetPos(0);
      Real y = pmbp->pz4c->ptracker[p]->GetPos(1);
      Real z = pmbp->pz4c->ptracker[p]->GetPos(2);
      maxdist = Kokkos::fmax(maxdist,
                Kokkos::sqrt(SQR(x - xp) + SQR(y - yp) + SQR(z - zp)));
    }
  }
  return maxdist;
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::PuncMaxDistance(const int pix)
//! \brief Max Euclidean distance from puncture pix to other punctures.
Real FastFlow::PuncMaxDistance(const int pix) {
  Real xp = pmbp->pz4c->ptracker[pix]->GetPos(0);
  Real yp = pmbp->pz4c->ptracker[pix]->GetPos(1);
  Real zp = pmbp->pz4c->ptracker[pix]->GetPos(2);
  Real maxdist = 0.0;

  for (int p = 0; p < npunct; ++p) {
    if (p==pix) continue;
    Real x = pmbp->pz4c->ptracker[p]->GetPos(0);
    Real y = pmbp->pz4c->ptracker[p]->GetPos(1);
    Real z = pmbp->pz4c->ptracker[p]->GetPos(2);
    maxdist = Kokkos::fmax(maxdist,
              Kokkos::sqrt(SQR(x - xp) + SQR(y - yp) + SQR(z - zp)));
  }

  return maxdist;
}

//----------------------------------------------------------------------------------------
//! \fn Real FastFlow::PuncSumMasses()
//! \brief Return sum of puncture's intial masses.
Real FastFlow::PuncSumMasses() {
  Real mass = 0.0;
  for (int p = 0; p < npunct; ++p) {
    mass += pmbp->pz4c->ptracker[p]->GetMass();
  }
  return mass;
}

//----------------------------------------------------------------------------------------
//! \fn void FastFlow::PuncWeightedMassCentralPoint(Real *xc, Real *yc, Real *zc)
//! \brief Return mss-weighted center of puncture positions.
void FastFlow::PuncWeightedMassCentralPoint(Real *xc, Real *yc, Real *zc) {
  Real sumx = 0.0; // sum of m_i*x_i
  Real sumy = 0.0;
  Real sumz = 0.0;
  Real divsum = 0.0; // sum of m_i to later divide by
  for (int p = 0; p < npunct; p++) {
    Real x = pmbp->pz4c->ptracker[p]->GetPos(0);
    Real y = pmbp->pz4c->ptracker[p]->GetPos(1);
    Real z = pmbp->pz4c->ptracker[p]->GetPos(2);
    Real m = pmbp->pz4c->ptracker[p]->GetMass();
    sumx += m*x;
    sumy += m*y;
    sumz += m*z;
    divsum += m;
  }
  divsum = 1.0/divsum;
  *xc = sumx * divsum;
  *yc = sumy * divsum;
  *zc = sumz * divsum;
}

//----------------------------------------------------------------------------------------
//! \fn bool FastFlow::PuncAreClose()
//! \brief Check when the maximal distance between all punctures is below threshold.
bool FastFlow::PuncAreClose() {
  Real const mass = PuncSumMasses();
  Real const maxdist = PuncMaxDistance();
  return (maxdist < merger_distance * mass);
}

FastFlowFinder::FastFlowFinder(MeshBlockPack *pmbp, ParameterInput *pin): pmbp(pmbp) {
  int nh = pin->GetOrAddInteger("fastflow", "num_horizons", 0);
  for (int n = 0; n < nh; ++n) {
    pff.push_back(std::make_unique<FastFlow>(pmbp, pin, n));
  }
}

void FastFlowFinder::Find(Driver *pdrive, int stage) {
  if (stage != pdrive->nexp_stages) return;
  Real time = pmbp->pmesh->time;
  int cycle = pmbp->pmesh->ncycle;
  for (auto &pahf : pff) {
    pahf->Find(cycle, time);
    pahf->Write(cycle, time);
  }
}
