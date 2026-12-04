//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file spherical_surface.cpp
//! \brief writes data on a SphericalSurface sub-grid in binary VTK format
//!
//! Parameters of an <output> block with file_type = sph:
//!   radius | radii | (nradii, r_min, r_max, r_spacing,
//!                                             r_scale)  surface radii, see ParseRadii
//!   ntheta, nphi, theta_spacing, theta_centering        angular grid, see
//!                                                       ParseAngleOptions
//!   xc, yc, zc                                          center of the surfaces
//!   center_tracker                                      index of a compact object
//!                                                       tracker to follow, or -1
//!                                                       (default) for a fixed center.
//!                                                       xc/yc/zc are then an offset
//!                                                       from the tracked position.
//!   weights                                             write the surface element of
//!                                                       each point (default true)
//!
//! Points are written with the radius varying fastest, then theta, then phi. theta
//! increases with its index, phi starts at 0.

#include "utils/spherical_surface.hpp"

#include <sys/stat.h>  // mkdir

#include <algorithm>
#include <cmath>
#include <cstdio>  // snprintf
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "outputs.hpp"
#include "z4c/z4c.hpp"
#include "z4c/compact_object_tracker.hpp"

namespace {
//! \fn std::vector<Real> ParseRadii(ParameterInput *pin, const OutputParameters &op)
//! \brief Build the list of surface radii requested by an <output> block.
//! Accepted formats:
//!   radius = 100.0                  (single surface)
//!   radii  = 10.0, 20.0, 50.0       (explicit list)
//!   r_min, r_max, nradii, r_spacing (linear, log-spaced, or sinh-spaced list)
std::vector<Real> ParseRadii(ParameterInput *pin, const OutputParameters &op) {
  std::vector<Real> rad;
  bool has_radius = pin->DoesParameterExist(op.block_name, "radius");
  bool has_radii  = pin->DoesParameterExist(op.block_name, "radii");
  bool has_range  = pin->DoesParameterExist(op.block_name, "nradii");

  if (static_cast<int>(has_radius) + static_cast<int>(has_radii) +
      static_cast<int>(has_range) != 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Output block '" << op.block_name << "' must specify"
              << "exactly one of 'radius', 'radii', or 'nradii' (with r_min/r_max)"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  if (has_radius) {
    rad.push_back(pin->GetReal(op.block_name, "radius"));
  } else if (has_radii) {
    std::string list = pin->GetString(op.block_name, "radii");
    std::replace(list.begin(), list.end(), ',', ' ');
    std::istringstream iss(list);
    Real r;
    while (iss >> r) {
      rad.push_back(r);
    }
    if (rad.empty()) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Could not parse any radii in output block '"
                << op.block_name << "'" << std::endl;
      exit(EXIT_FAILURE);
    }
  } else {
    int nradii = pin->GetInteger(op.block_name, "nradii");
    Real rmin  = pin->GetReal(op.block_name, "r_min");
    Real rmax  = pin->GetReal(op.block_name, "r_max");
    std::string spacing = pin->GetOrAddString(op.block_name, "r_spacing", "linear");

    // Check that the input parameters for the list fulfill certain conditions.
    if (nradii < 1) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "nradii must be >= 1 in output block '"
                << op.block_name << "'" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (spacing.compare("log") == 0 && rmin <= 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "r_min must be > 0 for r_spacing=log in output block '"
                << op.block_name << "'" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (rmin >= rmax) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "r_min = " << rmin << " must be smaller than r_max = "
                << rmax << " in output block '" << op.block_name << "'" << std::endl;
      exit(EXIT_FAILURE);
    }

    Real x0 = 0.0, x1 = 0.0, rscale = 0.0;
    if (spacing.compare("sinh") == 0) {
      rscale = pin->GetReal(op.block_name, "r_scale");
      if (rscale <= 0.0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "r_scale = " << rscale << " must be greater than 0 "
                  << "in output block '" << op.block_name << "'" << std::endl;
        exit(EXIT_FAILURE);
      }
      x0 = std::asinh(rmin / rscale);
      x1 = std::asinh(rmax / rscale);
    }
    for (int i = 0; i < nradii; ++i) {
      // if nradii == 1, then single surface sits at r_min
      Real f = (nradii > 1) ? static_cast<Real>(i)/static_cast<Real>(nradii - 1) : 0.0;
      if (spacing.compare("log") == 0) {
        rad.push_back(rmin * std::pow(rmax/rmin, f));
      } else if (spacing.compare("linear") == 0) {
        rad.push_back(rmin + (rmax - rmin) * f);
      } else if (spacing.compare("sinh") == 0) {
        rad.push_back(rscale * std::sinh(x0 + (x1 - x0) * f));
      } else {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "Unrecognized r_spacing = '" << spacing
                  << "' in output block '" << op.block_name
                  << "' (must be 'linear', 'log', or 'sinh')" << std::endl;
        exit(EXIT_FAILURE);
      }
    }
  }

  for (auto r : rad) {
    if (r <= 0.0) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "Surface radii must be > 0, found " << r
                << " in output block '" << op.block_name << "'" << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  return rad;
}

//! \fn SphericalSurface::AngleOptions ParseAngleOptions(...)
//! \brief Build the angular grid description requested by an <output> block.
//! Accepted parameters:
//!   ntheta           number of points along theta (default 32)
//!   nphi             number of points along phi (default 2*ntheta)
//!   theta_spacing    'uniform_costheta' (default) or 'uniform_theta'
//!   theta_centering  'node' (default) or 'cell'
SphericalSurface::AngleOptions ParseAngleOptions(ParameterInput *pin,
                                                 const OutputParameters &op,
                                                 int ntheta) {
  SphericalSurface::AngleOptions aopt;
  aopt.nphi = pin->GetOrAddInteger(op.block_name, "nphi", 2*ntheta);

  std::string spacing = pin->GetOrAddString(op.block_name, "theta_spacing",
                                            "uniform_costheta");
  if (spacing.compare("uniform_theta") == 0) {
    aopt.theta_spacing = SphThetaSpacing::uniform_theta;
  } else if (spacing.compare("uniform_costheta") == 0) {
    aopt.theta_spacing = SphThetaSpacing::uniform_costheta;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Unrecognized theta_spacing = '" << spacing
              << "' in output block '" << op.block_name
              << "' (must be 'uniform_theta' or 'uniform_costheta')" << std::endl;
    exit(EXIT_FAILURE);
  }

  std::string centering = pin->GetOrAddString(op.block_name, "theta_centering", "node");
  if (centering.compare("cell") == 0) {
    aopt.theta_centering = SphThetaCentering::cell;
  } else if (centering.compare("node") == 0) {
    aopt.theta_centering = SphThetaCentering::node;
  } else {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "Unrecognized theta_centering = '" << centering
              << "' in output block '" << op.block_name
              << "' (must be 'cell' or 'node')" << std::endl;
    exit(EXIT_FAILURE);
  }
  return aopt;
}

//! \brief names of the angular grid layout, written to the file header so that the grid
//! a file was dumped on can be identified without the input file
const char *SpacingName(SphThetaSpacing spacing) {
  return (spacing == SphThetaSpacing::uniform_theta) ? "uniform_theta"
                                                     : "uniform_costheta";
}
const char *CenteringName(SphThetaCentering centering) {
  return (centering == SphThetaCentering::cell) ? "cell" : "node";
}
} // namespace

SphericalSurfaceOutput::SphericalSurfaceOutput(ParameterInput *pin, Mesh *pm,
                                               OutputParameters op)
    : BaseTypeOutput(pin, pm, op) {
  mkdir("sph", 0755);

  std::vector<Real> rad = ParseRadii(pin, op);
  int ntheta = pin->GetOrAddInteger(op.block_name, "ntheta", 32);
  SphericalSurface::AngleOptions aopt = ParseAngleOptions(pin, op, ntheta);
  Real xc = pin->GetOrAddReal(op.block_name, "xc", 0.0);
  Real yc = pin->GetOrAddReal(op.block_name, "yc", 0.0);
  Real zc = pin->GetOrAddReal(op.block_name, "zc", 0.0);
  center_tracker = pin->GetOrAddInteger(op.block_name, "center_tracker", -1);
  xc_off = xc;
  yc_off = yc;
  zc_off = zc;
  if (center_tracker >= 0) {
    z4c::Z4c *pz4c = pm->pmb_pack->pz4c;
    if (pz4c == nullptr) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "center_tracker = " << center_tracker
                << " in output block '" << op.block_name
                << "' requires z4c, which is not enabled" << std::endl;
      exit(EXIT_FAILURE);
    }
    if (static_cast<std::size_t>(center_tracker) >= pz4c->ptracker.size()) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "center_tracker = " << center_tracker
                << " in output block '" << op.block_name << "' is out of range for "
                << pz4c->ptracker.size() << " compact object tracker(s)" << std::endl;
      exit(EXIT_FAILURE);
    }
  }
  // the quadrature weights are only useful when integrating over the surface, so they
  // can be switched off if not needed
  dump_weights = pin->GetOrAddBoolean(op.block_name, "weights", true);
  psurf = new SphericalSurface(pm->pmb_pack, ntheta, rad, xc, yc, zc, aopt);
}

SphericalSurfaceOutput::~SphericalSurfaceOutput() { delete psurf; }

void SphericalSurfaceOutput::LoadOutputData(Mesh *pm) {
  if (center_tracker >= 0) {
    CompactObjectTracker *pt = pm->pmb_pack->pz4c->ptracker[center_tracker].get();
    psurf->SetCenter(pt->GetPos(0) + xc_off, pt->GetPos(1) + yc_off,
                     pt->GetPos(2) + zc_off);
  }

  if (out_params.contains_derived) {
    ComputeDerivedVariable(out_params.variable, pm);
  }

  int nout_vars = outvars.size();
  int npoints = psurf->npoints;
  std::vector<int> own_idx;
  std::vector<Real> own_vals;
  for (int n = 0; n < nout_vars; ++n) {
    psurf->InterpolateToSphere(outvars[n].data_index, *(outvars[n].data_ptr));
    if (n == 0) {
      auto &iindcs = psurf->interp_indcs.h_view;
      for (int p = 0; p < npoints; ++p) {
        if (iindcs(p, 0) != -1) own_idx.push_back(p);
      }
      own_vals.resize(own_idx.size() * nout_vars);
    }
    auto &ivals = psurf->interp_vals.h_view;
    for (std::size_t k = 0; k < own_idx.size(); ++k) {
      own_vals[k * nout_vars + n] = ivals(own_idx[k]);
    }
  }

  // each point is owned by exactly one rank, so gather only owned points on rank 0
  if (0 == global_variable::my_rank) {
    Kokkos::realloc(outarray, nout_vars, 1, 1, 1, npoints);
    Kokkos::deep_copy(outarray, 0.0);
  }
  int nown = static_cast<int>(own_idx.size());
#if MPI_PARALLEL_ENABLED
  int nranks = global_variable::nranks;
  std::vector<int> counts(nranks, 0), displs(nranks, 0);
  MPI_Gather(&nown, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
  int ntot = 0;
  if (0 == global_variable::my_rank) {
    for (int r = 0; r < nranks; ++r) {
      displs[r] = ntot;
      ntot += counts[r];
    }
  }
  std::vector<int> all_idx(ntot);
  std::vector<Real> all_vals(static_cast<std::size_t>(ntot) * nout_vars);
  MPI_Gatherv(own_idx.data(), nown, MPI_INT, all_idx.data(), counts.data(),
              displs.data(), MPI_INT, 0, MPI_COMM_WORLD);
  MPI_Datatype point_type;
  MPI_Type_contiguous(nout_vars, MPI_ATHENA_REAL, &point_type);
  MPI_Type_commit(&point_type);
  MPI_Gatherv(own_vals.data(), nown, point_type, all_vals.data(), counts.data(),
              displs.data(), point_type, 0, MPI_COMM_WORLD);
  MPI_Type_free(&point_type);
#else
  int ntot = nown;
  std::vector<int> &all_idx = own_idx;
  std::vector<Real> &all_vals = own_vals;
#endif
  if (0 == global_variable::my_rank) {
    for (int k = 0; k < ntot; ++k) {
      for (int n = 0; n < nout_vars; ++n) {
        outarray(n, 0, 0, 0, all_idx[k]) = all_vals[static_cast<std::size_t>(k) *
                                                    nout_vars + n];
      }
    }
  }
}

void SphericalSurfaceOutput::WriteOutputFile(Mesh *pm, ParameterInput *pin) {
  bool big_end = IsBigEndian();

#if MPI_PARALLEL_ENABLED
  if (0 == global_variable::my_rank) {
#endif
    int nradii = psurf->nradii;
    int nangles = psurf->nangles;

    // Assemble filename
    char fname[BUFSIZ];
    if (nradii == 1) {
      std::snprintf(fname, BUFSIZ, "sph/%s.r=%.2f.%s.%05d.vtk",
                    out_params.file_basename.c_str(), psurf->radii.h_view(0),
                    out_params.file_id.c_str(), out_params.file_number);
    } else {
      std::snprintf(fname, BUFSIZ, "sph/%s.r=%.2f-%.2f.%s.%05d.vtk",
                    out_params.file_basename.c_str(), psurf->radii.h_view(0),
                    psurf->radii.h_view(nradii-1), out_params.file_id.c_str(),
                    out_params.file_number);
    }

    // Open file
    std::ofstream ofile(fname, std::ios::binary);

    ofile << "# vtk DataFile Version 3.0" << std::endl;
    const std::streamsize hdr_prec = ofile.precision();
    ofile << "# AthenaK data at time=" << pm->time
          << " cycle=" << pm->ncycle << " nradii=" << nradii
          << " rmin=" << psurf->radii.h_view(0)
          << " rmax=" << psurf->radii.h_view(nradii-1)
          << " xc=" << std::setprecision(17) << psurf->xc
          << " yc=" << psurf->yc << " zc=" << psurf->zc
          << std::setprecision(hdr_prec)
          << " theta_spacing=" << SpacingName(psurf->theta_spacing)
          << " theta_centering=" << CenteringName(psurf->theta_centering);
    const std::string &blk = out_params.block_name;
    if (pin->DoesParameterExist(blk, "r_spacing")) {
      ofile << " r_spacing=" << pin->GetString(blk, "r_spacing");
    }
    if (pin->DoesParameterExist(blk, "r_scale")) {
      ofile << " r_scale=" << std::setprecision(17) << pin->GetReal(blk, "r_scale")
            << std::setprecision(hdr_prec);
    }
    ofile << std::endl;
    ofile << "BINARY" << std::endl;
    ofile << "DATASET STRUCTURED_GRID" << std::endl;
    // radius varies fastest, then theta, then phi
    ofile << "DIMENSIONS " << nradii << " " << psurf->ntheta
          << " " << psurf->nphi << std::endl;
    ofile << "POINTS " << psurf->npoints << " float\n";

    std::vector<float> buf(3 * static_cast<std::size_t>(psurf->npoints));
    auto write_buf = [&](std::size_t count) {
      if (!big_end) {
        for (std::size_t k = 0; k < count; ++k) Swap4Bytes(&buf[k]);
      }
      ofile.write(reinterpret_cast<char *>(buf.data()), count * sizeof(float));
    };

    for (int i = 0; i < nangles; ++i) {
      for (int r = 0; r < nradii; ++r) {
        std::size_t k = 3 * (static_cast<std::size_t>(i) * nradii + r);
        buf[k] = static_cast<float>(psurf->radii.h_view(r));
        buf[k + 1] = static_cast<float>(psurf->polar_pos.h_view(i, 0));
        buf[k + 2] = static_cast<float>(psurf->polar_pos.h_view(i, 1));
      }
    }
    write_buf(3 * static_cast<std::size_t>(psurf->npoints));

    float t = static_cast<float>(pm->time);
    if (!big_end) {
      Swap4Bytes(&t);
    }
    ofile << "\nFIELD FieldData 3\n";
    ofile << "TIME 1 1 float\n";
    ofile.write(reinterpret_cast<char *>(&t), sizeof(float));

    ofile << "\nCYCLE 1 1 int\n";
    int cycle = pm->ncycle;
    if (!big_end) {
      Swap4Bytes(&cycle);
    }
    ofile.write(reinterpret_cast<char *>(&cycle), sizeof(int));

    // write the radii explicitely
    ofile << "\nRADII 1 " << nradii << " float\n";
    for (int r = 0; r < nradii; ++r) {
      float rr = static_cast<float>(psurf->radii.h_view(r));
      if (!big_end) {
        Swap4Bytes(&rr);
      }
      ofile.write(reinterpret_cast<char *>(&rr), sizeof(float));
    }

    // every block below starts on a new line, since the preceding one ends in binary data
    ofile << "\nPOINT_DATA " << psurf->npoints;
    if (dump_weights) {
      ofile << "\nSCALARS weights float 1" << std::endl;
      ofile << "LOOKUP_TABLE default" << std::endl;
      for (int i = 0; i < nangles; ++i) {
        for (int r = 0; r < nradii; ++r) {
          Real rad = psurf->radii.h_view(r);
          buf[static_cast<std::size_t>(i) * nradii + r] =
              rad * rad * psurf->int_weights.h_view(i);
        }
      }
      write_buf(psurf->npoints);
    }

    int nout_vars = outvars.size();
    for (int n = 0; n < nout_vars; ++n) {
      ofile << "\nSCALARS " << outvars[n].label << " float 1" << std::endl;
      ofile << "LOOKUP_TABLE default" << std::endl;
      for (int r = 0; r < nradii; ++r) {
        for (int i = 0; i < nangles; ++i) {
          buf[static_cast<std::size_t>(i) * nradii + r] =
              static_cast<float>(outarray(n, 0, 0, 0, r * nangles + i));
        }
      }
      write_buf(psurf->npoints);
    }

#if MPI_PARALLEL_ENABLED
  }
#endif

  // increment counters
  out_params.file_number++;
  if (out_params.last_time < 0.0) {
    out_params.last_time = pm->time;
  } else {
    out_params.last_time += out_params.dt;
  }
  pin->SetInteger(out_params.block_name, "file_number", out_params.file_number);
  pin->SetReal(out_params.block_name, "last_time", out_params.last_time);
}
