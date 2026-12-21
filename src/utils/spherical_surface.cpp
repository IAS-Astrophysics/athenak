//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gauss_legendre.cpp
//  \brief Initializes a Gauss-Legendre grid to interpolate data onto

#include "spherical_surface.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <list>
#include <vector>

#include "athena.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "coordinates/coordinates.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"

//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

SphericalSurface::SphericalSurface(MeshBlockPack *pmy_pack, int ntheta,
                                   Real rad, Real xc, Real yc, Real zc,
                                   const AngleOptions &aopt)
    : SphericalSurface(pmy_pack, ntheta, std::vector<Real>{rad}, xc, yc, zc, aopt) {}

SphericalSurface::SphericalSurface(MeshBlockPack *pmy_pack, int ntheta,
                                   const std::vector<Real> &rad, Real xc, Real yc,
                                   Real zc, const AngleOptions &aopt)
    : ntheta(ntheta),
      nphi((aopt.nphi < 0) ? 2 * ntheta : aopt.nphi),
      nradii(static_cast<int>(rad.size())),
      theta_spacing(aopt.theta_spacing),
      theta_centering(aopt.theta_centering),
      radii("radii", 1),
      xc(xc),
      yc(yc),
      zc(zc),
      int_weights("int_weights", 1),
      cart_pos("cart_pos", 1, 1),
      polar_pos("polar_pos", 1, 1),
      interp_vals("interp_vals", 1),
      interp_indcs("interp_indcs", 1, 1),
      interp_wghts("interp_wghts", 1, 1, 1),
      pmy_pack(pmy_pack) {
  // reallocate and set interpolation coordinates, indices, and weights
  int &ng = pmy_pack->pmesh->mb_indcs.ng;

  if (ntheta < 1 || nphi < 1) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "SphericalSurface requires ntheta >= 1 and nphi >= 1, got "
              << "ntheta = " << ntheta << ", nphi = " << nphi << std::endl;
    exit(EXIT_FAILURE);
  }
  // node centering places points on both poles, so the ntheta points span ntheta-1
  // intervals and at least two of them are needed
  if (theta_centering == SphThetaCentering::node && ntheta < 2) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "SphericalSurface requires ntheta >= 2 for node centering"
              << std::endl;
    exit(EXIT_FAILURE);
  }

  nangles = ntheta * nphi;
  npoints = nradii * nangles;

  // Allocate memory for the radii DualArray1D<Real>
  // and subsequently fill the array with the specified
  // radii.
  Kokkos::realloc(radii, nradii);
  for (int r = 0; r < nradii; ++r) {
    radii.view_host()(r) = rad[r];
  }

  // Sync to GPU.
  radii.template modify<HostMemSpace>();
  radii.template sync<DevExeSpace>();

  Kokkos::realloc(int_weights, nangles);
  Kokkos::realloc(polar_pos, nangles, 2);
  Kokkos::realloc(cart_pos, npoints, 3);
  Kokkos::realloc(interp_vals, npoints);
  Kokkos::realloc(interp_indcs, npoints, 4);
  Kokkos::realloc(interp_wghts, npoints, 2 * ng, 3);

  InitializeAngleAndWeights();
  InitializeRadius();
  SetInterpolationIndices();
  SetInterpolationWeights();
  return;
}

//----------------------------------------------------------------------------------------
//! \brief SphericalSurface destructor

SphericalSurface::~SphericalSurface() {}

//----------------------------------------------------------------------------------------
//! \fn void SphericalSurface::InitializeAngleAndWeights
//! \brief set the (theta,phi) of every angle and the solid angle it represents
//
// theta increases with the angle index for both spacings, so index 0 is the point
// closest to (cell centering) or on (node centering) the north pole. phi is periodic and
// always starts at phi=0 with spacing 2*pi/nphi.
//
// The weight of an angle is the solid angle of the cell it owns,
//   w = dphi * [cos(theta_minus) - cos(theta_plus)],
// with the cell edges theta_minus/theta_plus clipped to [0,pi]. Node centered grids
// therefore automatically get half weights on the poles, and the weights sum to 4*pi
// exactly for every combination of spacing and centering.

void SphericalSurface::InitializeAngleAndWeights() {
  const Real dphi = 2.0 * M_PI / nphi;
  const bool node = (theta_centering == SphThetaCentering::node);
  // points on both poles span one interval less than there are points
  const Real nspan = static_cast<Real>(node ? ntheta - 1 : ntheta);

  int n = 0;
  for (int i = 0; i < nphi; ++i) {
    Real phi = dphi * i;
    for (int j = 0; j < ntheta; ++j) {
      Real theta, dcos;
      if (theta_spacing == SphThetaSpacing::uniform_theta) {
        Real dth = M_PI / nspan;
        theta = node ? j * dth : (j + 0.5) * dth;
        Real thm = fmax(theta - 0.5 * dth, 0.0);
        Real thp = fmin(theta + 0.5 * dth, M_PI);
        dcos = cos(thm) - cos(thp);
      } else {
        // mu = cos(theta) decreases with j so that theta still increases with j
        Real dmu = 2.0 / nspan;
        Real mu = node ? 1.0 - j * dmu : 1.0 - (j + 0.5) * dmu;
        // roundoff can push mu on the poles just outside of [-1,1]
        theta = acos(fmin(fmax(mu, -1.0), 1.0));
        dcos = fmin(mu + 0.5 * dmu, 1.0) - fmax(mu - 0.5 * dmu, -1.0);
      }
      int_weights.view_host()(n) = dphi * dcos;
      polar_pos.view_host()(n, 0) = theta;
      polar_pos.view_host()(n, 1) = phi;
      n++;
    }
  }

  // sync to device
  polar_pos.template modify<HostMemSpace>();
  polar_pos.template sync<DevExeSpace>();

  int_weights.template modify<HostMemSpace>();
  int_weights.template sync<DevExeSpace>();
}

void SphericalSurface::InitializeRadius() {
  for (int r = 0; r < nradii; ++r) {
    Real &rad = radii.view_host()(r);
    for (int n = 0; n < nangles; ++n) {
      Real &theta = polar_pos.view_host()(n, 0);
      Real &phi = polar_pos.view_host()(n, 1);
      int p = r * nangles + n;
      cart_pos.view_host()(p, 0) = rad * cos(phi) * sin(theta) + xc;
      cart_pos.view_host()(p, 1) = rad * sin(phi) * sin(theta) + yc;
      cart_pos.view_host()(p, 2) = rad * cos(theta) + zc;
    }
  }
  cart_pos.template modify<HostMemSpace>();
  cart_pos.template sync<DevExeSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn bool SphericalSurface::SetCenter
//! \brief move the center of the surfaces to (xc_new,yc_new,zc_new)

bool SphericalSurface::SetCenter(Real xc_new, Real yc_new, Real zc_new) {
  if (xc_new == xc && yc_new == yc && zc_new == zc) return false;

  xc = xc_new;
  yc = yc_new;
  zc = zc_new;

  InitializeRadius();
  SetInterpolationIndices();
  SetInterpolationWeights();

  return true;
}

//----------------------------------------------------------------------------------------
//! \fn void SphericalSurface::SetInterpolationIndices
//! \brief determine which MeshBlocks and MeshBlock zones therein that will be
//! used in
//         interpolation onto the sphere

void SphericalSurface::SetInterpolationIndices() {
  // record the mesh these indices are built against, so that every caller (constructor,
  // SetCenter, UpdateInterpolationOnMeshChange) keeps the AMR stamp up to date
  MeshRefinement *pmr = pmy_pack->pmesh->pmr;
  amr_nmb_created = (pmr == nullptr) ? 0 : pmr->nmb_created;
  amr_nmb_deleted = (pmr == nullptr) ? 0 : pmr->nmb_deleted;

  auto &size = pmy_pack->pmb->mb_size;
  int nmb = pmy_pack->nmb_thispack;
  auto &rcoord = cart_pos;
  auto &iindcs = interp_indcs;
  par_for("sph_indcs", DevExeSpace(), 0, npoints - 1, KOKKOS_LAMBDA(int n) {
    Real x = rcoord.view_device()(n, 0);
    Real y = rcoord.view_device()(n, 1);
    Real z = rcoord.view_device()(n, 2);
    iindcs.view_device()(n, 0) = -1;
    iindcs.view_device()(n, 1) = -1;
    iindcs.view_device()(n, 2) = -1;
    iindcs.view_device()(n, 3) = -1;
    for (int m = 0; m < nmb; ++m) {
      Real x1min = size.view_device()(m).x1min, x1max = size.view_device()(m).x1max;
      Real x2min = size.view_device()(m).x2min, x2max = size.view_device()(m).x2max;
      Real x3min = size.view_device()(m).x3min, x3max = size.view_device()(m).x3max;
      // MeshBlock upper bounds are exclusive so that a point landing exactly on a
      // MeshBlock face is owned by exactly one block; the search stops at first match.
      if (x >= x1min && x < x1max && y >= x2min && y < x2max &&
          z >= x3min && z < x3max) {
        Real dx1 = size.view_device()(m).dx1;
        Real dx2 = size.view_device()(m).dx2;
        Real dx3 = size.view_device()(m).dx3;
        iindcs.view_device()(n, 0) = m;
        iindcs.view_device()(n, 1) =
            static_cast<int>(floor((x - (x1min + dx1 / 2.0)) / dx1));
        iindcs.view_device()(n, 2) =
            static_cast<int>(floor((y - (x2min + dx2 / 2.0)) / dx2));
        iindcs.view_device()(n, 3) =
            static_cast<int>(floor((z - (x3min + dx3 / 2.0)) / dx3));
        break;
      }
    }
  });

  interp_indcs.template modify<DevExeSpace>();
  interp_indcs.template sync<HostMemSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn void SphericalSurface::UpdateInterpolationOnMeshChange
//! \brief recompute interpolation indices and weights after the mesh has changed
//
// interp_indcs stores the *local* MeshBlock index of the owner of each point, so any
// refinement, derefinement or load balance invalidates it: an index can point at a
// MeshBlock that now covers a different region, or past the end of a shrunken pack.
// nmb_created/nmb_deleted are cumulative counters that MeshRefinement only advances when
// blocks were actually redistributed, so comparing against them makes this a no-op on
// the (many) outputs where the mesh did not move.

void SphericalSurface::UpdateInterpolationOnMeshChange() {
  if (!pmy_pack->pmesh->adaptive) return;

  MeshRefinement *pmr = pmy_pack->pmesh->pmr;
  if (pmr == nullptr) return;
  if (pmr->nmb_created == amr_nmb_created && pmr->nmb_deleted == amr_nmb_deleted) return;

  SetInterpolationIndices();
  SetInterpolationWeights();

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void SphericalSurface::SetInterpolationWeights
//! \brief set weights used by Lagrangian interpolation

void SphericalSurface::SetInterpolationWeights() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto &size = pmy_pack->pmb->mb_size;
  int ng = indcs.ng;
  int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  auto &rcoord = cart_pos;
  auto &iindcs = interp_indcs;
  auto &iwghts = interp_wghts;
  par_for("sph_wghts", DevExeSpace(), 0, npoints - 1, KOKKOS_LAMBDA(int n) {
    int ii0 = iindcs.view_device()(n, 0);
    if (ii0 == -1) {
      for (int i = 0; i < 2 * ng; ++i) {
        iwghts.view_device()(n, i, 0) = 0.0;
        iwghts.view_device()(n, i, 1) = 0.0;
        iwghts.view_device()(n, i, 2) = 0.0;
      }
      return;
    }
    int ii1 = iindcs.view_device()(n, 1);
    int ii2 = iindcs.view_device()(n, 2);
    int ii3 = iindcs.view_device()(n, 3);
    Real x0 = rcoord.view_device()(n, 0);
    Real y0 = rcoord.view_device()(n, 1);
    Real z0 = rcoord.view_device()(n, 2);
    Real x1min = size.view_device()(ii0).x1min, x1max = size.view_device()(ii0).x1max;
    Real x2min = size.view_device()(ii0).x2min, x2max = size.view_device()(ii0).x2max;
    Real x3min = size.view_device()(ii0).x3min, x3max = size.view_device()(ii0).x3max;
    for (int i = 0; i < 2 * ng; ++i) {
      Real w1 = 1.0, w2 = 1.0, w3 = 1.0;
      for (int j = 0; j < 2 * ng; ++j) {
        if (j != i) {
          Real x1i = CellCenterX(ii1 - ng + i + 1, nx1, x1min, x1max);
          Real x1j = CellCenterX(ii1 - ng + j + 1, nx1, x1min, x1max);
          w1 *= (x0 - x1j) / (x1i - x1j);
          Real x2i = CellCenterX(ii2 - ng + i + 1, nx2, x2min, x2max);
          Real x2j = CellCenterX(ii2 - ng + j + 1, nx2, x2min, x2max);
          w2 *= (y0 - x2j) / (x2i - x2j);
          Real x3i = CellCenterX(ii3 - ng + i + 1, nx3, x3min, x3max);
          Real x3j = CellCenterX(ii3 - ng + j + 1, nx3, x3min, x3max);
          w3 *= (z0 - x3j) / (x3i - x3j);
        }
      }
      iwghts.view_device()(n, i, 0) = w1;
      iwghts.view_device()(n, i, 1) = w2;
      iwghts.view_device()(n, i, 2) = w3;
    }
  });

  // only the device copy is used, skip the large host sync
  interp_wghts.template modify<DevExeSpace>();
}
//----------------------------------------------------------------------------------------
//! \fn void SphericalSurface::InterpolateToSphere
//! \brief interpolate Cartesian data to surface of sphere

void SphericalSurface::InterpolateToSphere(int var_ind,
                                           DvceArray5D<Real> &val) {
  // reinitialize interpolation indices and weights if the mesh has changed
  UpdateInterpolationOnMeshChange();

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is;
  int &js = indcs.js;
  int &ks = indcs.ks;
  int &ng = indcs.ng;
  int nang1 = npoints - 1;
  int v = var_ind;

  // reallocate container
  auto &iindcs = interp_indcs;
  auto &iwghts = interp_wghts;
  auto &ivals = interp_vals;
  par_for(
      "int2sph", DevExeSpace(), 0, nang1, KOKKOS_LAMBDA(int n) {
        int &ii0 = iindcs.view_device()(n, 0);
        int &ii1 = iindcs.view_device()(n, 1);
        int &ii2 = iindcs.view_device()(n, 2);
        int &ii3 = iindcs.view_device()(n, 3);

        if (ii0 == -1) {  // angle not on this rank
          ivals.view_device()(n) = 0.0;
        } else {
          Real int_value = 0.0;
          for (int i = 0; i < 2 * ng; i++) {
            for (int j = 0; j < 2 * ng; j++) {
              for (int k = 0; k < 2 * ng; k++) {
                Real iwght =
                    iwghts.view_device()(n, i, 0) * iwghts.view_device()(n, j, 1) *
                             iwghts.view_device()(n, k, 2);
                int_value += iwght * val(ii0, v, ii3 - (ng - k - ks) + 1,
                                         ii2 - (ng - j - js) + 1,
                                         ii1 - (ng - i - is) + 1);
              }
            }
          }
          ivals.view_device()(n) = int_value;
        }
      });

  // sync dual arrays
  interp_vals.template modify<DevExeSpace>();
  interp_vals.template sync<HostMemSpace>();

  return;
}

