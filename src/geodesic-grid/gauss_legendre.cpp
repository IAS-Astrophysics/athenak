//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gauss_legendre.cpp
//  \brief Initializes a Gauss-Legendre grid to interpolate data onto

#include <cmath>
#include <iostream>
#include <list>

#include "athena.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "coordinates/coordinates.hpp"
#include "gauss_legendre.hpp"
#include "utils/spherical_harm.hpp"
#include "utils/legendre_roots.hpp"

//----------------------------------------------------------------------------------------
// constructor, initializes data structures and parameters

GaussLegendreGrid::GaussLegendreGrid(MeshBlockPack *pmy_pack, int ntheta, Real rad):
  ntheta(ntheta),
  radius(rad),
  int_weights("int_weights",1),
  cart_pos("cart_pos",1,1),
  polar_pos("polar_pos",1,1),
  interp_vals("interp_vals",1),
  interp_indcs("interp_indcs",1,1),
  interp_wghts("interp_wghts",1,1,1),
  pmy_pack(pmy_pack) {
  // reallocate and set interpolation coordinates, indices, and weights
  int &ng = pmy_pack->pmesh->mb_indcs.ng;
  nangles = 2*ntheta*ntheta;

  // stamp of the mesh the indices below are computed against
  MeshRefinement *pmr = pmy_pack->pmesh->pmr;
  amr_nmb_created = (pmr == nullptr) ? 0 : pmr->nmb_created;
  amr_nmb_deleted = (pmr == nullptr) ? 0 : pmr->nmb_deleted;

  Kokkos::realloc(int_weights,nangles);
  Kokkos::realloc(polar_pos,nangles,2);
  Kokkos::realloc(cart_pos,nangles,3);
  Kokkos::realloc(interp_indcs,nangles,4);
  Kokkos::realloc(interp_wghts,nangles,2*ng,3);

  InitializeAngleAndWeights();
  InitializeRadius();
  SetInterpolationIndices();
  SetInterpolationWeights();
  return;
}

//----------------------------------------------------------------------------------------
//! \brief GaussLegendreGrid destructor

GaussLegendreGrid::~GaussLegendreGrid() {
}

void GaussLegendreGrid::InitializeAngleAndWeights() {
  // calculate roots and weights for the legendre polynomial
  auto roots_and_weights = RootsAndWeights(ntheta);

  // order for storing angle, first theta, then phi
  for (int n=0; n<nangles; ++n) {
    // save the weights
    int_weights.view_host()(n) =  roots_and_weights[1][n%ntheta]*M_PI/ntheta;
    // calculate theta
    polar_pos.view_host()(n,0) = acos(roots_and_weights[0][n%ntheta]);
    // calculate phi
    polar_pos.view_host()(n,1) = 2*M_PI/(2*ntheta)*(n/ntheta);
  }

  // sync to device
  polar_pos.template modify<HostMemSpace>();
  polar_pos.template sync<DevExeSpace>();

  int_weights.template modify<HostMemSpace>();
  int_weights.template sync<DevExeSpace>();
}

void GaussLegendreGrid::InitializeRadius() {
  for (int n=0; n<nangles; ++n) {
    Real &theta = polar_pos.view_host()(n,0);
    Real &phi = polar_pos.view_host()(n,1);
    cart_pos.view_host()(n,0) = radius*cos(phi)*sin(theta);
    cart_pos.view_host()(n,1) = radius*sin(phi)*sin(theta);
    cart_pos.view_host()(n,2) = radius*cos(theta);
  }
  cart_pos.template modify<HostMemSpace>();
  cart_pos.template sync<DevExeSpace>();
}

//----------------------------------------------------------------------------------------
//! \fn void GaussLegendreGrid::SetInterpolationIndices
//! \brief determine which MeshBlocks and MeshBlock zones therein that will be used in
//         interpolation onto the sphere

void GaussLegendreGrid::SetInterpolationIndices() {
  auto &size = pmy_pack->pmb->mb_size;

  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nang1 = nangles - 1;
  auto &rcoord = cart_pos;
  auto &iindcs = interp_indcs;
  for (int n=0; n<=nang1; ++n) {
    // indices default to -1 if angle does not reside in this MeshBlockPack
    iindcs.view_host()(n,0) = -1;
    iindcs.view_host()(n,1) = -1;
    iindcs.view_host()(n,2) = -1;
    iindcs.view_host()(n,3) = -1;
    for (int m=0; m<=nmb1; ++m) {
      // extract MeshBlock bounds
      Real &x1min = size.view_host()(m).x1min;
      Real &x1max = size.view_host()(m).x1max;
      Real &x2min = size.view_host()(m).x2min;
      Real &x2max = size.view_host()(m).x2max;
      Real &x3min = size.view_host()(m).x3min;
      Real &x3max = size.view_host()(m).x3max;

      // extract MeshBlock grid cell spacings
      Real &dx1 = size.view_host()(m).dx1;
      Real &dx2 = size.view_host()(m).dx2;
      Real &dx3 = size.view_host()(m).dx3;

      // Save MeshBlock and zone indicies for nearest position to spherical patch center
      // if this angle position resides in this MeshBlock. NOTE: the upper bounds are
      // exclusive so that a point landing exactly on a MeshBlock face is owned by
      // exactly one block, and the search stops at the first match.
      if ((rcoord.view_host()(n,0) >= x1min && rcoord.view_host()(n,0) < x1max) &&
          (rcoord.view_host()(n,1) >= x2min && rcoord.view_host()(n,1) < x2max) &&
          (rcoord.view_host()(n,2) >= x3min && rcoord.view_host()(n,2) < x3max)) {
        iindcs.view_host()(n,0) = m;
        iindcs.view_host()(n,1) = static_cast<int>(std::floor((rcoord.view_host()(n,0)-
                                                          (x1min+dx1/2.0))/dx1));
        iindcs.view_host()(n,2) = static_cast<int>(std::floor((rcoord.view_host()(n,1)-
                                                          (x2min+dx2/2.0))/dx2));
        iindcs.view_host()(n,3) = static_cast<int>(std::floor((rcoord.view_host()(n,2)-
                                                          (x3min+dx3/2.0))/dx3));
        break;
      }
    }
  }

  // sync dual arrays
  interp_indcs.template modify<HostMemSpace>();
  interp_indcs.template sync<DevExeSpace>();

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GaussLegendreGrid::UpdateInterpolationOnMeshChange
//! \brief recompute interpolation indices and weights after the mesh has changed
//
// interp_indcs stores the *local* MeshBlock index of the owner of each angle, so any
// refinement, derefinement or load balance invalidates it: an index can point at a
// MeshBlock that now covers a different region, or past the end of a shrunken pack.
// Only fires, when the mesh has changed.

void GaussLegendreGrid::UpdateInterpolationOnMeshChange() {
  if (!pmy_pack->pmesh->adaptive) return;

  MeshRefinement *pmr = pmy_pack->pmesh->pmr;
  if (pmr == nullptr) return;
  if (pmr->nmb_created == amr_nmb_created && pmr->nmb_deleted == amr_nmb_deleted) return;

  amr_nmb_created = pmr->nmb_created;
  amr_nmb_deleted = pmr->nmb_deleted;
  SetInterpolationIndices();
  SetInterpolationWeights();

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void GaussLegendreGrid::SetInterpolationWeights
//! \brief set weights used by Lagrangian interpolation

void GaussLegendreGrid::SetInterpolationWeights() {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  auto &size = pmy_pack->pmb->mb_size;
  int &ng = indcs.ng;

  auto &iindcs = interp_indcs;
  auto &iwghts = interp_wghts;
  for (int n=0; n<nangles; ++n) {
    // extract indices
    int &ii0 = iindcs.view_host()(n,0);
    int &ii1 = iindcs.view_host()(n,1);
    int &ii2 = iindcs.view_host()(n,2);
    int &ii3 = iindcs.view_host()(n,3);

    if (ii0==-1) {  // angle not on this rank
      for (int i=0; i<2*ng; ++i) {
        iwghts.view_host()(n,i,0) = 0.0;
        iwghts.view_host()(n,i,1) = 0.0;
        iwghts.view_host()(n,i,2) = 0.0;
      }
    } else {
      // extract spherical grid positions
      Real &x0 = cart_pos.view_host()(n,0);
      Real &y0 = cart_pos.view_host()(n,1);
      Real &z0 = cart_pos.view_host()(n,2);

      // extract MeshBlock bounds
      Real &x1min = size.view_host()(ii0).x1min;
      Real &x1max = size.view_host()(ii0).x1max;
      Real &x2min = size.view_host()(ii0).x2min;
      Real &x2max = size.view_host()(ii0).x2max;
      Real &x3min = size.view_host()(ii0).x3min;
      Real &x3max = size.view_host()(ii0).x3max;

      // set interpolation weights
      for (int i=0; i<2*ng; ++i) {
        iwghts.view_host()(n,i,0) = 1.;
        iwghts.view_host()(n,i,1) = 1.;
        iwghts.view_host()(n,i,2) = 1.;
        for (int j=0; j<2*ng; ++j) {
          if (j != i) {
            Real x1vpi1 = CellCenterX(ii1-ng+i+1, indcs.nx1, x1min, x1max);
            Real x1vpj1 = CellCenterX(ii1-ng+j+1, indcs.nx1, x1min, x1max);
            iwghts.view_host()(n,i,0) *= (x0-x1vpj1)/(x1vpi1-x1vpj1);
            Real x2vpi1 = CellCenterX(ii2-ng+i+1, indcs.nx2, x2min, x2max);
            Real x2vpj1 = CellCenterX(ii2-ng+j+1, indcs.nx2, x2min, x2max);
            iwghts.view_host()(n,i,1) *= (y0-x2vpj1)/(x2vpi1-x2vpj1);
            Real x3vpi1 = CellCenterX(ii3-ng+i+1, indcs.nx3, x3min, x3max);
            Real x3vpj1 = CellCenterX(ii3-ng+j+1, indcs.nx3, x3min, x3max);
            iwghts.view_host()(n,i,2) *= (z0-x3vpj1)/(x3vpi1-x3vpj1);
          }
        }
      }
    }
  }

  // sync dual arrays
  interp_wghts.template modify<HostMemSpace>();
  interp_wghts.template sync<DevExeSpace>();

  return;
}
//----------------------------------------------------------------------------------------
//! \fn void GaussLegendreGrid::InterpolateToSphere
//! \brief interpolate Cartesian data to surface of sphere

void GaussLegendreGrid::InterpolateToSphere(int var_ind, DvceArray5D<Real> &val) {
  // reinitialize interpolation indices and weights if the mesh has changed
  UpdateInterpolationOnMeshChange();

  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is; int &js = indcs.js; int &ks = indcs.ks;
  int &ng = indcs.ng;
  int nang1 = nangles - 1;
  int v = var_ind;

  // reallocate container
  Kokkos::realloc(interp_vals,nangles);
  auto &iindcs = interp_indcs;
  auto &iwghts = interp_wghts;
  auto &ivals = interp_vals;
  par_for("int2sph",DevExeSpace(),0,nang1,
  KOKKOS_LAMBDA(int n) {
    int &ii0 = iindcs.view_device()(n,0);
    int &ii1 = iindcs.view_device()(n,1);
    int &ii2 = iindcs.view_device()(n,2);
    int &ii3 = iindcs.view_device()(n,3);

    if (ii0==-1) {  // angle not on this rank
      ivals.view_device()(n) = 0.0;
    } else {
      Real int_value = 0.0;
      for (int i=0; i<2*ng; i++) {
        for (int j=0; j<2*ng; j++) {
          for (int k=0; k<2*ng; k++) {
            Real iwght =
                iwghts.view_device()(n,i,0)*iwghts.view_device()(n,j,1)*
                    iwghts.view_device()(n,k,2);
            int_value += iwght*val(ii0,v,ii3-(ng-k-ks)+1,ii2-(ng-j-js)+1,ii1-(ng-i-is)+1);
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
