//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file bvals_part.cpp
//! \brief

#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>
#include <algorithm>
#include <Kokkos_Core.hpp>
#include <Kokkos_StdAlgorithms.hpp>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "mesh/nghbr_index.hpp"
#include "mesh/mesh.hpp"
#include "particles/particles.hpp"
#include "bvals.hpp"

namespace particles {
//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::UpdateGID()
//! \brief Updates GID of particles that cross boundary of their parent MeshBlock.  If
//! the new GID is on a different rank, then store in sendlist_buf DvceArray: (1) index of
//! particle in prtcl array, (2) destination GID, and (3) destination rank.

KOKKOS_INLINE_FUNCTION
void UpdateGID(int &newgid, NeighborBlock nghbr, int myrank, int *pcounter,
               DualArray1D<ParticleLocationData> slist, int p) {
  newgid = nghbr.gid;
#if MPI_PARALLEL_ENABLED
  if (nghbr.rank != myrank) {
    int index = Kokkos::atomic_fetch_add(pcounter,1);
    slist.d_view(index).prtcl_indx = p;
    slist.d_view(index).dest_gid   = nghbr.gid;
    slist.d_view(index).dest_rank  = nghbr.rank;
  }
#endif
  return;
}

namespace {

// Wrap a single periodic crossing using the distance past the crossed face.
// A tiny overshoot at xmin can round back to xmax, which the new owner excludes.
KOKKOS_INLINE_FUNCTION
Real WrapPeriodicPosition(Real x, Real xmin, Real xmax) {
  if (x < xmin) {
    Real wrapped = xmax - (xmin - x);
    return (wrapped == xmax) ? Kokkos::nextafter(xmax, xmin) : wrapped;
  }
  if (x >= xmax) return xmin + (x - xmax);
  return x;
}

template <typename NeighborViewType>
KOKKOS_INLINE_FUNCTION
int InitializedNeighborIndex(const NeighborViewType &nghbr, const int m, int indx) {
  const int neighbor_count = nghbr.extent_int(1);
  int group_end = indx + 1;
  if (indx >= 0 && indx < 16) {
    group_end = 4*(indx/4 + 1);
  } else if (indx >= 16 && indx < 24) {
    group_end = 16 + 2*((indx - 16)/2 + 1);
  } else if (indx >= 24 && indx < 32) {
    group_end = 24 + 4*((indx - 24)/4 + 1);
  } else if (indx >= 32 && indx < 48) {
    group_end = 32 + 2*((indx - 32)/2 + 1);
  }
  if (group_end > neighbor_count) group_end = neighbor_count;
  while (indx >= 0 && indx < group_end && nghbr(m,indx).gid < 0) ++indx;
  return (indx >= 0 && indx < group_end) ? indx : -1;
}

template <typename NeighborViewType>
KOKKOS_INLINE_FUNCTION
int CoarserFaceNeighbor(const NeighborViewType &nghbr, const int m,
                        const int mylevel, const int ix, const int iy, const int iz) {
  if (ix != 0) {
    int indx = InitializedNeighborIndex(nghbr, m, NeighborIndex(ix,0,0,0,0));
    if (indx >= 0 && nghbr(m,indx).lev < mylevel) return indx;
  }
  if (iy != 0) {
    int indx = InitializedNeighborIndex(nghbr, m, NeighborIndex(0,iy,0,0,0));
    if (indx >= 0 && nghbr(m,indx).lev < mylevel) return indx;
  }
  if (iz != 0) {
    int indx = InitializedNeighborIndex(nghbr, m, NeighborIndex(0,0,iz,0,0));
    if (indx >= 0 && nghbr(m,indx).lev < mylevel) return indx;
  }
  return -1;
}

// For an empty corner slot, the corner region is covered by a coarser MeshBlock stored
// under an edge or a face slot.  A coarser edge neighbor is stored only when both
// components of that edge leave the parent block, so if exactly one component of the
// corner crossing stays inside the parent, one of the three edges holds the coarser
// block that contains the particle.  Check the edges first, then the faces.
template <typename NeighborViewType>
KOKKOS_INLINE_FUNCTION
int CoarserCornerNeighbor(const NeighborViewType &nghbr, const int m,
                          const int mylevel, const int ix, const int iy, const int iz) {
  const int edges[3][3] = {
      {ix, iy, 0}, {ix, 0, iz}, {0, iy, iz}
  };
  for (int e=0; e<3; ++e) {
    int indx = InitializedNeighborIndex(nghbr, m,
                   NeighborIndex(edges[e][0], edges[e][1], edges[e][2], 0, 0));
    if (indx >= 0 && nghbr(m,indx).lev < mylevel) return indx;
  }
  return CoarserFaceNeighbor(nghbr, m, mylevel, ix, iy, iz);
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::SetNewGID()
//! \brief

TaskStatus ParticlesBoundaryValues::SetNewPrtclGID() {
  // create local references for variables in kernel
  auto gids = pmy_part->pmy_pack->gids;
  auto &pr = pmy_part->prtcl_rdata;
  auto &pi = pmy_part->prtcl_idata;
  int npart = pmy_part->nprtcl_thispack;
  auto &mbsize = pmy_part->pmy_pack->pmb->mb_size;
  auto &mblev = pmy_part->pmy_pack->pmb->mb_lev;
  auto &meshsize = pmy_part->pmy_pack->pmesh->mesh_size;
  auto myrank = global_variable::my_rank;
  auto &nghbr = pmy_part->pmy_pack->pmb->nghbr;
  auto &psendl = sendlist;
  auto *pmesh = pmy_part->pmy_pack->pmesh;
  const bool ix1_periodic =
      (pmesh->mesh_bcs[BoundaryFace::inner_x1] == BoundaryFlag::periodic ||
       pmesh->mesh_bcs[BoundaryFace::inner_x1] == BoundaryFlag::shear_periodic);
  const bool ox1_periodic =
      (pmesh->mesh_bcs[BoundaryFace::outer_x1] == BoundaryFlag::periodic ||
       pmesh->mesh_bcs[BoundaryFace::outer_x1] == BoundaryFlag::shear_periodic);
  const bool ix2_periodic =
      (pmesh->mesh_bcs[BoundaryFace::inner_x2] == BoundaryFlag::periodic);
  const bool ox2_periodic =
      (pmesh->mesh_bcs[BoundaryFace::outer_x2] == BoundaryFlag::periodic);
  const bool ix3_periodic =
      (pmesh->mesh_bcs[BoundaryFace::inner_x3] == BoundaryFlag::periodic);
  const bool ox3_periodic =
      (pmesh->mesh_bcs[BoundaryFace::outer_x3] == BoundaryFlag::periodic);
  int counter=0;
#if MPI_PARALLEL_ENABLED
  Kokkos::View<int> atom_count("particle_send_count");
  Kokkos::deep_copy(atom_count, counter);
  int *pcounter = atom_count.data();
#else
  int *pcounter = nullptr;
#endif
  bool &multi_d = pmy_part->pmy_pack->pmesh->multi_d;
  bool &three_d = pmy_part->pmy_pack->pmesh->three_d;

  Kokkos::realloc(sendlist, npart);
  par_for("part_update",DevExeSpace(),0,(npart-1), KOKKOS_LAMBDA(const int p) {
    int m = pi(PGID,p) - gids;
    int mylevel = mblev.d_view(m);
    Real x1 = pr(IPX,p);
    Real x2 = pr(IPY,p);
    Real x3 = pr(IPZ,p);

    // Handle physical-domain exits before an edge/corner lookup can select a
    // transverse neighbor. Periodic exits continue through normal routing below.
    const bool crossed_nonperiodic_boundary =
        (x1 < meshsize.x1min && !ix1_periodic) ||
        (x1 >= meshsize.x1max && !ox1_periodic) ||
        (x2 < meshsize.x2min && !ix2_periodic) ||
        (x2 >= meshsize.x2max && !ox2_periodic) ||
        (x3 < meshsize.x3min && !ix3_periodic) ||
        (x3 >= meshsize.x3max && !ox3_periodic);
    if (crossed_nonperiodic_boundary) {
      const int status = pi(PSTATUS,p);
      if (status == PFROZEN || status == PDELETE_AFTER_SNAPSHOT) return;
      Kokkos::abort("Particle crossed a nonperiodic boundary without being retired");
    }

    // Compare directly with block bounds so rounding cannot turn an interior
    // position into a crossing. The lower face belongs to this block; the upper does not.
    int ix = (x1 < mbsize.d_view(m).x1min) ? -1 :
             ((x1 >= mbsize.d_view(m).x1max) ? 1 : 0);
    int iy = (x2 < mbsize.d_view(m).x2min) ? -1 :
             ((x2 >= mbsize.d_view(m).x2max) ? 1 : 0);
    int iz = (x3 < mbsize.d_view(m).x3min) ? -1 :
             ((x3 >= mbsize.d_view(m).x3max) ? 1 : 0);

    // sublock indices for faces and edges with S/AMR
    int fx = (x1 < 0.5*(mbsize.d_view(m).x1min + mbsize.d_view(m).x1max))? 0 : 1;
    int fy = (x2 < 0.5*(mbsize.d_view(m).x2min + mbsize.d_view(m).x2max))? 0 : 1;
    int fz = (x3 < 0.5*(mbsize.d_view(m).x3min + mbsize.d_view(m).x3max))? 0 : 1;
    fy = multi_d ? fy : 0;
    fz = three_d ? fz : 0;

    // only update particle GID if it has crossed MeshBlock boundary
    if ((abs(ix) + abs(iy) + abs(iz)) != 0) {
      int indx = -1;
      if (iz == 0) {
        if (iy == 0) {
          // x1 face
          indx = NeighborIndex(ix,0,0,0,0);               // neighbor at same level
          if (nghbr.d_view(m,indx).lev > mylevel) {       // neighbor at finer level
            indx = NeighborIndex(ix,0,0,fy,fz);
          }
          indx = InitializedNeighborIndex(nghbr.d_view, m, indx);
        } else if (ix == 0) {
          // x2 face
          indx = NeighborIndex(0,iy,0,0,0);
          if (nghbr.d_view(m,indx).lev > mylevel) {
            indx = NeighborIndex(0,iy,0,fx,fz);
          }
          indx = InitializedNeighborIndex(nghbr.d_view, m, indx);
        } else {
          // x1x2 edge
          indx = NeighborIndex(ix,iy,0,0,0);
          if (nghbr.d_view(m,indx).lev > mylevel) {
            indx = NeighborIndex(ix,iy,0,fz,0);
          }
          indx = InitializedNeighborIndex(nghbr.d_view, m, indx);
          if (indx < 0) {
            indx = CoarserFaceNeighbor(nghbr.d_view, m, mylevel, ix, iy, 0);
          }
        }
      } else if (iy == 0) {
        if (ix == 0) {
          // x3 face
          indx = NeighborIndex(0,0,iz,0,0);
          if (nghbr.d_view(m,indx).lev > mylevel) {
            indx = NeighborIndex(0,0,iz,fx,fy);
          }
          indx = InitializedNeighborIndex(nghbr.d_view, m, indx);
        } else {
          // x3x1 edge
          indx = NeighborIndex(ix,0,iz,0,0);
          if (nghbr.d_view(m,indx).lev > mylevel) {
            indx = NeighborIndex(ix,0,iz,fy,0);
          }
          indx = InitializedNeighborIndex(nghbr.d_view, m, indx);
          if (indx < 0) {
            indx = CoarserFaceNeighbor(nghbr.d_view, m, mylevel, ix, 0, iz);
          }
        }
      } else {
        if (ix == 0) {
          // x2x3 edge
          indx = NeighborIndex(0,iy,iz,0,0);
          if (nghbr.d_view(m,indx).lev > mylevel) {
            indx = NeighborIndex(0,iy,iz,fx,0);
          }
          indx = InitializedNeighborIndex(nghbr.d_view, m, indx);
          if (indx < 0) {
            indx = CoarserFaceNeighbor(nghbr.d_view, m, mylevel, 0, iy, iz);
          }
        } else {
          // corners
          indx = NeighborIndex(ix,iy,iz,0,0);
          if (nghbr.d_view(m,indx).gid < 0) {
            indx = CoarserCornerNeighbor(nghbr.d_view, m, mylevel, ix, iy, iz);
          }
        }
      }

      if (indx < 0) {
        Kokkos::abort("Could not find a valid neighboring MeshBlock for particle");
      }
      UpdateGID(pi(PGID,p), nghbr.d_view(m,indx), myrank, pcounter, psendl, p);

      pr(IPX,p) = WrapPeriodicPosition(x1, meshsize.x1min, meshsize.x1max);
      pr(IPY,p) = WrapPeriodicPosition(x2, meshsize.x2min, meshsize.x2max);
      pr(IPZ,p) = WrapPeriodicPosition(x3, meshsize.x3min, meshsize.x3max);
    }
  });
#if MPI_PARALLEL_ENABLED
  Kokkos::deep_copy(counter, atom_count);
#endif
  nprtcl_send = counter;
  Kokkos::resize(sendlist, nprtcl_send);
  // sync sendlist device array with host
  sendlist.template modify<DevExeSpace>();
  sendlist.template sync<HostMemSpace>();

  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::CountSendsAndRecvs()
//! \brief

TaskStatus ParticlesBoundaryValues::CountSendsAndRecvs() {
#if MPI_PARALLEL_ENABLED
  // Sort sendlist on host by destrank.
  namespace KE = Kokkos::Experimental;
  std::sort(KE::begin(sendlist.h_view), KE::end(sendlist.h_view), SortByRank);
  // sync sendlist host array with device.  This results in sorted array on device
  sendlist.template modify<HostMemSpace>();
  sendlist.template sync<DevExeSpace>();

  // load STL::vector of ParticleMessageData with <sendrank, recvrank, nprtcls> for sends
  // from this rank. Length will be nsends; initially this length is unknown
  sends_thisrank.clear();
  if (nprtcl_send > 0) {
    // Split each destination into ordered messages before sharing the counts.
    // Both buffers use the same particle boundaries and fit an int byte count.
    const std::size_t record_bytes = std::max(pmy_part->nrdata*sizeof(Real),
                                              pmy_part->nidata*sizeof(int));
    const int max_particles = std::numeric_limits<int>::max()/record_bytes;
    int &myrank = global_variable::my_rank;
    int rank = sendlist.h_view(0).dest_rank;
    int nprtcl = 1;

    for (int n=1; n<nprtcl_send; ++n) {
      if (sendlist.h_view(n).dest_rank == rank && nprtcl < max_particles) {
        ++nprtcl;
      } else {
        sends_thisrank.emplace_back(ParticleMessageData(myrank,rank,nprtcl));
        rank = sendlist.h_view(n).dest_rank;
        nprtcl = 1;
      }
    }
    sends_thisrank.emplace_back(ParticleMessageData(myrank,rank,nprtcl));
  }
  nsends = sends_thisrank.size();

  // Share the number of outgoing messages on each rank
  nsends_eachrank[global_variable::my_rank] = nsends;
  MPI_Allgather(&nsends, 1, MPI_INT, nsends_eachrank.data(), 1, MPI_INT, mpi_comm_part);

  // Now share ParticleMessageData amongst all ranks
  // First create vector of starting indices in full vector
  std::vector<int> nsends_displ;
  nsends_displ.resize(global_variable::nranks);
  nsends_displ[0] = 0;
  for (int n=1; n<(global_variable::nranks); ++n) {
    nsends_displ[n] = nsends_displ[n-1] + nsends_eachrank[n-1];
  }
  int nsends_allranks = nsends_displ[global_variable::nranks - 1] +
                        nsends_eachrank[global_variable::nranks - 1];
  // Load ParticleMessageData on this rank into full vector
  sends_allranks.resize(nsends_allranks, ParticleMessageData(0,0,0));
  for (int n=0; n<nsends_eachrank[global_variable::my_rank]; ++n) {
    sends_allranks[n + nsends_displ[global_variable::my_rank]] = sends_thisrank[n];
  }

  // Share tuples using MPI derived data type for tuple of 3*int
  MPI_Datatype mpi_ituple;
  MPI_Type_contiguous(3, MPI_INT, &mpi_ituple);
  MPI_Type_commit(&mpi_ituple);
  MPI_Allgatherv(MPI_IN_PLACE, nsends_eachrank[global_variable::my_rank],
                   mpi_ituple, sends_allranks.data(), nsends_eachrank.data(),
                   nsends_displ.data(), mpi_ituple, mpi_comm_part);
  MPI_Type_free(&mpi_ituple);
#endif
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::InitPrtclRecv()
//! \brief

TaskStatus ParticlesBoundaryValues::InitPrtclRecv() {
#if MPI_PARALLEL_ENABLED
  // load STL::vector of ParticleMessageData with <sendrank,recvrank,nprtcl_recv> for
  // receives // on this rank. Length will be nrecvs, initially this length is unknown
  recvs_thisrank.clear();

  int nsends_allranks = sends_allranks.size();
  for (int n=0; n<nsends_allranks; ++n) {
    if (sends_allranks[n].recvrank == global_variable::my_rank) {
      recvs_thisrank.emplace_back(sends_allranks[n]);
    }
  }
  nrecvs = recvs_thisrank.size();

  // Figure out how many particles will be received from all ranks
  nprtcl_recv=0;
  for (int n=0; n<nrecvs; ++n) {
    nprtcl_recv += recvs_thisrank[n].nprtcls;
  }

  // Allocate receive buffer
  const std::size_t count = nprtcl_recv;
  Kokkos::realloc(prtcl_rrecvbuf, pmy_part->nrdata*count);
  Kokkos::realloc(prtcl_irecvbuf, pmy_part->nidata*count);

  // Post non-blocking receives
  bool no_errors=true;
  rrecv_req.clear();
  irecv_req.clear();
  for (int n=0; n<nrecvs; ++n) {
    rrecv_req.emplace_back(MPI_REQUEST_NULL);
    irecv_req.emplace_back(MPI_REQUEST_NULL);
  }

  // Init receives for Reals
  std::size_t data_start=0;
  for (int n=0; n<nrecvs; ++n) {
    // calculate amount of data to be passed, get pointer to variables
    int data_size = (pmy_part->nrdata)*(recvs_thisrank[n].nprtcls);
    auto *recv_ptr = prtcl_rrecvbuf.data() + data_start;
    int drank = recvs_thisrank[n].sendrank;
    int tag = 0; // 0 for Reals, 1 for ints

    // Post non-blocking receive
    int ierr = MPI_Irecv(recv_ptr, data_size, MPI_ATHENA_REAL, drank, tag,
                         mpi_comm_part, &(rrecv_req[n]));
    if (ierr != MPI_SUCCESS) {no_errors=false;}
    data_start += data_size;
  }
  // Init receives for ints
  data_start=0;
  for (int n=0; n<nrecvs; ++n) {
    // calculate amount of data to be passed, get pointer to variables
    int data_size = (pmy_part->nidata)*(recvs_thisrank[n].nprtcls);
    auto *recv_ptr = prtcl_irecvbuf.data() + data_start;
    int drank = recvs_thisrank[n].sendrank;
    int tag = 1; // 0 for Reals, 1 for ints

    // Post non-blocking receive
    int ierr = MPI_Irecv(recv_ptr, data_size, MPI_INT, drank, tag,
                         mpi_comm_part, &(irecv_req[n]));
    if (ierr != MPI_SUCCESS) {no_errors=false;}
    data_start += data_size;
  }

  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "MPI error in posting non-blocking receives" << std::endl;
    std::exit(EXIT_FAILURE);
  }
#endif
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::PackAndSendPrtcls()
//! \brief

TaskStatus ParticlesBoundaryValues::PackAndSendPrtcls() {
#if MPI_PARALLEL_ENABLED
  // Figure out how many particles will be sent from this ranks
  nprtcl_send=0;
  for (int n=0; n<nsends; ++n) {
    nprtcl_send += sends_thisrank[n].nprtcls;
  }

  bool no_errors=true;
  if (nprtcl_send > 0) {
    // Allocate send buffer
    const std::size_t count = nprtcl_send;
    Kokkos::realloc(prtcl_rsendbuf, pmy_part->nrdata*count);
    Kokkos::realloc(prtcl_isendbuf, pmy_part->nidata*count);

    // sendlist on device is already sorted by destrank in CountSendAndRecvs()
    // Use sendlist on device to load particles into send buffer ordered by dest_rank
    int nrdata = pmy_part->nrdata;
    int nidata = pmy_part->nidata;
    auto &pr = pmy_part->prtcl_rdata;
    auto &pi = pmy_part->prtcl_idata;
    auto &rsendbuf = prtcl_rsendbuf;
    auto &isendbuf = prtcl_isendbuf;
    auto psendl = sendlist.d_view;
    par_for("ppack",DevExeSpace(),0,(nprtcl_send-1), KOKKOS_LAMBDA(const int n) {
      int p = psendl(n).prtcl_indx;
      for (int i=0; i<nidata; ++i) {
        isendbuf(nidata*static_cast<std::size_t>(n) + i) = pi(i,p);
      }
      for (int i=0; i<nrdata; ++i) {
        rsendbuf(nrdata*static_cast<std::size_t>(n) + i) = pr(i,p);
      }
    });

    // Post non-blocking sends
    Kokkos::fence();
    rsend_req.clear();
    isend_req.clear();
    for (int n=0; n<nsends; ++n) {
      rsend_req.emplace_back(MPI_REQUEST_NULL);
      isend_req.emplace_back(MPI_REQUEST_NULL);
    }

    // Send Reals
    std::size_t data_start=0;
    for (int n=0; n<nsends; ++n) {
      // calculate amount of data to be passed, get pointer to variables
      int data_size = nrdata*(sends_thisrank[n].nprtcls);
      auto *send_ptr = prtcl_rsendbuf.data() + data_start;
      int drank = sends_thisrank[n].recvrank;
      int tag = 0; // 0 for Reals, 1 for ints

      // Post non-blocking sends
      int ierr = MPI_Isend(send_ptr, data_size, MPI_ATHENA_REAL, drank, tag,
                           mpi_comm_part, &(rsend_req[n]));
      if (ierr != MPI_SUCCESS) {no_errors=false;}
      data_start += data_size;
    }
    // Send ints
    data_start=0;
    for (int n=0; n<nsends; ++n) {
      // calculate amount of data to be passed, get pointer to variables
      int data_size = nidata*(sends_thisrank[n].nprtcls);
      auto *send_ptr = prtcl_isendbuf.data() + data_start;
      int drank = sends_thisrank[n].recvrank;
      int tag = 1; // 0 for Reals, 1 for ints

      // Post non-blocking sends
      int ierr = MPI_Isend(send_ptr, data_size, MPI_INT, drank, tag,
                           mpi_comm_part, &(isend_req[n]));
      if (ierr != MPI_SUCCESS) {no_errors=false;}
      data_start += data_size;
    }
  }

  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "MPI error in posting non-blocking receives" << std::endl;
    std::exit(EXIT_FAILURE);
  }
#endif
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::RecvAndUnpackPrtcls()
//! \brief

TaskStatus ParticlesBoundaryValues::RecvAndUnpackPrtcls() {
#if MPI_PARALLEL_ENABLED
  // Sort sendlist on host by index in particle array
  namespace KE = Kokkos::Experimental;
  std::sort(KE::begin(sendlist.h_view), KE::end(sendlist.h_view), SortByIndex);
  // sync sendlist host array with device.  This results in sorted array on device
  sendlist.template modify<HostMemSpace>();
  sendlist.template sync<DevExeSpace>();

  // increase size of particle arrays if needed
  int new_npart = pmy_part->nprtcl_thispack + (nprtcl_recv - nprtcl_send);
  if (nprtcl_recv > nprtcl_send) {
    Kokkos::resize(pmy_part->prtcl_idata, pmy_part->nidata, new_npart);
    Kokkos::resize(pmy_part->prtcl_rdata, pmy_part->nrdata, new_npart);
  }

  // check that particle communications have all completed
  bool bflag = false;
  bool no_errors=true;
  for (int n=0; n<nrecvs; ++n) {
    int test;
    int ierr = MPI_Test(&(rrecv_req[n]), &test, MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) {no_errors=false;}
    if (!(static_cast<bool>(test))) {
      bflag = true;
    }
    ierr = MPI_Test(&(irecv_req[n]), &test, MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) {no_errors=false;}
    if (!(static_cast<bool>(test))) {
      bflag = true;
    }
  }
  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
              << std::endl << "MPI error in testing non-blocking receives"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
  // exit if particle communications have not completed
  if (bflag) {return TaskStatus::incomplete;}

  // unpack particles into positions of sent particles
  if (nprtcl_recv > 0) {
    int nrdata = pmy_part->nrdata;
    int nidata = pmy_part->nidata;
    auto &pr = pmy_part->prtcl_rdata;
    auto &pi = pmy_part->prtcl_idata;
    auto &rrecvbuf = prtcl_rrecvbuf;
    auto &irecvbuf = prtcl_irecvbuf;
    auto psendl = sendlist.d_view;
    int nsend = nprtcl_send;
    int &npart = pmy_part->nprtcl_thispack;
    par_for("punpack",DevExeSpace(),0,(nprtcl_recv-1), KOKKOS_LAMBDA(const int n) {
      int p;
      if (n < nsend) {
        p = psendl(n).prtcl_indx; // place particles in holes created by sends
      } else {
        p = npart + (n - nsend);  // place particle at end of arrays
      }
      for (int i=0; i<nidata; ++i) {
        pi(i,p) = irecvbuf(nidata*static_cast<std::size_t>(n) + i);
      }
      for (int i=0; i<nrdata; ++i) {
        pr(i,p) = rrecvbuf(nrdata*static_cast<std::size_t>(n) + i);
      }
    });
  }

  // At this point have filled npart_recv holes in particle arrays from sends
  // If (nprtcl_recv < nprtcl_send), have to move particles from end of arrays to fill
  // remaining holes
  int nremain = nprtcl_send - nprtcl_recv;
  if (nremain > 0) {
    int &npart = pmy_part->nprtcl_thispack;
    int i_last_hole = nprtcl_send-1;
    int i_next_hole = nprtcl_recv;
    for (int n=1; n<=nremain; ++n) {
      int nend = npart-n;
      if (nend > sendlist.h_view(i_last_hole).prtcl_indx) {
        // copy particle from end into hole
        int next_hole = sendlist.h_view(i_next_hole).prtcl_indx;
        auto rdest = Kokkos::subview(pmy_part->prtcl_rdata, Kokkos::ALL, next_hole);
        auto rsrc  = Kokkos::subview(pmy_part->prtcl_rdata, Kokkos::ALL, nend);
        Kokkos::deep_copy(rdest, rsrc);
        auto idest = Kokkos::subview(pmy_part->prtcl_idata, Kokkos::ALL, next_hole);
        auto isrc  = Kokkos::subview(pmy_part->prtcl_idata, Kokkos::ALL, nend);
        Kokkos::deep_copy(idest, isrc);
        i_next_hole += 1;
      } else {
        // this index contains a hole, so do nothing except find new index of last hole
        i_last_hole -= 1;
      }
    }

    // shrink size of particle data arrays
    Kokkos::resize(pmy_part->prtcl_idata, pmy_part->nidata, new_npart);
    Kokkos::resize(pmy_part->prtcl_rdata, pmy_part->nrdata, new_npart);
  }

  // Update this population, then refresh aggregate particle counts.
  pmy_part->nprtcl_thispack = new_npart;
  pmy_part->pmy_pack->pmesh->UpdateParticleCounts();
#endif
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::ClearPrtclSend()
//! \brief

TaskStatus ParticlesBoundaryValues::ClearPrtclSend() {
#if MPI_PARALLEL_ENABLED
  bool no_errors=true;
  // wait for all non-blocking sends for vars to finish before continuing
  for (int n=0; n<nsends; ++n) {
    int ierr = MPI_Wait(&(rsend_req[n]), MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) {no_errors=false;}
    ierr = MPI_Wait(&(isend_req[n]), MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) {no_errors=false;}
  }
  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
       << std::endl << "MPI error in clearing sends" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  rsend_req.clear();
  isend_req.clear();
#endif
  nsends=0;
  return TaskStatus::complete;
}

//----------------------------------------------------------------------------------------
//! \fn void ParticlesBoundaryValues::ClearPrtclRecv()
//! \brief

TaskStatus ParticlesBoundaryValues::ClearPrtclRecv() {
#if MPI_PARALLEL_ENABLED
  bool no_errors=true;
  // wait for all non-blocking receives to finish before continuing
  for (int n=0; n<nrecvs; ++n) {
    int ierr = MPI_Wait(&(rrecv_req[n]), MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) {no_errors=false;}
    ierr = MPI_Wait(&(irecv_req[n]), MPI_STATUS_IGNORE);
    if (ierr != MPI_SUCCESS) {no_errors=false;}
  }
  // Quit if MPI error detected
  if (!(no_errors)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
       << std::endl << "MPI error in clearing receives" << std::endl;
    std::exit(EXIT_FAILURE);
  }
  rrecv_req.clear();
  irecv_req.clear();
#endif
  nrecvs=0;
  return TaskStatus::complete;
}

} // namespace particles
