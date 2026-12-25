//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_compose.cpp
//  \brief Implementation of EOSCompose

#include <math.h>

#include <cassert>
#include <cstdio>
#include <limits>
#include <iostream>
#include <cstddef>
#include <string>
#include <type_traits>

#include <Kokkos_Core.hpp>

#include "athena.hpp"
#include "eos_compose.hpp"
#include "utils/tr_table.hpp"
#include "logs.hpp"

namespace Primitive {

template<typename LogPolicy>
void EOSCompOSE<LogPolicy>::ReadTableFromFile(std::string fname) {
  if (m_initialized==false) {
    TableReader::Table table;
    auto read_result = table.ReadTable(fname);
    if (read_result.error != TableReader::ReadResult::SUCCESS) {
      std::cout << read_result.message << "\n"
                << "Table could not be read.\n";
      std::exit(EXIT_FAILURE);
    }
    // Make sure table has correct dimensions
    assert(table.GetNDimensions()==3);
    // TODO(PH) check that required fields are present?

    // Read baryon (neutron) mass
    auto& table_scalars = table.GetScalars();
    mb = table_scalars.at("mn");

    // Physical nucleon masses, kept separately from mb: mb is overwritten with
    // the rho <-> n_b convention (<mhd> bmass) by the transition EOS, while
    // these must stay the values the table's energies and chemical potentials
    // were built with.
    {
      auto it_mn = table_scalars.find("mn");
      auto it_mp = table_scalars.find("mp");
      if (it_mn != table_scalars.end()) { m_table_mn = it_mn->second; }
      if (it_mp != table_scalars.end()) { m_table_mp = it_mp->second; }
    }

    // Get table dimensions
    auto& point_info = table.GetPointInfo();
    m_nn = point_info[0].second;
    m_ny = point_info[1].second;
    m_nt = point_info[2].second;

    // (Re)Allocate device storage
    Kokkos::realloc(m_log_nb, m_nn);
    Kokkos::realloc(m_yq,     m_ny);
    Kokkos::realloc(m_log_t,  m_nt);
    Kokkos::realloc(m_table, ECNVARS, m_nn, m_ny, m_nt);

    // Create host storage to read into
    HostArray1D<Real>::HostMirror host_log_nb = create_mirror_view(m_log_nb);
    HostArray1D<Real>::HostMirror host_yq =     create_mirror_view(m_yq);
    HostArray1D<Real>::HostMirror host_log_t =  create_mirror_view(m_log_t);
    HostArray4D<Real>::HostMirror host_table =  create_mirror_view(m_table);

    // Note that the some quantities are perturbed down slightly from what the top of
    // the table allows. This is because a lot of the interpolation operations need
    // n[i], n[i+1], yq[j], and yq[j+1], where i and j are the indices providing the
    // nearest table values at or below a specified i and yq.
    Real grid_drift = 0.0;
    { // read nb
      Real * table_nb = table["nb"];

      for (size_t in=0; in<m_nn; ++in) {
        host_log_nb(in) = log2_(table_nb[in]);
      }

      m_id_log_nb = 1.0/(host_log_nb(1) - host_log_nb(0));
      min_n = table_nb[0];
      max_n = table_nb[m_nn-1];
      for (size_t in=0; in<m_nn; ++in) {
        grid_drift = Kokkos::fmax(grid_drift, Kokkos::fabs(
            (host_log_nb(in) - host_log_nb(0))*m_id_log_nb - static_cast<Real>(in)));
      }
    }

    { // read yq
      Real * table_yq = table["yq"];
      for (size_t iy=0; iy<m_ny; ++iy) {
        host_yq(iy) = table_yq[iy];
      }
      m_id_yq = 1.0/(host_yq(1) - host_yq(0));
      min_Y[0] = table_yq[0];
      max_Y[0] = table_yq[m_ny-1];
    }

    { // read T
      Real * table_t = table["t"];

      for (size_t it=0; it<m_nt; ++it) {
        host_log_t(it) = log2_(table_t[it]);
      }

      m_id_log_t = 1.0/(host_log_t(1) - host_log_t(0));
      min_T = table_t[0];
      max_T = table_t[m_nt-1];
      for (size_t it=0; it<m_nt; ++it) {
        grid_drift = Kokkos::fmax(grid_drift, Kokkos::fabs(
            (host_log_t(it) - host_log_t(0))*m_id_log_t - static_cast<Real>(it)));
      }
    }

    // The cell lookup assumes nb and T nodes uniform in this LogPolicy's log2_
    if (grid_drift > 1e-3) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << "\n"
                << "EOSCompOSE: the nb/T grid of " << fname << " is not uniform in "
                << (std::is_same_v<LogPolicy, NQTLogs> ? "NQT" : "true") << " log2 (off "
                << "by " << grid_drift << " cells). use_NQT = true needs a table gridded "
                << "uniformly in NQT log2 (*_NQT.athtab), use_NQT = false a standard one."
                << std::endl;
      std::exit(EXIT_FAILURE);
    }

    { // Read Q1 -> log(P)
      Real * table_Q1 = table["Q1"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            Real p_current = table_Q1[iflat]*exp2_(host_log_nb(in));
            host_table(ECLOGP,in,iy,it) = log2_(p_current);
          }
        }
      }
    }

    { // Read Q2 -> S
      Real * table_Q2 = table["Q2"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECENT,in,iy,it) = table_Q2[iflat];
          }
        }
      }
    }

    { // Read Q3-> mu_b
      Real * table_Q3 = table["Q3"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECMUB,in,iy,it) = (table_Q3[iflat]+1)*mb;
          }
        }
      }
    }

    { // Read Q4-> mu_q
      Real * table_Q4 = table["Q4"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECMUQ,in,iy,it) = table_Q4[iflat]*mb;
          }
        }
      }
    }

    { // Read Q5-> mu_le
      Real * table_Q5 = table["Q5"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECMUL,in,iy,it) = table_Q5[iflat]*mb;
          }
        }
      }
    }

    { // Read Q7-> log(e)
      Real * table_Q7 = table["Q7"];
      size_t const npts = m_nn*m_ny*m_nt;
      if constexpr (std::is_same_v<LogPolicy, NQTLogs>) {
        // Tabulate the per-baryon excess over m_mn_eff, which is just below the
        // lowest e/n of the table, with at least 1e-4 m_n of margin
        Real eps_min = table_Q7[0];
        for (size_t i=0; i<npts; ++i) {
          eps_min = Kokkos::fmin(eps_min, table_Q7[i]);
        }
        Real const eps0 = Kokkos::floor(eps_min*1.0e3 - 0.1)*1.0e-3;
        m_mn_eff = (1.0 + eps0)*mb;
        for (size_t in=0; in<m_nn; ++in) {
          for (size_t iy=0; iy<m_ny; ++iy) {
            for (size_t it=0; it<m_nt; ++it) {
              size_t iflat = it + m_nt*(iy + m_ny*in);
              Real eps_res = mb*(table_Q7[iflat] + 1) - m_mn_eff;
              if (!(eps_res > 0.0)) {
                Kokkos::abort("Non-positive energy per baryon above m_mn_eff in table!");
              }
              host_table(ECLOGE,in,iy,it) = log2_(eps_res);
            }
          }
        }
      } else {
        for (size_t in=0; in<m_nn; ++in) {
          for (size_t iy=0; iy<m_ny; ++iy) {
            for (size_t it=0; it<m_nt; ++it) {
              size_t iflat = it + m_nt*(iy + m_ny*in);
              Real e_current = mb*(table_Q7[iflat] + 1)*exp2_(host_log_nb(in));
              host_table(ECLOGE,in,iy,it) = log2_(e_current);
            }
          }
        }
      }
    }

    { // Read cs2-> cs
      Real * table_cs2 = table["cs2"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECCS,in,iy,it) = sqrt(table_cs2[iflat]);
          }
        }
      }
    }

    // Composition channels: needed only by the transition EOS / RHINE. A plain compose
    // run does not use them, so a table lacking them loads with m_has_composition =
    // false; EOSTransition::InitializeTables is what rejects such a table.
    auto clamp01 = [](Real x) { return fmax(0.0, fmin(x, 1.0)); };

    const char *comp_fields[6] = {"Y[n]", "Y[p]", "Y[He4]", "A[N]", "Z[N]", "Y[N]"};
    m_has_composition = true;
    std::string missing;
    for (int l = 0; l < 6; ++l) {
      if (!table.HasField(comp_fields[l])) {
        m_has_composition = false;
        missing += (missing.empty() ? "" : ", ");
        missing += comp_fields[l];
      }
    }
    // Y[n]/Y[p] are consumed on their own by ProtonFraction/NeutronFraction, which do
    // not need the heavy-nucleus channels. All HasField queries precede any operator[].
    // Tables written before these two fields became mandatory do not carry them. Fall
    // back on free npe matter, Y[p] = Yq and Y[n] = 1 - Yq, which keeps such a table
    // usable: exact where there are no nuclei, wrong where there are, so say so.
    const bool has_yn = table.HasField("Y[n]");
    const bool has_yp = table.HasField("Y[p]");
    if (!has_yp || !has_yn) {
      std::cout << "### WARNING in " << __FILE__ << std::endl
                << "The EOS table does not provide "
                << (has_yp ? "Y[n]" : (has_yn ? "Y[p]" : "Y[p] or Y[n]"))
                << ". Approximating the nucleon fractions as free npe matter,"
                << " Y[p] = Yq and Y[n] = 1 - Yq. That is only exact where no nuclei"
                << " are present: regenerate the table before using it with"
                << " bns_nurates.\n";
    }
    if (m_has_composition) {
      std::string opt;
      for (const char *f : {"Y[H2]", "Y[H3]", "Y[He3]", "dU"}) {
        if (table.HasField(f)) {
          opt += (opt.empty() ? "" : ", ");
          opt += f;
        }
      }
      std::cout << "CompOSE table " << fname << ": composition channels present"
                << (opt.empty() ? "; no optional channels" : "; optional: " + opt)
                << std::endl;
    } else {
      std::cout << "CompOSE table " << fname << ": composition channels absent ("
                << missing << "); NSE composition unavailable." << std::endl;
      for (int v : {ECXA, ECXH, ECYH, ECZN}) {
        for (size_t in=0; in<m_nn; ++in) {
          for (size_t iy=0; iy<m_ny; ++iy) {
            for (size_t it=0; it<m_nt; ++it) {
              host_table(v,in,iy,it) = 0.0;
            }
          }
        }
      }
    }

    { // Y[n] -> ECYN
      Real * d = has_yn ? table["Y[n]"] : nullptr;
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECYN,in,iy,it) = has_yn ? clamp01(d[iflat]) : 1.0 - host_yq(iy);
          }
        }
      }
    }

    { // Y[p] -> ECYP
      Real * d = has_yp ? table["Y[p]"] : nullptr;
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECYP,in,iy,it) = has_yp ? clamp01(d[iflat]) : host_yq(iy);
          }
        }
      }
    }

    if (m_has_composition) { // Y[He4] -> ECXA, plus optional light nuclei H2/H3/He3
      Real * d = table["Y[He4]"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECXA,in,iy,it) = clamp01(d[iflat]*4.0);
          }
        }
      }
      const char* light[3] = {"Y[H2]", "Y[H3]", "Y[He3]"};
      const Real amass[3] = {2.0, 3.0, 3.0};
      for (int l = 0; l < 3; ++l) {
        if (!table.HasField(light[l])) { continue; }
        Real * dl = table[light[l]];
        for (size_t in=0; in<m_nn; ++in) {
          for (size_t iy=0; iy<m_ny; ++iy) {
            for (size_t it=0; it<m_nt; ++it) {
              size_t iflat = it + m_nt*(iy + m_ny*in);
              host_table(ECXA,in,iy,it) += clamp01(dl[iflat]*amass[l]);
            }
          }
        }
      }
    }

    if (m_has_composition) { // A[N] -> ECYH (A for now, Y_h below)
      Real * d = table["A[N]"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECYH,in,iy,it) = fmax(1.0, d[iflat]);
          }
        }
      }
    }

    if (m_has_composition) { // Z[N] -> ECZN
      Real * d = table["Z[N]"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECZN,in,iy,it) = d[iflat];
          }
        }
      }
    }

    if (table.HasField("dU")) { // optional dU -> ECDU
      Real * d = table["dU"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            host_table(ECDU,in,iy,it) = d[iflat];
          }
        }
      }
      m_has_dU = true;
    } else {
      std::cout << "### WARNING in " << __FILE__ << std::endl
                << "The EOS table does not provide dU. Setting dU = 0, so"
                << " <bns_nurates>/use_dU has no effect.\n";
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            host_table(ECDU,in,iy,it) = 0.0;
          }
        }
      }
      m_has_dU = false;
    }

    if (m_has_composition) { // Y[N] with A[N] -> ECXH = A_N * Y_N, ECYH = ECXH/A_N
      Real * d = table["Y[N]"];
      for (size_t in=0; in<m_nn; ++in) {
        for (size_t iy=0; iy<m_ny; ++iy) {
          for (size_t it=0; it<m_nt; ++it) {
            size_t iflat = it + m_nt*(iy + m_ny*in);
            const Real a = host_table(ECYH,in,iy,it);
            host_table(ECXH,in,iy,it) = clamp01(a*d[iflat]);
            host_table(ECYH,in,iy,it) = host_table(ECXH,in,iy,it)/a;
          }
        }
      }
    }

    // Copy from host to device
    Kokkos::deep_copy(m_log_nb, host_log_nb);
    Kokkos::deep_copy(m_yq,     host_yq);
    Kokkos::deep_copy(m_log_t,  host_log_t);
    Kokkos::deep_copy(m_table,  host_table);

    m_initialized = true;

    m_min_h = std::numeric_limits<Real>::max();
    // New form of bound based on properties of NQT functions and their
    // departure from 'true' log behaviour
    size_t it = 0; // T = T_min is a safe assumption for the minimum enthalpy
    for (size_t in = 0; in < m_nn-1; ++in) {
      Real const nb = exp2_(host_log_nb(in));
      for (size_t iy = 0; iy < m_ny-1; ++iy) {
        Real min_log2_e_in = Kokkos::fmin(host_table(ECLOGE,in,iy,it),
                                          host_table(ECLOGE,in,iy+1,it));
        Real max_log2_e_in = Kokkos::fmax(host_table(ECLOGE,in,iy,it),
                                          host_table(ECLOGE,in,iy+1,it));

        Real min_log2_e_inp1 = Kokkos::fmin(host_table(ECLOGE,in+1,iy,it),
                                            host_table(ECLOGE,in+1,iy+1,it));
        Real max_log2_e_inp1 = Kokkos::fmax(host_table(ECLOGE,in+1,iy,it),
                                            host_table(ECLOGE,in+1,iy+1,it));

        Real e_over_n_min;
        if constexpr (std::is_same_v<LogPolicy, NQTLogs>) {
          // The tabulated quantity is per baryon and exp2_ is monotonic, so the
          // interpolated value cannot fall below the smallest node
          e_over_n_min = m_mn_eff + Kokkos::fmin(exp2_(min_log2_e_in),
                                                 exp2_(min_log2_e_inp1));
        } else {
          Real pow_e = Kokkos::fmax(
                       Kokkos::fmax(Kokkos::fabs(min_log2_e_inp1-min_log2_e_in),
                                    Kokkos::fabs(max_log2_e_inp1-min_log2_e_in)),
                       Kokkos::fmax(Kokkos::fabs(min_log2_e_inp1-max_log2_e_in),
                                    Kokkos::fabs(max_log2_e_inp1-max_log2_e_in)));
          Real k0 =  3.696e-3; // Exact number rounded up
          Real k1 = -9.709e-3; // Exact number rounded down
          Real fac_e = (1-k0)*Kokkos::exp2(pow_e*k1); // N.B. not exp2_
          e_over_n_min = fac_e*Kokkos::fmin(exp2_(min_log2_e_in)/nb,
                                       exp2_(min_log2_e_inp1)/exp2_(host_log_nb(in+1)));
        }

        Real min_log2_p_in = Kokkos::fmin(host_table(ECLOGP,in,iy,it),
                                          host_table(ECLOGP,in,iy+1,it));
        Real max_log2_p_in = Kokkos::fmax(host_table(ECLOGP,in,iy,it),
                                          host_table(ECLOGP,in,iy+1,it));

        Real min_log2_p_inp1 = Kokkos::fmin(host_table(ECLOGP,in+1,iy,it),
                                            host_table(ECLOGP,in+1,iy+1,it));
        Real max_log2_p_inp1 = Kokkos::fmax(host_table(ECLOGP,in+1,iy,it),
                                            host_table(ECLOGP,in+1,iy+1,it));

        Real pow_p = Kokkos::fmax(
                     Kokkos::fmax(Kokkos::fabs(min_log2_p_inp1-min_log2_p_in),
                                  Kokkos::fabs(max_log2_p_inp1-min_log2_p_in)),
                     Kokkos::fmax(Kokkos::fabs(min_log2_p_inp1-max_log2_p_in),
                                  Kokkos::fabs(max_log2_p_inp1-max_log2_p_in)));

        Real k0 =  3.696e-3; // Exact number rounded up
        Real k1 = -9.709e-3; // Exact number rounded down

        Real fac_p = (1-k0)*Kokkos::exp2(pow_p*k1);

        Real p_over_n_min = fac_p*Kokkos::fmin(exp2_(min_log2_p_in)/nb,
                                         exp2_(min_log2_p_inp1)/exp2_(host_log_nb(in+1)));

        m_min_h = Kokkos::fmin(m_min_h,e_over_n_min+p_over_n_min);
      }
    }
    if (m_min_h <= 0.0) {
      Kokkos::abort("There was a problem computing the minimum enthalpy in the table!");
    }
  } // if (m_initialized==false)
}

template class EOSCompOSE<NormalLogs>;
template class EOSCompOSE<NQTLogs>;

} // namespace Primitive
