#ifndef EOS_PRIMITIVE_SOLVER_EOS_HELMHOLTZ_HPP_
#define EOS_PRIMITIVE_SOLVER_EOS_HELMHOLTZ_HPP_
//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_helmholtz.hpp
//  \brief Device port of EOSHelmholtz: a thermal EOS built on a tabulated
//         electron gas (2D in log n_e, log T) plus analytic ion/radiation terms.
//
//  Used only as a sub-component of EOSTransition (never a standalone EOSPolicy).
//  The electron-gas table lives in Kokkos Views and evaluation is device
//  callable. Composition is passed through Y[] via the ScalarVariables indices, plus
//  the binding E_B in Y[iEB] (set by EOSTransition).

///  \warning Assumes the table is uniformly spaced in log n_e and log T.

#include <cassert>
#include <string>
#include <limits>

#include <Kokkos_Core.hpp>

#include "../../athena.hpp"
#include "ps_types.hpp"
#include "eos_policy_interface.hpp"
#include "fermi_dirac.hpp"
#include "nuclear_mass.hpp"
#include "unit_system.hpp"

namespace Primitive {

template<typename LogPolicy> class EOSTransition;

class EOSHelmholtz : public EOSPolicyInterface {
  template<typename LP> friend class EOSTransition;

 public:
  enum TableVariables {
    ECLOGP   = 0,  //! log of electron pressure / 1 MeV fm^-3
    ECENT    = 1,  //! electron entropy per baryon [kb]
    ECLOGEPS = 2,  //! log of electron specific internal energy
    ECETA    = 3,  //! electron degeneracy parameter
    ECDEPSDT = 4,
    ECDPDN   = 5,
    ECDPDT   = 6,
    ECNVARS  = 7
  };
  //! E_B = mbar/mb - 1 slot appended to the composition, and the length of Y.
  static constexpr int iEB = SCNVAR;
  static constexpr int nY  = SCNVAR + 1;

  EOSHelmholtz() :
      m_log_ne("helm log ne", 1),
      m_log_t("helm log T", 1),
      m_t("helm T", 1),
      m_table("helm table", 1, 1, 1),
      m_ne("helm ne", 1),
      m_herm("helm herm", 1, 1, 1) {
    n_species = 1;
    eos_units = MakeNuclear();
    m_initialized = false;
    m_id_log_ne = std::numeric_limits<Real>::quiet_NaN();
    m_id_log_t  = std::numeric_limits<Real>::quiet_NaN();
    m_nn = 0;
    m_nt = 0;
    SetNucleonMasses(mn_codata, mp_codata);

    min_Y[SCYE] = 0.0;  min_Y[SCXN] = 0.0;  min_Y[SCXP] = 0.0;
    min_Y[SCXA] = 0.0;  min_Y[SCXH] = 0.0;  min_Y[SCYH] = 0.0;
    max_Y[SCYE] = 1.0;  max_Y[SCXN] = 1.0;  max_Y[SCXP] = 1.0;
    max_Y[SCXA] = 1.0;  max_Y[SCXH] = 1.0;  max_Y[SCYH] = 1.0;
  }

  /// Reads the table file (host only). Ye range comes from the compose table.
  void ReadTableFromFile(std::string fname, Real min_Ye, Real max_Ye);

  /// Set the baryon mass.
  ///
  /// N.B. mb is a convention, not a physical mass: the reference mass per
  /// baryon that defines rho = mb*n and the rest-mass/eps split.
  KOKKOS_INLINE_FUNCTION void SetBaryonMass(Real new_mb) { mb = new_mb; }

  /// Set the physical nucleon masses [MeV].
  ///
  /// Used by EOSTransition to adopt the values carried by the compose table so
  /// that both halves of the blend build their chemical potentials and
  /// rest-mass zero points from the same constants.
  KOKKOS_INLINE_FUNCTION void SetNucleonMasses(Real new_mn, Real new_mp) {
    mn = new_mn;
    mp = new_mp;
    x_nT[0] = Kokkos::pow(sac_const/mn, 1.5)/g_n;
    x_nT[1] = Kokkos::pow(sac_const/mp, 1.5)/g_p;
  }

  /// Enable/disable the ion Coulomb correction to P, eps and s; thermal: OCP fit, else
  /// the static Wigner-Seitz lattice term alone.
  KOKKOS_INLINE_FUNCTION void SetCoulomb(bool use, bool thermal) {
    use_coulomb = use;
    coulomb_thermal = thermal;
  }
  KOKKOS_INLINE_FUNCTION bool GetCoulomb() const { return use_coulomb; }

  /// Enable/disable the heavy-nucleus excitation energy (exc_k_a, exc_d).
  KOKKOS_INLINE_FUNCTION void SetExcitation(bool use) { use_excitation = use; }

  /// Nucleon mean field [MeV fm^3]: f = e = C (n_n^2 + n_p^2)/2 + C_np n_n n_p.
  KOKKOS_INLINE_FUNCTION void SetNucleonC(Real C, Real C_np) {
    nucleon_C = C;
    nucleon_C_np = C_np;
  }

  //! dU = U_n - U_p: the mean field and the Coulomb shift of mu_p.
  KOKKOS_INLINE_FUNCTION Real InteractionPotentialDifference(Real n, Real T,
                                                             const Real *Y) const {
    return (nucleon_C - nucleon_C_np)*n*(Y[SCXN] - Y[SCXP]) - coulomb_mu_p(n, T, Y);
  }

  /// Electron table scheme, "bilinear" (per channel, .athtab file) or "biquintic"
  /// (Timmes: Hermite interpolation of the free energy, helm_table.dat). The build
  /// decides (-DEIR_BIQUINTIC): compiled in as a runtime branch, the biquintic code
  /// slows the bilinear GPU kernels by a third. This only checks the parfile against it.
  void SetInterpolation(const std::string &scheme);

  KOKKOS_INLINE_FUNCTION bool IsInitialized() const { return m_initialized; }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromE(Real n, Real e, Real *Y) const {
    return TemperatureFromEps(n, e/(mb*n) - 1.0, Y);
  }

  //! Temperature from specific internal energy. guess_it, when given,
  //! warm-starts the bracket hunt with the table index found by a previous
  //! call (the c2p iteration hot path).
  KOKKOS_INLINE_FUNCTION Real TemperatureFromEps(Real n, Real eps, Real *Y,
                                                 int *guess_it = nullptr) const {
    // Lazy bounds: floor-clamped states (the atmosphere) hit the min early-out
    // and never pay for the max bound.
    Real eps_min = MinimumInternalEnergy(n, Y);
    if (eps <= eps_min) { return min_T; }
    Real eps_max = MaximumInternalEnergy(n, Y);
    if (eps >= eps_max) { return max_T; }
    return temperature_from_var(ECLOGEPS, eps, n, Y, guess_it);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromP(Real n, Real p, Real *Y) const {
    // Lazy bounds, as in TemperatureFromEps.
    Real p_min = MinimumPressure(n, Y);
    if (p <= p_min) { return min_T; }
    Real p_max = MaximumPressure(n, Y);
    if (p >= p_max) { return max_T; }
    return temperature_from_var(ECLOGP, p, n, Y);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromEntropy(Real n, Real s, Real *Y) const {
    Real s_min = MinimumEntropy(n, Y);
    Real s_max = MaximumEntropy(n, Y);
    return (s <= s_min) ? min_T
         : (s >= s_max) ? max_T
                        : temperature_from_var(ECENT, s, n, Y);
  }

  KOKKOS_INLINE_FUNCTION Real SpecificInternalEnergy(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECLOGEPS, n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real Energy(Real n, Real T, Real *Y) const {
    return (SpecificInternalEnergy(n, T, Y) + 1.0)*n*mb;
  }

  KOKKOS_INLINE_FUNCTION Real Pressure(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECLOGP, n, T, Y);
  }

  //! Specific internal energy and pressure from one Coulomb prep and nucleon evaluation.
  KOKKOS_INLINE_FUNCTION void EpsAndPressure(Real n, Real T, const Real *Y, Real &eps,
                                             Real &p) const {
    const Real lT = Kokkos::log(T);
    const Real ln_ne = Kokkos::log(n*Y[SCYE]);
    const CoulombPrep cp = coulomb_prep(n, Y);
    const NucleonTerms nt = nucleon_terms(cp, n, T, lT, false, false);
    const Real ne = n*Y[SCYE];
    eps = add_rad_ion_lin(ECLOGEPS, elec(ECLOGEPS, ne, T, ln_ne, lT), n, T, lT, Y, cp,
                          nt);
    p = add_rad_ion_lin(ECLOGP, elec(ECLOGP, ne, T, ln_ne, lT), n, T, lT, Y, cp, nt);
  }

  KOKKOS_INLINE_FUNCTION Real Abar(Real n, Real T, Real *Y) const {
    return 1.0/inverse_abar(Y);
  }

  KOKKOS_INLINE_FUNCTION Real Entropy(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECENT, n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real Enthalpy(Real n, Real T, Real *Y) const {
    return (Pressure(n, T, Y) + Energy(n, T, Y))/n;
  }

  KOKKOS_INLINE_FUNCTION Real SoundSpeed(Real n, Real T, Real *Y) const {
    // Timmes & Arnett (1999) Gamma_1 from the (n, T) derivatives. One table
    // point (log n_e, log T), one Coulomb prep and one nucleon evaluation serve all
    // five channels.
    const Real ln_ne = Kokkos::log(n*Y[SCYE]);
    const Real lT    = Kokkos::log(T);
    const CoulombPrep cp = coulomb_prep(n, Y);
    const NucleonTerms nt = nucleon_terms(cp, n, T, lT, false, true);
    const Real ne    = n*Y[SCYE];
    // electron values of P, eps, dP/dT, deps/dT, dP/dn
    const int chan[5] = {ECLOGP, ECLOGEPS, ECDPDT, ECDEPSDT, ECDPDN};
    Real el[5];
    if constexpr (m_biquintic) {  // one cell, one n_e sum per n_e derivative
      int in, it;
      Real w0, w1, a0[2][3], a1[2][3];
      weight_idx_ln(&w0, &w1, &in, ln_ne);
      weight_idx_lt(&w0, &w1, &it, lT);
      herm_nsums(in, it, ne, 0, a0);
      herm_nsums(in, it, ne, 1, a1);
      el[0] = herm_tsum(ECLOGP,   it, ne, T, a1);
      el[1] = herm_tsum(ECLOGEPS, it, ne, T, a0);
      el[2] = herm_tsum(ECDPDT,   it, ne, T, a1);
      el[3] = herm_tsum(ECDEPSDT, it, ne, T, a0);
      el[4] = herm_cell(ECDPDN, in, it, ne, T);
    }
    // bilinear: each lookup next to its use, as fewer values stay live
    auto ch = [&](int c) {
      const Real v = m_biquintic ? el[c] : elec(chan[c], ne, T, ln_ne, lT);
      return add_rad_ion_lin(chan[c], v, n, T, lT, Y, cp, nt);
    };
    Real pres    = ch(0);
    Real eps     = ch(1);
    Real dpresdt = ch(2);                                   // dP/dT [fm^-3]
    Real dpresdn = ch(4);                                   // dP/dn [MeV]
    Real cv      = ch(3);                                   // deps/dT [1/MeV]
    Real chit    = T/pres*dpresdt;
    Real chin    = n/pres*dpresdn;
    Real x       = pres*chit/(n*mb*T*cv);
    Real gam1    = chit*x + chin;
    Real z = 1.0 + (1.0 + eps)*n*mb/pres;
    return Kokkos::sqrt(gam1/z);
  }

  // Yn/Yp are floored: min_Y[SCXN] is 0 and frozen-out ejecta legitimately
  // reach it, which would send mu -> -inf and overflow the nurates degeneracy
  // parameters. The floor is far below any composition the rates resolve.
  KOKKOS_INLINE_FUNCTION Real NeutronChemicalPotential(Real n, Real T, Real *Y) const {
    Real Yn = Kokkos::fmax(Y[SCXN], min_Y_free);
    Real x  = n*Yn/g_n*Kokkos::pow(sac_const/(mn*T), 1.5);
    return mn + T*fd.EtaFromLnx(Kokkos::log(x)) +
           n*(nucleon_C*Y[SCXN] + nucleon_C_np*Y[SCXP]);
  }

  KOKKOS_INLINE_FUNCTION Real ProtonChemicalPotential(Real n, Real T, Real *Y) const {
    Real Yp = Kokkos::fmax(Y[SCXP], min_Y_free);
    Real x  = n*Yp/g_p*Kokkos::pow(sac_const/(mp*T), 1.5);
    return mp + T*fd.EtaFromLnx(Kokkos::log(x)) +
           n*(nucleon_C*Y[SCXP] + nucleon_C_np*Y[SCXN]) + coulomb_mu_p(n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real ElectronChemicalPotential(Real n, Real T, Real *Y) const {
    return eval_lin_at_nty(ECETA, n, T, Y)*T + me;
  }

  KOKKOS_INLINE_FUNCTION Real BaryonChemicalPotential(Real n, Real T, Real *Y) const {
    return NeutronChemicalPotential(n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real ChargeChemicalPotential(Real n, Real T, Real *Y) const {
    return ProtonChemicalPotential(n, T, Y) - NeutronChemicalPotential(n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real ElectronLeptonChemicalPotential(Real n, Real T,
                                                              Real *Y) const {
    return ElectronChemicalPotential(n, T, Y) + ChargeChemicalPotential(n, T, Y);
  }

  KOKKOS_INLINE_FUNCTION Real MinimumEnthalpy() const { return m_min_h; }
  KOKKOS_INLINE_FUNCTION Real MinimumPressure(Real n, Real *Y) const {
    return Pressure(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumPressure(Real n, Real *Y) const {
    return Pressure(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumInternalEnergy(Real n, Real *Y) const {
    return SpecificInternalEnergy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumInternalEnergy(Real n, Real *Y) const {
    return SpecificInternalEnergy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEntropy(Real n, Real *Y) const {
    return Entropy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEntropy(Real n, Real *Y) const {
    return Entropy(n, max_T, Y);
  }

 private:
  KOKKOS_INLINE_FUNCTION Real inverse_abar(const Real *Y) const {
    Real abar = Y[SCXN] + Y[SCXP] + Y[SCXA]/4 + ((Y[SCXH] > 0.0) ? Y[SCYH] : 0.0);
    if (abar <= 0.0) {
      return 1.0;
    }
    return abar;
  }

  // Ion Coulomb correction in the linear mixing rule: F_C = sum_j N_j T f(Gamma_j) over
  // alphas and heavies with Gamma_j = Z_j^(5/3) Gamma_e (free protons are weakly coupled
  // and carry none, as in the tables), f the one-component
  // plasma fit of Yakovlev & Shalybkov (1989) with the Timmes Helmholtz coefficients
  // (coulomb_thermal), else the static Wigner-Seitz lattice f = u = -0.9 Gamma, s = 0.
  // Returns sums over species per baryon; zero means no correction. The chemical
  // potentials carry it on mu_p alone (coulomb_mu_p), mu_e stays the ideal-gas value.
  struct CoulombTerms {
    Real u;    // E_C/(n_b T) = sum_j y_j u_j
    Real gdu;  // sum_j y_j Gamma_j du_j/dGamma_j
    Real s;    // S_C per baryon in kB
  };
  // The (n, Y)-only part of the ion, free-nucleon and Coulomb terms. Gamma = G/T and the
  // nucleon log(x) = log(x_T) - 1.5 log(T) at fixed (n, Y), so the cbrts and logs are
  // taken once per prep and every temperature then costs a division, and for Gamma < 1
  // one exp in place of the pow.
  // Callers that evaluate many temperatures at one (n, Y) (the inversions, the
  // multi-channel SoundSpeed, the transition strip solver) build the prep once.
  struct CoulombPrep {
    Real inv_abar;       // classical ions (alphas, heavies) per baryon
    Real y_ion[2];       // alpha, heavy ions per baryon in F_C; 0 = no correction
    Real gamma_T[2];     // Gamma*T = Z^(5/3) e^2/a_e [MeV] of alphas and heavies
    Real ln_gamma_T[2];  // log(gamma_T)
    Real y_nuc[2];       // free neutrons, protons per baryon
    Real ln_x_T[2];      // log(x T^1.5), x = n_i lambda^3/g, if the species is present
    Real ex_a;           // heavy-nucleus level density per baryon Xh/k_a [1/MeV]; 0 = off
    Real ex_d;           // excitation gap d/sqrt(Ah) [MeV]
    Real gT_ws;          // sum_j y_j Gamma_j T [MeV], the static-lattice Coulomb sum
    Real p_int;          // nucleon mean-field pressure = energy density [MeV fm^-3]
  };
  KOKKOS_INLINE_FUNCTION CoulombPrep coulomb_prep(Real n, const Real *Y) const {
    CoulombPrep cp;
    cp.inv_abar = Y[SCXA]/4 + ((Y[SCXH] > 0.0) ? Y[SCYH] : 0.0);
    if (Y[SCXN] + Y[SCXP] + cp.inv_abar <= 0.0) { cp.inv_abar = 1.0; }
    for (int i = 0; i < 2; ++i) {
      cp.y_nuc[i] = Y[SCXN + i];
      cp.ln_x_T[i] = (cp.y_nuc[i]*n > 0.0) ? Kokkos::log(n*cp.y_nuc[i]*x_nT[i]) : 0.0;
    }
    for (int j = 0; j < 2; ++j) {
      cp.y_ion[j] = 0.0;
      cp.gamma_T[j] = 0.0;
      cp.ln_gamma_T[j] = 0.0;
    }
    cp.ex_a = (use_excitation && Y[SCXH] > 0.0) ? Y[SCXH]/exc_k_a : 0.0;
    cp.ex_d = (cp.ex_a > 0.0) ? exc_d/Kokkos::sqrt(heavy_a(Y[SCXH], Y[SCYH])) : 0.0;
    const Real nn = n*Y[SCXN], np = n*Y[SCXP];
    cp.p_int = 0.5*nucleon_C*(nn*nn + np*np) + nucleon_C_np*nn*np;
    cp.gT_ws = 0.0;
    if (!use_coulomb || !(Y[SCYE] > 0.0)) { return cp; }
    const Real ne = 4.0*M_PI/3.0*n*Y[SCYE];  // a_e^-3
    if (Y[SCXA] > 0.0) {
      cp.y_ion[0] = Y[SCXA]/4;
      cp.gamma_T[0] = ocp_z53*esqu*Kokkos::cbrt(ne);
      cp.ln_gamma_T[0] = Kokkos::log(cp.gamma_T[0]);
    }
    // Heavy charge from neutrality, capped to [0, A]
    const Real y_h = (Y[SCXH] > 0.0) ? Y[SCYH] : 0.0;
    const Real z_h = (y_h > 0.0) ? Kokkos::fmin(Kokkos::fmax(
                       (Y[SCYE] - Y[SCXP] - Y[SCXA]/2)/y_h, 0.0), heavy_a(Y[SCXH], y_h)) : 0.0;
    if (z_h > 0.0) {
      cp.y_ion[1] = y_h;
      cp.gamma_T[1] = esqu*Kokkos::cbrt(ne*z_h*z_h*z_h*z_h*z_h);
      cp.ln_gamma_T[1] = Kokkos::log(cp.gamma_T[1]);
    }
    cp.gT_ws = cp.y_ion[0]*cp.gamma_T[0] + cp.y_ion[1]*cp.gamma_T[1];
    // Static lattice: P_C does not depend on T, so drop it once per (n, Y) where cold
    // electrons cannot carry it. Every channel and temperature then agrees.
    if (!coulomb_thermal && cp.gT_ws > 0.0) {
      const Real pcoul = -ws_lattice*n*cp.gT_ws/3.0;
      if (cp.p_int + pcoul <= 0.0 && cp.p_int + pcoul +
          elec(ECLOGP, n*Y[SCYE], m_t(0), Kokkos::log(n*Y[SCYE]), m_log_t(0)) <= 0.0) {
        cp.y_ion[0] = cp.y_ion[1] = 0.0;
        cp.gT_ws = 0.0;
      }
    }
    return cp;
  }
  //! One-component-plasma fit at gamma (lng = log gamma): u = E/(N T),
  //! gdu = gamma du/dgamma, s = S/(N kB); the free energy per ion is T (u - s).
  //! x = gamma^(1/4) for gamma >= 1, else x = gamma^(3/2) and y = gamma^b2.
  KOKKOS_INLINE_FUNCTION void ocp_fit(Real gamma, Real lng, Real x, Real y, Real &u,
                                      Real &gdu, Real &s) const {
    constexpr Real a1 = -0.898004, b1 = 0.96786, c1 = 0.220703,
                   d1 = -0.86097, e1 = 2.5269;
    constexpr Real a2 = 0.29561, b2 = ocp_b2, c2 = 0.288675;
    if (gamma >= 1.0) {
      u   = a1*gamma + b1*x + c1/x + d1;
      gdu = a1*gamma + 0.25*(b1*x - c1/x);
      s   = -(3.0*b1*x - 5.0*c1/x + d1*(lng - 1.0) - e1);
    } else {
      u   = -3.0*c2*x + a2*y;
      gdu = -4.5*c2*x + a2*b2*y;
      s   = -(c2*x - a2*(b2 - 1.0)/b2*y);
    }
  }
  KOKKOS_INLINE_FUNCTION void ocp_at(Real gamma, Real lng, Real &u, Real &gdu,
                                     Real &s) const {
    const Real sg = Kokkos::sqrt(gamma);
    if (gamma >= 1.0) {
      ocp_fit(gamma, lng, Kokkos::sqrt(sg), 0.0, u, gdu, s);
    } else {
      ocp_fit(gamma, lng, gamma*sg, Kokkos::exp(ocp_b2*lng), u, gdu, s);
    }
  }
  //! OCP fit sums over the Coulomb species at T, lT = log(T).
  KOKKOS_INLINE_FUNCTION CoulombTerms ocp_terms(const CoulombPrep &cp, Real T,
                                                Real lT) const {
    CoulombTerms c = {0.0, 0.0, 0.0};
    Real u, gdu, sc;
    auto add = [&](Real y) {
      c.u   += y*u;
      c.gdu += y*gdu;
      c.s   += y*sc;
    };
    for (int j = 0; j < 2; ++j) {
      if (cp.y_ion[j] > 0.0) {
        ocp_at(cp.gamma_T[j]/T, cp.ln_gamma_T[j] - lT, u, gdu, sc);
        add(cp.y_ion[j]);
      }
    }
    return c;
  }
  //! lT = log(T), p_nuc the free-nucleon pressure. p_e, when known (the P channel),
  //! saves the electron-pressure lookup of the positivity guard.
  KOKKOS_INLINE_FUNCTION CoulombTerms coulomb_terms(const CoulombPrep &cp, Real n,
                                                     Real T, Real lT, const Real *Y,
                                                     Real p_nuc, Real p_e = -1.0) const {
    if (!(T > 0.0)) {
      return CoulombTerms{0.0, 0.0, 0.0};
    }
    CoulombTerms c = {0.0, 0.0, 0.0};
    if (!coulomb_thermal) {   // positivity is settled in coulomb_prep
      c.u = c.gdu = -ws_lattice*cp.gT_ws/T;
      return c;
    }
    c = ocp_terms(cp, T, lT);
    const Real pcoul = n*T*c.u/3.0;
    const Real p_ir  = asol/3.0*T*T*T*T + n*cp.inv_abar*T + p_nuc + cp.p_int;
    if (p_ir + pcoul <= 0.0) {
      if (p_e < 0.0) {
        p_e = elec(ECLOGP, n*Y[SCYE], T, Kokkos::log(n*Y[SCYE]), lT);
      }
      if (p_e + p_ir + pcoul <= 0.0) {
        return CoulombTerms{0.0, 0.0, 0.0};
      }
    }
    return c;
  }
  //! Coulomb part of mu_p: dF_C/dN_e = T U/(3 Ye) for the electron a proton brings,
  //! so mu_e keeps the ideal value as in the CompOSE tables.
  KOKKOS_INLINE_FUNCTION Real coulomb_mu_p(Real n, Real T, const Real *Y) const {
    if (!use_coulomb) { return 0.0; }
    const CoulombPrep cp = coulomb_prep(n, Y);
    const Real lT = Kokkos::log(T);
    const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y,
                                         nucleon_terms(cp, n, T, lT, false, false).p);
    if (c.u == 0.0) { return 0.0; }  // no ions, or F_C dropped by the guard
    return T*c.u/(3.0*Y[SCYE]);
  }

  //! Heavy-nucleus excitation: ln G = a T exp(-Delta/T) per nucleus, so per baryon
  //! E* = ae T (T + Delta), s* = ae (2T + Delta), no pressure, with ae the returned
  //! (Xh/k_a) exp(-Delta/T).
  KOKKOS_INLINE_FUNCTION Real excitation_ae(const CoulombPrep &cp, Real T) const {
    return (cp.ex_a > 0.0) ? cp.ex_a*Kokkos::exp(-cp.ex_d/T) : 0.0;
  }

  // Free neutrons and protons as nonrelativistic ideal Fermi-Dirac gases (g = 2):
  // pressure and, on request, the entropy per baryon and the pressure derivatives;
  // e = 1.5 P/n.
  struct NucleonTerms {
    Real p;     // pressure [MeV fm^-3]
    Real s;     // entropy per baryon [kB]
    Real dpdt;  // dP/dT at fixed n [fm^-3]
    Real dpdn;  // dP/dn at fixed T [MeV]
  };
  KOKKOS_INLINE_FUNCTION NucleonTerms nucleon_terms(const CoulombPrep &cp, Real n,
                                                    Real T, Real lT, bool entropy,
                                                    bool derivs) const {
    NucleonTerms nt = {0.0, 0.0, 0.0, 0.0};
    for (int i = 0; i < 2; ++i) {
      if (!(cp.y_nuc[i]*n > 0.0)) { continue; }
      const FDGas g = fd.GasFromLnx(cp.ln_x_T[i] - 1.5*lT, entropy, derivs);
      const Real y = cp.y_nuc[i];
      nt.p += y*g.r32;
      if (entropy) { nt.s += y*(2.5*g.r32 - g.eta); }
      if (derivs) {
        nt.dpdt += y*(2.5*g.r32 - 1.5*g.r12);
        nt.dpdn += y*g.r12;
      }
    }
    nt.p    *= n*T;
    nt.dpdt *= n;
    nt.dpdn *= T;
    return nt;
  }

  /// Add the analytic radiation + ion terms to an electron-gas value from elec()
  /// (P_e and u_e themselves, not their logs). lT = log(T); cp = coulomb_prep(n, Y);
  /// nt = nucleon_terms(cp, n, T, ...). ECLOGP and ECLOGEPS return the total itself.
  KOKKOS_INLINE_FUNCTION Real add_rad_ion_lin(int vi, Real var, Real n, Real T,
                                              Real lT, const Real *Y,
                                              const CoulombPrep &cp,
                                              const NucleonTerms &nt) const {
    const Real Ye      = Y[SCYE];
    const Real eps_fac = Ye/mb;
    switch (vi) {
      case ECLOGP: {
        Real pele = var;
        Real ptot = pele + (asol/3.0*T*T*T*T + n*cp.inv_abar*T + nt.p + cp.p_int);
        if (use_coulomb) {
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, nt.p, pele);
          Real pcoul = n*T*c.u/3.0;
          if (ptot + pcoul > 0.0) { ptot += pcoul; }
        }
        return ptot;
      }
      case ECENT: {
        Real srad = 4.0*asol/3.0*T*T*T/n;
        Real Yn = Y[SCXN];
        Real Yp = Y[SCXP];
        Real Ya = Y[SCXA]/4;
        Real Yh = (Y[SCXH] > 0.0) ? Y[SCYH] : 0.0;
        Real sa = (Ya > 0.0) ?
          Ya*(2.5 - Kokkos::log(n*Ya/g_a*Kokkos::pow(sac_const/(ma*T), 1.5))) : 0.0;
        Real sh = 0.0;
        if (Yh > 0.0) {
          Real mbar = mb*(1 + Y[iEB]);
          Real mh   = (mbar - Yn*mn - Yp*mp - Ya*ma)/Yh;
          if (mh > 0.0) {
            sh = Yh*(2.5 - Kokkos::log(n*Yh/g_h*Kokkos::pow(sac_const/(mh*T), 1.5)));
          }
        }
        Real scoul = 0.0;
        if (use_coulomb) {
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, nt.p);
          scoul = c.s;
        }
        const Real sexc = excitation_ae(cp, T)*(2.0*T + cp.ex_d);
        return Ye*var + srad + nt.s + sa + sh + scoul + sexc;
      }
      case ECLOGEPS: {
        Real erad  = asol*T*T*T*T/(n*mb);
        Real eion  = 1.5*(T*cp.inv_abar + nt.p/n)/mb;
        Real ebind = Y[iEB];
        Real eexc  = excitation_ae(cp, T)*T*(T + cp.ex_d)/mb;
        Real eint  = cp.p_int/(n*mb);
        Real etot  = eps_fac*var + erad + eion + ebind + eexc + eint;
        if (use_coulomb) {
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, nt.p);
          etot += T*c.u/mb;
        }
        return etot;
      }
      case ECDEPSDT: {
        Real deraddt = 4.0*asol*T*T*T/(n*mb);
        Real deiondt = 1.5*(cp.inv_abar + nt.dpdt/n)/mb;
        Real decouldt = 0.0;
        if (use_coulomb) {
          // d/dT of T*u/mb with dGamma_j/dT = -Gamma_j/T
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, nt.p);
          decouldt = (c.u - c.gdu)/mb;
        }
        const Real dexcdt = excitation_ae(cp, T)*
                            (2.0*(T + cp.ex_d) + cp.ex_d*cp.ex_d/T)/mb;
        return eps_fac*var + deraddt + deiondt + decouldt + dexcdt;
      }
      case ECDPDN: {
        Real dpiondn = T*cp.inv_abar + nt.dpdn;
        Real dpcouldn = 0.0;
        if (use_coulomb) {
          // d/dn of n*T*u/3 with dGamma_j/dn = Gamma_j/(3n)
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, nt.p);
          dpcouldn = T*(c.u + c.gdu/3.0)/3.0;
        }
        return Ye*var + dpiondn + dpcouldn + 2.0*cp.p_int/n;
      }
      case ECDPDT: {
        Real dpraddt = 4.0/3.0*asol*T*T*T;
        Real dpiondt = n*cp.inv_abar + nt.dpdt;
        Real dpcouldt = 0.0;
        if (use_coulomb) {
          // d/dT of n*T*u/3 with dGamma_j/dT = -Gamma_j/T
          const CoulombTerms c = coulomb_terms(cp, n, T, lT, Y, nt.p);
          dpcouldt = n*(c.u - c.gdu)/3.0;
        }
        return var + dpraddt + dpiondt + dpcouldt;
      }
      case ECETA:
      default:
        return var;
    }
  }

  /// Full channel value at (n, T, Y); ECLOGP/ECLOGEPS return P and eps themselves.
  KOKKOS_INLINE_FUNCTION Real eval_lin_at_nty(int vi, Real n, Real T,
                                              const Real *Y) const {
    const Real lT = Kokkos::log(T);
    const Real ne = n*Y[SCYE];
    Real var = elec(vi, ne, T, Kokkos::log(ne), lT);
    if (vi == ECETA) { return var; }  // no analytic terms: skip the prep
    const CoulombPrep cp = coulomb_prep(n, Y);
    return add_rad_ion_lin(vi, var, n, T, lT, Y, cp,
                           nucleon_terms(cp, n, T, lT, vi == ECENT, vi >= ECDEPSDT));
  }

  /// Pressure and energy density with ln_ne = log(n Ye), lT = log(T) and the prep
  /// supplied by the caller (EOSTransition's strip solver scans T at fixed n, Y).
  KOKKOS_INLINE_FUNCTION Real pressure_at(Real n, Real T, Real ln_ne, Real lT,
                                          const Real *Y, const CoulombPrep &cp) const {
    return add_rad_ion_lin(ECLOGP, elec(ECLOGP, n*Y[SCYE], T, ln_ne, lT), n, T, lT, Y, cp,
                           nucleon_terms(cp, n, T, lT, false, false));
  }
  KOKKOS_INLINE_FUNCTION Real energy_at(Real n, Real T, Real ln_ne, Real lT,
                                        const Real *Y, const CoulombPrep &cp) const {
    return (add_rad_ion_lin(ECLOGEPS, elec(ECLOGEPS, n*Y[SCYE], T, ln_ne, lT), n, T, lT,
                            Y, cp,
                            nucleon_terms(cp, n, T, lT, false, false)) + 1.0)*n*mb;
  }

  KOKKOS_INLINE_FUNCTION void weight_idx_ln(Real *w0, Real *w1, int *in,
                                            Real log_n) const {
    *in = (log_n - m_log_ne(0))*m_id_log_ne;
    if (*in > m_nn - 2) {
      *in = m_nn - 2;
    } else if (*in < 0) {
      *in = 0;
    }
    *w1 = (log_n - m_log_ne(*in))*m_id_log_ne;
    *w0 = 1.0 - (*w1);
  }

  KOKKOS_INLINE_FUNCTION void weight_idx_lt(Real *w0, Real *w1, int *it,
                                            Real log_t) const {
    *it = (log_t - m_log_t(0))*m_id_log_t;
    if (*it > m_nt - 2) {
      *it = m_nt - 2;
    } else if (*it < 0) {
      *it = 0;
    }
    *w1 = (log_t - m_log_t(*it))*m_id_log_t;
    *w0 = 1.0 - (*w1);
  }

  /// Electron-gas value of channel iv at n_e = exp(ln_ne), T = exp(lT), by the scheme
  /// selected with SetInterpolation. P_e and u_e themselves, not their logs.
  KOKKOS_INLINE_FUNCTION Real elec(int iv, Real ne, Real T, Real ln_ne, Real lT) const {
    if constexpr (m_biquintic) {
      int in, it;
      Real w0, w1;
      weight_idx_ln(&w0, &w1, &in, ln_ne);
      weight_idx_lt(&w0, &w1, &it, lT);
      return herm_cell(iv, in, it, ne, T);
    }
    return lin(iv, eval_at_lnty(iv, ln_ne, lT));
  }

  /// Undo the log of the log-stored bilinear channels.
  static KOKKOS_INLINE_FUNCTION Real lin(int iv, Real v) {
    return (iv == ECLOGP || iv == ECLOGEPS) ? Kokkos::exp(v) : v;
  }

  /// Hermite basis functions of Timmes & Swesty (2000) on a cell of width h at
  /// x in [0, 1]: w[k][j] multiplies the k-th derivative at node j, ord is the
  /// derivative taken of the interpolant.
  static KOKKOS_INLINE_FUNCTION void quintic_basis(Real x, Real h, int ord,
                                                   Real w[3][2]) {
    const Real z[2] = {x, 1.0 - x};
    for (int j = 0; j < 2; ++j) {
      const Real y = z[j], sg = 1.0 - 2.0*j;  // d/dx of the mirrored function flips sign
      if (ord == 0) {
        w[0][j] = y*y*y*(y*(-6.0*y + 15.0) - 10.0) + 1.0;
        w[1][j] = sg*h*y*(y*y*(y*(-3.0*y + 8.0) - 6.0) + 1.0);
        w[2][j] = h*h*0.5*y*y*(y*(y*(-y + 3.0) - 3.0) + 1.0);
      } else if (ord == 1) {
        w[0][j] = sg/h*y*y*(y*(-30.0*y + 60.0) - 30.0);
        w[1][j] = y*y*(y*(-15.0*y + 32.0) - 18.0) + 1.0;
        w[2][j] = sg*h*0.5*y*(y*(y*(-5.0*y + 12.0) - 9.0) + 2.0);
      } else {
        w[0][j] = y*(y*(-120.0*y + 180.0) - 60.0)/(h*h);
        w[1][j] = sg/h*y*(y*(-60.0*y + 96.0) - 36.0);
        w[2][j] = 0.5*(y*(y*(-20.0*y + 36.0) - 18.0) + 2.0);
      }
    }
  }
  static KOKKOS_INLINE_FUNCTION void cubic_basis(Real x, Real h, Real w[2][2]) {
    const Real z[2] = {x, 1.0 - x};
    for (int j = 0; j < 2; ++j) {
      const Real y = z[j], sg = 1.0 - 2.0*j;
      w[0][j] = y*y*(2.0*y - 3.0) + 1.0;
      w[1][j] = sg*h*y*(y*(y - 2.0) + 1.0);
    }
  }

  /// Electron channel iv in table cell (in, it) by the Timmes scheme: biquintic Hermite
  /// interpolation of the free energy per electron F(n_e, T) for P_e = n_e^2 F_n,
  /// s_e = -F_T, u_e = F - T F_T and their T derivatives, bicubic for dP_e/dn_e and
  /// eta. Linear in n_e and T as in helmholtz.f90; the table was converted to
  /// (fm^-3, MeV) when read.
  KOKKOS_INLINE_FUNCTION Real herm_cell(int iv, int in, int it, Real ne, Real T) const {
    if (iv == ECDPDN || iv == ECETA) {
      const Real hn = m_ne(in+1) - m_ne(in);
      const Real ht = m_t(it+1) - m_t(it);
      Real wn[2][2], wt[2][2];
      cubic_basis((ne - m_ne(in))/hn, hn, wn);
      cubic_basis((T - m_t(it))/ht, ht, wt);
      const int c0 = (iv == ECDPDN) ? HDPDN : HETA;
      Real v = 0.0;
      for (int jn = 0; jn < 2; ++jn) {
        for (int jt = 0; jt < 2; ++jt) {
          for (int kt = 0; kt < 2; ++kt) {
            for (int kn = 0; kn < 2; ++kn) {
              v += m_herm(in+jn, it+jt, c0 + 2*kt + kn)*wt[kt][jt]*wn[kn][jn];
            }
          }
        }
      }
      // dP/dn_e is clipped at zero as in helmholtz.f90
      return (iv == ECDPDN) ? Kokkos::fmax(v, 0.0) : v;
    }
    Real a[2][3];
    herm_nsums(in, it, ne, (iv == ECLOGP || iv == ECDPDT) ? 1 : 0, a);
    return herm_tsum(iv, it, ne, T, a);
  }

  /// herm_nsum at both T nodes of cell (in, it), for the n_e derivative of order ord.
  KOKKOS_INLINE_FUNCTION void herm_nsums(int in, int it, Real ne, int ord,
                                         Real a[2][3]) const {
    const Real hn = m_ne(in+1) - m_ne(in);
    Real wn[3][2];
    quintic_basis((ne - m_ne(in))/hn, hn, ord, wn);
    herm_nsum(in, it, wn, a[0]);
    herm_nsum(in, it+1, wn, a[1]);
  }

  /// The n_e direction of the biquintic sum at T node it: a[k] multiplies the T basis
  /// function of order k at that node. wn is the n_e basis, of the n_e derivative
  /// wanted. Scans in T at fixed n_e do this once per node.
  KOKKOS_INLINE_FUNCTION void herm_nsum(int in, int it, const Real wn[3][2],
                                        Real a[3]) const {
    for (int k = 0; k < 3; ++k) {
      a[k] = 0.0;
      for (int kn = 0; kn < 3; ++kn) {
        a[k] += m_herm(in, it, 3*k + kn)*wn[kn][0] + m_herm(in+1, it, 3*k + kn)*wn[kn][1];
      }
    }
  }

  /// The T direction of the biquintic sum in cell it, a[j] from herm_nsum at node it+j.
  KOKKOS_INLINE_FUNCTION Real herm_tsum(int iv, int it, Real ne, Real T,
                                        const Real a[2][3]) const {
    const Real ht = m_t(it+1) - m_t(it);
    const Real xt = (T - m_t(it))/ht;
    Real wt[3][2];
    quintic_basis(xt, ht, (iv == ECLOGP || iv == ECLOGEPS) ? 0
                        : (iv == ECDEPSDT) ? 2 : 1, wt);
    if (iv == ECLOGEPS) {  // F - T F_T in one sum
      Real wt1[3][2];
      quintic_basis(xt, ht, 1, wt1);
      for (int k = 0; k < 3; ++k) {
        for (int j = 0; j < 2; ++j) { wt[k][j] -= T*wt1[k][j]; }
      }
    }
    Real v = 0.0;
    for (int k = 0; k < 3; ++k) { v += a[0][k]*wt[k][0] + a[1][k]*wt[k][1]; }
    switch (iv) {
      case ECLOGP: case ECDPDT: return ne*ne*v;
      case ECENT:               return -v;
      case ECDEPSDT:            return -T*v;
      default:                  return v;  // ECLOGEPS
    }
  }

  /// Electron-gas-only bilinear interpolation (no analytic terms).
  KOKKOS_INLINE_FUNCTION Real eval_at_lnty(int iv, Real log_n, Real log_t) const {
    int in, it;
    Real wn0, wn1, wt0, wt1;
    weight_idx_ln(&wn0, &wn1, &in, log_n);
    weight_idx_lt(&wt0, &wt1, &it, log_t);
    return wn0*(wt0*m_table(iv, in+0, it+0) + wt1*m_table(iv, in+0, it+1)) +
           wn1*(wt0*m_table(iv, in+1, it+0) + wt1*m_table(iv, in+1, it+1));
  }

  /// Invert one table variable for temperature at fixed (n, Y). Returns NaN on
  /// bracketing failure. var is the target value itself (P, eps or s), not its log:
  /// the root of var - value is the root of log var - log value, and staying linear
  /// saves a log per evaluation. The analytic terms make f nonlinear in log T inside a
  /// cell, so refine with a false-position (Anderson-Bjorck) iteration.
  KOKKOS_INLINE_FUNCTION Real temperature_from_var(int iv, Real var, Real n,
                                                   const Real *Y,
                                                   int *guess_it = nullptr) const {
    int in;
    Real wn0, wn1;
    const Real ne = n*Y[SCYE];
    weight_idx_ln(&wn0, &wn1, &in, Kokkos::log(ne));
    // Biquintic: the n_e basis is the same at every T of the scan. iv is P, eps or s.
    Real wnh[3][2];
    if constexpr (m_biquintic) {
      const Real hn = m_ne(in+1) - m_ne(in);
      quintic_basis((ne - m_ne(in))/hn, hn, (iv == ECLOGP) ? 1 : 0, wnh);
    }
    // (n, Y)-only parts of the ion/Coulomb terms, identical at every T.
    const CoulombPrep cp = coulomb_prep(n, Y);
    const bool entropy = (iv == ECENT);
    const bool derivs  = (iv >= ECDEPSDT);

    auto f = [=](int it) {
      Real var_pt;
      if constexpr (m_biquintic) {  // at a T node the interpolant is the node datum
        Real a[3];
        herm_nsum(in, it, wnh, a);
        var_pt = (iv == ECLOGP) ? ne*ne*a[0]
               : (iv == ECENT)  ? -a[1] : a[0] - m_t(it)*a[1];
      } else {
        var_pt = lin(iv, wn0*m_table(iv, in+0, it) + wn1*m_table(iv, in+1, it));
      }
      var_pt = add_rad_ion_lin(iv, var_pt, n, m_t(it), m_log_t(it), Y, cp,
                               nucleon_terms(cp, n, m_t(it), m_log_t(it), entropy,
                                             derivs));
      return var - var_pt;
    };

    int ilo = 0;
    int ihi = m_nt - 1;
    Real flo, fhi;
    bool bracketed = false;

    // Hunt locally around the warm-start index first. f = var - var_pt is
    // monotone in it for these channels, so f < 0 puts the root to the left.
    // A miss (stale index, or one left behind by another call) fails the sign
    // check and falls through to the full search below, so any int is safe.
    if (guess_it != nullptr && *guess_it >= 0 && *guess_it < m_nt - 1) {
      int itg = *guess_it;
      Real fl = f(itg);
      Real fh = f(itg + 1);
      if (fl*fh <= 0) {
        ilo = itg; ihi = itg + 1; flo = fl; fhi = fh; bracketed = true;
      } else if (fl < 0 && itg > 0) {              // try shifting left
        Real fl_minus = f(itg - 1);
        if (fl_minus*fl <= 0) {
          ilo = itg - 1; ihi = itg; flo = fl_minus; fhi = fl; bracketed = true;
        }
      } else if (fh > 0 && itg + 2 < m_nt) {       // try shifting right
        Real fh_plus = f(itg + 2);
        if (fh*fh_plus <= 0) {
          ilo = itg + 1; ihi = itg + 2; flo = fh; fhi = fh_plus; bracketed = true;
        }
      }
    }

    if (!bracketed) {
      ilo = 0;
      ihi = m_nt - 1;
      flo = f(ilo);
      fhi = f(ihi);
      while (flo*fhi > 0) {
        if (ilo == ihi - 1) {
          break;
        } else {
          ilo += 1;
          flo = f(ilo);
        }
      }
    }
    if (flo*fhi > 0) {
      return Kokkos::Experimental::quiet_NaN_v<Real>;
    }
    while (ihi - ilo > 1) {
      int ip = ilo + (ihi - ilo)/2;
      Real fp = f(ip);
      if (fp*flo <= 0) {
        ihi = ip;
        fhi = fp;
      } else {
        ilo = ip;
        flo = fp;
      }
    }
    if (guess_it != nullptr) { *guess_it = ilo; }
    Real lthi = m_log_t(ihi);
    Real ltlo = m_log_t(ilo);
    if (flo == 0) { return m_t(ilo); }
    if (fhi == 0) { return m_t(ihi); }

    Real const v_lo = m_biquintic ? 0.0
                    : wn0*m_table(iv, in+0, ilo) + wn1*m_table(iv, in+1, ilo);
    Real const v_hi = m_biquintic ? 0.0
                    : wn0*m_table(iv, in+0, ihi) + wn1*m_table(iv, in+1, ihi);
    Real ah[2][3];
    if constexpr (m_biquintic) {
      herm_nsum(in, ilo, wnh, ah[0]);
      herm_nsum(in, ihi, wnh, ah[1]);
    }
    auto g = [=](Real lt) {
      const Real T = Kokkos::exp(lt);
      Real var_pt;
      if constexpr (m_biquintic) {
        var_pt = herm_tsum(iv, ilo, ne, T, ah);
      } else {
        Real wt = (lt - ltlo)/(lthi - ltlo);
        var_pt  = lin(iv, (1.0 - wt)*v_lo + wt*v_hi);
      }
      return var - add_rad_ion_lin(iv, var_pt, n, T, lt, Y, cp,
                                   nucleon_terms(cp, n, T, lt, entropy, derivs));
    };

    Real la = ltlo, lb_ = lthi;
    Real fa = flo, fb = fhi;
    Real lt   = la - fa*(lb_ - la)/(fb - fa);
    int side  = 0;
    for (int i = 0; i < 50; ++i) {
      Real ft = g(lt);
      if (ft == 0.0) { break; }
      if (ft*fa > 0) {
        if (side == 1) {
          Real m = 1.0 - ft/fa;
          fb = (m > 0) ? fb*m : 0.5*fb;
        }
        la = lt; fa = ft; side = 1;
      } else {
        if (side == -1) {
          Real m = 1.0 - ft/fb;
          fa = (m > 0) ? fa*m : 0.5*fa;
        }
        lb_ = lt; fb = ft; side = -1;
      }
      Real lt_new = la - fa*(lb_ - la)/(fb - fa);
      if (Kokkos::fabs(lt_new - lt) <= 1e-13*(Kokkos::fabs(lt_new) + 1e-13)) {
        lt = lt_new;
        break;
      }
      lt = lt_new;
    }
    return Kokkos::exp(lt);
  }

 private:
  Real m_id_log_ne, m_id_log_t;
  int m_nn, m_nt;
  static constexpr Real m_min_h = 0.0;
  bool m_initialized;
  bool use_coulomb = true;  // ion Coulomb correction
#ifdef EIR_BIQUINTIC
  static constexpr bool m_biquintic = true;   // Timmes Hermite scheme
#else
  static constexpr bool m_biquintic = false;  // bilinear channels
#endif
  bool coulomb_thermal = false;  // OCP fit (true) or static Wigner-Seitz lattice (false)
  bool use_excitation = true;  // heavy-nucleus excitation energy
  Real nucleon_C = 0.0;     // like-nucleon mean field [MeV fm^3]
  Real nucleon_C_np = 0.0;  // neutron-proton mean field [MeV fm^3]

  // Table storage on device.
  DvceArray1D<Real> m_log_ne;
  DvceArray1D<Real> m_log_t;
  DvceArray1D<Real> m_t;       // exp(m_log_t), so scans need no exp per node
  DvceArray3D<Real> m_table;   // (ECNVARS, m_nn, m_nt)
  FDTable fd;                  // free-nucleon Fermi-Dirac functions
  // Biquintic only: n_e nodes and, per node, F and its derivatives at index
  // 3*(T order) + (n_e order), then dP/dn_e and eta with their first and cross
  // derivatives at HDPDN/HETA + 2*(T order) + (n_e order).
  enum { HDPDN = 9, HETA = 13, HNVARS = 17 };
  DvceArray1D<Real> m_ne;
  DvceArray3D<Real> m_herm;    // (m_nn, m_nt, HNVARS)
  void read_timmes_table(const std::string &fname, Real min_Ye, Real max_Ye);

 public:
  static constexpr Real hbarc = 197.3269804;  // MeV fm
  static constexpr Real asol = M_PI*M_PI/(15.0*hbarc*hbarc*hbarc);  // (MeV fm)^-3
  static constexpr Real min_Y_free = 1.0e-30;  // floor for Yn/Yp in log()
  static constexpr Real sac_const = hbarc*hbarc*2.0*M_PI;           // (MeV fm)^2
  static constexpr Real me = 0.5109989461;   // MeV
  static constexpr Real esqu = 1.4399764;    // e^2 [MeV fm]
  static constexpr Real ocp_b2 = 1.9885;    // Gamma < 1 exponent of ocp_fit
  static constexpr Real ocp_z53 = 3.174802103936399;  // 2^(5/3) = Gamma_a/Gamma_p
  static constexpr Real ws_lattice = 0.9;   // Wigner-Seitz lattice energy -0.9 Gamma T
  // Physical nucleon masses [MeV]. The CODATA values are the defaults; when the
  // Helmholtz EOS is driven by EOSTransition these are replaced by the values
  // carried by the compose table (SetNucleonMasses), since the table energies
  // and chemical potentials were built with them.
  static constexpr Real mn_codata = 939.5654133;  // MeV
  static constexpr Real mp_codata = 938.2720813;  // MeV
  Real mn, mp;                                    // MeV
  Real x_nT[2];  // n, p: x*T^1.5/(n Y) = (2 pi hbar^2/m)^1.5/g [MeV^1.5 fm^3]
  // Excitation level density a = Ah/k_a [1/MeV] and gap Delta = d/sqrt(Ah) [MeV], NSE
  // average of the winvne partition functions at 0.6-0.86 MeV.
  Real exc_k_a = 5.7, exc_d = 11.9;
  static constexpr Real ma = 3727.379378;    // MeV
  static constexpr int g_n = 2;
  static constexpr int g_p = 2;
  static constexpr int g_a = 1;
  static constexpr int g_h = 1;
};

}  // namespace Primitive

#endif  // EOS_PRIMITIVE_SOLVER_EOS_HELMHOLTZ_HPP_
