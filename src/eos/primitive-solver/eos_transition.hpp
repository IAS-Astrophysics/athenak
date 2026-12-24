#ifndef EOS_PRIMITIVE_SOLVER_EOS_TRANSITION_HPP_
#define EOS_PRIMITIVE_SOLVER_EOS_TRANSITION_HPP_
//========================================================================================
// PrimitiveSolver equation-of-state framework
// Copyright(C) 2023 Jacob M. Fields <jmf6719@psu.edu>
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file eos_transition.hpp
//  \brief Device port of EOSTransition: a density/temperature blend between the
//         CompOSE (NSE) table and the Helmholtz (out-of-NSE) thermal EOS.
//
//  The two sub-EOSs are held by value; their tables live in Kokkos Views so the
//  whole policy is device-copyable. All log/exp math internal to the blend uses
//  natural logs; compose grid nodes and table values are decoded via the
//  compose LogPolicy (log2_/exp2_).

#include <cassert>
#include <string>
#include <limits>

#include <Kokkos_Core.hpp>

#include "../../athena.hpp"
#include "ps_types.hpp"
#include "eos_policy_interface.hpp"
#include "unit_system.hpp"
#include "logs.hpp"
#include "numtools_root.hpp"
#include "eos_compose.hpp"
#include "eos_helmholtz.hpp"
#include "nuclear_mass.hpp"

namespace Primitive {

template<typename LogPolicy>
class EOSTransition : public EOSPolicyInterface, public LogPolicy,
                      public SupportsEntropy, public SupportsChemicalPotentials,
                      public SupportsTransition,
                      public SupportsInteractionPotentialDifference {
 private:
  using LogPolicy::log2_;
  using LogPolicy::exp2_;

 protected:
  //! Xn, Xp, Xa, Xh are the mass fractions of one baryon pool: sum(X) = 1.
  //! Ye and Y_h = X_h/A_h carry no such constraint.
  static constexpr int i_massfrac = SCXN;
  static constexpr int n_massfrac = 4;
  static constexpr int i_yefrac = SCYE;

  EOSTransition() {
    n_species = SCNVAR;
    eos_units = MakeNuclear();
    m_initialized = false;

    min_Y[SCYE] = 0.0;  min_Y[SCXN] = 0.0;  min_Y[SCXP] = 0.0;
    min_Y[SCXA] = 0.0;  min_Y[SCXH] = 0.0;  min_Y[SCYH] = 0.0;
    max_Y[SCYE] = 1.0;  max_Y[SCXN] = 1.0;  max_Y[SCXP] = 1.0;
    max_Y[SCXA] = 1.0;  max_Y[SCXH] = 1.0;  max_Y[SCYH] = 1.0;

    m_min_h          = std::numeric_limits<Real>::max();
    m_trans_T_width  = std::numeric_limits<Real>::quiet_NaN();
    m_trans_ln_width = std::numeric_limits<Real>::quiet_NaN();
    trans_T_start    = std::numeric_limits<Real>::quiet_NaN();
    trans_T_end      = std::numeric_limits<Real>::quiet_NaN();
    trans_ln_start   = std::numeric_limits<Real>::quiet_NaN();
    trans_ln_end     = std::numeric_limits<Real>::quiet_NaN();
    m_helm_n_max     = std::numeric_limits<Real>::quiet_NaN();
    m_helm_T_max     = std::numeric_limits<Real>::quiet_NaN();
    m_helm_n_ramp_dec = 1.0;
    m_helm_T_ramp_dec = 0.5;
    m_ln_n_h0 = std::numeric_limits<Real>::quiet_NaN();
    m_ln_T_h0 = std::numeric_limits<Real>::quiet_NaN();
    m_n_h0 = std::numeric_limits<Real>::quiet_NaN();
    m_ln_T_cmin = std::numeric_limits<Real>::quiet_NaN();
    m_id_ln_n_ramp = std::numeric_limits<Real>::quiet_NaN();
    m_id_ln_T_ramp = std::numeric_limits<Real>::quiet_NaN();
    root.iterations = 500;
  }

  //--------------------------------------------------------------------------
  // Transition weight: 1 => pure compose (NSE), 0 => pure Helmholtz.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real TransitionFactor(Real n, Real T) const {
    return TransitionFactor(n, T, Kokkos::log(n), Kokkos::log(T));
  }
  KOKKOS_INLINE_FUNCTION Real TransitionFactor(Real n, Real T, Real ln, Real lT) const {
    if ((n > m_helm_n_max) || (T > m_helm_T_max)) {
      return 1.0;
    }
    if (n < compose_eos.min_n) {
      return 0.0;
    }
    if (T < compose_eos.min_T) {
      if (n < m_n_h0) { return 0.0; }
      T  = compose_eos.min_T;
      lT = m_ln_T_cmin;
    }
    Real u = Kokkos::fmin(1.0, Kokkos::fmax(0.0, (T - trans_T_end)/m_trans_T_width));
    u *= Kokkos::fmin(1.0, Kokkos::fmax(0.0, (ln - trans_ln_end)/m_trans_ln_width));
    Real v_n = Kokkos::fmin(1.0, Kokkos::fmax(0.0, (ln - m_ln_n_h0)*m_id_ln_n_ramp));
    Real v_T = Kokkos::fmin(1.0, Kokkos::fmax(0.0, (lT - m_ln_T_h0)*m_id_ln_T_ramp));
    return 1.0 - (1.0 - u)*(1.0 - v_n)*(1.0 - v_T);
  }

  //--------------------------------------------------------------------------
  // Temperature floor of the density ramp band (n >= n_h0, where w >= v_n > 0): the
  // compose half is not defined below its table edge, the inversions never return less
  // and ResetFloorTransition floors T there to the same value, so the forward EOS uses it
  // too.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real BandT(Real n, Real T) const {
    return (n >= m_n_h0 && T < compose_eos.min_T) ? compose_eos.min_T : T;
  }

  //--------------------------------------------------------------------------
  // Fast path: for n above the Helmholtz cutoff the weight is identically 1,
  // so delegate straight to the compose table with a clamped Ye.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION bool InteriorYq(Real n, const Real *Y, Real &yq) const {
    if (n <= m_helm_n_max) {
      return false;
    }
    yq = Kokkos::fmax(min_Y[SCYE], Kokkos::fmin(Y[SCYE], max_Y[SCYE]));
    return true;
  }

  //--------------------------------------------------------------------------
  // Clamp + normalize the composition, remapping unphysical states to free
  // nucleons. Returns the pre-normalization mass-fraction sum.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real SanitizeMassFractions(const Real *Y, Real *Y_norm) const {
    for (int i = 0; i < SCNVAR; ++i) {
      Y_norm[i] = Kokkos::fmax(min_Y[i], Kokkos::fmin(Y[i], max_Y[i]));
    }
    Real Xsum = Y_norm[SCXN] + Y_norm[SCXP] + Y_norm[SCXA] + Y_norm[SCXH];
    if (Xsum <= 0.0) {
      Y_norm[SCYE] = 0.5;
      Y_norm[SCXN] = 0.5;
      Y_norm[SCXP] = 0.5;
      Y_norm[SCXA] = 0.0;
      Y_norm[SCXH] = 0.0;
      Y_norm[SCYH] = 0.0;
      return 1.0;
    }
    Y_norm[SCXN] /= Xsum;
    Y_norm[SCXP] /= Xsum;
    Y_norm[SCXA] /= Xsum;
    Y_norm[SCXH] /= Xsum;
    Y_norm[SCYH] /= Xsum;
    const Real q_h = Y_norm[SCYE] - Y_norm[SCXP] - 0.5*Y_norm[SCXA];
    if (q_h < -0.05 || q_h > 0.5*Y_norm[SCXH] + 0.05) {
      Y_norm[SCXN] = 1.0 - Y_norm[SCYE];
      Y_norm[SCXP] = Y_norm[SCYE];
      Y_norm[SCXA] = 0.0;
      Y_norm[SCXH] = 0.0;
      Y_norm[SCYH] = 0.0;
    }
    return Xsum;
  }

  //! Atomic mass excess per baryon [MeV] of a composition.
  KOKKOS_INLINE_FUNCTION Real MassExcess(const Real *Y) const {
    return nuclear_mass(Y[SCYE], Y[SCXN], Y[SCXP], Y[SCXA], Y[SCXH], Y[SCYH]);
  }
  //! E_B of a composition: mbar = mb*(1 + E_B).
  KOKKOS_INLINE_FUNCTION Real CompositionBinding(const Real *Y) const {
    return (MassExcess(Y) + kAtomicMassUnitMeV)/mb - 1.0;
  }

  //--------------------------------------------------------------------------
  // Hot-path composition guard, used by the public accessors in place of
  // SanitizeMassFractions. Live cells keep their advected mass fractions: the
  // clamp, the normalization and the charge remap are no-ops on every cell whose
  // EOS output survives, while the accessors run O(100) times per zone-cycle
  // inside the c2p root find. Only a degenerate Xsum <= 0, i.e. a
  // floor-overwritten cell is repaired. Y_fb has EOSHelmholtz::nY entries: the
  // composition plus E_B = m(X) in the internal slot EOSHelmholtz::iEB.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real *GuardMassFractions(const Real *Y, Real *Y_fb) const {
    for (int i = 0; i < SCNVAR; ++i) {
      Y_fb[i] = Y[i];
    }
    if (!(Y[SCXN] + Y[SCXP] + Y[SCXA] + Y[SCXH] > 0.0)) {
      Y_fb[SCYE] = 0.5;
      Y_fb[SCXN] = 0.5;
      Y_fb[SCXP] = 0.5;
      Y_fb[SCXA] = 0.0;
      Y_fb[SCXH] = 0.0;
      Y_fb[SCYH] = 0.0;
    }
    Y_fb[EOSHelmholtz::iEB] = CompositionBinding(Y_fb);
    return Y_fb;
  }

  //--------------------------------------------------------------------------
  // Thermodynamic quantities (blended).
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real Pressure(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.Pressure(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    return PressureSanitized(n, T, GuardMassFractions(Y, Y_fb));
  }

  //--------------------------------------------------------------------------
  // Thermal coefficient kt = (dP/de)_n, e = n mb (1 + eps) the energy density, used
  // by the entropy flux limiter (EFL) for its characteristic high-order flux; the
  // blended counterpart of EOSCompOSE::ThermalKt. Above the Helmholtz cutoff it is
  // the compose value. Elsewhere it is a centered difference in T of the blended
  // P and eps, so it includes the dw/dT (P_c - P_h) term from the T dependence of
  // the transition weight. One-sided at the T bounds; NaN if the difference
  // degenerates, which makes EFL keep the low-order flux at that face.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real ThermalKt(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.ThermalKt(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    constexpr Real kRelStep = 1.0e-3;
    const Real T_min = (n >= m_n_h0) ? compose_eos.min_T : min_T;
    const Real T_c = Kokkos::fmin(Kokkos::fmax(T, T_min), max_T);
    const Real T_lo = Kokkos::fmax(T_c*(1.0 - kRelStep), T_min);
    const Real T_hi = Kokkos::fmin(T_c*(1.0 + kRelStep), max_T);
    const Real de = n*mb*(SpecificInternalEnergySanitized(n, T_hi, Yn) -
                          SpecificInternalEnergySanitized(n, T_lo, Yn));
    if (!(de > 0.0)) {
      return std::numeric_limits<Real>::quiet_NaN();
    }
    return (PressureSanitized(n, T_hi, Yn) - PressureSanitized(n, T_lo, Yn))/de;
  }

  KOKKOS_INLINE_FUNCTION Real Entropy(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.Entropy(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.Entropy(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.Entropy(n, T, Yn); }
    return helmholtz_eos.Entropy(n, T, Yn)*(1 - w) +
           compose_eos.Entropy(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real SpecificInternalEnergy(Real n, Real T,
                                                     const Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.SpecificInternalEnergy(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    return SpecificInternalEnergySanitized(n, T, GuardMassFractions(Y, Y_fb));
  }

  KOKKOS_INLINE_FUNCTION Real Energy(Real n, Real T, const Real *Y) const {
    return (SpecificInternalEnergy(n, T, Y) + 1.0)*mb*n;
  }

  //! Energy density and pressure at one (n, T, Y), guarding the composition once.
  KOKKOS_INLINE_FUNCTION void EnergyAndPressure(Real n, Real T, Real *Y, Real &e,
                                                Real &p) const {
    Real yq, eps;
    if (InteriorYq(n, Y, yq)) {
      eps = compose_eos.SpecificInternalEnergy(n, T, &yq);
      p = compose_eos.Pressure(n, T, &yq);
    } else {
      Real Y_fb[EOSHelmholtz::nY];
      Real *Yn = GuardMassFractions(Y, Y_fb);
      T = BandT(n, T);
      const Real w = TransitionFactor(n, T);
      if (w == 1.0) {
        eps = compose_eos.SpecificInternalEnergy(n, T, Yn);
        p = compose_eos.Pressure(n, T, Yn);
      } else {
        helmholtz_eos.EpsAndPressure(n, T, Yn, eps, p);
        if (w != 0.0) {
          eps = eps*(1 - w) + compose_eos.SpecificInternalEnergy(n, T, Yn)*w;
          p = p*(1 - w) + compose_eos.Pressure(n, T, Yn)*w;
        }
      }
    }
    e = (eps + 1.0)*mb*n;
  }

  KOKKOS_INLINE_FUNCTION Real Enthalpy(Real n, Real T, Real *Y) const {
    return (Pressure(n, T, Y) + Energy(n, T, Y))/n;
  }

  KOKKOS_INLINE_FUNCTION Real SoundSpeed(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.SoundSpeed(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.SoundSpeed(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.SoundSpeed(n, T, Yn); }
    return helmholtz_eos.SoundSpeed(n, T, Yn)*(1 - w) +
           compose_eos.SoundSpeed(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real BaryonChemicalPotential(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.BaryonChemicalPotential(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.BaryonChemicalPotential(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.BaryonChemicalPotential(n, T, Yn); }
    return helmholtz_eos.BaryonChemicalPotential(n, T, Yn)*(1 - w) +
           compose_eos.BaryonChemicalPotential(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real ChargeChemicalPotential(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.ChargeChemicalPotential(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.ChargeChemicalPotential(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.ChargeChemicalPotential(n, T, Yn); }
    return helmholtz_eos.ChargeChemicalPotential(n, T, Yn)*(1 - w) +
           compose_eos.ChargeChemicalPotential(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real ElectronLeptonChemicalPotential(Real n, Real T,
                                                              Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) {
      return compose_eos.ElectronLeptonChemicalPotential(n, T, &yq);
    }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.ElectronLeptonChemicalPotential(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.ElectronLeptonChemicalPotential(n, T, Yn); }
    return helmholtz_eos.ElectronLeptonChemicalPotential(n, T, Yn)*(1 - w) +
           compose_eos.ElectronLeptonChemicalPotential(n, T, Yn)*w;
  }

  //--------------------------------------------------------------------------
  // Free-nucleon fractions seen by the weak rates. The compose half is NSE, so
  // out of NSE it hides the free neutrons RHINE is tracking; blend to the
  // advected values, which agree with the table at w = 1 after the resync.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real ProtonFraction(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.ProtonFraction(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.ProtonFraction(n, T, Yn); }
    if (w == 0.0) { return Yn[SCXP]; }
    return Yn[SCXP]*(1 - w) + compose_eos.ProtonFraction(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real NeutronFraction(Real n, Real T, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.NeutronFraction(n, T, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.NeutronFraction(n, T, Yn); }
    if (w == 0.0) { return Yn[SCXN]; }
    return Yn[SCXN]*(1 - w) + compose_eos.NeutronFraction(n, T, Yn)*w;
  }

  //--------------------------------------------------------------------------
  // Temperature inversions.
  //--------------------------------------------------------------------------
  //! guess_it, when given, warm-starts the Helmholtz-branch temperature
  //! bracket across c2p iterations. It is validated inside
  //! EOSHelmholtz::temperature_from_var, so a stale index (or one written
  //! while the iterate was on the other side of the cutoff) is harmless.
  KOKKOS_INLINE_FUNCTION Real TemperatureFromE(Real n, Real e, Real *Y,
                                               int *guess_it = nullptr) const {
    if (n > m_helm_n_max) { return compose_eos.TemperatureFromE(n, e, Y); }
    return TemperatureFromEps(n, e/(mb*n) - 1.0, Y, guess_it);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromEps(Real n, Real eps, Real *Y,
                                                 int *guess_it = nullptr) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.TemperatureFromEps(n, eps, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    return TemperatureFromEpsSanitized(n, eps, GuardMassFractions(Y, Y_fb), guess_it);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromP(Real n, Real p, Real *Y) const {
    Real yq;
    if (InteriorYq(n, Y, yq)) { return compose_eos.TemperatureFromP(n, p, &yq); }
    Real Y_fb[EOSHelmholtz::nY];
    return TemperatureFromPSanitized(n, p, GuardMassFractions(Y, Y_fb));
  }

  //--------------------------------------------------------------------------
  // Internal variants that assume Y_norm has already been through
  // GuardMassFractions. The public accessors guard exactly once and route
  // here; nested calls (the bounds inside the temperature inversions) reuse
  // that composition instead of re-deriving it at every level. (The
  // `Sanitized` suffix is GR-Athena++'s and predates the guard, which
  // replaced the full sanitize on this path -- kept for greppability.)
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real PressureSanitized(Real n, Real T, Real *Yn) const {
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.Pressure(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.Pressure(n, T, Yn); }
    return helmholtz_eos.Pressure(n, T, Yn)*(1 - w) +
           compose_eos.Pressure(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real SpecificInternalEnergySanitized(Real n, Real T,
                                                              Real *Yn) const {
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    if (w == 1.0) { return compose_eos.SpecificInternalEnergy(n, T, Yn); }
    if (w == 0.0) { return helmholtz_eos.SpecificInternalEnergy(n, T, Yn); }
    return helmholtz_eos.SpecificInternalEnergy(n, T, Yn)*(1 - w) +
           compose_eos.SpecificInternalEnergy(n, T, Yn)*w;
  }

  KOKKOS_INLINE_FUNCTION Real MinimumPressureSanitized(Real n, Real *Yn) const {
    return PressureSanitized(n, (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T
                                                              : min_T, Yn);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumPressureSanitized(Real n, Real *Yn) const {
    return PressureSanitized(n, max_T, Yn);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumSpecificInternalEnergySanitized(Real n,
                                                                     Real *Yn) const {
    return SpecificInternalEnergySanitized(
        n, (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T : min_T, Yn);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumSpecificInternalEnergySanitized(Real n,
                                                                     Real *Yn) const {
    return SpecificInternalEnergySanitized(n, max_T, Yn);
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromEpsSanitized(Real n, Real eps,
                                                          Real *Yn,
                                                          int *guess_it = nullptr) const {
    if (n < compose_eos.min_n) {
      return helmholtz_eos.TemperatureFromEps(n, eps, Yn, guess_it);
    }
    // NSE shortcut (see NSEShortcut): straight to the compose inversion below.
    if (!NSEShortcut(n, Yn, eps)) {
      // Bounds are evaluated lazily: floor-clamped states (the atmosphere) hit
      // the eps_min early-out, so the max bound is only computed when needed.
      Real eps_min = MinimumSpecificInternalEnergySanitized(n, Yn);
      if (eps <= eps_min) {
        return (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T : min_T;
      }
      Real eps_max = MaximumSpecificInternalEnergySanitized(n, Yn);
      if (eps >= eps_max) { return max_T; }

      if (Kokkos::log(n) < m_ln_n_h0) {
        Real T_h = helmholtz_eos.TemperatureFromEps(n, eps, Yn, guess_it);
        if (TransitionFactor(n, T_h) == 0.0) { return T_h; }
      }
      Real T_b = temperature_from_var_trans(EOSCompOSE<LogPolicy>::ECLOGE,
                                            n*mb*(1 + eps), n, Yn);
      if (!Kokkos::isnan(T_b)) { return T_b; }
    }
    Real T_c = compose_eos.TemperatureFromEps(n, eps, Yn);
    return T_c;
  }

  //--------------------------------------------------------------------------
  // NSE shortcut: for n >= n_start the weight is identically 1 at T >= T_start.
  // Below T_start the blend is a convex combination of two functions increasing
  // in T, so it never exceeds max(eps_c, eps_h) at T_start. Above that bound the
  // lowest root (the one the strip scan returns) is the unique compose root.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION bool NSEShortcut(Real n, Real *Yn, Real eps) const {
    return (n >= m_n_start) &&
           (eps >= compose_eos.SpecificInternalEnergy(n, trans_T_start, Yn)) &&
           (eps >= helmholtz_eos.SpecificInternalEnergy(n, trans_T_start, Yn));
  }

  KOKKOS_INLINE_FUNCTION Real TemperatureFromPSanitized(Real n, Real p,
                                                        Real *Yn) const {
    if (n < compose_eos.min_n) { return helmholtz_eos.TemperatureFromP(n, p, Yn); }
    // Lazy bounds, as in TemperatureFromEpsSanitized.
    Real p_min = MinimumPressureSanitized(n, Yn);
    if (p <= p_min) {
      return (Kokkos::log(n) >= m_ln_n_h0) ? compose_eos.min_T : min_T;
    }
    Real p_max = MaximumPressureSanitized(n, Yn);
    if (p >= p_max) { return max_T; }

    if (Kokkos::log(n) < m_ln_n_h0) {
      Real T_h = helmholtz_eos.TemperatureFromP(n, p, Yn);
      if (TransitionFactor(n, T_h) == 0.0) { return T_h; }
    }
    Real T_b = temperature_from_var_trans(EOSCompOSE<LogPolicy>::ECLOGP,
                                          p, n, Yn);
    if (!Kokkos::isnan(T_b)) { return T_b; }
    return compose_eos.TemperatureFromP(n, p, Yn);
  }

  //--------------------------------------------------------------------------
  // Extrema (used by the temperature inversions and the error policy).
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real MinimumEnthalpy() const { return m_min_h; }

  KOKKOS_INLINE_FUNCTION Real MinimumPressure(Real n, Real *Y) const {
    return (Kokkos::log(n) >= m_ln_n_h0) ? Pressure(n, compose_eos.min_T, Y)
                                         : Pressure(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumPressure(Real n, Real *Y) const {
    return Pressure(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEntropy(Real n, Real *Y) const {
    return (Kokkos::log(n) >= m_ln_n_h0) ? Entropy(n, compose_eos.min_T, Y)
                                         : Entropy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEntropy(Real n, Real *Y) const {
    return Entropy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumSpecificInternalEnergy(Real n, Real *Y) const {
    return (Kokkos::log(n) >= m_ln_n_h0) ? SpecificInternalEnergy(n, compose_eos.min_T, Y)
                                         : SpecificInternalEnergy(n, min_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MaximumSpecificInternalEnergy(Real n, Real *Y) const {
    return SpecificInternalEnergy(n, max_T, Y);
  }
  KOKKOS_INLINE_FUNCTION Real MinimumEnergy(Real n, Real *Y) const {
    return (MinimumSpecificInternalEnergy(n, Y) + 1.0)*mb*n;
  }
  KOKKOS_INLINE_FUNCTION Real MaximumEnergy(Real n, Real *Y) const {
    return (MaximumSpecificInternalEnergy(n, Y) + 1.0)*mb*n;
  }

  //--------------------------------------------------------------------------
  // Neutrino equilibrium: only meaningful in the NSE interior, so delegate.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION int BetaEquilibriumTrapped(Real n, Real e, Real *Yl,
      Real &T_eq, Real *Y_eq, Real T_guess, Real *Y_guess,
      int *status = nullptr) const {
    return compose_eos.BetaEquilibriumTrapped(n, e, Yl, T_eq, Y_eq, T_guess, Y_guess,
                                              status);
  }
  KOKKOS_INLINE_FUNCTION int BetaEquilibriumPartial(Real n, Real e_rhs, Real *Yl_rhs,
      const Real w[PEQ_NWEIGHTS], Real &T_eq, Real *Y_eq, Real T_guess, Real *Y_guess,
      int *status = nullptr) const {
    return compose_eos.BetaEquilibriumPartial(n, e_rhs, Yl_rhs, w, T_eq, Y_eq,
                                              T_guess, Y_guess, status);
  }
  KOKKOS_INLINE_FUNCTION void TrappedNeutrinos(Real n, Real T, Real *Y,
      Real n_nu[3], Real e_nu[3]) const {
    compose_eos.TrappedNeutrinos(n, T, Y, n_nu, e_nu);
  }

 public:
  //--------------------------------------------------------------------------
  // Public wrappers so external drivers (e.g. RHINE) can query the blend
  // weight and sanitize a composition without touching the EOS internals.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real GetTransitionFactor(Real n, Real T) const {
    return TransitionFactor(n, T);
  }
  KOKKOS_INLINE_FUNCTION Real GetSanitizedMassFractions(const Real *Y,
                                                        Real *Y_norm) const {
    return SanitizeMassFractions(Y, Y_norm);
  }
  //! Raw baryon mass in EOS (nuclear, MeV) units, for per-baryon energetics.
  KOKKOS_INLINE_FUNCTION Real GetBaryonMassMeV() const { return mb; }
  //! Density [fm^-3] above which the CompOSE fast path applies (no Helmholtz branch).
  KOKKOS_INLINE_FUNCTION Real GetHelmholtzNMax() const { return m_helm_n_max; }

  //! Physical nucleon masses [MeV] as carried by the compose table. Names
  //! follow EOSCompOSE so that table-aware consumers work against either
  //! policy unchanged.
  KOKKOS_INLINE_FUNCTION Real GetTableNeutronMass() const {
    return compose_eos.GetTableNeutronMass();
  }
  KOKKOS_INLINE_FUNCTION Real GetTableProtonMass() const {
    return compose_eos.GetTableProtonMass();
  }

  //! Atomic mass excess per baryon [MeV] of a composition (Y[SCYE..SCYH]).
  KOKKOS_INLINE_FUNCTION Real GetMassExcess(const Real *Y) const { return MassExcess(Y); }

  //! eps_table - eps_low at (n, T, Y); 0 where only one branch is defined.
  KOKKOS_INLINE_FUNCTION Real GetBranchEnergyGap(Real n, Real T, const Real *Y) const {
    if (n > m_helm_n_max || T > m_helm_T_max || n < compose_eos.min_n ||
        (T < compose_eos.min_T && n < m_n_h0)) {
      return 0.0;
    }
    Real Y_fb[EOSHelmholtz::nY];
    GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    return compose_eos.SpecificInternalEnergy(n, T, Y_fb) -
           helmholtz_eos.SpecificInternalEnergy(n, T, Y_fb);
  }

  //--------------------------------------------------------------------------
  // Composition accessors (NSE composition where w==1, advected otherwise).
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real FrYn(Real n, Real T, Real *Y) const {
    return (TransitionFactor(n, T) == 1.0) ? compose_eos.FrYn(n, T, Y) : Y[SCXN];
  }
  KOKKOS_INLINE_FUNCTION Real FrYp(Real n, Real T, Real *Y) const {
    return (TransitionFactor(n, T) == 1.0) ? compose_eos.FrYp(n, T, Y) : Y[SCXP];
  }
  KOKKOS_INLINE_FUNCTION Real FrXa(Real n, Real T, Real *Y) const {
    return (TransitionFactor(n, T) == 1.0) ? compose_eos.FrXa(n, T, Y) : Y[SCXA];
  }
  KOKKOS_INLINE_FUNCTION Real FrXh(Real n, Real T, Real *Y) const {
    return (TransitionFactor(n, T) == 1.0) ? compose_eos.FrXh(n, T, Y) : Y[SCXH];
  }
  KOKKOS_INLINE_FUNCTION Real AN(Real n, Real T, Real *Y) const {
    return (TransitionFactor(n, T) == 1.0) ? compose_eos.AN(n, T, Y)
                                            : heavy_a(Y[SCXH], Y[SCYH]);
  }
  KOKKOS_INLINE_FUNCTION Real ZN(Real n, Real T, Real *Y) const {
    if (TransitionFactor(n, T) == 1.0) { return compose_eos.ZN(n, T, Y); }
    return (Y[SCXH] > 0 && Y[SCYH] > 0) ? (Y[SCYE] - Y[SCXP] - Y[SCXA]/2)/Y[SCYH] : 0.0;
  }
  KOKKOS_INLINE_FUNCTION Real InteractionPotentialDifference(Real n, Real T,
                                                             Real *Y) const {
    Real Y_fb[EOSHelmholtz::nY];
    Real *Yn = GuardMassFractions(Y, Y_fb);
    T = BandT(n, T);
    Real w = TransitionFactor(n, T);
    // EIR dU only when the table supplies one (else 0 on both sides)
    Real du_h = compose_eos.HasDU() ?
                helmholtz_eos.InteractionPotentialDifference(n, T, Yn) : 0.0;
    if (w == 0.0) { return du_h; }
    return du_h*(1 - w) + w*compose_eos.InteractionPotentialDifference(n, T, Y);
  }

  //! E_B that matches the Helmholtz energy to the table at the NSE composition
  //! (diagnostic of the hand-off).
  KOKKOS_INLINE_FUNCTION Real GetNSEBindingEnergy(Real n, Real T, Real *Y) const {
    if (n > helmholtz_eos.max_n || T > helmholtz_eos.max_T) {
      return 0.0;
    } else if (n < compose_eos.min_n || T < compose_eos.min_T) {
      return CompositionBinding(Y);
    }
    Real Y_NSE[EOSHelmholtz::nY];
    Y_NSE[SCYE] = Y[SCYE];
    Y_NSE[SCXN] = compose_eos.FrYn(n, T, Y);
    Y_NSE[SCXP] = compose_eos.FrYp(n, T, Y);
    Y_NSE[SCXA] = compose_eos.FrXa(n, T, Y);
    Y_NSE[SCXH] = compose_eos.FrXh(n, T, Y);
    Y_NSE[SCYH] = compose_eos.FrYh(n, T, Y);
    Y_NSE[EOSHelmholtz::iEB] = 0.0;
    // The table fractions need not sum to 1 (species missing from the table at some
    // nodes). Normalize them, so that eps_helm and [min_EB, max_EB] refer to the
    // composition that is actually stored.
    Real const Xsum = Y_NSE[SCXN] + Y_NSE[SCXP] + Y_NSE[SCXA] + Y_NSE[SCXH];
    if (Xsum > 0.0) {
      Y_NSE[SCXN] /= Xsum;
      Y_NSE[SCXP] /= Xsum;
      Y_NSE[SCXA] /= Xsum;
      Y_NSE[SCXH] /= Xsum;
      Y_NSE[SCYH] /= Xsum;
    }

    Real eps_helm = helmholtz_eos.SpecificInternalEnergy(n, T, Y_NSE);
    Real eps_comp = compose_eos.SpecificInternalEnergy(n, T, Y);

    Real Zh = (Y_NSE[SCXH] > 0 && Y_NSE[SCYH] > 0)
              ? (Y_NSE[SCYE] - Y_NSE[SCXP] - Y_NSE[SCXA]/2)/Y_NSE[SCYH] : 0.0;
    Real Ah = heavy_a(Y_NSE[SCXH], Y_NSE[SCYH]);
    Real const mn   = helmholtz_eos.mn;
    Real const mH   = helmholtz_eos.mp + me;  // atomic 1H
    Real const yq_h = (Ah > 0) ? Zh/Ah : 0.5;
    Real min_EB = (Y_NSE[SCXN]*mn + Y_NSE[SCXP]*mH + Y_NSE[SCXA]*(ma + 2*me)/4 +
                   Y_NSE[SCXH]*mFe/56.0)/mb - 1;
    Real max_EB = (Y_NSE[SCXN]*mn + Y_NSE[SCXP]*mH + Y_NSE[SCXA]*(mn + mH)/2 +
                   Y_NSE[SCXH]*((1 - yq_h)*mn + yq_h*mH))/mb - 1;
    return Kokkos::fmax(min_EB, Kokkos::fmin(eps_comp - eps_helm, max_EB));
  }

  //! \brief Overwrite the advected composition of a state in full NSE (w == 1) with the
  //! table values. Returns false if Y was left unchanged.
  KOKKOS_INLINE_FUNCTION bool NSEResync(Real n, Real T, Real *Y) const {
    if (TransitionFactor(n, T) < 1.0) { return false; }
    if (n < compose_eos.min_n || T < compose_eos.min_T) { return false; }
    const Real xn = compose_eos.FrYn(n, T, Y);
    const Real xp = compose_eos.FrYp(n, T, Y);
    const Real xa = compose_eos.FrXa(n, T, Y);
    const Real xh = compose_eos.FrXh(n, T, Y);
    const Real xsum = xn + xp + xa + xh;
    if (!(xsum > 0.0)) { return false; }
    // Both read Y: evaluate before writing.
    const Real yh = compose_eos.FrYh(n, T, Y);
    Y[SCXN] = xn/xsum;
    Y[SCXP] = xp/xsum;
    Y[SCXA] = xa/xsum;
    Y[SCXH] = xh/xsum;
    Y[SCYH] = yh/xsum;
    return true;
  }

  KOKKOS_INLINE_FUNCTION bool IsInitialized() const { return m_initialized; }

  KOKKOS_INLINE_FUNCTION void SetNSpecies(int n) {
    assert(n <= MAX_SPECIES && n >= 0);
    n_species = n;
  }

  /// Effective low/high-density and temperature validity limits for the
  /// error policy. ld_* are the ramp starts; hd_* the compose table edges.
  KOKKOS_INLINE_FUNCTION void GetTableBoundaries(Real &ld_n, Real &hd_n,
                                                 Real &ld_t, Real &hd_t) const {
    ld_n = Kokkos::exp(m_ln_n_h0);
    ld_t = Kokkos::exp(m_ln_T_h0);
    hd_n = compose_eos.min_n;
    hd_t = compose_eos.min_T;
  }

  //--------------------------------------------------------------------------
  // Host-side setup (defined in eos_transition.cpp).
  //--------------------------------------------------------------------------
  void InitializeTables(std::string fname, std::string helm_fname, Real baryon_mass);
  void SetNuclearMass(const NuclearMass &m) { nuclear_mass = m; }
  void SetTransition(Real n_start, Real n_end, Real T_start, Real T_end);
  void SetHelmholtzTMax(Real T_max) { m_helm_T_max = T_max; if (m_initialized) update_bounds(); }
  void SetHelmholtzNMax(Real n_max) { m_helm_n_max = n_max; if (m_initialized) update_bounds(); }
  void SetHelmholtzCoulomb(bool use, bool thermal) {
    helmholtz_eos.SetCoulomb(use, thermal);
  }
  //! k_a, d: excitation level density Ah/k_a [1/MeV] and gap d/sqrt(Ah) [MeV].
  void SetHelmholtzExcitation(bool use, Real k_a, Real d);
  void SetHelmholtzNucleonC(Real C, Real C_np) { helmholtz_eos.SetNucleonC(C, C_np); }
  void SetHelmholtzInterpolation(const std::string &scheme) {
    helmholtz_eos.SetInterpolation(scheme);
  }
  void SetHelmholtzRampDecades(Real n_dec, Real T_dec) {
    m_helm_n_ramp_dec = n_dec; m_helm_T_ramp_dec = T_dec;
    if (m_initialized) update_bounds();
  }

 private:
  /// Set the baryon mass.
  void SetBaryonMass(Real new_mb);

  /// Adopt the nucleon masses carried by the compose table.
  ///
  /// The table energies and chemical potentials were built with the table's
  /// own mn, mp, so the Helmholtz half of the blend must use the same pair,
  /// otherwise mu_q = mu_p - mu_n (which carries mp - mn explicitly) has a
  /// different zero point on either side of the transition ramp. The table
  /// wins; a deviation from the CODATA defaults of 1e-3 MeV or more is
  /// reported but not treated as an error.
  void SyncNucleonMasses();

  void update_bounds();

  //--------------------------------------------------------------------------
  // Strip solver: invert P or e (var_lin, linear) for temperature across the
  // blended region. Returns NaN if no root is bracketed. The node scan compares
  // in linear space (same sign as the log residual, one log per node less); the
  // root polish uses the natural-log residual. Compose grid nodes and table
  // values are decoded via exp2_.
  //--------------------------------------------------------------------------
  KOKKOS_INLINE_FUNCTION Real temperature_from_var_trans(int iv, Real var_lin,
                                                         Real n, Real *Y) const {
    Real const var = Kokkos::log(var_lin);
    int in, iy;
    Real wn0, wn1, wy0, wy1;
    Real Yq = Y[SCYE];
    Real const ln_n = Kokkos::log(n);
    compose_eos.weight_idx_ln(&wn0, &wn1, &in, log2_(n));
    compose_eos.weight_idx_yq(&wy0, &wy1, &iy, Yq);
    // Loop invariants of the Helmholtz evaluations: log(n Ye) and the (n, Y)-only
    // ion/Coulomb terms.
    Real const ln_ne = Kokkos::log(n*Yq);
    const EOSHelmholtz::CoulombPrep cp = helmholtz_eos.coulomb_prep(n, Y);

    // T at compose grid node it.
    auto T_node = [=](int it) {
      return exp2_(compose_eos.m_log_t(it));
    };
    // Compose table value interpolated in (n, Ye) at node it: log2 of P, or the
    // ECLOGE encoding (decode with EnergyFromTableValue; for NQT it is not log2 e).
    auto vcomp_node = [=](int it) {
      return wn0*(wy0*compose_eos.m_table(iv, in+0, iy+0, it) +
                  wy1*compose_eos.m_table(iv, in+0, iy+1, it)) +
             wn1*(wy0*compose_eos.m_table(iv, in+1, iy+0, it) +
                  wy1*compose_eos.m_table(iv, in+1, iy+1, it));
    };
    auto f = [=](int it) {
      Real T  = T_node(it);
      Real lT = Kokkos::log(T);
      Real w  = TransitionFactor(n, T, ln_n, lT);
      Real var_helm = (iv == EOSCompOSE<LogPolicy>::ECLOGP)
                    ? helmholtz_eos.pressure_at(n, T, ln_ne, lT, Y, cp)
                    : helmholtz_eos.energy_at(n, T, ln_ne, lT, Y, cp);
      Real var_comp = (iv == EOSCompOSE<LogPolicy>::ECLOGP)
                    ? exp2_(vcomp_node(it))
                    : compose_eos.EnergyFromTableValue(vcomp_node(it), n);
      return var_lin - (var_helm*(1 - w) + var_comp*w);
    };

    int nt_max = static_cast<int>(compose_eos.m_nt) - 1;
    int ilo_0 = (ln_n >= m_ln_n_h0) ? 0 : comp_it_trans_end;
    int ihi_0 = (ln_n < trans_ln_start)
              ? ((comp_it_helm_tmax < nt_max) ? comp_it_helm_tmax : nt_max)
              : comp_it_trans_start;
    if (ihi_0 < ilo_0 + 1) { ihi_0 = ilo_0 + 1; }

    int ilo = ilo_0;
    int ihi = ihi_0;
    Real flo = f(ilo);
    Real fhi = flo;
    bool bracketed = false;
    for (int i = ilo_0; i < ihi_0; ++i) {
      Real fnext = f(i + 1);
      if (flo*fnext <= 0) {
        ilo = i; ihi = i + 1; fhi = fnext; bracketed = true;
        break;
      }
      flo = fnext;
    }
    if (!bracketed) { return Kokkos::Experimental::quiet_NaN_v<Real>; }

    if (flo == 0) { return T_node(ilo); }
    if (fhi == 0) { return T_node(ihi); }

    // The root is sought in the compose table's own T variable (log2_ of the
    // LogPolicy, linear between nodes), so that the result inverts the forward compose
    // interpolation exactly.
    Real v0 = vcomp_node(ilo);
    Real v1 = vcomp_node(ihi);
    Real dv = v1 - v0;
    Real lt0 = compose_eos.m_log_t(ilo);
    Real dlt = compose_eos.m_log_t(ihi) - lt0;

    Real wt;
    Real lb = 0.0;
    Real ub = 1.0;
    root.FalsePositionModified(RootFunction, lb, ub, wt, 1e-13, 1e-15,
                               iv, ilo, v0, dv, lt0, dlt, n, ln_n, ln_ne, cp, Y, var,
                               this);
    return exp2_(lt0 + wt*dlt);
  }

  //--------------------------------------------------------------------------
  // Root functor for the strip solver (blended log(var) residual in wt).
  //--------------------------------------------------------------------------
  class RootFunctor {
   public:
    KOKKOS_INLINE_FUNCTION
    Real operator()(Real wt, int iv, int it, Real v0, Real dv, Real lt0, Real dlt,
                    Real n, Real ln, Real ln_ne, EOSHelmholtz::CoulombPrep cp,
                    Real *Y, Real var, const EOSTransition *peos) const {
      Real t  = peos->exp2_(lt0 + wt*dlt);  // lt0, dlt: compose log2_(T) node/spacing
      Real lt = Kokkos::log(t);
      Real f_trans = peos->TransitionFactor(n, t, ln, lt);
      Real var_helm = (iv == EOSCompOSE<LogPolicy>::ECLOGP)
                    ? peos->helmholtz_eos.pressure_at(n, t, ln_ne, lt, Y, cp)
                    : peos->helmholtz_eos.energy_at(n, t, ln_ne, lt, Y, cp);
      Real var_comp = (iv == EOSCompOSE<LogPolicy>::ECLOGP)
                    ? peos->exp2_(v0 + wt*dv)
                    : peos->compose_eos.EnergyFromTableValue(v0 + wt*dv, n);
      Real var_pt   = Kokkos::log(var_comp*f_trans + var_helm*(1 - f_trans));
      return (var - var_pt)/var;
    }
  };

 protected:
  EOSCompOSE<LogPolicy> compose_eos;
  EOSHelmholtz          helmholtz_eos;

  Real trans_T_start, trans_T_end, trans_ln_start, trans_ln_end;
  Real m_trans_T_width, m_trans_ln_width;
  Real m_min_h;
  bool m_initialized;

  Real m_helm_n_max, m_helm_T_max;
  Real m_helm_n_ramp_dec, m_helm_T_ramp_dec;
  Real m_ln_n_h0, m_ln_T_h0, m_id_ln_n_ramp, m_id_ln_T_ramp;
  Real m_n_h0, m_ln_T_cmin;  // exp(m_ln_n_h0), log(compose min_T)
  Real m_n_start;             // exp(trans_ln_start)
  int  comp_it_trans_start, comp_it_trans_end, comp_it_helm_tmax;

  NumTools::Root root;
  RootFunctor RootFunction;
  NuclearMass nuclear_mass;

  // Physical masses. The nucleon pair lives in EOSHelmholtz (single source of
  // truth, table-synced by SyncNucleonMasses); read it as helmholtz_eos.mn/.mp.
  // The remaining masses have no table counterpart.
  static constexpr Real ma  = EOSHelmholtz::ma;
  static constexpr Real me  = EOSHelmholtz::me;
  static constexpr Real mFe = 52103.06261020851;  // atomic mass of 56Fe [MeV]
};

}  // namespace Primitive

#endif  // EOS_PRIMITIVE_SOLVER_EOS_TRANSITION_HPP_
