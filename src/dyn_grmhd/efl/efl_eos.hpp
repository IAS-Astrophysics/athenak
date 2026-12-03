#ifndef DYN_GRMHD_EFL_EFL_EOS_HPP_
#define DYN_GRMHD_EFL_EFL_EOS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <math.h>

#include <limits>
#include <type_traits>

#include "athena.hpp"
#include "dyn_grmhd/dyn_grmhd.hpp"
#include "eos/primitive_solver_hyd.hpp"
#include "eos/primitive-solver/idealgas.hpp"
#include "eos/primitive-solver/piecewise_polytrope.hpp"
#include "eos/primitive-solver/eos_compose.hpp"
#include "eos/primitive-solver/eos_hybrid.hpp"
#include "eos/primitive-solver/eos_transition.hpp"

namespace dyngr {
namespace efl {

template<class T> struct IsThermalSplitEOS : std::false_type {};
template<> struct IsThermalSplitEOS<Primitive::PiecewisePolytrope> : std::true_type {};
template<class L> struct IsThermalSplitEOS<Primitive::EOSHybrid<L>> : std::true_type {};

// EOSs that provide Entropy(n, T, Y) and ThermalKt(n, T, Y): the EFL sensor uses the
// physical entropy per baryon and the cs5 high-order flux the per-face (dP/de)_n.
template<class T> struct IsTabulatedEOS : std::false_type {};
template<class L> struct IsTabulatedEOS<Primitive::EOSCompOSE<L>> : std::true_type {};
template<class L> struct IsTabulatedEOS<Primitive::EOSTransition<L>> : std::true_type {};

template<class T> struct IsHybridEOS : std::false_type {};
template<class L> struct IsHybridEOS<Primitive::EOSHybrid<L>> : std::true_type {};

template<class EOSPolicy, class ErrorPolicy>
Real ThermalKt(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &eos) {
  const auto &e = eos.ps.GetEOS();
  if constexpr (std::is_same_v<EOSPolicy, Primitive::IdealGas>) {
    return e.GetGamma() - 1.0;
  } else if constexpr (IsThermalSplitEOS<EOSPolicy>::value) {
    return e.GetThermalGamma() - 1.0;
  } else {
    return std::numeric_limits<Real>::quiet_NaN();
  }
}

template<class EOSPolicy, class ErrorPolicy>
KOKKOS_INLINE_FUNCTION
Real FaceKt(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &eos, const Real n,
            const Real T, Real *Y, const Real kt_const, bool &clamped) {
  clamped = false;
  if constexpr (IsTabulatedEOS<EOSPolicy>::value) {
    const Real kt = eos.ps.GetEOS().GetThermalKt(n, T, Y);
    if (!IsFinite(kt)) {
      return kt;
    }
    clamped = (kt < 0.0) || (kt > kKtMax);
    return (kt < 0.0) ? 0.0 : ((kt > kKtMax) ? kKtMax : kt);
  } else {
    return kt_const;
  }
}

struct EFLProxyConst {
  Real gamma = 5.0/3.0;
  Real gamma_th = 5.0/3.0;
  Real c_th = 1.0;
  Real mb = 1.0;
  bool needs_norm = false;
};

template<class EOSPolicy, class ErrorPolicy>
EFLProxyConst MakeProxyConst(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &eos) {
  EFLProxyConst c;
  const auto &e = eos.ps.GetEOS();
  c.mb = e.GetBaryonMass();
  c.needs_norm = IsThermalSplitEOS<EOSPolicy>::value;
  if constexpr (std::is_same_v<EOSPolicy, Primitive::IdealGas>) {
    c.gamma = e.GetGamma();
  } else if constexpr (IsThermalSplitEOS<EOSPolicy>::value) {
    c.gamma_th = e.GetThermalGamma();
    Real Yz[MAX_SPECIES] = {0.0};
    const Real n0 = 1.0, T1 = 1.0;
    c.c_th = (e.GetPressure(n0, T1, Yz) - e.GetPressure(n0, 0.0, Yz))/(n0*T1);
  }
  return c;
}

template<class EOSPolicy, class ErrorPolicy>
KOKKOS_INLINE_FUNCTION
Real EntropyProxy(const PrimitiveSolverHydro<EOSPolicy, ErrorPolicy> &eos,
                  const Real rho, const Real p, const Real T, Real *Y,
                  const EFLProxyConst &c) {
  if constexpr (IsTabulatedEOS<EOSPolicy>::value) {
    return eos.ps.GetEOS().GetEntropyPerBaryon(rho/c.mb, T, Y);
  } else if constexpr (IsThermalSplitEOS<EOSPolicy>::value) {
    const Real p_th = c.c_th*(rho/c.mb)*fmax(T, 0.0);
    return p_th*pow(rho, -c.gamma_th);
  } else {
    const Real tiny = std::numeric_limits<Real>::min();
    return log(fmax(p, tiny)) - c.gamma*log(fmax(rho, tiny));
  }
}

} // namespace efl
} // namespace dyngr

#endif  // DYN_GRMHD_EFL_EFL_EOS_HPP_
