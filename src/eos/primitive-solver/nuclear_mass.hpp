#ifndef EOS_PRIMITIVE_SOLVER_NUCLEAR_MASS_HPP_
#define EOS_PRIMITIVE_SOLVER_NUCLEAR_MASS_HPP_
//! \file nuclear_mass.hpp
//  \brief Mass excess of a free n, 1H, 4He and heavy-nucleus composition.

#include <Kokkos_Core.hpp>

#include "../../athena.hpp"

namespace Primitive {

constexpr Real kAtomicMassUnitMeV = 931.49410242;

//! Average heavy mass number A_h = X_h/Y_h in [1, 300]. Every use is weighted by X_h, so
//! the clamp is harmless where both vanish.
KOKKOS_INLINE_FUNCTION Real heavy_a(Real xh, Real yh) {
  return (yh > 0.0) ? Kokkos::fmin(Kokkos::fmax(xh/yh, 1.0), 300.0)
                    : ((xh > 0.0) ? 300.0 : 1.0);
}

//! Atomic mass excess per baryon [MeV]; heavy nuclei (charge Ye - Xp - Xa/2) from a
//! liquid drop in (x = Z/A, A). Default coefficients: unbiased fit to WinNet tracers and
//! the DD2, HS_DD2, SRO hand-off with EIR excitation off (README.md).
struct NuclearMass {
  Real vol  = -16.29559274;
  Real surf = 21.65470206;
  Real coul = 0.847527306;
  Real sym  = 27.6181787;
  Real ssym = -32.65653071;
  Real cdif = -4.113354218;

  KOKKOS_INLINE_FUNCTION Real operator()(Real ye, Real xn, Real xp, Real xa, Real xh,
                                         Real yh) const {
    Real m = 8.071*xn + 7.289*xp + 0.60625*xa;
    if (xh > 0.0) {
      const Real a = heavy_a(xh, yh);
      const Real x = Kokkos::fmin(Kokkos::fmax((ye - xp - 0.5*xa)/xh, 0.2), 0.6);
      const Real a13 = Kokkos::cbrt(a);
      const Real i2 = (1.0 - 2.0*x)*(1.0 - 2.0*x);
      m += xh*(7.289*x + 8.071*(1.0 - x) + vol + surf/a13 + coul*x*x*a13*a13
               + sym*i2 + ssym*i2/a13 + cdif*x*x);
    }
    return m;
  }
};

}  // namespace Primitive

#endif  // EOS_PRIMITIVE_SOLVER_NUCLEAR_MASS_HPP_
