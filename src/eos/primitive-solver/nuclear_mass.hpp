#ifndef EOS_PRIMITIVE_SOLVER_NUCLEAR_MASS_HPP_
#define EOS_PRIMITIVE_SOLVER_NUCLEAR_MASS_HPP_
//! \file nuclear_mass.hpp
//  \brief Mass excess of a free n, 1H, 4He and heavy-nucleus composition.

#include <Kokkos_Core.hpp>

#include "../../athena.hpp"

namespace Primitive {

constexpr Real kAtomicMassUnitMeV = 931.49410242;

//! Atomic mass excess per baryon [MeV]; heavy nuclei (charge Ye - Xp - Xa/2) from a
//! liquid drop in (x = Z/A, A).
struct NuclearMass {
  Real vol  = -15.741809018;
  Real surf =  19.799190027;
  Real coul =  0.80036981190;
  Real sym  =  25.808143912;
  Real ssym = -27.524197787;
  Real cdif = -3.8419953429;

  KOKKOS_INLINE_FUNCTION Real operator()(Real ye, Real xn, Real xp, Real xa, Real xh,
                                         Real ah) const {
    Real m = 8.071*xn + 7.289*xp + 0.60625*xa;
    if (xh > 0.0) {
      const Real a = Kokkos::fmax(ah, 1.0);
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
