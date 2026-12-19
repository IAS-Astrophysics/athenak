#ifndef Z4C_HORIZON_FINDER_HPP_
#define Z4C_HORIZON_FINDER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file horizon_finder.hpp
//! \brief Definition for the horizon finder interface.

#include <cmath>
#include <memory>
#include <string>

#include "athena.hpp"

class Driver;
class MeshBlockPack;
class ParameterInput;

class HorizonFinder {
 public:
  static std::unique_ptr<HorizonFinder> Create(MeshBlockPack *pmbp, ParameterInput *pin);
  static std::string Type(ParameterInput *pin);
  static int NumTrackers(ParameterInput *pin);
  virtual ~HorizonFinder() = default;
  virtual void Find(Driver *pdrive, int stage) = 0;
  virtual int NumHorizons() const = 0;
  virtual bool Found(int h) const = 0;
  virtual const Real *Center(int h) const = 0;
  virtual Real MinRadius(int h) const = 0;
  virtual Real IrreducibleMass(int h) const = 0;
  virtual const Real *Spin(int h) const = 0;
  Real Mass(int h) const {
    const Real mirr = IrreducibleMass(h);
    if (!(mirr > 0.0)) return 0.0;
    const Real *j = Spin(h);
    return std::sqrt(SQR(mirr) + (SQR(j[0]) + SQR(j[1]) + SQR(j[2]))/(4.0*SQR(mirr)));
  }
};

#endif  // Z4C_HORIZON_FINDER_HPP_
