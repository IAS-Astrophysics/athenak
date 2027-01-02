#ifndef OUTPUTS_PARTICLE_IO_HPP_
#define OUTPUTS_PARTICLE_IO_HPP_
//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Copyright(C) 2020 James M. Stone and the AthenaK collaboration
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file particle_io.hpp
//! \brief Chunked output of rank-ordered particle arrays.

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>

#include "outputs/io_wrapper.hpp"

namespace particles {

// Counts are in elements, offset is in bytes. Every rank writes the same common
// prefix collectively, then writes its own remaining elements independently.
// Limit bytes as well as elements for MPI implementations with int byte counts.
template <typename T>
bool WriteParticleData(IOWrapper &file, const T *data, std::size_t count,
                       std::size_t common, IOWrapperSizeT offset,
                       const std::string &type) {
  constexpr std::size_t max_chunk = std::numeric_limits<int>::max()/sizeof(T);
  bool ok = true;
  for (std::size_t done=0; done<count; ) {
    const bool collective = done < common;
    const std::size_t chunk = std::min(max_chunk, (collective ? common : count) - done);
    const auto written = collective
        ? file.Write_any_type_at_all(data + done, chunk, offset, type)
        : file.Write_any_type_at(data + done, chunk, offset, type);
    // Finish all collective calls even if one rank reports a short write.
    if (written != chunk) ok = false;
    done += chunk;
    offset += chunk*sizeof(T);
  }
  return ok;
}

} // namespace particles
#endif // OUTPUTS_PARTICLE_IO_HPP_
