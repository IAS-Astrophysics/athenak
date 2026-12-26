// SPDX-License-Identifier: BSD-3-Clause
// Upstream AthenaK oracle generator matching:
//   1. src/reconstruct/wenoz.hpp:28-83 (WENOZ)
//   2. src/mhd/mhd_ct.cpp:45-65 (2D Constrained Transport update, three_d = false)
//   3. src/eos/eos.hpp:50-57 (IdealMHDFastSpeed)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

inline double sqr(double x) { return x * x; }

// Exact formula from src/reconstruct/wenoz.hpp:28-83
__attribute__((noinline))
void athenak_wenoz5(const double* q, double* ql, double* qr, size_t n) {
  const double beta_coeff0 = 13.0 / 12.0;
  const double beta_coeff1 = 0.25;
  const double epsL = 1.0e-42;

  for (size_t i = 2; i + 2 < n; ++i) {
    const double q_im2 = q[i - 2];
    const double q_im1 = q[i - 1];
    const double q_i   = q[i];
    const double q_ip1 = q[i + 1];
    const double q_ip2 = q[i + 2];

    const double beta0 = beta_coeff0 * sqr(q_im2 + q_i - 2.0 * q_im1) +
                         beta_coeff1 * sqr(q_im2 + 3.0 * q_i - 4.0 * q_im1);
    const double beta1 = beta_coeff0 * sqr(q_im1 + q_ip1 - 2.0 * q_i) +
                         beta_coeff1 * sqr(q_im1 - q_ip1);
    const double beta2 = beta_coeff0 * sqr(q_ip2 + q_i - 2.0 * q_ip1) +
                         beta_coeff1 * sqr(q_ip2 + 3.0 * q_i - 4.0 * q_ip1);

    const double tau5 = std::fabs(beta0 - beta2);

    const double ind0 = sqr(tau5 / (beta0 + epsL));
    const double ind1 = sqr(tau5 / (beta1 + epsL));
    const double ind2 = sqr(tau5 / (beta2 + epsL));

    // ql_ip1 stored at ql[i]
    double f0 = 2.0 * q_im2 - 7.0 * q_im1 + 11.0 * q_i;
    double f1 = -1.0 * q_im1 + 5.0 * q_i + 2.0 * q_ip1;
    double f2 = 2.0 * q_i + 5.0 * q_ip1 - q_ip2;

    double a0 = 0.1 * (1.0 + ind0);
    double a1 = 0.6 * (1.0 + ind1);
    double a2 = 0.3 * (1.0 + ind2);
    double asum = 6.0 * (a0 + a1 + a2);
    ql[i] = (f0 * a0 + f1 * a1 + f2 * a2) / asum;

    // qr_i stored at qr[i]
    f0 = 2.0 * q_ip2 - 7.0 * q_ip1 + 11.0 * q_i;
    f1 = -1.0 * q_ip1 + 5.0 * q_i + 2.0 * q_im1;
    f2 = 2.0 * q_i + 5.0 * q_im1 - q_im2;

    a0 = 0.1 * (1.0 + ind2);
    a2 = 0.3 * (1.0 + ind0);
    asum = 6.0 * (a0 + a1 + a2);
    qr[i] = (f0 * a0 + f1 * a1 + f2 * a2) / asum;
  }
}

// Exact formula & op order from src/mhd/mhd_ct.cpp:45-65 (2D, three_d = false)
__attribute__((noinline))
void athenak_mhd_ct_2d(const double* bx0, const double* bx1,
                       const double* by0, const double* by1,
                       const double* ez,
                       double gam0, double gam1, double beta_dt,
                       double dx, double dy,
                       size_t ny, size_t nx,
                       double* bx_out, double* by_out) {
  const size_t sx = nx + 1;
  // update B1 (bx)
  for (size_t j = 0; j < ny; ++j) {
    for (size_t i = 0; i < sx; ++i) {
      const size_t idx = j * sx + i;
      double val = gam0 * bx0[idx] + gam1 * bx1[idx];
      val -= beta_dt * (ez[(j + 1) * sx + i] - ez[idx]) / dy;
      bx_out[idx] = val;
    }
  }
  // update B2 (by)
  for (size_t j = 0; j <= ny; ++j) {
    for (size_t i = 0; i < nx; ++i) {
      const size_t idx = j * nx + i;
      const size_t eidx = j * sx + i;
      double val = gam0 * by0[idx] + gam1 * by1[idx];
      val += beta_dt * (ez[eidx + 1] - ez[eidx]) / dx;
      by_out[idx] = val;
    }
  }
}

// Exact formula from src/eos/eos.hpp:50-57 (IdealMHDFastSpeed)
__attribute__((noinline))
void athenak_mhd_fast_speed(const double* d, const double* p,
                            const double* bx, const double* by, const double* bz,
                            double gamma, double* cf, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const double asq = gamma * p[i];
    const double ct2 = by[i] * by[i] + bz[i] * bz[i];
    const double qsq = bx[i] * bx[i] + ct2 + asq;
    const double tmp = bx[i] * bx[i] + ct2 - asq;
    cf[i] = std::sqrt(0.5 * (qsq + std::sqrt(tmp * tmp + 4.0 * asq * ct2)) / d[i]);
  }
}

double max_abs_div_b(const std::vector<double>& bx, const std::vector<double>& by,
                     size_t ny, size_t nx, double dx, double dy) {
  const size_t sx = nx + 1;
  double max_div = 0.0;
  for (size_t j = 0; j < ny; ++j) {
    for (size_t i = 0; i < nx; ++i) {
      const double dbx = (bx[j * sx + (i + 1)] - bx[j * sx + i]) / dx;
      const double dby = (by[(j + 1) * nx + i] - by[j * nx + i]) / dy;
      const double div = std::fabs(dbx + dby);
      if (div > max_div || std::isnan(div)) max_div = div;
    }
  }
  return max_div;
}

uint64_t fnv1a(const void* data, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(data);
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

template <typename T>
void dump_bin(const std::string& path, const std::vector<T>& v) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "Failed to open %s for writing\n", path.c_str());
    std::exit(1);
  }
  f.write(reinterpret_cast<const char*>(v.data()),
          static_cast<std::streamsize>(v.size() * sizeof(T)));
  if (!f) {
    std::fprintf(stderr, "Failed to write %s\n", path.c_str());
    std::exit(1);
  }
}

template <typename Fn>
double bench_median_ns(Fn&& fn, size_t n, int rounds = 25) {
  for (int w = 0; w < 5; ++w) fn();
  std::vector<double> t(static_cast<size_t>(rounds));
  for (int r = 0; r < rounds; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    t[static_cast<size_t>(r)] =
        std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(n);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void require_all_finite(const char* name, const std::vector<double>& v, bool require_pos = false) {
  for (size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i]) || (require_pos && !(v[i] > 0.0))) {
      std::fprintf(stderr, "Invalid output in %s at index %zu: %.17g\n", name, i, v[i]);
      std::exit(1);
    }
  }
}

}  // namespace

int main() {
  constexpr size_t N = 65536;
  constexpr size_t NY = 256;
  constexpr size_t NX = 256;
  constexpr size_t NBX = NY * (NX + 1);
  constexpr size_t NBY = (NY + 1) * NX;
  constexpr size_t NEZ = (NY + 1) * (NX + 1);
  constexpr double kPi = 3.14159265358979323846;

  uint64_t s = 0xa7e4a0c0de5eed11ull;
  auto rf = [&]() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<double>(s & 0xffffu) * (1.0 / 65536.0);
  };

  // 1. WENO-Z5 inputs: smooth sinusoids + step shocks + flat plateaus + rippled regions
  std::vector<double> q(N), ql(N, 0.0), qr(N, 0.0);
  for (size_t i = 0; i < N; ++i) {
    const size_t block = (i / 256) % 4;
    if (block == 0) {
      // Smooth sinusoids (tau5 > 0, smooth 5th-order regime)
      const double x = static_cast<double>(i);
      q[i] = std::sin(0.015 * x) + 0.5 * std::cos(0.007 * x) + 1.5;
    } else if (block == 1) {
      // Piecewise step shocks with flat shelves (tau5 == 0 inside shelves, sharp at jumps)
      const size_t sub = (i % 256) / 64;
      static constexpr double kSteps[4] = {1.0, 4.5, -0.75, 2.25};
      q[i] = kSteps[sub];
    } else if (block == 2) {
      // Pure flat plateau (tests epsL = 1e-42 when beta0 == beta1 == beta2 == 0)
      q[i] = (i % 512 < 256) ? 2.5 : -1.0;
    } else {
      // Smooth wave + deterministic perturbation (asymmetric smoothness indicators)
      const double x = static_cast<double>(i);
      q[i] = 0.8 * std::sin(0.05 * x) + 0.35 * (rf() - 0.5) + 0.25 * std::cos(0.11 * x);
    }
  }
  // Ensure an exact zero plateau segment as well
  for (size_t i = 2048; i < 2112; ++i) q[i] = 0.0;

  size_t tau_zero = 0, tau_pos = 0;
  for (size_t i = 2; i + 2 < N; ++i) {
    const double b0 = (13.0 / 12.0) * sqr(q[i - 2] + q[i] - 2.0 * q[i - 1]) +
                      0.25 * sqr(q[i - 2] + 3.0 * q[i] - 4.0 * q[i - 1]);
    const double b2 = (13.0 / 12.0) * sqr(q[i + 2] + q[i] - 2.0 * q[i + 1]) +
                      0.25 * sqr(q[i + 2] + 3.0 * q[i] - 4.0 * q[i + 1]);
    if (std::fabs(b0 - b2) == 0.0) ++tau_zero;
    else ++tau_pos;
  }

  // 2. MHD 2D Constrained Transport inputs: exact divergence-free B0, B1 from A_z
  constexpr double gam0 = 0.75;
  constexpr double gam1 = 0.25;
  constexpr double beta_dt = 0.01;
  constexpr double dx = 0.02;
  constexpr double dy = 0.025;
  const std::vector<double> ct_params = {gam0, gam1, beta_dt, dx, dy};

  const double Lx = static_cast<double>(NX) * dx;
  const double Ly = static_cast<double>(NY) * dy;
  std::vector<double> az0(NEZ), az1(NEZ), ez(NEZ);
  for (size_t j = 0; j <= NY; ++j) {
    const double y = static_cast<double>(j) * dy;
    const double cy = y - 0.5 * Ly;
    for (size_t i = 0; i <= NX; ++i) {
      const double x = static_cast<double>(i) * dx;
      const double cx = x - 0.5 * Lx;
      const size_t idx = j * (NX + 1) + i;
      az0[idx] = std::sin(2.0 * kPi * x / Lx) * std::cos(2.0 * kPi * y / Ly) +
                 0.3 * std::cos(4.0 * kPi * x / Lx + 2.0 * kPi * y / Ly);
      az1[idx] = 0.8 * std::cos(2.0 * kPi * x / Lx) * std::sin(2.0 * kPi * y / Ly) -
                 0.25 * std::sin(6.0 * kPi * x / Lx - 4.0 * kPi * y / Ly);
      const double r2 = cx * cx + cy * cy;
      const double w = 0.15 * Lx;
      ez[idx] = 0.5 * std::sin(2.0 * kPi * x / Lx) * std::sin(2.0 * kPi * y / Ly) +
                1.2 * std::exp(-r2 / (w * w)) * std::cos(3.0 * kPi * (cx - cy) / Lx);
    }
  }

  std::vector<double> bx0(NBX), bx1(NBX), by0(NBY), by1(NBY);
  std::vector<double> bx_out(NBX, 0.0), by_out(NBY, 0.0);
  for (size_t j = 0; j < NY; ++j) {
    for (size_t i = 0; i <= NX; ++i) {
      const size_t idx = j * (NX + 1) + i;
      bx0[idx] = (az0[(j + 1) * (NX + 1) + i] - az0[idx]) / dy;
      bx1[idx] = (az1[(j + 1) * (NX + 1) + i] - az1[idx]) / dy;
    }
  }
  for (size_t j = 0; j <= NY; ++j) {
    for (size_t i = 0; i < NX; ++i) {
      const size_t idx = j * NX + i;
      const size_t cidx = j * (NX + 1) + i;
      by0[idx] = -(az0[cidx + 1] - az0[cidx]) / dx;
      by1[idx] = -(az1[cidx + 1] - az1[cidx]) / dx;
    }
  }

  // 3. Ideal MHD fast magnetosonic speed inputs (gamma = 5/3)
  constexpr double kGamma = 5.0 / 3.0;
  std::vector<double> d(N), p(N), bx(N), by(N), bz(N), cf(N, 0.0);
  for (size_t i = 0; i < N; ++i) {
    d[i] = 0.1 + 9.9 * rf();    // [0.1, 10.0)
    p[i] = 0.05 + 19.95 * rf(); // [0.05, 20.0)
    const size_t m = i % 64;
    if (m == 0) {
      // Zero-B hydrodynamic limit
      bx[i] = 0.0;
      by[i] = 0.0;
      bz[i] = 0.0;
    } else if (m == 1) {
      // Pure parallel B
      bx[i] = (rf() - 0.5) * 10.0;
      by[i] = 0.0;
      bz[i] = 0.0;
    } else if (m == 2) {
      // Pure transverse B
      bx[i] = 0.0;
      by[i] = (rf() - 0.5) * 10.0;
      bz[i] = (rf() - 0.5) * 10.0;
    } else if (m == 3) {
      // Strongly magnetized regime
      bx[i] = (rf() - 0.5) * 40.0;
      by[i] = (rf() - 0.5) * 40.0;
      bz[i] = (rf() - 0.5) * 40.0;
    } else {
      bx[i] = (rf() - 0.5) * 10.0;
      by[i] = (rf() - 0.5) * 10.0;
      bz[i] = (rf() - 0.5) * 10.0;
    }
  }

  // Benchmarks (25 rounds, 5 warmup; pinned to CPU 0 via taskset -c 0)
  const double ns_wenoz = bench_median_ns([&]() {
    athenak_wenoz5(q.data(), ql.data(), qr.data(), N);
  }, N);
  const double ns_ct = bench_median_ns([&]() {
    athenak_mhd_ct_2d(bx0.data(), bx1.data(), by0.data(), by1.data(), ez.data(),
                      gam0, gam1, beta_dt, dx, dy, NY, NX, bx_out.data(), by_out.data());
  }, NY * NX);
  const double ns_fast = bench_median_ns([&]() {
    athenak_mhd_fast_speed(d.data(), p.data(), bx.data(), by.data(), bz.data(),
                           kGamma, cf.data(), N);
  }, N);

  // Sanity & physics invariants
  require_all_finite("ref_wenoz_ql", ql);
  require_all_finite("ref_wenoz_qr", qr);
  require_all_finite("ref_ct_bx", bx_out);
  require_all_finite("ref_ct_by", by_out);
  require_all_finite("ref_mhd_cf", cf, /*require_pos=*/true);

  const double div_b0 = max_abs_div_b(bx0, by0, NY, NX, dx, dy);
  const double div_b1 = max_abs_div_b(bx1, by1, NY, NX, dx, dy);
  const double div_bout = max_abs_div_b(bx_out, by_out, NY, NX, dx, dy);
  if (!(div_b0 < 1.0e-13) || !(div_b1 < 1.0e-13) || !(div_bout < 1.0e-13)) {
    std::fprintf(stderr, "DIV-B INVARIANT FAILED: div_b0=%.3e div_b1=%.3e div_bout=%.3e\n",
                 div_b0, div_b1, div_bout);
    return 1;
  }

  // Dump frozen oracle binary files
  dump_bin("in_wenoz_q.bin", q);
  dump_bin("ref_wenoz_ql.bin", ql);
  dump_bin("ref_wenoz_qr.bin", qr);

  dump_bin("in_ct_bx0.bin", bx0);
  dump_bin("in_ct_bx1.bin", bx1);
  dump_bin("in_ct_by0.bin", by0);
  dump_bin("in_ct_by1.bin", by1);
  dump_bin("in_ct_ez.bin", ez);
  dump_bin("in_ct_params.bin", ct_params);
  dump_bin("ref_ct_bx.bin", bx_out);
  dump_bin("ref_ct_by.bin", by_out);

  dump_bin("in_mhd_d.bin", d);
  dump_bin("in_mhd_p.bin", p);
  dump_bin("in_mhd_bx.bin", bx);
  dump_bin("in_mhd_by.bin", by);
  dump_bin("in_mhd_bz.bin", bz);
  dump_bin("ref_mhd_cf.bin", cf);

  std::printf("AthenaK oracle (CPU0, 25 rounds, 5 warmup):\n");
  std::printf("  wenoz5_reconstruct : %.4f ns/cell  (N=%zu, interior=%zu, tau_zero=%zu, tau_pos=%zu)\n",
              ns_wenoz, N, N - 4, tau_zero, tau_pos);
  std::printf("                       fnv_ql=%016llx fnv_qr=%016llx\n",
              static_cast<unsigned long long>(fnv1a(ql.data(), ql.size() * 8)),
              static_cast<unsigned long long>(fnv1a(qr.data(), qr.size() * 8)));
  std::printf("  mhd_ct_update_2d   : %.4f ns/cell  (NY=%zu, NX=%zu, NBX=%zu, NBY=%zu, NEZ=%zu)\n",
              ns_ct, NY, NX, NBX, NBY, NEZ);
  std::printf("                       max|div B0|=%.3e max|div B1|=%.3e max|div B_out|=%.3e\n",
              div_b0, div_b1, div_bout);
  std::printf("                       fnv_bx=%016llx fnv_by=%016llx\n",
              static_cast<unsigned long long>(fnv1a(bx_out.data(), bx_out.size() * 8)),
              static_cast<unsigned long long>(fnv1a(by_out.data(), by_out.size() * 8)));
  std::printf("  mhd_fast_speed     : %.4f ns/cell  (N=%zu, gamma=%.17g, hydro_zero_b=%zu)\n",
              ns_fast, N, kGamma, N / 64);
  std::printf("                       fnv_cf=%016llx\n",
              static_cast<unsigned long long>(fnv1a(cf.data(), cf.size() * 8)));
  return 0;
}
