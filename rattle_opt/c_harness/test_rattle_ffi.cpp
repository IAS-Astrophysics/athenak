// SPDX-License-Identifier: BSD-3-Clause
// Direct C++ FFI parity & pinned CPU-0 benchmark harness for libathenak_rattle.so

#include "athenak_rattle.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#ifdef __linux__
#include <sched.h>
#endif

namespace {

void pin_cpu0() {
#ifdef __linux__
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(0, &cpuset);
  if (sched_setaffinity(0, sizeof(cpuset), &cpuset) != 0) {
    std::fprintf(stderr, "WARNING: sched_setaffinity(CPU0) failed\n");
  }
#endif
}

template <typename T>
std::vector<T> load_bin(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "Failed to open %s\n", path.c_str());
    std::exit(1);
  }
  const std::streamoff pos = f.tellg();
  if (pos < 0) {
    std::fprintf(stderr, "Failed to stat %s\n", path.c_str());
    std::exit(1);
  }
  const size_t sz = static_cast<size_t>(pos);
  if (sz % sizeof(T) != 0) {
    std::fprintf(stderr, "File %s size %zu not a multiple of %zu\n",
                 path.c_str(), sz, sizeof(T));
    std::exit(1);
  }
  f.seekg(0);
  std::vector<T> v(sz / sizeof(T));
  if (sz > 0 && !f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz))) {
    std::fprintf(stderr, "Failed to read %s\n", path.c_str());
    std::exit(1);
  }
  return v;
}

struct FpStats {
  size_t bit_diffs;
  double max_abs;
};

FpStats compare_f64(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) {
    return {std::max(a.size(), b.size()), INFINITY};
  }
  size_t diffs = 0;
  double max_abs = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint64_t ua = 0;
    uint64_t ub = 0;
    std::memcpy(&ua, &a[i], sizeof(ua));
    std::memcpy(&ub, &b[i], sizeof(ub));
    if (ua != ub) ++diffs;
    const double d = std::fabs(a[i] - b[i]);
    if (d > max_abs || std::isnan(d)) max_abs = d;
  }
  return {diffs, max_abs};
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

template <typename Fn>
double bench_median_ns_per_elem(Fn&& fn, size_t n, int warmup, int rounds) {
  for (int w = 0; w < warmup; ++w) fn();
  std::vector<double> t;
  t.reserve(static_cast<size_t>(rounds));
  for (int r = 0; r < rounds; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    t.push_back(std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(n));
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

void require_size(const char* name, size_t got, size_t expected) {
  if (got != expected) {
    std::fprintf(stderr, "Size mismatch for %s: got %zu, expected %zu\n", name, got, expected);
    std::exit(1);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string oracle_dir = "oracle";
  int rounds = 25;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--oracle-dir") == 0 && i + 1 < argc) {
      oracle_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
      rounds = std::atoi(argv[++i]);
      if (rounds < 1) rounds = 1;
    }
  }

  pin_cpu0();

  // Load frozen oracle inputs and references matching oracle/gen_oracle.cpp
  const auto q = load_bin<double>(oracle_dir + "/in_wenoz_q.bin");
  const auto ref_ql = load_bin<double>(oracle_dir + "/ref_wenoz_ql.bin");
  const auto ref_qr = load_bin<double>(oracle_dir + "/ref_wenoz_qr.bin");

  const auto bx0 = load_bin<double>(oracle_dir + "/in_ct_bx0.bin");
  const auto bx1 = load_bin<double>(oracle_dir + "/in_ct_bx1.bin");
  const auto by0 = load_bin<double>(oracle_dir + "/in_ct_by0.bin");
  const auto by1 = load_bin<double>(oracle_dir + "/in_ct_by1.bin");
  const auto ez = load_bin<double>(oracle_dir + "/in_ct_ez.bin");
  const auto ct_params = load_bin<double>(oracle_dir + "/in_ct_params.bin");
  const auto ref_ct_bx = load_bin<double>(oracle_dir + "/ref_ct_bx.bin");
  const auto ref_ct_by = load_bin<double>(oracle_dir + "/ref_ct_by.bin");

  const auto d = load_bin<double>(oracle_dir + "/in_mhd_d.bin");
  const auto p = load_bin<double>(oracle_dir + "/in_mhd_p.bin");
  const auto bx = load_bin<double>(oracle_dir + "/in_mhd_bx.bin");
  const auto by = load_bin<double>(oracle_dir + "/in_mhd_by.bin");
  const auto bz = load_bin<double>(oracle_dir + "/in_mhd_bz.bin");
  const auto ref_cf = load_bin<double>(oracle_dir + "/ref_mhd_cf.bin");

  const size_t N = q.size();
  require_size("ref_wenoz_ql.bin", ref_ql.size(), N);
  require_size("ref_wenoz_qr.bin", ref_qr.size(), N);

  constexpr size_t NY = 256;
  constexpr size_t NX = 256;
  constexpr size_t NBX = NY * (NX + 1);
  constexpr size_t NBY = (NY + 1) * NX;
  constexpr size_t NEZ = (NY + 1) * (NX + 1);
  require_size("in_ct_params.bin", ct_params.size(), 5);
  require_size("in_ct_bx0.bin", bx0.size(), NBX);
  require_size("in_ct_bx1.bin", bx1.size(), NBX);
  require_size("in_ct_by0.bin", by0.size(), NBY);
  require_size("in_ct_by1.bin", by1.size(), NBY);
  require_size("in_ct_ez.bin", ez.size(), NEZ);
  require_size("ref_ct_bx.bin", ref_ct_bx.size(), NBX);
  require_size("ref_ct_by.bin", ref_ct_by.size(), NBY);

  const double gam0 = ct_params[0];
  const double gam1 = ct_params[1];
  const double beta_dt = ct_params[2];
  const double dx = ct_params[3];
  const double dy = ct_params[4];

  const size_t NM = ref_cf.size();
  require_size("in_mhd_d.bin", d.size(), NM);
  require_size("in_mhd_p.bin", p.size(), NM);
  require_size("in_mhd_bx.bin", bx.size(), NM);
  require_size("in_mhd_by.bin", by.size(), NM);
  require_size("in_mhd_bz.bin", bz.size(), NM);

  constexpr double kGamma = 5.0 / 3.0;

  std::vector<double> b_ql(N, 0.0), b_qr(N, 0.0), o_ql(N, 0.0), o_qr(N, 0.0);
  std::vector<double> b_bx(NBX, 0.0), b_by(NBY, 0.0), o_bx(NBX, 0.0), o_by(NBY, 0.0);
  std::vector<double> b_cf(NM, 0.0), o_cf(NM, 0.0);

  int fails = 0;

  // 1. wenoz5_reconstruct (Regime B bit-exact 0 ULP)
  athenak_rattle_wenoz5_base(q.data(), N, b_ql.data(), N, b_qr.data(), N);
  athenak_rattle_wenoz5_opt(q.data(), N, o_ql.data(), N, o_qr.data(), N);
  const FpStats ql_b = compare_f64(b_ql, ref_ql);
  const FpStats ql_o = compare_f64(o_ql, ref_ql);
  const FpStats ql_bo = compare_f64(b_ql, o_ql);
  const FpStats qr_b = compare_f64(b_qr, ref_qr);
  const FpStats qr_o = compare_f64(o_qr, ref_qr);
  const FpStats qr_bo = compare_f64(b_qr, o_qr);
  const bool wenoz_ok = (ql_b.bit_diffs == 0 && ql_o.bit_diffs == 0 && ql_bo.bit_diffs == 0 &&
                         qr_b.bit_diffs == 0 && qr_o.bit_diffs == 0 && qr_bo.bit_diffs == 0);
  std::printf("PARITY %-24s : %s (ql bit_diffs: base=%zu opt=%zu b_vs_o=%zu max_abs=%.3e; "
              "qr bit_diffs: base=%zu opt=%zu b_vs_o=%zu max_abs=%.3e)\n",
              "wenoz5_reconstruct", wenoz_ok ? "PASS" : "FAIL",
              ql_b.bit_diffs, ql_o.bit_diffs, ql_bo.bit_diffs, std::max(ql_b.max_abs, ql_o.max_abs),
              qr_b.bit_diffs, qr_o.bit_diffs, qr_bo.bit_diffs, std::max(qr_b.max_abs, qr_o.max_abs));
  if (!wenoz_ok) ++fails;

  // 2. mhd_ct_update_2d (Regime B bit-exact 0 ULP + discrete div(B) < 1e-13)
  athenak_rattle_mhd_ct_2d_base(
      bx0.data(), NBX, bx1.data(), NBX, by0.data(), NBY, by1.data(), NBY,
      ez.data(), NEZ, gam0, gam1, beta_dt, dx, dy, NY, NX,
      b_bx.data(), NBX, b_by.data(), NBY);
  athenak_rattle_mhd_ct_2d_opt(
      bx0.data(), NBX, bx1.data(), NBX, by0.data(), NBY, by1.data(), NBY,
      ez.data(), NEZ, gam0, gam1, beta_dt, dx, dy, NY, NX,
      o_bx.data(), NBX, o_by.data(), NBY);
  const FpStats cbx_b = compare_f64(b_bx, ref_ct_bx);
  const FpStats cbx_o = compare_f64(o_bx, ref_ct_bx);
  const FpStats cbx_bo = compare_f64(b_bx, o_bx);
  const FpStats cby_b = compare_f64(b_by, ref_ct_by);
  const FpStats cby_o = compare_f64(o_by, ref_ct_by);
  const FpStats cby_bo = compare_f64(b_by, o_by);
  const double div_b = max_abs_div_b(b_bx, b_by, NY, NX, dx, dy);
  const double div_o = max_abs_div_b(o_bx, o_by, NY, NX, dx, dy);
  const bool ct_ok = (cbx_b.bit_diffs == 0 && cbx_o.bit_diffs == 0 && cbx_bo.bit_diffs == 0 &&
                      cby_b.bit_diffs == 0 && cby_o.bit_diffs == 0 && cby_bo.bit_diffs == 0 &&
                      div_b < 1.0e-13 && div_o < 1.0e-13);
  std::printf("PARITY %-24s : %s (bx bit_diffs: base=%zu opt=%zu b_vs_o=%zu max_abs=%.3e; "
              "by bit_diffs: base=%zu opt=%zu b_vs_o=%zu max_abs=%.3e; "
              "max|div B|: base=%.3e opt=%.3e)\n",
              "mhd_ct_update_2d", ct_ok ? "PASS" : "FAIL",
              cbx_b.bit_diffs, cbx_o.bit_diffs, cbx_bo.bit_diffs, std::max(cbx_b.max_abs, cbx_o.max_abs),
              cby_b.bit_diffs, cby_o.bit_diffs, cby_bo.bit_diffs, std::max(cby_b.max_abs, cby_o.max_abs),
              div_b, div_o);
  if (!ct_ok) ++fails;

  // 3. mhd_fast_speed (Regime B bit-exact 0 ULP)
  athenak_rattle_mhd_fast_speed_base(
      d.data(), NM, p.data(), NM, bx.data(), NM, by.data(), NM, bz.data(), NM,
      kGamma, b_cf.data(), NM);
  athenak_rattle_mhd_fast_speed_opt(
      d.data(), NM, p.data(), NM, bx.data(), NM, by.data(), NM, bz.data(), NM,
      kGamma, o_cf.data(), NM);
  const FpStats cf_b = compare_f64(b_cf, ref_cf);
  const FpStats cf_o = compare_f64(o_cf, ref_cf);
  const FpStats cf_bo = compare_f64(b_cf, o_cf);
  const bool fast_ok = (cf_b.bit_diffs == 0 && cf_o.bit_diffs == 0 && cf_bo.bit_diffs == 0);
  std::printf("PARITY %-24s : %s (bit_diffs: base=%zu opt=%zu base_vs_opt=%zu; max_abs: base=%.3e opt=%.3e)\n",
              "mhd_fast_speed", fast_ok ? "PASS" : "FAIL",
              cf_b.bit_diffs, cf_o.bit_diffs, cf_bo.bit_diffs, cf_b.max_abs, cf_o.max_abs);
  if (!fast_ok) ++fails;

  if (fails != 0) {
    std::fprintf(stderr, "FAILED %d parity checks!\n", fails);
    return 1;
  }

  std::printf("\n=== AthenaK Rattle FFI Pinned Benchmarks (libathenak_rattle.so, CPU0, rounds=%d) ===\n", rounds);
  auto report = [](const char* name, size_t n, double ns_b, double ns_o) {
    std::printf("BENCH  %-24s : N=%zu  base=%7.4f  opt=%7.4f ns/elem  (base/opt=%5.2fx)\n",
                name, n, ns_b, ns_o, ns_b / ns_o);
  };

  report("wenoz5_reconstruct", N,
         bench_median_ns_per_elem([&]() {
           athenak_rattle_wenoz5_base(q.data(), N, b_ql.data(), N, b_qr.data(), N);
         }, N, 5, rounds),
         bench_median_ns_per_elem([&]() {
           athenak_rattle_wenoz5_opt(q.data(), N, o_ql.data(), N, o_qr.data(), N);
         }, N, 5, rounds));

  report("mhd_ct_update_2d", NY * NX,
         bench_median_ns_per_elem([&]() {
           athenak_rattle_mhd_ct_2d_base(
               bx0.data(), NBX, bx1.data(), NBX, by0.data(), NBY, by1.data(), NBY,
               ez.data(), NEZ, gam0, gam1, beta_dt, dx, dy, NY, NX,
               b_bx.data(), NBX, b_by.data(), NBY);
         }, NY * NX, 5, rounds),
         bench_median_ns_per_elem([&]() {
           athenak_rattle_mhd_ct_2d_opt(
               bx0.data(), NBX, bx1.data(), NBX, by0.data(), NBY, by1.data(), NBY,
               ez.data(), NEZ, gam0, gam1, beta_dt, dx, dy, NY, NX,
               o_bx.data(), NBX, o_by.data(), NBY);
         }, NY * NX, 5, rounds));

  report("mhd_fast_speed", NM,
         bench_median_ns_per_elem([&]() {
           athenak_rattle_mhd_fast_speed_base(
               d.data(), NM, p.data(), NM, bx.data(), NM, by.data(), NM, bz.data(), NM,
               kGamma, b_cf.data(), NM);
         }, NM, 5, rounds),
         bench_median_ns_per_elem([&]() {
           athenak_rattle_mhd_fast_speed_opt(
               d.data(), NM, p.data(), NM, bx.data(), NM, by.data(), NM, bz.data(), NM,
               kGamma, o_cf.data(), NM);
         }, NM, 5, rounds));

  std::printf("ALL ATHENAK RATTLE FFI PARITY CHECKS PASSED (0 bit diffs)\n");
  return 0;
}
