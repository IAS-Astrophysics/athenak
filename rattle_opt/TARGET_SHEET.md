# AthenaK Rattlecage Target Sheet (`rattle_opt/TARGET_SHEET.md`)

## 1. Repository & Upstream Policy
- **Upstream URL:** `https://github.com/IAS-Astrophysics/athenak.git` (shallow clone `d59a54b`, branch `rattle-opt` at `origin/main`)
- **Root License:** `BSD-3-Clause` (`athenak/LICENSE`, Copyright (c) 2020, Institute for Advanced Study / High-Performance Computing / jmstone / Athena-Parthenon)
- **Per-File License Audit:**
  - `src/reconstruct/wenoz.hpp`: `BSD-3-Clause` (AthenaXXX, Copyright(C) 2020 James M. Stone and the Athena code team; "Licensed under the 3-clause BSD License (the \"LICENSE\")")
  - `src/mhd/mhd_ct.cpp`: `BSD-3-Clause` (AthenaXXX, Copyright(C) 2020 James M. Stone and the Athena code team; "Licensed under the 3-clause BSD License (the \"LICENSE\")")
  - `src/eos/eos.hpp`: `BSD-3-Clause` (AthenaXXX, Copyright(C) 2020 James M. Stone and the Athena code team; "Licensed under the 3-clause BSD License (the \"LICENSE\")")
  - `src/athena.hpp`: `BSD-3-Clause` (AthenaK, Copyright(C) 2020 James M. Stone and the AthenaK collaboration; defines `SQR(x) ( (x)*(x) )` at line 51)
- **Verdict:** Clean `BSD-3-Clause` permissive license across root `LICENSE` and all audited upstream headers/sources. Safe for independent Rattle kernel extraction and optimization.

## 2. Target Kernels & Numerical Contract
| Kernel | Upstream File & Lines | Regime | Contract | Workload |
|---|---|---|---|---|
| `wenoz5_reconstruct` | `src/reconstruct/wenoz.hpp:28-83` (`WENOZ`) | **Regime B** | Bit-exact `0 ULP` scalar≡opt≡ref (`epsL = 1.0e-42`, `beta_coeff = {13.0/12.0, 0.25}`, interior `i ∈ [2, N-2)`, boundaries preserved) | `N = 65536` cells (`65532` interior) |
| `mhd_ct_update_2d` | `src/mhd/mhd_ct.cpp:45-65` (`MHD::CT`, `three_d = false`) | **Regime B** | Bit-exact `0 ULP` scalar≡opt≡ref with exact upstream op order (`val = gam0*b0 + gam1*b1; val ∓ beta_dt*(ez_hi - ez_lo)/d;`) and discrete `max\|div B_out\| < 1e-13` | `NY = 256, NX = 256` (`NBX = 65792, NBY = 65792, NEZ = 66049`) |
| `mhd_fast_speed` | `src/eos/eos.hpp:50-57` (`EOS_Data::IdealMHDFastSpeed`) | **Regime B** | Bit-exact `0 ULP` scalar≡opt≡ref (`gamma = 5.0/3.0`, strictly positive `d, p`, finite positive `cf`, includes `B = 0` hydro limit) | `N = 65536` cells (`1024` zero-B hydro limit) |

### C ABI Surface (`include/athenak_rattle.h` / `src/lib.rt`)
- `void athenak_rattle_wenoz5_{base,opt}(const double* q, size_t q_len, double* ql, size_t ql_len, double* qr, size_t qr_len);`
- `void athenak_rattle_mhd_ct_2d_{base,opt}(const double* bx0, size_t bx0_len, const double* bx1, size_t bx1_len, const double* by0, size_t by0_len, const double* by1, size_t by1_len, const double* ez, size_t ez_len, double gam0, double gam1, double beta_dt, double dx, double dy, size_t ny, size_t nx, double* bx_out, size_t bx_out_len, double* by_out, size_t by_out_len);`
- `void athenak_rattle_mhd_fast_speed_{base,opt}(const double* d, size_t d_len, const double* p, size_t p_len, const double* bx, size_t bx_len, const double* by, size_t by_len, const double* bz, size_t bz_len, double gamma, double* cf, size_t cf_len);`

## 3. Shipped C++ Baseline & Frozen Oracle (`oracle/`)
- **Compiler & Flags:** `g++ (GCC) 16.2.1 20260810`, `-O3 -std=c++20 -Wall -Wextra -march=znver4 -fno-fast-math -ffp-contract=off`
- **Benchmark Protocol:** `taskset -c 0`, 5 warmup rounds, 25 timed rounds, median `ns/cell`
- **Integrity:** All 17 `.bin` files verified via `sha256sum -c oracle/SHA256SUMS.txt`

| Kernel | Median (`ns/cell`) | Output FNV-1a (64-bit) | Dataset & Invariant Notes |
|---|---:|---|---|
| `wenoz5_reconstruct` | `1.6618` | `ql=25ae6c1169062a3a`<br>`qr=e67dacf67130b1c2` | `N=65536`, `interior=65532`, `tau_zero=31548`, `tau_pos=33984`; smooth sinusoids + step shocks + flat plateaus (incl. exact `0.0` shelf) |
| `mhd_ct_update_2d` | `0.6696` | `bx=a00aa22ab1f4095a`<br>`by=1bf00eb9ac190f32` | `NY=256, NX=256`, `gam0=0.75, gam1=0.25, beta_dt=0.01, dx=0.02, dy=0.025`; `max\|div B0\|=1.998e-14`, `max\|div B1\|=1.943e-14`, `max\|div B_out\|=2.887e-14` |
| `mhd_fast_speed` | `4.5500` | `cf=27520ec368434d15` | `N=65536`, `gamma=5.0/3.0`, `d ∈ [0.1, 10.0)`, `p ∈ [0.05, 20.0)`, `hydro_zero_b=1024`, parallel/transverse/strong-B regimes |

### Oracle Fixtures (`oracle/SHA256SUMS.txt`)
- `wenoz5_reconstruct`: `in_wenoz_q.bin`, `ref_wenoz_ql.bin`, `ref_wenoz_qr.bin`
- `mhd_ct_update_2d`: `in_ct_bx0.bin`, `in_ct_bx1.bin`, `in_ct_by0.bin`, `in_ct_by1.bin`, `in_ct_ez.bin`, `in_ct_params.bin` (`[gam0, gam1, beta_dt, dx, dy]`), `ref_ct_bx.bin`, `ref_ct_by.bin`
- `mhd_fast_speed`: `in_mhd_d.bin`, `in_mhd_p.bin`, `in_mhd_bx.bin`, `in_mhd_by.bin`, `in_mhd_bz.bin`, `ref_mhd_cf.bin`

## 4. Execution Matrix & Stack Budget
- **Native:** x86-64 Linux (AMD Ryzen 9 7900X3D 12-Core Processor, GCC 16.2.1, Clang 23.1.5, Zig 0.17.1)
- **Bazel Setup:** Bazel `8.4.2`, `module(name = "athenak_rattle_opt")`, `@rattle` (`/home/offlineartisan/rattle/rattle`), `@rattle_dsp_proofs` (`/home/offlineartisan/rattle/proofs`), Rust `nightly/2026-08-15`
- **Role of Rattle:** 0-axiom `#![total]` proved x86-64 kernels (`libathenak_rattle.so`, `o3 = True, whole_program = True`) bridged via `athenak_bridge` -> `//athenak_kernels:athenak_kernels`.
- **Stack Budget:** `<= 256 B` static frame per kernel.
