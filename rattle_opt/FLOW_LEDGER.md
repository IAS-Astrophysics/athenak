# AthenaK Rattlecage Flow Ledger (`rattle_opt/FLOW_LEDGER.md`)

- **Upstream:** `IAS-Astrophysics/athenak` (`d59a54b`, branch `rattle-opt`, `BSD-3-Clause`, permissive across root `LICENSE`, `src/reconstruct/wenoz.hpp`, `src/mhd/mhd_ct.cpp`, `src/eos/eos.hpp`, and `src/athena.hpp`).
- **Host:** AMD Ryzen 9 7900X3D 12-Core Processor (Zen 4, x86-64 Linux), GCC 16.2.1 (`-O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off`), Bazel 8.4.2, Rattle + AnTT.
- **Proved Crate:** `//athenak_kernels:athenak_kernels` (`#![total]`, `proved = True`, **0 axioms**, **0 `unsafe`** in `athenak_kernels/src/`, **0 `DUPLICATE OF dsp_core`** via `dup_scan.py`).
- **Shared `@rattle_dsp_proofs//dsp_core` Reuse:** `dsp_core::{add64, sub64, mul64, div64, load_f64x4, store_f64x4, sqrt64_total}`, `Rattle.dsp_core.specs.Lanes.{lane_f64, clane_f64, zero64}`, `Rattle.dsp_core.specs.Lemmas.SimdLanes64.*`, `Rattle.dsp_core.specs.Lemmas.Canon.*`, and `Rattle.dsp_core.specs.Lemmas.{ErrorFloats, ErrorLinear, Estimate, Near}`.

## Formally Proved Specifications & Theorems (0 Axioms)

### 1. Regime B Exact IEEE-754 Equivalence (`base ≡ opt ≡ spec`, 0 ULP)
- **`wenoz5_base` & `wenoz5_opt`** (`athenak_kernels/src/lib.rt`, `athenak_kernels/proofs/Lib.antt`):
  - Exact IEEE-754 binary64 lane-for-lane equivalence for all interior cells `k ∈ [2, n - 2)` against `wenoz5_spec`, matching `src/reconstruct/wenoz.hpp:28-83` (`beta_coeff = {13/12, 1/4}`, `epsL = 1.0e-42`, branchless `abs`).
  - Formal boundary preservation (`bnd_lo`: `k < 2`, `bnd_hi`: `n - 2 ≤ k` unchanged).
- **`mhd_ct_2d_base` & `mhd_ct_2d_opt`**:
  - Exact IEEE-754 binary64 equivalence on staggered `bx_out` (`k < ny * (nx + 1)`) against `mhd_ct_bx_spec` and `by_out` (`j ≤ ny, i < nx`) against `mhd_ct_by_spec`, matching `src/mhd/mhd_ct.cpp:45-65`.
- **`mhd_fast_speed_base` & `mhd_fast_speed_opt`**:
  - Exact IEEE-754 binary64 equivalence on all cells `k < n` against `mhd_fast_speed_spec`, matching `src/eos/eos.hpp:50-57` (total `dsp_core::sqrt64_total` scalar ≡ `f64x4::sqrt` SIMD).

### 2. Exact `ℚ` Physics & Numerical Analysis Theorems (0 Axioms)
- `wenoz5_beta0_nonneg_q`, `wenoz5_beta1_nonneg_q`, `wenoz5_beta2_nonneg_q`: unconditional nonnegativity of all three WENO-Z smoothness indicators (`0 ≤ β_0, β_1, β_2`).
- `wenoz5_const_pres_q`: on any constant stencil `(q, q, q, q, q)`, `β_0 = β_1 = β_2 = 0`, `τ_5 = 0`, and reconstructed states satisfy `q_L = q_R = q`.
- **`mhd_ct_div_free_q`** (crown jewel): exact algebraic telescoping cancellation of all 4 corner EMFs `(e00, e10, e01, e11)` for any `dx ≠ 0, dy ≠ 0` and any SSP-RK weights `(gam0, gam1, beta_dt)`:
  `divB(bx_out, by_out) ≡ gam0 * divB(bx0, by0) + gam1 * divB(bx1, by1)`.
- **`mhd_ct_div_zero_preserved_q`**: corollary proving `divB(bx0, by0) = 0 ∧ divB(bx1, by1) = 0 ⇒ divB(bx_out, by_out) = 0`.
- `mhd_fast_disc_nonneg_q`: `asq ≥ 0 ∧ ct2 ≥ 0 ⇒ tmp^2 + 4 * asq * ct2 ≥ 0`.
- `mhd_fast_disc_eq_standard_q`: `(b1 + ct2 - asq)^2 + 4 * asq * ct2 ≡ (b1 + ct2 + asq)^2 - 4 * asq * b1` (AthenaK's cancellation-free form equals the textbook MHD dispersion discriminant).
- `mhd_fast_zero_b_q`: zero-B hydrodynamic limit `bx = by = bz = 0 ⇒ ct2 = 0, qsq = asq, tmp = -asq, disc = asq^2`.

### 3. Regime C (`ℝ`) Forward Rounding-Error Bounds (`Near` / `Estimate`, 0 Axioms)
- `wenoz5_poly_near`: WENO-Z quadratic stencil polynomial `(2*qa - 7*qb) + 11*qc` forward error `≤ 49 * ulp binary64 * s` (tight: `48` rejected RED).
- `mhd_ct_update_near`: 2D Constrained Transport edge update `(gam0*b0 + gam1*b1) - c*(e_hi - e_lo)` forward error `≤ 6 * ulp binary64 * (sg*sb + sc*se)`.
- `mhd_fast_qsq_near`: MHD wave-speed sum `((bx^2) + (by^2 + bz^2)) + gamma*p` forward error `≤ ulp binary64 * (11*(sb*sb) + 2*(sg*sp))`.

## Planted-Bug Checks (RED → GREEN)
1. **Kernel sign/weight bugs (`athenak_kernels/src/lib.rt`)**:
   - Flipped `-` to `+` in `mhd_ct_bx_f64x4` → `bazel test --nocache_test_results //athenak_kernels:all` rejected **RED** (exit `1`), reverted cleanly.
   - Mutated WENO-Z5 linear weight `0.1_f64` → `0.2_f64` in `wenoz5_recon_f64x4` → AnTT rejected **RED** (`expected w0_64 vs found fin false ... (negsuc 53)`, exit `1`), reverted cleanly.
2. **Regime C `ℝ` forward error tightening (`athenak_kernels/proofs/Lib.antt`)**:
   - Tightened `wenoz5_poly_near` error budget from `whole 49` → `whole 48` → AnTT rejected **RED** (`NotByTheseFacts`, exit `1`), reverted cleanly to **GREEN**.

## Binary Audit (`build/libathenak_rattle.so`)
- **Exported C ABI symbols (`nm -D`):** all 6 `T` symbols present (`athenak_rattle_wenoz5_{base,opt}`, `athenak_rattle_mhd_ct_2d_{base,opt}`, `athenak_rattle_mhd_fast_speed_{base,opt}`).
- **Disassembly (`objdump -d`):**
  - **0 `ud2`** instructions across all 6 exported symbols and all `athenak_kernels::*` / `athenak_bridge::*` bodies.
  - **0 FMA** instructions (exact IEEE-754 `-ffp-contract=off` parity).
  - **AVX2 `%ymm` vectorization confirmed** in all 3 `*_opt` kernels:
    - `athenak_kernels::wenoz5_opt`: `349` `%ymm` refs, `0` `ud2`
    - `athenak_kernels::mhd_ct_2d_opt`: `78` `%ymm` refs, `0` `ud2`
    - `athenak_kernels::mhd_fast_speed_opt`: `47` `%ymm` refs, `0` `ud2`

## Pinned CPU-0 Multi-Arm Benchmark (`taskset -c 0`, 25 rounds, 5 warmup, quiet single-process median `ns/cell`)

| Kernel | Workload | Shipped GCC 16 (`-O3 -march=znver4`) | Rattle `base` FFI | Rattle `opt` FFI (`libathenak_rattle.so`) | Zokkos AVX-512 (`ecosystem-bench`) | Parity & Physics vs Frozen Oracle |
|---|---|---:|---:|---:|---:|---|
| `wenoz5_reconstruct` | `N = 65536` cells | `1.6618` | `3.4241` | `2.6730` (**1.28×** vs base; AVX2 `f64x4`) | `1.7757` (sliding-window `f64x8`) | **0 bit diffs 3-way** (`ql=0x25ae6c1169062a3a`, `qr=0xe67dacf67130b1c2`) |
| `mhd_ct_update_2d` | `256 × 256` (`NBX=65792, NBY=65792`) | `0.6696` | `0.9052` | `0.9148` (AVX2 `f64x4`) | `0.7561` (2× `f64x8`) | **0 bit diffs 3-way**, `max\|div B_out\| = 2.887e-14` (`bx=0xa00aa22ab1f4095a`) |
| `mhd_fast_speed` | `N = 65536` cells (`1024` zero-B) | `4.5500` | `5.5295` | **`1.3793`** (**3.30×** vs GCC 16, **4.01×** vs base) | **`1.0562`** (**4.31×** vs GCC 16) | **0 bit diffs 3-way** (`cf=0x27520ec368434d15`) |

> Note: On Zen 4, GCC 16 with `-march=znver4` emits 8-wide AVX-512 `vdivpd %zmm` for `wenoz5` and `mhd_ct_2d` (both division-throughput bound), while Rattle's x86-64 AVX2 `f64x4` emits 4-wide `vdivpd %ymm` and Zokkos matches GCC 16's AVX-512 tier. On `mhd_fast_speed`, GCC 16 leaves `std::sqrt` scalar under `-fno-fast-math`, so Rattle's proved total `f64x4::sqrt` achieves **3.30×** (**4.01×** vs base) and Zokkos `f64x8` achieves **4.31×** at 0 ULP.
