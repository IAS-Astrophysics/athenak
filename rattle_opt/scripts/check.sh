#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
RATTLE_DSP="${RATTLE_DSP:-$HOME/rattle}"
ROUNDS="${ATHENAK_BENCH_ROUNDS:-25}"

cd "$ROOT"
mkdir -p "$ROOT/build"
if [ -f "$ROOT/oracle/gen_oracle.cpp" ] && [ -f "$ROOT/oracle/SHA256SUMS.txt" ]; then
  MISSING_ORACLE=0
  while read -r _ fname; do
    if [ -n "$fname" ] && [ ! -f "$ROOT/oracle/$fname" ]; then
      MISSING_ORACLE=1
      break
    fi
  done < "$ROOT/oracle/SHA256SUMS.txt"
  if [ "$MISSING_ORACLE" -eq 1 ]; then
    echo "Generating missing oracle fixtures from oracle/gen_oracle.cpp..."
    g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off \
        "$ROOT/oracle/gen_oracle.cpp" -lm -o "$ROOT/build/gen_oracle"
    (cd "$ROOT/oracle" && "$ROOT/build/gen_oracle")
  fi
fi

echo "[1/8] Checking frozen oracle SHA-256 digests..."
(cd oracle && sha256sum -c SHA256SUMS.txt)

echo "[2/8] Auditing 0 axioms, 0 unproved, 0 unsafe in athenak_kernels/src/..."
if rg -n '^\s*axiom\b|\bunproved\b|proved\s*=\s*False' athenak_kernels src proofs BUILD.bazel; then
    echo "FAIL: forbidden axiom/unproved/proved=False found" >&2
    exit 1
fi
if grep -rn '\bunsafe\b' athenak_kernels/src/; then
    echo "FAIL: unsafe token found in athenak_kernels/src/" >&2
    exit 1
fi

echo "[3/8] Checking 0 DUPLICATE OF dsp_core..."
DUP_OUT="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$ROOT")"
if echo "$DUP_OUT" | grep -q "DUPLICATE OF dsp_core"; then
    echo "$DUP_OUT" | grep "DUPLICATE OF dsp_core" >&2
    echo "FAIL: duplicate of dsp_core detected" >&2
    exit 1
fi

echo "[4/8] Running Bazel formal proof verification (//athenak_kernels:all)..."
bazel test --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" --nocache_test_results //athenak_kernels:all

echo "[5/8] Building //:athenak_bridge and //:libathenak_rattle.so..."
bazel build --override_module=rattle="$RATTLE_DSP/rattle" --override_module=rattle_dsp_proofs="$RATTLE_DSP/proofs" --disk_cache="$CACHE" //:athenak_bridge //:libathenak_rattle.so
mkdir -p build
cp -f bazel-bin/libathenak_rattle.so build/libathenak_rattle.so

echo "[6/8] Verifying 6 exported C ABI symbols..."
NM_OUT="$(nm -D build/libathenak_rattle.so)"
for sym in \
    athenak_rattle_wenoz5_base \
    athenak_rattle_wenoz5_opt \
    athenak_rattle_mhd_ct_2d_base \
    athenak_rattle_mhd_ct_2d_opt \
    athenak_rattle_mhd_fast_speed_base \
    athenak_rattle_mhd_fast_speed_opt; do
    if ! echo "$NM_OUT" | grep -q " T ${sym}$"; then
        echo "FAIL: missing exported symbol ${sym}" >&2
        exit 1
    fi
done

echo "[7/8] Auditing 0 ud2 and AVX2 ymm instructions in libathenak_rattle.so..."
python3 - <<'PY'
import re, subprocess, sys

out = subprocess.check_output(["objdump", "-d", "build/libathenak_rattle.so"], text=True)
funcs = {}
cur = None
for line in out.splitlines():
    m = re.match(r"^[0-9a-f]+ <([^>]+)>:$", line)
    if m:
        cur = m.group(1)
        funcs[cur] = []
    elif cur is not None:
        funcs[cur].append(line)

ud2_total = 0
for name in sorted(k for k in funcs if "athenak_rattle_" in k or "athenak_kernels" in k or "athenak_bridge" in k):
    ud2 = sum(1 for l in funcs[name] if "\tud2" in l)
    ud2_total += ud2
    if ud2 != 0:
        print(f"FAIL: {name} has {ud2} ud2 instructions", file=sys.stderr)
        sys.exit(1)

for opt_name in [
    "athenak_kernels::wenoz5_opt",
    "athenak_kernels::mhd_ct_2d_opt",
    "athenak_kernels::mhd_fast_speed_opt",
]:
    if opt_name not in funcs:
        print(f"FAIL: missing {opt_name} in disassembly", file=sys.stderr)
        sys.exit(1)
    ymm = sum(1 for l in funcs[opt_name] if "%ymm" in l)
    if ymm == 0:
        print(f"FAIL: {opt_name} has 0 %ymm AVX2 instructions", file=sys.stderr)
        sys.exit(1)
    print(f"  {opt_name}: ud2=0, ymm={ymm}")

print(f"  Binary audit clean: ud2_total={ud2_total}")
PY

echo "[8/8] Compiling and running C++ FFI parity & CPU-0 benchmark harness..."
g++ -O3 -std=c++20 -march=znver4 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror \
    -Iinclude c_harness/test_rattle_ffi.cpp -Lbuild -Wl,-rpath,"$ROOT/build" -lathenak_rattle -lm \
    -o build/test_rattle_ffi
taskset -c 0 ./build/test_rattle_ffi --oracle-dir oracle --rounds "$ROUNDS"

echo "ATHENAK RATTLECAGE ALL GATES PASSED"
