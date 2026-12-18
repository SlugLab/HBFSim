#!/usr/bin/env bash
# EQ1 fidelity microbenchmark driver (latency exposure of one load).  Sweeps
#   L (HBF read latency)     in {2,10,20,50} us  -> configs/profiles/arch/eq1/eq1-L<L>us.json
#   t_ind (independent work) in {0,5,10,20,40,80} us
#   R (loads per thread)     in {1,4}
#   W (grid)                 single_warp (1 block x 1 warp), full_grid (1 block per SM x 4 warps)
# arms: native, oracle_issue, oracle_deferred, hbf_sync, hbf_future (benchmarks/cuda/eq1_stall.cu).
#
# usage: run_eq1_micro.sh [--dry-run] OUT_DIR
# env:   HBFSIM_BUILD_DIR (libptxpass_hbf.so, libhbfsim_core.{a,so}), NVCC (default nvcc),
#        EQ1_ARCH (default 120), EQ1_SAMPLES (default 10), EQ1_JSON_INCLUDE (dir with json.hpp)
#        EQ1_LATENCIES / EQ1_TIND / EQ1_LOADS / EQ1_GRIDS narrow the sweep (space separated)
# then:  python3 scripts/eval/arch/collect.py --eq1 OUT_DIR/raw --run <name>
set -euo pipefail

DRY=0
if [[ ${1:-} == --dry-run ]]; then DRY=1; shift; fi
OUT=${1:?usage: run_eq1_micro.sh [--dry-run] OUT_DIR}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
SRC="$ROOT/benchmarks/cuda/eq1_stall.cu"
PROFILES="$ROOT/configs/profiles/arch/eq1"
NVCC=${NVCC:-nvcc}
ARCH=${EQ1_ARCH:-120}
SAMPLES=${EQ1_SAMPLES:-10}
LATENCIES=${EQ1_LATENCIES:-"2 10 20 50"}
TIND=${EQ1_TIND:-"0 5 10 20 40 80"}
LOADS=${EQ1_LOADS:-"1 4"}
GRIDS=${EQ1_GRIDS:-"single_warp full_grid"}
CAL_STEPS=4096
ASSUMED_NS_PER_STEP=2.0   # dry run only: the real run calibrates on the GPU

run() {
    if (( DRY )); then printf '%s\n' "$*"; else echo "+ $*" >&2; "$@"; fi
}

if (( ! DRY )); then
    : "${HBFSIM_BUILD_DIR:?HBFSIM_BUILD_DIR is required}"
    command -v "$NVCC" >/dev/null || { echo "nvcc not found" >&2; exit 2; }
    mkdir -p "$OUT"/{bin,ptx,raw,reports}
fi
BIN="$OUT/bin/eq1_stall"
PLUGIN="${HBFSIM_BUILD_DIR:-<HBFSIM_BUILD_DIR>}/libptxpass_hbf.so"
JSON_INCLUDE=${EQ1_JSON_INCLUDE:-$ROOT/third_party/bpftime/third_party}

core_lib() {
    local lib
    lib=$(find "$HBFSIM_BUILD_DIR" -maxdepth 3 \( -name 'libhbfsim_core.a' -o -name 'libhbfsim_core.so' \) | head -n1)
    [[ -n $lib ]] || { echo "libhbfsim_core not found under $HBFSIM_BUILD_DIR" >&2; exit 2; }
    printf '%s' "$lib"
}

build_host() {
    local core=$1
    if [[ $core == *.a ]]; then
        run "$NVCC" -std=c++20 -O2 -DEQ1_HOST_ONLY=1 -I "$ROOT/include" -I "$JSON_INCLUDE" "$SRC" \
            -Xlinker --whole-archive "$core" -Xlinker --no-whole-archive -Xlinker --export-dynamic \
            -lcuda -ldl -lpthread -o "$BIN"
    else
        run "$NVCC" -std=c++20 -O2 -DEQ1_HOST_ONLY=1 -I "$ROOT/include" -I "$JSON_INCLUDE" "$SRC" \
            "$core" -Xlinker -rpath -Xlinker "$(dirname "$core")" -Xlinker --export-dynamic \
            -lcuda -ldl -lpthread -o "$BIN"
    fi
}

build_ptx() {  # steps loads
    local steps=$1 loads=$2 ptx="$OUT/ptx/eq1-s$1-r$2.ptx"
    run "$NVCC" --ptx -std=c++20 -O3 "--gpu-architecture=compute_$ARCH" -DEQ1_KERNEL_ONLY=1 \
        -DEQ1_WORK_STEPS="$steps" -DEQ1_LOADS="$loads" "$SRC" -o "$ptx"
    if (( ! DRY )); then
        # the futures transform needs a branch-free eq1_target body
        if awk '/\.entry eq1_target/,/^}/' "$ptx" | grep -Eq '(^|[[:space:]])bra(\.uni)?[[:space:]]'; then
            echo "eq1_target in $ptx contains a branch; the MAD chain was not fully unrolled" >&2
            exit 3
        fi
    fi
}

geometry() {  # grid -> "warps blocks"; blocks 0 = one block per SM
    if [[ $1 == single_warp ]]; then echo "1 1"; else echo "4 0"; fi
}

measure() {  # arm grid ptx steps loads t_ind latency
    local arm=$1 grid=$2 ptx=$3 steps=$4 loads=$5 tind=$6 lat=$7 warps blocks
    read -r warps blocks <<<"$(geometry "$grid")"
    local tag="$grid/eq1-$arm-L$lat-t$tind-r$loads"
    local args=(--arm "$arm" --ptx "$ptx" --grid "$grid" --t-ind-us "$tind" --work-steps "$steps"
                --loads "$loads" --warps "$warps" --blocks "$blocks" --samples "$SAMPLES"
                --output "$OUT/raw/$tag.json")
    [[ $arm == native ]] || args+=(--latency-us "$lat")
    if [[ $arm == hbf_* ]]; then
        args+=(--profile "$PROFILES/eq1-L${lat}us.json" --plugin "$PLUGIN" --report-dir "$OUT/reports/$tag")
        if (( ! DRY )); then
            mkdir -p "$OUT/reports/$tag"
            export HBFSIM_PASS_MANIFEST_PATH="$OUT/reports/$tag/pass-manifest.json"
        fi
    fi
    (( DRY )) || mkdir -p "$OUT/raw/$grid"
    run "$BIN" "${args[@]}"
}

# 1. host binary
if (( DRY )); then build_host "<HBFSIM_BUILD_DIR>/libhbfsim_core.a"; else build_host "$(core_lib)"; fi

# 2. calibrate ns per MAD step with the native arm
build_ptx "$CAL_STEPS" 1
run "$BIN" --arm native --ptx "$OUT/ptx/eq1-s$CAL_STEPS-r1.ptx" --grid single_warp --t-ind-us 0 \
    --work-steps "$CAL_STEPS" --loads 1 --warps 1 --blocks 1 --samples "$SAMPLES" \
    --output "$OUT/calibration.json"
if (( DRY )); then
    NS_PER_STEP=$ASSUMED_NS_PER_STEP
    echo "# ASSUMED ns/step = $NS_PER_STEP (dry run; the real run reads calibration.json)"
else
    NS_PER_STEP=$(python3 - "$OUT/calibration.json" "$CAL_STEPS" <<'PY'
import json, statistics, sys
doc = json.load(open(sys.argv[1]))
work = statistics.median(s["work_ns_median"] for s in doc["samples"])
print(f"{work / int(sys.argv[2]):.6f}")
PY
)
    echo "calibrated ns/step = $NS_PER_STEP" >&2
    printf '{"ns_per_step": %s, "steps": %s}\n' "$NS_PER_STEP" "$CAL_STEPS" > "$OUT/calibration-summary.json"
fi

# 3. sweep (one PTX image per t_ind x R; all arms load the same image)
for loads in $LOADS; do
    for tind in $TIND; do
        steps=$(python3 -c "print(int(round($tind * 1000 / $NS_PER_STEP)))")
        build_ptx "$steps" "$loads"
        ptx="$OUT/ptx/eq1-s$steps-r$loads.ptx"
        for grid in $GRIDS; do
            measure native "$grid" "$ptx" "$steps" "$loads" "$tind" 0
            for lat in $LATENCIES; do
                for arm in oracle_issue oracle_deferred hbf_sync hbf_future; do
                    measure "$arm" "$grid" "$ptx" "$steps" "$loads" "$tind" "$lat"
                done
            done
        done
    done
done
(( DRY )) || echo "EQ1 raw results in $OUT/raw; next: python3 $ROOT/scripts/eval/arch/collect.py --eq1 $OUT/raw --run <name>" >&2
