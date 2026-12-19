#!/usr/bin/env bash
# Build HBFSim, run its tests and compare short placement runs to native.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
fail() { echo "deploy: $*" >&2; exit 64; }
placement=${HBFSIM_PLACEMENT:-all}
reuse=0
smoke_only=0
model=()
paired=()
while (( $# )); do
    case $1 in
        --help|-h)
            cat <<'HELP'
Usage: scripts/deploy.sh [--placement NAME|all] [--qwen LOCAL_MODEL_DIR]
                         [--qwen-wait-blocks N] [--reuse-bpftime] [--smoke-only]
Default: build patched bpftime and HBFSim (CUDA + MQSim), run CTest,
then compare fused_moe with native for all five placements.
--qwen also checks one 2+2 request against native and zero-injected controls.
--qwen-wait-blocks N adds balanced comparisons with DRAM logging for one local placement.
--reuse-bpftime uses an existing build subject to the usual provenance check.
--smoke-only skips builds and CTest. See docs/perf/deploy.md for prerequisites.
HELP
            python3 "$root/scripts/placement.py" --list
            exit 0 ;;
        --placement) placement=${2:?--placement needs a name or all}; shift 2 ;;
        --placement=*) placement=${1#*=}; shift ;;
        --qwen)
            [[ -r ${2:-}/config.json ]] || fail "--qwen requires a local model with config.json"
            model=(--qwen "$(realpath "$2")"); shift 2 ;;
        --qwen-wait-blocks)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || fail "expected a positive block count"
            paired=(--qwen-wait-blocks "$2"); shift 2 ;;
        --reuse-bpftime) reuse=1; shift ;;
        --smoke-only) smoke_only=1; shift ;;
        *) fail "unknown option $1" ;;
    esac
done
if [[ $placement != all ]]; then
    placement=$(python3 "$root/scripts/placement.py" --name --placement "$placement")
fi
if (( ${#paired[@]} )) && [[ ${#model[@]} == 0 || $placement == all || $placement == hbf-pool ]]; then
    fail "--qwen-wait-blocks requires --qwen and a single local placement"
fi
unset HBFSIM_PLACEMENT HBFSIM_SHARED_POOL HBFSIM_ARCH_CONFIG
export HBFSIM_CUDA_ROOT=${HBFSIM_CUDA_ROOT:-/usr/local/cuda-13.0}
export PATH="$HBFSIM_CUDA_ROOT/bin:$PATH"
[[ -x "$HBFSIM_CUDA_ROOT/bin/nvcc" ]] || fail "missing $HBFSIM_CUDA_ROOT/bin/nvcc"
export HBFSIM_BUILD_DIR=${HBFSIM_BUILD_DIR:-"$root/build-deploy"}
export HBFSIM_BPFTIME_BUILD_DIR=${HBFSIM_BPFTIME_BUILD_DIR:-"$root/build-bpftime-hbfsim"}
export HBFSIM_BUILD_JOBS=${HBFSIM_BUILD_JOBS:-6}
export HBFSIM_GPU_LOCK=${HBFSIM_GPU_LOCK:-"$HBFSIM_BUILD_DIR/gpu.lock"}
for path in "$HBFSIM_BUILD_DIR" "$HBFSIM_BPFTIME_BUILD_DIR" "$HBFSIM_GPU_LOCK" "$HBFSIM_CUDA_ROOT"; do
    [[ $path == /* && $path != / ]] || fail "expected an absolute path, got $path"
done
[[ $HBFSIM_BUILD_JOBS =~ ^[1-9][0-9]*$ ]] || fail "invalid HBFSIM_BUILD_JOBS"
for tool in git ninja cmake ctest python3 flock timeout nvidia-smi "${CXX:-c++}" "${CC:-cc}" clang; do
    command -v "$tool" >/dev/null || fail "missing prerequisite $tool"
done
mkdir -p "$HBFSIM_BUILD_DIR"
nvcc --version
"${CXX:-c++}" --version
flock "$HBFSIM_GPU_LOCK" nvidia-smi --query-gpu=name,driver_version --format=csv
python3 - <<'PY'
from importlib.util import find_spec
missing = [name for name in ("torch", "triton", "vllm") if find_spec(name) is None]
if missing:
    raise SystemExit("Missing Python packages for fused_moe: " + ", ".join(missing))
PY

if (( ! smoke_only )); then
    git -C "$root" submodule update --init --recursive -- third_party/bpftime third_party/mqsim
    if (( ! reuse )); then
        "$root/scripts/build_patched_bpftime.sh" "$HBFSIM_BPFTIME_BUILD_DIR"
    fi
    cmake -S "$root" -B "$HBFSIM_BUILD_DIR" -G Ninja \
        -DHBFSIM_ENABLE_CUDA=ON -DHBFSIM_ENABLE_MQSIM=ON \
        -DCMAKE_CUDA_COMPILER="$HBFSIM_CUDA_ROOT/bin/nvcc" \
        -DCUDAToolkit_ROOT="$HBFSIM_CUDA_ROOT" \
        -DCMAKE_CUDA_ARCHITECTURES="${HBFSIM_CUDA_ARCHITECTURES:-120}" \
        -DHBFSIM_GPU_LOCK="$HBFSIM_GPU_LOCK"
    cmake --build "$HBFSIM_BUILD_DIR" -j "$HBFSIM_BUILD_JOBS"
    # GPU CTests acquire HBFSIM_GPU_LOCK themselves.
    ctest --test-dir "$HBFSIM_BUILD_DIR" --output-on-failure --no-tests=error
fi
exec python3 "$root/scripts/placement_smoke.py" --placement "$placement" "${model[@]}" "${paired[@]}"
