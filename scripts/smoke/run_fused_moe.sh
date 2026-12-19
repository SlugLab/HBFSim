#!/usr/bin/env bash
# Internal launcher for placement_smoke.py. Native populates the Triton cache.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
mode=${1:?missing smoke mode}
shift
worker=(python3 "$root/scripts/smoke/fused_moe.py" --mode "$mode" "$@")
case $mode in
    native) exec "${worker[@]}" ;;
    nominal|zero_injected) ;;
    *) echo "unknown smoke mode: $mode" >&2; exit 64 ;;
esac

cache=${HBFSIM_VLLM_CACHE:?}
if [[ ! -d $cache/triton ]]; then
    echo "Missing native Triton cache at $cache/triton" >&2
    exit 64
fi
build=${HBFSIM_BUILD_DIR:?}
stage=${HBFSIM_TRITON_PTX_STAGE:?}
report="$PWD/k0.report"
mkdir -p "$report"
python3 "$root/adapters/vllm/prepare_triton_ptx.py" \
    --cache-root "$cache/triton" --staging-dir "$stage" \
    --kernel fused_moe_kernel --pass-library "$build/libptxpass_hbf.so" \
    --pass-manifest "$stage/pass-manifests.jsonl" --quiet

export BPFTIME_CUDA_LATE_PTX_DIR="$stage"
export BPFTIME_CUDA_LATE_PTX_PREPATCHED=1
export HBFSIM_BPFTIME_PROBE="${HBFSIM_BPFTIME_PROBE:-$build/vllm_fused_moe_probe.bpf.o}"
export HBFSIM_VLLM_EXTENSION="${HBFSIM_VLLM_EXTENSION:-$build/libhbfsim_vllm_extension.so}"
export HBFSIM_COVERAGE_PATH="$report/coverage.jsonl"
export HBFSIM_PASS_MANIFEST_PATH="$report/pass-manifests.jsonl"
export HBFSIM_PRESTAGED_PASS_MANIFEST_PATH="$stage/pass-manifests.jsonl"
export HBFSIM_INSTRUMENTATION_POLICY=partial
export HBFSIM_HBF_WAIT_MODE="$mode"
cd "$report"
exec "$root/scripts/run_with_bpftime.sh" -- "${worker[@]}"
