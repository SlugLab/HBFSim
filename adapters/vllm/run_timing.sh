#!/usr/bin/env bash
set -euo pipefail

HBFSIM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
HBFSIM_VLLM_CACHE=${HBFSIM_VLLM_CACHE:-/dev/shm/hbfsim-vllm-live-cache}
HBFSIM_TRITON_PTX_STAGE=${HBFSIM_TRITON_PTX_STAGE:-/dev/shm/hbfsim-vllm-ptx-stage}
# Select the FAST implementation before preparing PTX, including per-cell
# profile overrides supplied by run_matrix.py.
profile=
timing_model=
has_ratio=${HBFSIM_COMPREHENSIVE_RATIO+x}
use_tmpfs=0
args=()
while (( $# )); do
    case $1 in
        -h|--help)
            echo "--coverage-tmpfs stages coverage in DRAM until activation checks finish."
            exec python3 "$HBFSIM_ROOT/adapters/vllm/run.py" --help ;;
        --coverage-tmpfs) use_tmpfs=1; shift ;;
        --hbf-timing-model) timing_model=${2:?missing model}; args+=("$1" "$2"); shift 2 ;;
        --hbf-timing-model=*) timing_model=${1#*=}; args+=("$1"); shift ;;
        --comprehensive-ratio|--hybrid-ratio|--comprehensive-ratio=*|--hybrid-ratio=*)
            has_ratio=x; args+=("$1"); shift ;;
        --placement) HBFSIM_PLACEMENT=${2:?missing placement}; shift 2 ;;
        --placement=*) HBFSIM_PLACEMENT=${1#*=}; shift ;;
        # Counting accesses costs the default FAST kernels an instruction or two
        # per load, so the pass leaves it out of runs that do not ask for it.
        --request-accounting) export HBFSIM_FAST_ACCESS_COUNT=1; args+=("$1"); shift ;;
        --profile) profile=${2:?missing profile}; args+=("$1" "$2"); shift 2 ;;
        --profile=*) profile=${1#*=}; args+=("$1"); shift ;;
        *) args+=("$1"); shift ;;
    esac
done
use_helper=0
if [[ -n $has_ratio || ( -n $timing_model && $timing_model != fast ) ]]; then
    use_helper=1
    unset HBFSIM_FAST_PROFILE
    export HBFSIM_FAST_IMPL=helper
fi
if [[ -v HBFSIM_PLACEMENT ]]; then
    selector="$HBFSIM_ROOT/scripts/placement.py"
    HBFSIM_PLACEMENT=$(python3 "$selector" --name --placement "$HBFSIM_PLACEMENT")
    export HBFSIM_PLACEMENT
    if (( use_helper )); then
        [[ $HBFSIM_PLACEMENT == hbf-only ]] || { echo "$HBFSIM_PLACEMENT requires fast timing" >&2; exit 64; }
    else
        HBFSIM_FAST_PROFILE=$(python3 "$selector" --launch --profile "$profile")
        export HBFSIM_FAST_PROFILE
    fi
fi
triton_cache="$HBFSIM_VLLM_CACHE/triton"
pass_library="${HBFSIM_BUILD_DIR:?HBFSIM_BUILD_DIR is required}/libptxpass_hbf.so"
prestaged_manifest="$HBFSIM_TRITON_PTX_STAGE/pass-manifests.jsonl"

if [[ ! -d $triton_cache ]]; then
    echo "run_timing.sh: Triton cache is missing; run the baseline warmup first: $triton_cache" >&2
    exit 64
fi

python3 "$HBFSIM_ROOT/adapters/vllm/prepare_triton_ptx.py" \
    --cache-root "$triton_cache" \
    --staging-dir "$HBFSIM_TRITON_PTX_STAGE" \
    --kernel fused_moe_kernel \
    --pass-library "$pass_library" \
    --pass-manifest "$prestaged_manifest" \
    --quiet

# Compiled-module cache of the bpftime agent (patches/bpftime/0005): a later
# process loads the rewritten modules an earlier one compiled instead of
# compiling them again.  Default <HBFSIM_VLLM_CACHE>/modules; an empty
# HBFSIM_MODULE_CACHE_DIR turns it off.  The agent loads the entries as GPU
# code, so the default directory is used only when it is absolute, owned by
# this user and not writable by group or others.
if [[ -z ${HBFSIM_MODULE_CACHE_DIR+x} ]]; then
    module_cache="$HBFSIM_VLLM_CACHE/modules"
    if [[ $module_cache == /* ]] &&
        mkdir -p -m 700 -- "$module_cache" 2>/dev/null &&
        [[ -O $module_cache ]] &&
        (( (8#$(stat -c %a -- "$module_cache") & 8#022) == 0 )); then
        export HBFSIM_MODULE_CACHE_DIR="$module_cache"
    else
        echo "run_timing.sh: module cache $module_cache not used (relative, not ours or writable by others)" >&2
    fi
elif [[ -z $HBFSIM_MODULE_CACHE_DIR ]]; then
    unset HBFSIM_MODULE_CACHE_DIR
fi

export BPFTIME_CUDA_LATE_PTX_DIR="$HBFSIM_TRITON_PTX_STAGE"
export BPFTIME_CUDA_LATE_PTX_PREPATCHED=1
export HBFSIM_BPFTIME_PROBE="${HBFSIM_BPFTIME_PROBE:-${HBFSIM_BUILD_DIR:?HBFSIM_BUILD_DIR is required}/vllm_fused_moe_probe.bpf.o}"
export HBFSIM_VLLM_EXTENSION="${HBFSIM_VLLM_EXTENSION:-$HBFSIM_BUILD_DIR/libhbfsim_vllm_extension.so}"
export HBFSIM_COVERAGE_PATH="${HBFSIM_COVERAGE_PATH:-$PWD/coverage.jsonl}"
export HBFSIM_PASS_MANIFEST_PATH="${HBFSIM_PASS_MANIFEST_PATH:-$PWD/pass-manifests.jsonl}"
export HBFSIM_PRESTAGED_PASS_MANIFEST_PATH="$prestaged_manifest"

cmd=("$HBFSIM_ROOT/scripts/run_with_bpftime.sh" --
     python3 "$HBFSIM_ROOT/adapters/vllm/run.py" --mode timing "${args[@]}")
if (( ! use_tmpfs )); then
    exec "${cmd[@]}"
fi

# Keep the same audit writer and activation checks. Stage just the coverage
# file in a private tmpfs directory and publish it after the child exits.
if [[ $(stat -f -c %T /dev/shm) != tmpfs ]]; then
    echo "run_timing.sh: --coverage-tmpfs requires tmpfs on /dev/shm" >&2
    exit 64
fi
destination=$HBFSIM_COVERAGE_PATH
mkdir -p -- "$(dirname -- "$destination")"
scratch=$(mktemp -d /dev/shm/hbfsim-coverage.XXXXXXXX)
export HBFSIM_COVERAGE_PATH=$scratch/coverage.jsonl
status=0
"${cmd[@]}" || status=$?
if [[ -f $HBFSIM_COVERAGE_PATH ]]; then
    # Preserve partial evidence on a failed run too. Never replace an old
    # report with a short copy, even when destination storage is exhausted.
    stage=$(mktemp -- "$destination.XXXXXXXX")
    if ! cp -- "$HBFSIM_COVERAGE_PATH" "$stage" ||
       ! sync -d -- "$stage" || ! cmp -s -- "$HBFSIM_COVERAGE_PATH" "$stage" ||
       ! mv -fT -- "$stage" "$destination"; then
        rm -f -- "$stage"
        echo "run_timing.sh: could not publish coverage, retained in $scratch" >&2
        exit 74
    fi
    rm -- "$HBFSIM_COVERAGE_PATH"
elif (( ! status )); then
    echo "run_timing.sh: missing coverage in $scratch" >&2
    status=74
fi
rmdir "$scratch"
exit "$status"
