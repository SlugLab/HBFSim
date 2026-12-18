#!/usr/bin/env bash
# Build a clean checkout of one commit with the documented command sequences.
#
# Usage: scripts/ci/check_clean_build.sh [COMMIT]        (default: HEAD)
#
# The commit is cloned into a fresh scratch directory, so untracked files,
# local edits and existing build directories of this checkout play no part.
# scripts/bootstrap.sh then fetches the two build submodules, as it does for a
# user who has just run "git clone".  Three sequences run in order; the script
# stops at the first command that exits non-zero and prints the tail of that
# command's log.
#
#   quickstart  README "Quick start": CUDA off, MQSim on, directory build
#   cuda        README "Build the GPU components": CUDA on, directory build-gpu
#   futures     the CUDA-on configuration reconfigured with
#               HBFSIM_ENABLE_TIMING_FUTURES=ON (CUDA 13, sm_120), build-fut
#
# Environment:
#   HBFSIM_CUDA_ROOT        CUDA toolkit for the cuda and futures sequences
#                           (default /usr/local/cuda-13.0)
#   HBFSIM_CHECK_DIR        parent of the scratch directory (default TMPDIR or /tmp)
#   HBFSIM_CHECK_JOBS       parallel build jobs (default: nproc)
#   HBFSIM_CHECK_SEQUENCES  space-separated subset of "quickstart cuda futures"
#   HBFSIM_CHECK_KEEP_GOING=1  run every sequence and report each instead of
#                           stopping at the first failure (the exit status is
#                           still non-zero if any sequence failed)
#   HBFSIM_CHECK_KEEP=1     keep the scratch directory after a successful run
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"

commit="$(git -C "${repo_root}" rev-parse --verify "${1:-HEAD}^{commit}")"
cuda_root="${HBFSIM_CUDA_ROOT:-/usr/local/cuda-13.0}"
jobs="${HBFSIM_CHECK_JOBS:-$(nproc)}"
sequences="${HBFSIM_CHECK_SEQUENCES:-quickstart cuda futures}"
keep_going="${HBFSIM_CHECK_KEEP_GOING:-0}"
parent="${HBFSIM_CHECK_DIR:-${TMPDIR:-/tmp}}"

mkdir -p "${parent}"
scratch="$(mktemp -d "${parent}/hbfsim-clean-build.XXXXXX")"
src="${scratch}/HBFSim"
logs="${scratch}/logs"
mkdir -p "${logs}"
failed=()

cleanup() {
    if [[ ${#failed[@]} -eq 0 && "${HBFSIM_CHECK_KEEP:-0}" != 1 ]]; then
        rm -rf -- "${scratch}"
    else
        echo "scratch directory kept: ${scratch}"
    fi
}
trap cleanup EXIT

echo "commit:  ${commit}"
echo "scratch: ${scratch}"
git clone --quiet --no-checkout --shared "${repo_root}" "${src}"
git -C "${src}" checkout --quiet --detach "${commit}"

# run_step NAME LOG COMMAND...: run one documented command inside the clone.
run_step() {
    local name="$1" log="$2"
    shift 2
    echo "  [${name}] $*"
    if ! (cd "${src}" && "$@") >>"${log}" 2>&1; then
        echo "FAILED: ${name}: $*" >&2
        echo "---- error lines in ${log} (first 20, cut at 300 columns) ----" >&2
        grep -E '^FAILED|error|CMake Error' "${log}" | head -n 20 | cut -c1-300 >&2 || true
        echo "---- last 20 lines of ${log} (cut at 300 columns) ----" >&2
        tail -n 20 "${log}" | cut -c1-300 >&2
        return 1
    fi
}

# expect_cache BUILD_DIR LINE: the configuration really is the one described.
expect_cache() {
    if ! grep -qx -- "$2" "${src}/$1/CMakeCache.txt"; then
        echo "FAILED: $1/CMakeCache.txt has no line '$2'" >&2
        return 1
    fi
}

# expect_file PATH: a build product that the sequence must have produced.
expect_file() {
    if [[ ! -f "${src}/$1" ]]; then
        echo "FAILED: $1 was not built" >&2
        return 1
    fi
}

seq_quickstart() {
    local log="${logs}/quickstart.log"
    run_step quickstart "${log}" env HBFSIM_ENABLE_CUDA=OFF HBFSIM_ENABLE_MQSIM=ON \
        ./scripts/bootstrap.sh &&
    run_step quickstart "${log}" cmake --build build -j"${jobs}" &&
    expect_cache build "HBFSIM_ENABLE_CUDA:BOOL=OFF"
}

seq_cuda() {
    local log="${logs}/cuda.log"
    run_step cuda "${log}" env HBFSIM_BUILD_DIR="${src}/build-gpu" HBFSIM_ENABLE_CUDA=ON \
        HBFSIM_CUDA_ROOT="${cuda_root}" ./scripts/bootstrap.sh &&
    run_step cuda "${log}" cmake --build build-gpu -j"${jobs}" &&
    expect_cache build-gpu "HBFSIM_ENABLE_CUDA:BOOL=ON" &&
    expect_file build-gpu/libhbfsim_launch_gate.so
}

seq_futures() {
    local log="${logs}/futures.log"
    run_step futures "${log}" env HBFSIM_BUILD_DIR="${src}/build-fut" HBFSIM_ENABLE_CUDA=ON \
        HBFSIM_CUDA_ROOT="${cuda_root}" ./scripts/bootstrap.sh &&
    run_step futures "${log}" cmake -S . -B build-fut -DHBFSIM_ENABLE_TIMING_FUTURES=ON &&
    run_step futures "${log}" cmake --build build-fut -j"${jobs}" &&
    expect_cache build-fut "HBFSIM_ENABLE_TIMING_FUTURES:BOOL=ON" &&
    expect_file build-fut/libhbfsim_launch_gate.so
}

for sequence in ${sequences}; do
    case "${sequence}" in
        quickstart|cuda|futures) ;;
        *) echo "unknown sequence: ${sequence}" >&2; exit 64 ;;
    esac
    echo "== sequence ${sequence}"
    start=${SECONDS}
    if "seq_${sequence}"; then
        echo "== sequence ${sequence}: OK ($((SECONDS - start)) s)"
    else
        failed+=("${sequence}")
        echo "== sequence ${sequence}: FAILED ($((SECONDS - start)) s)"
        [[ "${keep_going}" == 1 ]] || break
    fi
done

if [[ ${#failed[@]} -ne 0 ]]; then
    echo "clean build check FAILED: ${failed[*]} (logs in ${logs})"
    exit 1
fi
echo "clean build check passed: ${sequences}"
