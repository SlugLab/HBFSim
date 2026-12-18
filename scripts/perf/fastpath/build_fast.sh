#!/usr/bin/env bash
# Configure and build the FAST-path tree (CUDA on; MQSim, timing futures,
# thermal, SASS lifter and UCIe off), optionally followed by the CPU tests of
# the fast tier.
#
#   scripts/perf/fastpath/build_fast.sh [--ctest] <build-dir> [extra cmake args...]
#
# Environment: CUDA_HOME (default /usr/local/cuda-13.0), CUDA_ARCH (default
# 120), JOBS (default 24), CTEST_JOBS (default 8).  Extra arguments go to cmake
# unchanged, e.g. -DCMAKE_BUILD_TYPE=Release.  The tests run with the GPU
# hidden (CUDA_VISIBLE_DEVICES=""): GPU checks are separate commands.
set -euo pipefail

run_ctest=0
if [[ ${1:-} == --ctest ]]; then
    run_ctest=1
    shift
fi
if [[ $# -lt 1 ]]; then
    echo "usage: $0 [--ctest] <build-dir> [extra cmake args...]" >&2
    exit 64
fi
build_dir=$1
shift

source_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cuda_home=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH="$cuda_home/bin:$PATH"
export CUDAToolkit_ROOT=$cuda_home

cmake -S "$source_dir" -B "$build_dir" -G Ninja \
    -DHBFSIM_ENABLE_CUDA=ON \
    -DHBFSIM_ENABLE_MQSIM=OFF \
    -DHBFSIM_ENABLE_TIMING_FUTURES=OFF \
    -DHBFSIM_ENABLE_THERMAL=OFF \
    -DHBFSIM_ENABLE_SASS_LIFTER=OFF \
    -DHBFSIM_ENABLE_UCIE=OFF \
    "-DCMAKE_CUDA_COMPILER=$cuda_home/bin/nvcc" \
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH:-120}" \
    "$@"
ninja -C "$build_dir" -j "${JOBS:-24}"

if [[ $run_ctest -eq 1 ]]; then
    CUDA_VISIBLE_DEVICES="" ctest --test-dir "$build_dir" -j "${CTEST_JOBS:-8}" \
        --timeout 180 -L tier-fast --output-on-failure
fi
