#!/usr/bin/env bash
set -euo pipefail

HBFSIM_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BPFTIME_SOURCE="$HBFSIM_ROOT/third_party/bpftime"
# Every patches/bpftime/*.patch file (not subdirectories) is applied in C-locale
# name order; patches/bpftime/archive/ holds superseded patches that are not applied.
BPFTIME_PATCH_DIR="$HBFSIM_ROOT/patches/bpftime"
BPFTIME_COMMIT=ec26daecc8e787fb80fd95dd596a576404a5e36e

# Prints the series as "name ..." on the first line and its digest on the second.
# The digest is the SHA-256 of the sha256sum listing of the series in name order;
# scripts/run_with_bpftime.sh recomputes it the same way.
patch_series() {
    local dir=$1 names=()
    local file
    while IFS= read -r file; do
        names+=("$file")
    done < <(cd "$dir" && LC_ALL=C find . -maxdepth 1 -type f -name '*.patch' \
        -printf '%f\n' | LC_ALL=C sort)
    if [[ ${#names[@]} -eq 0 ]]; then
        echo "build_patched_bpftime: no patches in $dir" >&2
        return 1
    fi
    echo "${names[*]}"
    (cd "$dir" && sha256sum -- "${names[@]}") | sha256sum | awk '{print $1}'
}

actual_commit=$(git -C "$BPFTIME_SOURCE" rev-parse HEAD)
if [[ $actual_commit != "$BPFTIME_COMMIT" ]]; then
    echo "build_patched_bpftime: expected $BPFTIME_COMMIT, found $actual_commit" >&2
    exit 65
fi
if ! source_status=$(git -C "$BPFTIME_SOURCE" status --porcelain=v1 \
    --untracked-files=all --ignore-submodules=none); then
    echo "build_patched_bpftime: unable to inspect pinned bpftime source worktree" >&2
    exit 65
fi
if [[ -n $source_status ]]; then
    echo "build_patched_bpftime: pinned bpftime source worktree is dirty" >&2
    exit 65
fi
if [[ ${1:-} == --check ]]; then
    if [[ $# -ne 1 ]]; then
        echo "usage: $0 --check" >&2
        exit 64
    fi
    check_root=$(mktemp -d "${TMPDIR:-/tmp}/hbfsim-bpftime-check.XXXXXX")
    trap 'rm -rf -- "$check_root"' EXIT
    cmake -DBPFTIME_SOURCE="$BPFTIME_SOURCE" -DPATCH_DIR="$BPFTIME_PATCH_DIR" \
        -DOUTPUT_SOURCE="$check_root/bpftime-hbfsim-src" \
        -P "$HBFSIM_ROOT/cmake/PreparePatchedBpftime.cmake"
    echo "bpftime patch series applies to pinned source in name order"
    exit 0
fi

build_dir=${1:-$HBFSIM_ROOT/build-bpftime-hbfsim}
if [[ $# -gt 0 ]]; then
    shift
fi
if [[ $build_dir != /* || $build_dir == / ]]; then
    echo "build_patched_bpftime: build directory must be a specific absolute path" >&2
    exit 64
fi
case $build_dir in
    "$HBFSIM_ROOT"|"$BPFTIME_SOURCE")
        echo "build_patched_bpftime: refusing unsafe build directory: $build_dir" >&2
        exit 64
        ;;
esac

# The series recorded in the stamp is the one read before preparation; it is
# read again before stamping so that a patch directory changed during the build
# is not recorded as built.
mapfile -t series < <(patch_series "$BPFTIME_PATCH_DIR")
if [[ ${#series[@]} -ne 2 ]]; then
    exit 65
fi
source_copy="$build_dir/_deps/bpftime-hbfsim-src"
cmake \
    -DBPFTIME_SOURCE="$BPFTIME_SOURCE" \
    -DPATCH_DIR="$BPFTIME_PATCH_DIR" \
    -DOUTPUT_SOURCE="$source_copy" \
    -P "$HBFSIM_ROOT/cmake/PreparePatchedBpftime.cmake"

cuda_root=${HBFSIM_CUDA_ROOT:-/usr/local/cuda-13.0}
# The pinned bpftime LLVM JIT does not compile against LLVM 22 (llvm::Triple
# API change); LLVM 20 is the tested version.  HBFSIM_BPFTIME_LLVM_DIR selects
# the LLVM CMake package directory; otherwise LLVM 20 is used when installed
# and CMake's own search applies when it is not.
llvm_dir=${HBFSIM_BPFTIME_LLVM_DIR:-}
if [[ -z $llvm_dir && -d /usr/lib/llvm-20/lib/cmake/llvm ]]; then
    llvm_dir=/usr/lib/llvm-20/lib/cmake/llvm
fi
llvm_args=()
if [[ -n $llvm_dir ]]; then
    llvm_args=("-DLLVM_DIR=$llvm_dir")
fi
# bpftime's CMakeLists defaults to Debug (-g -D_DEBUG, no optimisation); the
# agent runs on every kernel launch and rewrites PTX, so build it optimised.
# A -DCMAKE_BUILD_TYPE=... argument to this script comes later and wins.
cmake -S "$source_copy" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DBPFTIME_ENABLE_CUDA_ATTACH=ON \
    -DBPFTIME_ENABLE_UNIT_TESTING=ON \
    -DBPFTIME_CUDA_ROOT="$cuda_root" \
    "${llvm_args[@]}" \
    "$@"
# Build only the two libraries HBFSim loads.  The default "all" target also
# builds bpftool and the llvm-jit CLI, whose vendored libbpf copies compile
# with -Werror and fail on glibc 2.43 (strchr on a const char * now returns
# const char *); neither is needed by the agent or the syscall server.
cmake --build "$build_dir" --target bpftime-agent bpftime-syscall-server \
    -j "${HBFSIM_BUILD_JOBS:-2}"

for artifact in \
    "$build_dir/runtime/agent/libbpftime-agent.so" \
    "$build_dir/runtime/syscall-server/libbpftime-syscall-server.so"; do
    if [[ ! -r $artifact ]]; then
        echo "build_patched_bpftime: expected artifact is missing: $artifact" >&2
        exit 66
    fi
done

mapfile -t series_after < <(patch_series "$BPFTIME_PATCH_DIR")
if [[ ${series_after[*]} != "${series[*]}" ]]; then
    echo "build_patched_bpftime: patch series changed during the build" >&2
    exit 65
fi
stamp="$build_dir/hbfsim-bpftime.provenance"
temporary_stamp=$(mktemp "$build_dir/.hbfsim-bpftime.provenance.XXXXXX")
cleanup() {
    rm -f -- "$temporary_stamp"
}
trap cleanup EXIT
printf 'bpftime_commit=%s\npatch_series=%s\npatch_series_sha256=%s\nbridge_version=3\n' \
    "$BPFTIME_COMMIT" "${series[0]}" "${series[1]}" > "$temporary_stamp"
mv -f -- "$temporary_stamp" "$stamp"
trap - EXIT
echo "build_patched_bpftime: wrote $stamp"
