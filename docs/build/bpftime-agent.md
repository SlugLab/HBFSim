# Building the patched bpftime agent

`scripts/build_patched_bpftime.sh <absolute build dir> [extra CMake args]` copies the
pinned bpftime submodule (`third_party/bpftime`, commit `ec26dae`) into
`<build dir>/_deps/bpftime-hbfsim-src`, applies the patch series from
`patches/bpftime/`, configures it, builds the two libraries HBFSim loads, and writes
`<build dir>/hbfsim-bpftime.provenance`, which `scripts/run_with_bpftime.sh` checks.

Prerequisite: the submodule and its nested submodules must be checked out
(`git submodule update --init --recursive third_party/bpftime`). Without the nested
ones, configure stops with "No download info given for 'libbpf'".

Example (16 parallel jobs, default CUDA 13.0):

    HBFSIM_BUILD_JOBS=16 scripts/build_patched_bpftime.sh /absolute/path/bpftime-build

Outputs:

- `<build dir>/runtime/agent/libbpftime-agent.so`
- `<build dir>/runtime/syscall-server/libbpftime-syscall-server.so`
- `<build dir>/hbfsim-bpftime.provenance`

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `HBFSIM_CUDA_ROOT` | `/usr/local/cuda-13.0` | CUDA toolkit used by bpftime's CUDA attach (`BPFTIME_CUDA_ROOT`); `run_with_bpftime.sh` uses the same default |
| `HBFSIM_BPFTIME_LLVM_DIR` | `/usr/lib/llvm-20/lib/cmake/llvm` if present, else CMake's search | LLVM CMake package for the bpftime LLVM JIT |
| `HBFSIM_BUILD_JOBS` | `2` | parallel build jobs |

Network: configure downloads the Frida 16.1.2 core and gum devkits from
`github.com/frida/frida/releases` (verified by hash in bpftime's CMake).

## The patch series

Every `patches/bpftime/*.patch` file (not subdirectories) is applied in C-locale name
order; a patch that does not apply stops the build. Current series:

| Patch | Content |
|---|---|
| `0002-supported-weights-from-ec26.patch` | exact module-load provenance, exact PTX-variant binding and gate publication, native binding from a manifest (`HBFSIM_NATIVE_BINDING_MANIFEST_PATH`), strict launch policy (`HBFSIM_INSTRUMENTATION_POLICY=strict`), PTX optimisation-level policy, CUDA runtime 12 and 13 symbol versions |
| `0003-supported-weights-ptx-compatibility.patch` | PTX target and version compatibility and full compiler diagnostics |
| `0004-native-binding-caches.patch` | caches for native binding, see below |
| `0005-compiled-module-disk-cache.patch` | optional on-disk cache of compiled modules, see below |
| `0006-sass-discovery-and-recovered-binding.patch` | SASS discovery and binding for recovered kernels |
| `0007-host-symbol-lookup-cache.patch` | caches host stub symbol lookups while the same object stays loaded |
| `0008-retry-short-pass-output.patch` | retries a PTX transform when its serialized response needs a larger buffer |
| `0009-cuda-library-kernel-binding.patch` | binds recovered kernels launched through CUDA Library handles, and drops the binding when the library is unloaded |
| `0010-launch-route-cache.patch` | remembers per thread which kernels run unchanged and which are redirected, enters the launch hooks by a plain jump, and waits on one event per context at detach; see [host cost per launch](../perf/launch-overhead.md) |
| `0011-sass-launch-records-and-domains.patch` | records launches of kernels without PTX (`HBFSIM_SASS_RECORD_LAUNCHES`), lets a launch differ from the admitted one in parameter bytes nobody reads, runs the original outside the domain under the partial policy, and leaves launches of recovered kernels to the agent; see [SASS recovery](../reference/sass-recovery.md) |

When the serialized result exceeds the initial 1 MiB, the pass returns
`-ENOSPC`. The agent doubles the response buffer up to 64 MiB. A failed
attempt publishes no manifest. Rebuild both the agent and the HBFSim
pass after updating this series. The vLLM adapters also accept the older
short-buffer status of 66.

To add a change, add the next numbered patch made against the result of the previous
ones. `patches/bpftime/archive/` holds superseded patches that are not applied (the
former `0001-exact-module-load-provenance.patch` +
`0002-ptx-target-compatibility-and-diagnostics.patch` chain, whose function the first
two patches above contain; that chain does not compile with CUDA 13.0).

The provenance file has four lines: `bpftime_commit=`, `patch_series=` (the patch file
names in order), `patch_series_sha256=` (SHA-256 of the `sha256sum` listing of those
files, in order) and `bridge_version=3`. `run_with_bpftime.sh` recomputes the series
from the checkout and refuses an agent built from a different series; rebuild after
adding or changing a patch.

`scripts/reproduce_bpftime_agent.py` is separate: it rebuilds the frozen
supported-weights agent from the two hash-pinned patches `0002-supported-weights` and
`0003` only.

### Native-binding caches (0004)

With `HBFSIM_NATIVE_BINDING_MANIFEST_PATH` set, the agent re-validates a natively
registered kernel on every launch: it reads and hashes the shared library that
registered the kernel, the staged PTX and the raw PTX. The three switches below, each
off unless set to `1`, avoid that work on repeated launches. They are the switches of
the v0.1.2 agent (`reproduction/olmoe-full147-v0.1.2/source/agent`), whose cache code
0004 carries unchanged.

| Switch | Effect |
|---|---|
| `HBFSIM_NATIVE_BINDING_DSO_DIGEST_CACHE_V1=1` | caches the shared library digest by path and file identity (device, inode, mode, size, mtime, ctime of the file and its directory); a changed file is read and hashed again |
| `HBFSIM_NATIVE_BINDING_PTX_INPUT_AUTH_CACHE_V1=1` | caches the authenticated staged and raw PTX inputs (at most 64 entries, 2 GiB); the raw PTX digest is handed to the binding step instead of being recomputed |
| `HBFSIM_NATIVE_BINDING_CHUNKED_READ_V1=1` | reads native-binding inputs in 64 KiB chunks instead of a character iterator |

### On-disk cache of compiled modules (0005)

The agent compiles each rewritten PTX module in its own process with the nvPTXCompiler
library (`fatbin_record::compile_ptxs`, the CUDA driver JIT is not used) and keeps the
result only in an in-process map, so every new process compiles every module again.
With `HBFSIM_MODULE_CACHE_DIR=<absolute directory>` (off when unset; a relative path
stops the run) each compiled module is also written to that directory as
`<digest>.cubin`, where the digest covers the prepared PTX (the rewritten module
including the helper code), the compiler options (`--gpu-name`, `-O` level,
`--maxrregcount`) and the nvPTXCompiler version; a later process loads the entry
instead of compiling. Entries are written to a temporary file and renamed, so a reader
never sees a partial entry; an entry that is not an ELF file is ignored and replaced.
Nothing removes old entries; delete the directory to clear it. Only use a directory
that untrusted users cannot write: a planted entry would be loaded as GPU code.
`adapters/vllm/run_timing.sh` sets it to `<HBFSIM_VLLM_CACHE>/modules` when it is unset (only
if that directory is absolute, owned by the user and not writable by group or others);
an empty `HBFSIM_MODULE_CACHE_DIR` turns the cache off for that script.

## Why the script builds only two targets and selects LLVM 20

- The default `all` target of bpftime also builds `bpftool` and the llvm-jit CLI
  (`libbpf_project`, which clones libbpf from GitHub). Both compile their own copy of
  libbpf with libbpf's default `CFLAGS` (`-Werror`). With glibc 2.43, `strchr` on a
  `const char *` returns `const char *` whenever `_GNU_SOURCE` is defined, so
  `libbpf.c` stops with `-Werror=discarded-qualifiers` under any GCC version. Neither
  program is part of the agent or the syscall server, so the script builds only
  `bpftime-agent` and `bpftime-syscall-server` and leaves the vendored code and warning
  flags unchanged.
- The pinned bpftime LLVM JIT does not compile against LLVM 22 (`llvm_jit_context.cpp`:
  "cannot convert 'std::string' to 'llvm::Triple'"). With LLVM 20 it builds.
- Tested on Ubuntu with GCC 15.2 (default `cc`/`c++`), glibc 2.43, Boost 1.90, LLVM 20
  and CUDA 13.0. Boost 1.90 ships `boost/process/v1.hpp`, so no compatibility include
  directory is needed.

## Testing

- `tests/integration/test_build_patched_bpftime.py` (ctest `build_patched_bpftime`):
  the series applies to the pinned commit; an invalid patch, an empty series and a
  series whose first patch is renamed to sort last are refused; a dirty submodule is
  refused; with a stand-in `cmake`, build mode applies two probe patches after the
  series in name order, ignores `archive/`, writes the series and its digest into the
  provenance file, forwards `HBFSIM_BPFTIME_LLVM_DIR` and requests only the two
  targets. It does not run the real compile; run the script for that.
- `tests/integration/test_run_with_bpftime.py` (ctest `run_with_bpftime`): the wrapper
  rejects a stamp for another commit, digest, series or bridge version and the old
  two-patch stamp format.
- `tests/integration/test_bpftime_native_binding_caches.py` (ctest
  `bpftime_native_binding_caches`, registered in `cmake/packages/agent.cmake`):
  compiles the patched auto-bind code against synthetic registration tables (CPU only)
  and checks that, with the switches on, the second launch of a kernel reads 0 bytes of
  its 4 MiB shared library and hashes it 0 times, that a changed library is read again,
  and that with the switches off every launch reads and hashes it.
- `tests/integration/test_bpftime_module_cache.py` (ctest `bpftime_module_cache`,
  registered in `cmake/packages/agent.cmake`): compiles the patched `compile_ptxs` against
  a fake compiler (CPU only); with `HBFSIM_MODULE_CACHE_DIR` unset every new record
  (standing for a new process) compiles; with it set a second record loads the module
  without compiling, a different `--maxrregcount` adds an entry, a damaged entry is
  replaced, and a relative directory is refused.
