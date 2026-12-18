# Flash edition: GPU-local timing without MQSim

In this tree `HBFSIM_ENABLE_MQSIM` stays `ON` by default. Flash mode is
selected at configure time with `-DHBFSIM_ENABLE_MQSIM=OFF`; the dependency
check in `cmake/Dependencies.cmake` then no longer requires the pinned MQSim
submodule. The pinned bpftime dependency remains required because the CPU
profile parser uses its JSON header. The Flash profile
`configs/profiles/hbf-flash-application16k-2tib.json` (`time_scale` 1) is
included here.

The MQSim-OFF host daemon was actually built and passed the existing protocol
test and a frozen-helper layout check. A real BF16 norm composition check and
the full147 A4 model run then completed. See
the run record (kept outside this repository): initialization
223.700974921 s, generation65.414735806 s and head10.218015777 s. Head includes
logits processing. These are end-to-end observations for the recorded workload,
not hardware latency-accuracy or causal speedup claims. The report separately
records the complete-original local transfer status.

## Timing semantics and frozen runtime

`configs/profiles/hbf-flash-application16k-2tib.json` changes only `time_scale`
from100 to1 relative to the accepted reproduction profile. Read10us,
program100us, bandwidth512GB/s, page16KiB and all remaining profile fields are
retained. The actual run selected existing FAST mode1, nominal wait, zeroOFF and
phase0. FAST retains the existing bandwidth-tail arbitration and bounded wait:
`target = max(arrival + latency, previous_tail + transfer)`. It does not enter
the HYBRID sampling or warmup branch. Retained sampling fields do not imply
active sampling in FAST.

This models GPU-local latency and bandwidth constraints; it does not claim
MQSim NAND/FTL/TSU queueing equivalence. The lightweight daemon still owns
control/range metadata, heartbeat, fault and shutdown handling. The OFF build
constructs no MQSim engine and rejects an unexpected REF/ring service request
as unsupported.

Preserve the accepted e847 agent, actual6fda helper and ce2 pass. The actual
helper source is under
`reproduction/olmoe-full147-v0.1.2/source/hbf/helper/source/src/cuda_runtime/device`,
not the top-level helper with the same filenames. No device algorithm was
changed for Flash. The actual runtime extension/context is a frozen historical
build, whose context was compiled with MQSIM=1. Its link audit found no extracted
MQSim engine members, retaining only five geometry-validation symbols. It is
not described as a newly built MQSIM=0 context. The measured run joined this
frozen extension to the new OFF daemon with actual ABI, address and loaded-file
evidence.

## Qualified host build

The successful build used GNU C++15.2.0 and Ninja. Run from the repository root:

```sh
cmake -S . -B build/flash-host-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DHBFSIM_ENABLE_CUDA=OFF -DHBFSIM_ENABLE_MQSIM=OFF \
  -DHBFSIM_ENABLE_UCIE=OFF -DHBFSIM_ENABLE_TIMING_FUTURES=OFF \
  -DHBFSIM_ENABLE_EVAL_TOOLS=OFF -DHBFSIM_ENABLE_LLM_TESTS=OFF \
  -DBUILD_TESTING=ON -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=TRUE
cmake --build build/flash-host-cpu \
  --target hbfsimd daemon_protocol_test --parallel 4
./build/flash-host-cpu/daemon_protocol_test ./build/flash-host-cpu/hbfsimd
```

Disabling optional PkgConfig lookup excludes the unused CUDA llama probe from
this host-only build. The earlier generation failure without that flag is
preserved. Do not run an unrestricted CUDA-enabled build to replace the frozen
helper: the top-level core target can generate a different device PTX. The host
commands above do not by themselves reproduce the complete measured model
package; its exact source, command/environment, model and loaded-library
identities are in the immutable package referenced by the measured report.

## Acceptance and remaining observation limit

The separate typed Flash checks retain all147 actual TIMING ranges,49 selected
and98 existing consumers, actual address/module and byte/access closure, native
input/output agreement, all19 original regions and positive FAST activity with
REF/submitted/completed ring counts all zero. Original MQSim/HYBRID validators
remain unchanged. MQSim service is explicitly not applicable.

The original collector acknowledged199 files. Target, daemon, worker, guards,
reservation and watchdog are gone; the original lock is free and owned shared
memory was released after archival. The frozen context discards daemon wait
status and can internally terminate a slow-closing child. Consequently the
daemon's numeric exit code and natural-versus-internally-forced termination
remain unknown. Scientific execution/timing and resource release were verified
with this explicit observation gap; API close success is not proof of daemon
natural exit0.

Every new execution needs fresh source/resource admission, GO, durable INTENT
and nonce. The completed package's authorizations must never be reused. Further
optimizations preserve these original results and the unchanged scientific
parameters; PTX memory-rewriting or device-helper algorithm changes retain the
prior user-approval boundary.
