# Documentation index

Start here if you are new to HBFSim. The root [`README.md`](../README.md) says what HBFSim is;
this file says where each kind of document lives.

## Run a workload

Start with the [GPU deployment guide](perf/deploy.md), choose a
[placement](reference/placements.md) and select a [timing mode](perf/fast-timing-modes.md).
The [shared HBF pool guide](perf/shared-hbf-pool.md) covers local clients and
GPUs on different hosts connected through a private SSH tunnel.

## Current guides

- [All run-time options](reference/configuration-details.md#run-time-options) with their defaults.
- [Where a kernel waits for a page](perf/fast-timing-modes.md#the-in-kernel-wait-default),
  [Hybrid request sampling](reference/hybrid.md), [HBF media geometry and flash effects](reference/flash-geometry.md) and [FAST Capacity](reference/capacity-fast.md).
- [Architecture pools](reference/arch-pools.md): stacks, links and the HBM cache in a profile.
- [Models larger than GPU memory](reference/capacity-resident.md).
- [CUDA graphs](reference/cuda-graphs.md): what a recorded graph fixes, launch numbers and admission.
- [CTA-local TMA reads](reference/tma.md) and the [runtime prefetch API](../include/hbfsim/prefetch.h).
- [SASS recovery](reference/sass-recovery.md) and the [per-entry workflow](../scripts/sass_workflow.py).
- [HBF-IR](../tools/hbfir/README.md), a standalone PTX and AMDGPU prototype.
- [Host cost per launch](perf/launch-overhead.md), and the coverage record queue.

## Read in this order

1. [`skills/00-reading-order.md`](skills/00-reading-order.md) — a reading order through the code,
   one document per subsystem.
2. [`proofs/`](proofs/) — the checkpoint documents. **Every experiment number HBFSim reports comes
   from one of these, together with the commands that produced it and the boundary of the claim.**
   A number quoted anywhere else without one of these behind it is not a result.
3. [`eval/`](eval/) — the evaluation plan, the workload methodology, and the reproduction runbooks.

## What each directory holds

- [`proofs/`](proofs/) — checkpoint documents, one per experiment. Read
  [`proofs/2026-08-11-cd8p-vmem-tuning.md`](proofs/2026-08-11-cd8p-vmem-tuning.md) first: it records
  the calibration the timing model rests on, its source hash, and what the calibration does not show.
- [`eval/`](eval/) — the evaluation plan, what is integrated on the default branch, and what is
  deliberately deferred. [`eval/README.md`](eval/README.md) is the entry point.
- [`skills/`](skills/) — one document per subsystem, written for someone reading the code for the
  first time: PTX instrumentation, CUDA memory semantics, asynchronous copies, the device helper and
  control ABI, the online MQSim service, capacity address translation, the vLLM integration.
- [`architecture/`](architecture/) — the runtime function map.
- [`superpowers/`](superpowers/) — the design contracts (`specs/`) and the implementation plans
  (`plans/`) that the components were built against.
- [`49-eval-audit/`](49-eval-audit/) and the `49-`/`50-` documents — the audit trail of the current
  measurement campaign: claim gates, capability audits, blockers, run status.
- [`51-defect-review-and-fixes.md`](51-defect-review-and-fixes.md) — defects found in the code by
  two independent reviews, what was changed in response, and the limits that still stand. Each
  entry states what goes wrong concretely if the defect is not fixed.
- [`eq3_thermal/`](eq3_thermal/) — the thermal and reliability model: design, verification against
  the specification, and its current status.
- [`reference/`](reference/) — reference notes, including the CUDA architecture compatibility audit
  the [configuration details](reference/configuration-details.md) behind the README's option table, the
  [thermal interface in the daemon](reference/thermal.md), [CUDA graphs](reference/cuda-graphs.md),
  the [flash geometry](reference/flash-geometry.md) and
  [models larger than GPU memory](reference/capacity-resident.md).
- [`build/`](build/) — the recorded RTX 5090 build environment, and the
  [CPU-only build and test notes](build/cpu-build-and-tests.md) behind the README's Quick start.
- [`ref_article/`](ref_article/) — the papers and specification captures HBFSim's claims are checked
  against. [`ref_article/README.md`](ref_article/README.md) records, for each one, the full citation,
  the open-access link, the file hash, and which part of it this project actually uses.
- [`HBF_OCP/`](HBF_OCP/) — the Open Compute Project HBF architecture specification capture.
- [`assets/`](assets/) — figures used by the two README files.

## Two conventions worth knowing

**Numbers carry their boundary with them.** A checkpoint document states what it does not show as
plainly as what it shows: that six calibration breakpoints matching exactly is a deterministic check
rather than a cross-validation, that a 110 GiB logical range is a sparse span rather than 110 GiB of
payload read, that a build passing CPU tests is not live GPU evidence. Keep those sentences when you
quote a number.

**A superseded number is marked in place, not deleted.** When a fix invalidates a published
measurement, the checkpoint document that carried the measurement says so and names the commit. The
`queue_depth` fix in commit `12ef138` is the worked example:
[`proofs/2026-08-10-capacity-runtime-non-live.md`](proofs/2026-08-10-capacity-runtime-non-live.md)
and [`proofs/2026-08-16-density-interleave-nand-sweep.md`](proofs/2026-08-16-density-interleave-nand-sweep.md)
both carry that mark.

## A note on paths you may not find

Some documents here cite a working document that is not in this repository — a session log, an
internal defect register, an evaluation design draft. Those are the project's own working material
rather than published artifacts, and the citation is kept so the provenance of a number stays
traceable for the authors. Where one of those citations points at a path that no longer resolves at
the current commit, the path was correct at the commit the document names.

## Paths in public examples

The [RTX 5090 build guide](build/rtx-5090-environment.md) records hardware and
toolchain versions. Its command appendix replaces private directories with named
variables while retaining the source receipt hashes.

Set path variables to directories on your own machine before using an example:
`HBFSIM_SOURCE` is the project checkout, `MODEL_ROOT` holds model files,
`EXPERIMENT_ROOT` holds research inputs and outputs, and `OUTPUT_ROOT` is a fresh
output directory. `ARCHIVE_ROOT`, `BACKUP_ROOT`, `LOCAL_EVIDENCE_ROOT`, `HF_HOME`,
`NVME_MEM_SOURCE` and `RESEARCH_ROOT` name the corresponding local archives,
cache or source inputs. `STORAGE_DEVICE`, `VMEM_DEVICE` and `GPU_PCI_ADDRESS`
stand for locally verified device nodes and PCI addresses. `GPU_UUID` selects your own device where a command
requires an exact device identity. These variables do not establish that the
external inputs are available or that a past experiment has been reproduced.

Original records are retained privately. Published documents, logs and examples
are path-normalized derivatives. Their embedded historical hashes describe the
original records; verify public bytes with [the public-copy manifest](../PUBLIC_COPY_NOTICE.md).
