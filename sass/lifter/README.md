# SASS-to-PTX lifter

`hbfsim_sass_recovery_diagnostic` reads one function from a `cuobjdump --dump-sass` listing and writes PTX for it. `tools/sass_runtime/instrument.py` calls it when a kernel has no PTX, and the recovered PTX then goes through the same HBF pass as native PTX.

## Build and test

With `-DHBFSIM_ENABLE_SASS_LIFTER=ON`, CMake builds the crate into `<build>/sass-lifter/release/hbfsim_sass_recovery_diagnostic` and registers its tests in ctest. By hand:

```sh
cargo build --locked --release --manifest-path sass/lifter/Cargo.toml --target-dir build/sass-lifter
HBFSIM_PTXAS=/usr/local/cuda/bin/ptxas cargo test --locked --manifest-path sass/lifter/Cargo.toml --target-dir build/sass-lifter
```

`HBFSIM_PTXAS` is required by four unit tests that assemble their lifted PTX.

## Where the sources come from

The SASS-to-PTX recovery in HBFSim is this project's work, built on the SASS front end and lifter of [Concordia](https://github.com/vickiegpt/Concordia) at commit `c60cfd8ab54fd1ec4512f749ad61cccc4a390a05`. `LICENSE-MIT` and `LICENSE-APACHE` are that commit's files, and the crate is `MIT OR Apache-2.0`. File by file, against Concordia's `ptx/src/sass/` at that commit:

- `disassembler.rs` and `cubin_parser.rs` are unchanged copies.
- `lifter.rs` derives from Concordia's `lifter.rs` and has been modified extensively here: the kernel-specific exact paths, the form checks, the exact lowerings of the generic paths and the best-effort mode described below were added in HBFSim. `legacy.rs` is `lifter.rs` as it was at HBFSim commit `98fa924` (before the exact-or-reject change), used only for approximate lowerings.
- `instruction.rs` derives from Concordia's `instruction.rs` and is modified (for example, an operand the parser does not understand is kept in place instead of being dropped).
- `mod.rs` is a reduced version of Concordia's `mod.rs` that declares these modules.
- `main.rs` (the command-line diagnostic) and the small programs in `src/bin/` were written for HBFSim; Concordia's `ptx/src/bin/` at that commit has no counterpart. The diagnostic's JSON report names this crate as the tool and Concordia `c60cfd8` as the base it is derived from.

HBFSim also carries local fixes for register pairs and predicate results. For example, an adjacent `IADD3` / `IADD3.X` pair passes carry between the low and high halves. A 64-bit select writes both registers. [The GPU regression](../../tests/sass/gpu_wide_rows.py) checks these cases at overflow boundaries. A device assertion in the supported embedding kernel uses a checked call sequence and relocation. Other indirect calls still require their own lowering.

Before this directory existed the lifter lived in three places: the frozen crate under `reproduction/sass-final147-20260926/` (lifter.rs SHA-256 `0ec6653a...`), and two later lines developed from it, one for tensor-core GEMM kernels (candidate v19, lifter.rs `0ada6bba...`) and one for normalization and embedding kernels (candidate v23, lifter.rs `a47c8b98...`). This crate is a three-way merge of the two later lines with the frozen crate as the base:

- Kernel-specific paths of both lines are kept. They are keyed on the kernel name and a SHA-256 of its instruction text, so they do not apply to other kernels.
- Where both lines added a helper with the same name and different bodies (`ushf_exact_op`, `lea_exact_op`, `lea_hix_exact_op`, `iadd_64_exact_extra_op`), both bodies are kept and the GEMM line's form is tried first.
- Where both lines changed a dispatch rule, the stricter rule is kept (for example the 64-bit `SEL` rejection of the normalization line).

Fixes made while merging, each with a unit test:

- `UPT` operands were read as a zero data operand, so `UIADD3 UR5, UPT, UPT, UR4, UR6, URZ` dropped `UR6`.
- Registers that appear only inside `|Rn|` operands were not declared, so ptxas rejected the PTX.
- The default shared scratch array is 1536 bytes: exact `ULEA`/`LEA` lowering keeps the 0x400 CTA window offset in shared addresses. (Shared accesses outside the kernel-specific paths have no exact lowering; under --strict they are rejected, and in the default mode they use this array and are listed as structural approximations.)

## Lowering policy: best effort by default, exact-or-reject with --strict

Every generic lowering accepts an explicit list of modifiers and operand kinds and is exact for those forms; `tests/ptxas_roundtrip.rs` checks them against ptxas. A row outside those forms (a sign, complement or absolute-value prefix the lowering does not handle, a constant-bank operand outside a mapped `LDC`, a carry predicate, a 64-bit comparison, select or conversion, `MUFU.SIN`/`MUFU.COS`, and, outside the kernel-specific paths, shared and local memory and `SR_CgaCtaId`) has no exact lowering.

By default (best effort) such a row still gets a lowering, and the report lists it under `approximations` with its address, the instruction, `kind`, `what` the lowering does differently, `exact_rejection` (why the exact lowering refused it) and `source`. The lowering is, in order of preference: the one written for this mode (`MUFU.SIN`/`COS`: `sin`/`cos.approx` of the argument multiplied by 2*pi); the lowering the lifter had before the exact-or-reject change, kept verbatim in `src/sass/legacy.rs` (commit `98fa924`); and, for rows that commit rejected, the generic rule of the hmma v19 / norm v23 research lifters (`SEL.64` as a 32-bit `selp`, `IMAD.HI.U32` pair as `mad.hi.u32`, and a few more listed in `legacy::lower_row`). Synchronization rows (`BSSY`, `BSYNC`, `BAR`, `DEPBAR`, `MEMBAR`) and the launch-domain restrictions of the kernel-specific paths are listed the same way (class `synchronization` and `domain`).

`kind` is `numerical` when the only difference is rounding, flush-to-zero, saturation, NaN ordering or an approximate math function, and `structural` otherwise (a dropped operand, sign, predicate or carry, a wrong width, an unrecovered memory layout or constant). The classification is a rule over the opcode, modifiers and the exact lowering's reason (`classify_approximation` in `lifter.rs`); when in doubt it says structural. Neither kind is measured here: the error of an approximate kernel is for the per-kernel output comparison on the GPU.

A kernel is `REJECTED` only when a row has no lowering at all, the input listing has a structural problem, or ptxas does not assemble the emitted PTX for the requested target (`--ptxas PATH`, else `HBFSIM_PTXAS`, else `ptxas` on `PATH`; `--ptxas off` skips the check and the report says `NOT_RUN`). Otherwise the status is `RECOVERED_EXACT` (no approximation) or `RECOVERED_APPROXIMATE`. Fixes that have an exact lowering stay exact: the `IMAD.HI.U32` carry, negative displacements, the `UIADD3` with `UPT` operands, and sign prefixes on float operands are not replaced by their old lowerings.

`--strict` (or `HBFSIM_SASS_LIFTER_STRICT=1`) restores the exact-or-reject policy: every row without an exact lowering, every synchronization row and every domain restriction becomes a rejection reason, and the PTX goes to the quarantine file. Exact lowerings are shared by both modes.

`tests/ptxas_roundtrip.rs` compiles small PTX kernels with ptxas for sm_120, lists them with cuobjdump, lifts them, compiles and lists again; for an exact form the two listings must agree row by row after register renaming (value numbering) with no approximation reported, and for a form without an exact lowering `--strict` must reject it and the default run must give the outcome named in the case (approximate of a given kind, approximate but rejected by ptxas, or no lowering). `tests/single_rows.rs` runs single SASS rows through the diagnostic in both modes without NVIDIA tools.

`tests/sass/lifter_oracles.json` lists eight vendor kernels with the PTX that earlier lifters wrote for them and pins, for each mode, the status, the rejected rows and the PTX, and in the default mode also the approximate rows with their kinds and the ptxas result. That test detects changes; it does not show that the output is correct.
