#!/usr/bin/env python3
"""Run deterministic baseline or HBF timing-backed vLLM generation."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import hbfsim_timing as timing  # noqa: E402

# Phases of one run, in order, reported in result.json "phases" (seconds):
# process_start  from process creation (incl. the preloaded bpftime agent) to main()
# imports        vLLM / HBFSim loader imports and loader registration
# weight_load    vLLM's DefaultModelLoader.load_model (weights read and placed)
# registration   HBFSim loader work after the weights: ranges and placement
# init_engine    the rest of LLM(...): profiling, KV cache, engine start
# warmup         warm-up requests
# request        the measured request
# teardown       releasing the engine after the result is written
PHASES = ("process_start", "imports", "weight_load", "registration",
          "init_engine", "warmup", "request", "teardown")


def process_age_seconds() -> float:
    """Seconds since this process was created (clock-tick resolution)."""
    try:
        stat = pathlib.Path("/proc/self/stat").read_text()
        start_ticks = int(stat.rsplit(")", 1)[1].split()[19])
        started = start_ticks / os.sysconf("SC_CLK_TCK")
        return max(0.0, time.clock_gettime(time.CLOCK_BOOTTIME) - started)
    except (OSError, ValueError, IndexError, AttributeError):
        return 0.0


class PhaseTimer:
    """Accumulates the seconds of each phase in PHASES."""

    def __init__(self) -> None:
        self.seconds = {name: 0.0 for name in PHASES}

    def add(self, name: str, seconds: float) -> None:
        self.seconds[name] += max(0.0, float(seconds))

    @contextlib.contextmanager
    def measure(self, name: str):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - started)

    def as_dict(self) -> dict[str, float]:
        return {name: float(self.seconds[name]) for name in PHASES}


def time_model_load(timer: PhaseTimer) -> None:
    """Time weight loading and the HBFSim loader's own work inside LLM(...).

    Wraps the methods in this process only (the engine core runs in-process,
    VLLM_ENABLE_V1_MULTIPROCESSING=0); return values and errors pass through."""
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    original_load = DefaultModelLoader.load_model

    def timed_load(self, *args, **kwargs):
        with timer.measure("weight_load"):
            return original_load(self, *args, **kwargs)

    DefaultModelLoader.load_model = timed_load
    loader = sys.modules.get("hbfsim_loader")
    if loader is None or not hasattr(loader, "HbfSimModelLoader"):
        return
    original_hbfsim = loader.HbfSimModelLoader.load_model

    def timed_hbfsim(self, *args, **kwargs):
        weights_before = timer.seconds["weight_load"]
        started = time.perf_counter()
        try:
            return original_hbfsim(self, *args, **kwargs)
        finally:
            inside = time.perf_counter() - started
            timer.add("registration",
                      inside - (timer.seconds["weight_load"] - weights_before))

    loader.HbfSimModelLoader.load_model = timed_hbfsim


@contextlib.contextmanager
def suppress_static_fatbin_scan(enabled: bool):
    """Skip expensive cubin-only extraction only while importing vLLM."""
    name = "BPFTIME_CUDA_DISABLE_CUOBJDUMP"
    previous = os.environ.get(name)
    if enabled:
        os.environ[name] = "1"
    try:
        yield
    finally:
        if enabled:
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    timing.add_hybrid_args(parser)
    parser.add_argument("--mode", choices=("baseline", "timing"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--profile")
    import hbfsim_placement as choice
    choice.add_argument(parser)
    parser.add_argument("--report-dir", required=True)
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument(
        "--cuda-graphs", action="store_true",
        help="capture decode for --num-prompts concurrent requests (default: eager)")
    parser.add_argument("--input-len", type=int, default=32)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--max-model-len", type=int, default=256)
    parser.add_argument("--max-num-batched-tokens", type=int, default=256)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--moe-backend", choices=("triton",), default="triton")
    parser.add_argument("--hbf-parameter-regex", default="")
    parser.add_argument("--hbf-range-bytes", type=int, default=0)
    parser.add_argument(
        "--hbf-weight-selection", choices=("all", "include", "off"),
        default=None,
        help="default: all; legacy --hbf-parameter-regex resolves to include",
    )
    parser.add_argument("--hbf-include-pattern", action="append", default=[])
    parser.add_argument("--hbf-exclude-pattern", action="append", default=[])
    parser.add_argument("--hbf-accept-storage-closure", action="store_true")
    parser.add_argument(
        "--hbf-instrumentation-policy", choices=("strict", "partial"),
        default=None,
        help="default: strict; legacy regex/range configs remain partial",
    )
    parser.add_argument(
        "--hbf-timing-model",
        choices=timing.MODELS,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--paired-wait-blocks", type=int, default=0,
                        help="run additional balanced cold-cache FAST comparisons")
    parser.add_argument("--warmup-requests", type=int, default=0)
    parser.add_argument(
        "--warmup-native", action="store_true",
        help="register the HBF ranges only after the warm-up requests: the "
             "engine's profiling run and the warm-up run the original kernels "
             "(partial instrumentation policy only)")
    parser.add_argument("--request-timeout-ns", type=int, default=1_000_000_000)
    parser.add_argument("--request-accounting", action="store_true")
    parser.add_argument(
        "--eval-delay-ns", type=int, default=-1,
        help="enable the established per-module eval-delay control; 0 is the matched control",
    )
    parser.add_argument("--accounting-epoch", type=int, default=1)
    parser.add_argument("--eval-trace-capacity", type=int, default=1_000_000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.mode == "timing":
        try:
            args.placement = choice.selected(args.placement)
            # Older matrices pass only the per-cell config and FAST profile.
            # Split tensors still need the gate to inspect indexed accesses.
            if (args.placement is None and args.hbf_timing_model == "fast" and
                    os.environ.get("HBFSIM_ARCH_CONFIG") and os.environ.get("HBFSIM_FAST_PROFILE")):
                import arch_placement
                config = arch_placement.load_config()
                static = {choice.PROFILES[name]: name for name in choice.STATIC}
                if config.get("arch") in static and config["placement"]["policy"] == "static_hot":
                    args.placement = static[config["arch"]]
                    args.profile = args.profile or os.environ["HBFSIM_FAST_PROFILE"]
            if args.placement:
                ratio = args.comprehensive_ratio is not None or "HBFSIM_COMPREHENSIVE_RATIO" in os.environ
                args.hbf_timing_model = args.hbf_timing_model or ("hybrid" if ratio else "fast")
                args.profile = choice.resolve_profile(
                    args.placement, args.profile, timing_model=args.hbf_timing_model)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif args.placement:
        parser.error("--placement requires --mode timing")
    args.hbf_timing_model = timing.validate_hybrid_args(
        parser, args, args.hbf_timing_model or "hybrid")
    return args


def configure_environment(report: pathlib.Path) -> pathlib.Path:
    cache = pathlib.Path(os.environ.get(
        "HBFSIM_VLLM_CACHE", "/dev/shm/hbfsim-vllm-live-cache"
    ))
    cache.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    defaults = {
        "TMPDIR": "/dev/shm",
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "FLASHINFER_WORKSPACE_BASE": str(cache / "flashinfer"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        # vLLM 0.15.1 uses Triton for unquantized BF16 MoE unless a
        # FlashInfer MoE opt-in is enabled.  Keep that opt-in disabled; the
        # actual fused_moe_kernel binding receipt remains the runtime proof.
        "VLLM_USE_FLASHINFER_MOE_FP16": "0",
    }
    for name, value in defaults.items():
        os.environ.setdefault(name, value)
    cc = os.environ.get("CC") or shutil.which("gcc-13") or shutil.which("gcc")
    cxx = os.environ.get("CXX") or shutil.which("g++-13") or shutil.which("g++")
    if not cc or not cxx:
        raise RuntimeError("no existing C/C++ compiler found for runtime JIT")
    os.environ["CC"] = cc
    os.environ["CXX"] = cxx
    # bpftime initializes CUDA state in the preloaded process. Forking a V1
    # engine core after that state exists is unsupported by the CUDA runtime.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    # The agent is already resident in this process. Do not inject it again
    # into Triton/FlashInfer compiler subprocesses spawned by vLLM.
    if "HBFSIM_TARGET_ORIGINAL_LD_PRELOAD" in os.environ:
        os.environ["LD_PRELOAD"] = os.environ[
            "HBFSIM_TARGET_ORIGINAL_LD_PRELOAD"
        ]
    build_dir = os.environ.get("HBFSIM_BUILD_DIR")
    if build_dir:
        os.environ.setdefault(
            "HBFSIM_DAEMON_PATH", str(pathlib.Path(build_dir) / "hbfsimd")
        )
    for value in defaults.values():
        if value.startswith("/dev/shm"):
            pathlib.Path(value).mkdir(parents=True, exist_ok=True)
    return cache


def runtime_versions() -> dict[str, str]:
    packages = ("vllm", "torch", "triton", "flashinfer-python")
    result = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "missing"
    return result


def model_vocab_size(model: pathlib.Path) -> int:
    config = json.loads((model / "config.json").read_text())
    return int(config["vocab_size"])


def deterministic_prompts(count: int, length: int, vocab: int,
                          seed: int) -> list[dict[str, list[int]]]:
    generator = random.Random(seed)
    lower = min(100, vocab - 1)
    return [
        {"prompt_token_ids": [generator.randrange(lower, vocab)
                              for _ in range(length)]}
        for _ in range(count)
    ]


def repository_commit() -> str:
    try:
        output = subprocess.run(
            ["git", "-C", str(pathlib.Path(__file__).resolve().parent),
             "rev-parse", "HEAD"], check=True, text=True,
            capture_output=True
        ).stdout
    except Exception:
        return "unknown"
    for line in reversed(output.splitlines()):
        candidate = line.strip()
        if re.fullmatch(r"[0-9a-fA-F]{40}", candidate):
            return candidate.lower()
    return "unknown"


def base_manifest(args: argparse.Namespace, cache: pathlib.Path) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "mode": args.mode,
        "model": str(pathlib.Path(args.model).resolve()),
        "profile": args.profile,
        "placement": args.placement,
        "num_prompts": args.num_prompts,
        "cuda_graphs": args.cuda_graphs,
        "input_len": args.input_len,
        "output_len": args.output_len,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "seed": args.seed,
        "warmup_requests": args.warmup_requests,
        "warmup_native": args.warmup_native,
        "request_timeout_ns": args.request_timeout_ns,
        "request_accounting": args.request_accounting,
        "eval_delay_ns": args.eval_delay_ns,
        "accounting_epoch": args.accounting_epoch,
        "attention_backend": "FLASHINFER",
        "moe_backend": args.moe_backend,
        "cache_root": str(cache),
        "versions": runtime_versions(),
        "git_commit": repository_commit(),
        "compiler": {"CC": os.environ["CC"], "CXX": os.environ["CXX"]},
        "hbf_selection": {
            "parameter_regex": args.hbf_parameter_regex,
            "max_bytes_per_storage": args.hbf_range_bytes,
        },
        "hbf_timing_model": args.hbf_timing_model,
        "comprehensive_ratio": args.comprehensive_ratio,
        "hybrid_seed": args.hybrid_seed,
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.mode == "timing" and not args.profile:
        raise SystemExit("--profile is required for timing mode")
    if min(args.num_prompts, args.input_len, args.output_len,
           args.max_model_len) <= 0:
        raise SystemExit("prompt counts and lengths must be positive")
    if args.max_num_batched_tokens <= 0 or args.hbf_range_bytes < 0:
        raise SystemExit(
            "max-num-batched-tokens must be positive and hbf-range-bytes "
            "must be nonnegative"
        )
    if args.input_len + args.output_len > args.max_model_len:
        raise SystemExit("input plus output exceeds max model length")
    if (args.warmup_requests < 0 or args.eval_delay_ns < -1 or
            not 0 < args.request_timeout_ns <= (1 << 64) - 1):
        raise SystemExit(
            "warmup-requests must be nonnegative, eval-delay-ns must be >= -1, "
            "and request-timeout-ns must be positive and fit uint64")
    if args.accounting_epoch <= 0 or args.eval_trace_capacity <= 0:
        raise SystemExit("accounting epoch and trace capacity must be positive")
    if (args.request_accounting or args.eval_delay_ns >= 0) and args.mode != "timing":
        raise SystemExit("request accounting and eval delay require timing mode")
    if args.eval_delay_ns >= 0 and not args.request_accounting:
        raise SystemExit("eval-delay-ns requires --request-accounting")
    if args.cuda_graphs:
        if args.output_len < 2:
            raise SystemExit("--cuda-graphs requires --output-len >= 2 for decode")
        if args.num_prompts > args.max_num_batched_tokens:
            raise SystemExit("--cuda-graphs requires --num-prompts <= --max-num-batched-tokens")
        if args.mode == "timing" and args.hbf_timing_model != "fast":
            raise SystemExit("--cuda-graphs in timing mode requires --hbf-timing-model fast")
        if args.eval_delay_ns >= 0:
            raise SystemExit("--eval-delay-ns needs individual launches, not --cuda-graphs")
    if args.warmup_native and args.mode != "timing":
        raise SystemExit("--warmup-native requires timing mode")


def resolve_weight_policy(args: argparse.Namespace) -> dict[str, Any]:
    explicit_new_selection = args.hbf_weight_selection is not None
    if args.hbf_parameter_regex and (
            explicit_new_selection or args.hbf_include_pattern):
        raise SystemExit(
            "legacy --hbf-parameter-regex cannot be combined with new "
            "weight-selection options")
    selection = args.hbf_weight_selection
    include_patterns = list(args.hbf_include_pattern)
    legacy = bool(args.hbf_parameter_regex or args.hbf_range_bytes)
    if selection is None:
        selection = "include" if args.hbf_parameter_regex else "all"
    if args.hbf_parameter_regex:
        include_patterns = [args.hbf_parameter_regex]
    if selection == "include" and not include_patterns:
        raise SystemExit("include selection requires --hbf-include-pattern")
    if selection != "include" and include_patterns:
        raise SystemExit("include patterns require selection=include")
    if selection == "off" and (
            include_patterns or args.hbf_exclude_pattern or
            args.hbf_range_bytes or args.hbf_accept_storage_closure):
        raise SystemExit("off selection cannot have binding filters or caps")
    policy = args.hbf_instrumentation_policy or (
        "partial" if legacy else "strict")
    if policy == "strict" and args.hbf_range_bytes:
        raise SystemExit("strict instrumentation forbids storage truncation")
    if getattr(args, "warmup_native", False) and policy != "partial":
        raise SystemExit(
            "--warmup-native requires --hbf-instrumentation-policy partial: "
            "strict policy runs every launch of a rewritten kernel instrumented")
    return {
        "selection": selection,
        "include_patterns": include_patterns,
        "exclude_patterns": list(args.hbf_exclude_pattern),
        "accept_storage_closure": args.hbf_accept_storage_closure,
        "instrumentation_policy": policy,
        "legacy": legacy,
    }


def configure_instrumentation_policy(policy: dict[str, Any]) -> None:
    if policy["selection"] == "off":
        return
    requested = policy["instrumentation_policy"]
    current = os.environ.get("HBFSIM_INSTRUMENTATION_POLICY")
    if current not in (None, "", requested):
        raise SystemExit(
            "conflicting process-global HBFSIM_INSTRUMENTATION_POLICY: "
            f"existing={current} requested={requested}")
    os.environ["HBFSIM_INSTRUMENTATION_POLICY"] = requested


def timing_loader_extra(
        args: argparse.Namespace, report: pathlib.Path,
        weight_policy: dict[str, Any]) -> dict[str, Any]:
    """Build the exact public loader configuration passed to vLLM."""
    extra = {
        "profile_path": str(pathlib.Path(args.profile).resolve()),
        "report_dir": str(report),
        "ring_capacity": 64,
        "request_timeout_ns": args.request_timeout_ns,
        "underlying_load_format": "safetensors",
        "require_modeled_accesses": True,
        "allow_opaque_timing": (
            weight_policy["instrumentation_policy"] == "partial"),
        "weight_selection": weight_policy["selection"],
        "include_patterns": weight_policy["include_patterns"],
        "exclude_patterns": weight_policy["exclude_patterns"],
        "accept_storage_closure": weight_policy["accept_storage_closure"],
        "instrumentation_policy": weight_policy["instrumentation_policy"],
        "max_bytes_per_storage": args.hbf_range_bytes,
        "timing_model": args.hbf_timing_model,
    }
    if getattr(args, "warmup_native", False):
        extra["defer_registration"] = True
    return extra


_WAIT_FIELDS = ("wait_events", "charged_wait_ns", "realized_wait_ns", "critical_wait_ns")


def timing_wait_stats() -> dict[str, Any]:
    """On-device wait counters of the loaded timing sessions (hbfsim_loader)."""
    loader = sys.modules.get("hbfsim_loader")
    if loader is None or not hasattr(loader, "wait_stats_snapshot"):
        return {"status": "UNAVAILABLE", "reason": "hbfsim_loader not loaded"}
    try:
        return loader.wait_stats_snapshot()
    except Exception as error:  # a failed read must not fail the request
        return {"status": "UNAVAILABLE", "reason": repr(error)}


def wait_stats_delta(before: dict[str, Any] | None,
                     after: dict[str, Any] | None) -> dict[str, Any]:
    """Counters accumulated between two snapshots (one generation)."""
    for snapshot in (before, after):
        if not snapshot or snapshot.get("status") != "AVAILABLE":
            return snapshot or {"status": "UNAVAILABLE", "reason": "no snapshot"}
    return {"status": "AVAILABLE",
            **{name: int(after[name]) - int(before[name]) for name in _WAIT_FIELDS}}


def run_warmup(llm: Any, prompts: list[dict[str, list[int]]], sampling: Any,
               count: int, timing_enabled: bool
               ) -> tuple[list[list[list[int]]], float, dict[str, Any] | None]:
    """Run the warm-up requests (no access accounting is active yet).

    Returns their token ids, their wall time and, for a timing run, the
    on-device wait counters they accumulated.
    """
    token_ids: list[list[list[int]]] = []
    before = timing_wait_stats() if timing_enabled and count > 0 else None
    started = time.perf_counter()
    for _ in range(count):
        warmup = llm.generate(prompts, sampling, use_tqdm=False)
        token_ids.append([list(output.outputs[0].token_ids) for output in warmup])
        del warmup
    seconds = time.perf_counter() - started
    wait = (wait_stats_delta(before, timing_wait_stats())
            if timing_enabled and count > 0 else None)
    return token_ids, seconds, wait


def warm_up_then_arm(llm: Any, prompts: list[dict[str, list[int]]], sampling: Any,
                     count: int, timing_enabled: bool, arm_after_warmup: bool,
                     triton_binder: Any = None
                     ) -> tuple[list[list[list[int]]], float, dict[str, Any] | None, float]:
    """Run the warm-up requests and, with --warmup-native, register the HBF
    ranges afterwards (hbfsim_loader.arm_deferred_registration).

    With --warmup-native no range is registered during the warm-up, so the
    launch gate approves every launch for the original kernel and there are
    no wait counters to read.  The launch gate refuses to bind a Triton kernel
    to its rewritten variant while no timing session is active, so the kernels
    loaded before arming are bound afterwards (triton_binder).  Returns the
    warm-up token ids, its seconds, its wait counters and the seconds the
    registration took (0.0 without it)."""
    token_ids, seconds, wait = run_warmup(
        llm, prompts, sampling, count, timing_enabled and not arm_after_warmup)
    if not arm_after_warmup:
        return token_ids, seconds, wait, 0.0
    started = time.perf_counter()
    armed = sys.modules["hbfsim_loader"].arm_deferred_registration()
    if armed <= 0:
        raise RuntimeError(
            "--warmup-native: the loader deferred nothing to register")
    if triton_binder is not None:
        _, refused = triton_binder.retry_gate_rejected()
        if refused:
            raise RuntimeError(
                f"--warmup-native: {refused} Triton kernel binding(s) still refused "
                "by the launch gate after arming")
    return token_ids, seconds, None, time.perf_counter() - started


def recapture_decode_graphs(worker: Any) -> int:
    """Replace vLLM 0.15's native decode graphs after deferred Triton binding."""
    runner = worker.model_runner
    settings = runner.compilation_config
    model = runner.model
    # Keep the old graphs alive so the graph pool survives recapture. Another
    # warmup would run instrumented kernels and charge pages before the request.
    previous = model.concrete_cudagraph_entries
    warmups = settings.cudagraph_num_of_warmups
    model.concrete_cudagraph_entries = {}
    settings.cudagraph_num_of_warmups = 0
    try:
        runner.capture_model()
        if not model.concrete_cudagraph_entries:
            raise RuntimeError("vLLM captured no decode graph after Triton binding")
        return len(model.concrete_cudagraph_entries)
    except BaseException:
        model.concrete_cudagraph_entries = previous
        raise
    finally:
        settings.cudagraph_num_of_warmups = warmups


class GateRequestAccounting:
    """Request-scoped access to the preloaded launch gate's module snapshots."""

    def __init__(self, eval_delay_ns: int, trace_capacity: int,
                 library: Any = None):
        self._library = library if library is not None else ctypes.CDLL(None)
        self._eval_delay_ns = eval_delay_ns
        self._trace_capacity = trace_capacity
        self._bind()
        self._accounting_active = False
        self._eval_active = False

    def _bind(self) -> None:
        self._library.hbfsim_access_accounting_begin_v2.argtypes = [ctypes.c_uint64]
        self._library.hbfsim_access_accounting_begin_v2.restype = ctypes.c_int
        self._library.hbfsim_access_accounting_snapshot_v2.argtypes = [
            ctypes.c_char_p, ctypes.c_size_t
        ]
        self._library.hbfsim_access_accounting_snapshot_v2.restype = ctypes.c_longlong
        self._library.hbfsim_access_accounting_abort_v2.argtypes = []
        self._library.hbfsim_access_accounting_abort_v2.restype = ctypes.c_int
        if self._eval_delay_ns >= 0:
            # The gate refuses an access-accounting begin while an eval-delay
            # session is active, so both start as one joint request session.
            self._library.hbfsim_request_accounting_begin_v1.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64
            ]
            self._library.hbfsim_request_accounting_begin_v1.restype = ctypes.c_int
            self._library.hbfsim_request_accounting_snapshot_v1.argtypes = [
                ctypes.c_char_p, ctypes.c_size_t
            ]
            self._library.hbfsim_request_accounting_snapshot_v1.restype = ctypes.c_longlong
            self._library.hbfsim_request_accounting_abort_v1.argtypes = []
            self._library.hbfsim_request_accounting_abort_v1.restype = ctypes.c_int

    @staticmethod
    def _read_json(function: Any) -> dict[str, Any]:
        required = int(function(None, 0))
        if required <= 1:
            raise RuntimeError(f"launch-gate snapshot size failed: {required}")
        buffer = ctypes.create_string_buffer(required)
        observed = int(function(buffer, required))
        if observed != required:
            raise RuntimeError(
                f"launch-gate snapshot size changed: required={required} observed={observed}"
            )
        return json.loads(buffer.value.decode())

    def begin(self, epoch: int) -> None:
        if self._eval_delay_ns >= 0:
            status = self._library.hbfsim_request_accounting_begin_v1(
                self._eval_delay_ns, epoch, self._trace_capacity
            )
            if status != 0:
                raise RuntimeError(f"request-accounting begin failed: {status}")
            self._eval_active = True
            return
        status = self._library.hbfsim_access_accounting_begin_v2(epoch)
        if status != 0:
            raise RuntimeError(f"access-accounting begin failed: {status}")
        self._accounting_active = True

    def snapshot(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        if self._accounting_active:
            result["access"] = self._read_json(
                self._library.hbfsim_access_accounting_snapshot_v2
            )
            self._accounting_active = False
        if self._eval_active:
            joint = self._read_json(
                self._library.hbfsim_request_accounting_snapshot_v1
            )
            self._eval_active = False
            result["access"] = joint["access"]
            result["eval_delay"] = joint["eval_delay"]
        return result

    def abort(self) -> None:
        if self._accounting_active:
            self._library.hbfsim_access_accounting_abort_v2()
            self._accounting_active = False
        if self._eval_active:
            self._library.hbfsim_request_accounting_abort_v1()
            self._eval_active = False


def fast_settle_expected() -> bool:
    """Match the FAST implementation selected by fast_impl.hpp for a valid profile."""
    impl = os.environ.get("HBFSIM_FAST_IMPL")
    if "HBFSIM_COMPREHENSIVE_RATIO" in os.environ or impl in ("helper", "per-access"):
        return False
    if impl == "settle":
        return True
    path = os.environ.get("HBFSIM_FAST_PROFILE")
    if not path:
        return False
    try:
        profile = json.loads(pathlib.Path(path).read_text())
    except (OSError, ValueError):
        return False  # The PTX pass uses the helper for unreadable profiles.
    pools = profile.get("pools", [])
    if len(pools) != 1 or profile.get("charge_filter") != "per_launch_page":
        return False
    if os.environ.get("HBFSIM_CAPACITY") == "1":
        pool = pools[0]
        if (("hbm_cache" in profile and pool.get("hbm_cached", True)) or
                "native_tsv_utilization" in pool or
                os.environ.get("HBFSIM_CAPACITY_PROGRAM_OBLIGATIONS", "") not in ("", "0")):
            return False
    return True


def check_settle_report(path: pathlib.Path) -> None:
    data = json.loads(path.read_text())
    mode = ("accumulate" if os.environ.get("HBFSIM_FAST_SETTLE_MODE") == "accumulate"
            else "apply")
    if (not isinstance(data, dict) or data.get("schema") != "hbfsim-fast-settle-report-v1" or
            data.get("mode") != mode or
            any(type(data.get(k)) is not int for k in ("pages", "page_bytes", "timeouts")) or
            data["pages"] < 0 or data["page_bytes"] <= 0 or data["timeouts"] != 0):
        raise ValueError(f"invalid or timed-out FAST settle report: {path}")


def main() -> int:
    phases = PhaseTimer()
    phases.add("process_start", process_age_seconds())
    args = parse_args()
    validate_args(args)
    timing.configure_hybrid(args, os.environ)
    if args.paired_wait_blocks and (
            args.paired_wait_blocks < 0 or args.mode != "timing" or
            args.hbf_timing_model != "fast" or not args.warmup_native or
            not args.warmup_requests or args.request_accounting or
            os.environ.get("HBFSIM_FAST_IMPL") != "settle" or
            os.environ.get("HBFSIM_FAST_SETTLE_MODE") == "accumulate" or
            args.placement not in ("daisy-chain", "side-by-side", "interleaved", "hbf-only")):
        raise SystemExit("--paired-wait-blocks requires a local FAST settle placement, "
                         "native warmup and no request accounting")
    if args.placement:
        os.environ["HBFSIM_PLACEMENT"] = args.placement
        if args.hbf_timing_model == "fast":
            os.environ["HBFSIM_FAST_PROFILE"] = args.profile
        else:
            os.environ["HBFSIM_FAST_IMPL"] = "helper"
            os.environ.pop("HBFSIM_FAST_PROFILE", None)
    weight_policy = resolve_weight_policy(args)
    if args.mode == "timing":
        configure_instrumentation_policy(weight_policy)
    report = pathlib.Path(args.report_dir).resolve()
    cache = configure_environment(report)
    manifest = base_manifest(args, cache)
    manifest["weight_binding"] = weight_policy
    if args.dry_run:
        manifest["phases"] = phases.as_dict()
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0

    model_path = pathlib.Path(args.model).resolve()
    prompts = deterministic_prompts(
        args.num_prompts, args.input_len, model_vocab_size(model_path), args.seed
    )
    load_format = "safetensors"
    loader_extra = None
    triton_binder = None
    timing_enabled = (
        args.mode == "timing" and weight_policy["selection"] != "off")
    fast = timing_enabled and args.hbf_timing_model == "fast"
    needs_settle = fast and fast_settle_expected()
    settle_path = report / "fast-settle-report.json"
    output_path = report / "result.json"
    if needs_settle:
        # A successful close can still leave no report. Preserve old evidence
        # outside the two paths that identify the current run.
        old = [p for p in (output_path, settle_path) if p.is_file() or p.is_symlink()]
        if old:
            previous = pathlib.Path(tempfile.mkdtemp(prefix="previous-", dir=report))
            for path in old:
                path.rename(previous / path.name)
    with phases.measure("imports"), suppress_static_fatbin_scan(enabled=timing_enabled):
        if timing_enabled:
            import hbfsim_loader
            import triton_binding

            hbfsim_loader.register()
            triton_binder = triton_binding.install_triton_binding(
                report,
                required=(weight_policy["legacy"] or
                          weight_policy["instrumentation_policy"] == "strict"),
                required_names=(
                    ("fused_moe_kernel",) if weight_policy["legacy"] else None
                ),
            )
            load_format = "hbfsim"
            loader_extra = timing_loader_extra(args, report, weight_policy)
        elif args.mode == "timing":
            manifest["instrumentation_status"] = "DISABLED_NATIVE"

        from vllm import LLM, SamplingParams
        from vllm.engine.arg_utils import EngineArgs

    engine_args = {
        "model": str(model_path),
        "tokenizer": str(pathlib.Path(args.tokenizer or args.model).resolve()),
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "enforce_eager": not args.cuda_graphs,
        "seed": args.seed,
        "disable_log_stats": True,
        "enable_prefix_caching": False,
        "attention_backend": "FLASHINFER",
        "load_format": load_format,
    }
    if args.cuda_graphs:
        engine_args["compilation_config"] = {
            "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [args.num_prompts],
        }
    engine_arg_parameters = inspect.signature(EngineArgs).parameters
    if "moe_backend" in engine_arg_parameters:
        engine_args["moe_backend"] = args.moe_backend
        manifest["moe_backend_control"] = "EXPLICIT_ENGINE_ARGUMENT"
    else:
        manifest["moe_backend_control"] = (
            "VLLM_0_15_DEFAULT_TRITON_RUNTIME_BINDING_REQUIRED"
        )
    if loader_extra is not None:
        engine_args["model_loader_extra_config"] = loader_extra
    time_model_load(phases)
    started = time.perf_counter()
    llm = LLM(**engine_args)
    loaded = time.perf_counter()
    phases.add("init_engine", (loaded - started) - phases.seconds["weight_load"] -
               phases.seconds["registration"])
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.output_len,
        ignore_eos=True,
        seed=args.seed,
    )
    warmup_token_ids, warmup_seconds, warmup_wait_stats, arm_seconds = warm_up_then_arm(
        llm, prompts, sampling, args.warmup_requests, timing_enabled,
        timing_enabled and args.warmup_native, triton_binder)
    phases.add("registration", arm_seconds)
    if args.cuda_graphs and timing_enabled and args.warmup_native:
        with phases.measure("registration"):
            manifest["recaptured_decode_graphs"] = llm.collective_rpc(
                recapture_decode_graphs)[0]

    accounting = None
    accounting_snapshot = None
    if args.request_accounting:
        accounting = GateRequestAccounting(
            args.eval_delay_ns, args.eval_trace_capacity
        )
        accounting.begin(args.accounting_epoch)
    outputs = None
    request_error = None
    request_error_traceback = None
    snapshot_error = None
    wait_before = timing_wait_stats() if timing_enabled else None
    generation_started = time.perf_counter()
    try:
        outputs = llm.generate(prompts, sampling, use_tqdm=True)
    except BaseException as error:
        request_error = error
        request_error_traceback = traceback.format_exc()
    finally:
        if accounting is not None:
            try:
                accounting_snapshot = accounting.snapshot()
            except BaseException as error:
                snapshot_error = error
                accounting.abort()
    finished = time.perf_counter()
    wait_stats = (wait_stats_delta(wait_before, timing_wait_stats())
                  if timing_enabled else None)
    if request_error is not None or snapshot_error is not None:
        failure = dict(manifest)
        failure.update({
            "request_terminal_status": "failed",
            "request_error": repr(request_error) if request_error else None,
            "request_traceback": request_error_traceback,
            "snapshot_error": repr(snapshot_error) if snapshot_error else None,
            "access_accounting": accounting_snapshot,
            "warmup_output_token_ids": warmup_token_ids,
            "warmup_seconds": warmup_seconds,
            "generation_seconds_before_failure": finished - generation_started,
            "scientific_status": "FAILED_REQUEST" if request_error else "INCOMPLETE",
        })
        (report / "request_failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n"
        )
        if request_error is not None:
            raise request_error
        raise snapshot_error
    assert outputs is not None
    token_ids = [list(output.outputs[0].token_ids) for output in outputs]
    token_payload = json.dumps(token_ids, separators=(",", ":")).encode()
    output_tokens = sum(len(tokens) for tokens in token_ids)
    prompt_tokens = sum(len(prompt["prompt_token_ids"]) for prompt in prompts)
    generation_seconds = finished - generation_started
    manifest.update({
        "load_seconds": loaded - started,
        "generation_seconds": generation_seconds,
        "warmup_seconds": warmup_seconds,
        "warmup_wait_stats": warmup_wait_stats,
        "requests_per_second": args.num_prompts / generation_seconds,
        "total_tokens_per_second": (
            prompt_tokens + output_tokens
        ) / generation_seconds,
        "output_tokens_per_second": output_tokens / generation_seconds,
        "prompt_token_ids": [prompt["prompt_token_ids"] for prompt in prompts],
        "output_token_ids": token_ids,
        "output_token_ids_sha256": hashlib.sha256(token_payload).hexdigest(),
        "warmup_output_token_ids": warmup_token_ids,
        "request_terminal_status": "success",
        "access_accounting": accounting_snapshot,
        "wait_stats": wait_stats,
        "triton_exact_bindings": (
            triton_binder.bound_count if triton_binder is not None else 0
        ),
    })
    access_status = None
    eval_status = None
    if accounting_snapshot is not None:
        access_status = accounting_snapshot.get("access", {}).get("status")
        eval_status = accounting_snapshot.get("eval_delay", {}).get("status")
    complete = accounting_snapshot is None or (
        access_status == "COMPLETE" and
        (args.eval_delay_ns < 0 or eval_status == "COMPLETE")
    )
    if args.paired_wait_blocks:
        from paired_wait import run_blocks
        manifest["paired_wait"] = run_blocks(
            llm, prompts, sampling, token_ids, report, args.paired_wait_blocks)
    elif fast:
        # Close while the CUDA context is alive, before reporting success.
        # Paired comparisons close and check each session in run_blocks.
        with phases.measure("teardown"):
            try:
                hbfsim_loader.single_timing_session().close()
                if needs_settle:
                    check_settle_report(settle_path)
            except (OSError, RuntimeError, ValueError) as error:
                if not needs_settle:
                    raise
                complete = False
                manifest["fast_settle_report_error"] = str(error)
    manifest["scientific_status"] = "COMPLETE" if complete else "INCOMPLETE"
    phases.add("warmup", warmup_seconds)
    phases.add("request", generation_seconds)
    manifest["phases"] = phases.as_dict()
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if not complete:
        raise SystemExit(70)
    with phases.measure("teardown"):
        del outputs
        del llm
        gc.collect()
    # Same result with the teardown time filled in.
    manifest["phases"] = phases.as_dict()
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())