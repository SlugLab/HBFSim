#!/usr/bin/env python3
"""Generate HBFSim timing profiles for the HBF architecture comparison.

One profile per architecture is written to configs/profiles/arch/<arch>.json,
plus a provenance sidecar <arch>.provenance.json and INDEX.json.  The single
parameter source is the parameter file

    scripts/eval/arch/params/architectures.json

(override with --params or HBFSIM_ARCH_PARAMS).  A parameter file that does
not exist is an error: the generator exits with status 2 and writes nothing.
When the file lacks a key, the value comes from
scripts/eval/arch/fallback_architectures.json and the provenance sidecar says
so (every fallback value is status "assumed").  --fallback-only builds the
profiles from the fallback file alone, on explicit request only.

Expected parameter schema (both files): every leaf parameter is either a raw
value or {"value", "unit", "source_key", "source_quote_or_note", "status"}.
Top-level sections: "defaults", "models", "architectures", "nvme" -- see
fallback_architectures.json for the exact keys.

Profile JSON keys follow the per-pool format that src/profile/profile.cpp
parses (described in docs/reference/arch-pools.md):
  pools: [{id, kind, read_latency_ns, bandwidth_bytes_per_s, stacks, page_bytes,
           link: {rtt_ns, bandwidth_bytes_per_s, shared_with_native}}]
  hbm_cache: {bytes, page_bytes, ways, policy}
  charge_filter: "none" | "per_launch_page"
pools[].bandwidth_bytes_per_s is the pool aggregate (stacks x per-stack).
The legacy single-pool keys (read_latency_ns, aggregate_bandwidth_bytes_per_s,
hbm_cache_bytes, ...) are filled too, so that a build without per-pool support
(origin/main) still loads the file: legacy read latency = pool latency + link
RTT, legacy bandwidth = min(pool, link).  That fallback is an approximation
and is recorded in hbfsim_arch.legacy_approximation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import placement  # noqa: E402
DEFAULT_PARAMS = HERE / "params" / "architectures.json"
FALLBACK_PARAMS = HERE / "fallback_architectures.json"
DEFAULT_OUT = REPO / "configs" / "profiles" / "arch"

# Architecture ids, in the order the results are plotted.
LEGACY_IDS = ("a0", "a1", "a2", "a3", "a4-pcie", "a4-nvlink",
            "nvme-1x20", "nvme-4x20", "nvme-1x100")
ARCH_IDS = LEGACY_IDS + ("a4-interleaved", "a5-hbf-pool")
CACHED_KINDS = {"hbm_cached", "off_package", "nvme"}
# Legacy MQSim geometry copied from configs/profiles/nominal.json; it only has
# to divide capacity_bytes (src/profile/profile.cpp calculate_blocks_per_plane).
LEGACY_GEOMETRY = {
    "channels": 32, "dies_per_channel": 8, "planes_per_die": 4,
    "pages_per_block": 256, "channel_width_bits": 8,
    "channel_transfer_rate_mtps": 1600,
}
EQ1_LATENCIES_US = (2, 10, 20, 50)
EQ1_BANDWIDTH = 10 ** 15  # 1 PB/s: 4 KiB transfer ~4 ps, so EQ1 isolates latency


def _portable(path: pathlib.Path) -> str:
    """Host-independent name for a recorded source: repo-relative inside this
    repository, otherwise the file name.  The sha256 next to it pins the
    content."""
    path = pathlib.Path(path).resolve()
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return path.name


class ParamError(ValueError):
    pass


def load_params(path: str | os.PathLike | None = None,
                fallback_only: bool = False) -> tuple[dict, dict]:
    """Return (merged params, source info).  The params file wins key by key.

    A parameter file that does not exist is an error (ParamError).  Profiles
    built from the fallback values alone are produced only when the caller
    asks for them with fallback_only=True (command line: --fallback-only).
    """
    fallback = json.loads(FALLBACK_PARAMS.read_text())
    info = {"fallback": _portable(FALLBACK_PARAMS), "fallback_sha256": _sha(FALLBACK_PARAMS),
            "params": None, "params_sha256": None}
    if fallback_only:
        if path is not None:
            raise ParamError("a parameter file and fallback_only exclude each other")
        return _mark(fallback, "fallback"), info
    chosen = pathlib.Path(path or os.environ.get("HBFSIM_ARCH_PARAMS") or DEFAULT_PARAMS)
    if not chosen.is_file():
        raise ParamError(f"parameter file not found: {chosen} "
                         "(pass --params FILE, or --fallback-only to use only the assumed fallback values)")
    primary = json.loads(chosen.read_text())
    info["params"] = _portable(chosen)
    info["params_sha256"] = _sha(chosen)
    if is_params_table(primary):
        info["schema"] = "params_table_v1"
        primary = from_params_table(primary)
    else:
        info["schema"] = "internal_v1"
    return _merge(_mark(fallback, "fallback"), _mark(primary, "params")), info


# Parameter-table schema (the shape of params/architectures.json): a flat
# "params" table of named values and an "architectures" map keyed by the
# display labels below.
ARCH_KEYS_BY_LABEL = {"A0": "a0", "A1": "a1", "A2": "a2", "A3": "a3",
                     "A4-PCIe": "a4-pcie", "A4-NVLink": "a4-nvlink",
                     "A4-Interleaved": "a4-interleaved", "A5-HBF-Pool": "a5-hbf-pool",
                     "NVMe-1x20": "nvme-1x20", "NVMe-4x20": "nvme-4x20",
                     "NVMe-1x100": "nvme-1x100"}
MODEL_KEYS_BY_LABEL = {"Qwen3-30B": "qwen3-30b", "OLMoE-1B-7B": "olmoe-1b-7b"}


def is_params_table(doc: dict) -> bool:
    """True for {"params": {...}, "architectures": {"A1": ...}}."""
    return isinstance(doc.get("params"), dict) and any(
        key in ARCH_KEYS_BY_LABEL for key in doc.get("architectures", {}))


def _leaf(params: dict, key: str, scale: float = 1.0, unit: str | None = None) -> dict | None:
    node = params.get(key)
    if node is None:
        return None
    value = node.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and scale != 1.0:
        value = int(round(value * scale))
    source = node.get("source") or {}
    note = node.get("note") or source.get("quote") or ""
    return {"value": value, "unit": unit or node.get("unit"),
            "source_key": f"params:{key}" + (f" ({source.get('url') or source.get('path')})"
                                                     if source.get("url") or source.get("path") else ""),
            "source_quote_or_note": note, "status": node.get("status", "assumed")}


def from_params_table(doc: dict) -> dict:
    """Translate a parameter-table file into this generator's schema.

    Keys the table does not define are left out, so the fallback file fills them
    (and the provenance sidecar then says origin=fallback, status=assumed).
    """
    p = doc["params"]
    out: dict[str, Any] = {"defaults": {}, "models": {}, "architectures": {},
                           "nvme": {"variants": {}}}
    d = out["defaults"]
    for target, key, scale, unit in (
            ("page_bytes", "hbf_page_bytes", 1.0, None),
            ("hbf_read_latency_ns", "hbf_read_latency", 1e9, "ns"),
            ("hbf_stack_capacity_bytes", "hbf_cube_capacity", 1.0, None),
            ("hbm_budget_fraction", "hbm_budget_default", 1.0, None)):
        leaf = _leaf(p, key, scale, unit)
        if leaf is not None:
            d[target] = leaf
    grade = (p.get("hbf_grade_default") or {}).get("value")
    if grade and _leaf(p, f"hbf_bw_{grade}") is not None:
        leaf = _leaf(p, f"hbf_bw_{grade}")
        leaf["source_quote_or_note"] = f"default speed grade {grade} (params:hbf_grade_default); " + \
            leaf["source_quote_or_note"]
        d["hbf_per_stack_bandwidth_bytes_per_s"] = leaf
    stacks = _leaf(p, "hbf_stacks_default")
    gpu_bw = _leaf(p, "gpu_mem_bw")
    for name, arch_id in ARCH_KEYS_BY_LABEL.items():
        entry = doc["architectures"].get(name)
        if entry is None or arch_id == "a0":
            continue
        if arch_id.startswith("nvme-"):
            variant: dict[str, Any] = {"drives": int(entry.get("drives", 1))}
            if entry.get("drive_bw") and _leaf(p, entry["drive_bw"]) is not None:
                variant["per_drive_bandwidth_bytes_per_s"] = _leaf(p, entry["drive_bw"])
            if entry.get("link") and _leaf(p, entry["link"]) is not None:
                variant["link_bandwidth_bytes_per_s"] = _leaf(p, entry["link"])
            out["nvme"]["variants"][arch_id] = variant
            continue
        arch: dict[str, Any] = {"pool": {}}
        if arch_id == "a4-interleaved":
            for field, key in (("stacks", "interleaved_stacks"),
                               ("per_stack_bandwidth_bytes_per_s", "tsv_peak_per_stack"),
                               ("native_tsv_utilization", "native_tsv_utilization")):
                if (leaf := _leaf(p, key)) is not None:
                    arch["pool"][field] = leaf
        elif stacks is not None:
            arch["pool"]["stacks"] = stacks
        link: dict[str, Any] = {}
        if entry.get("far") == "hbf_onpkg_chain" and gpu_bw is not None:
            # chained behind HBM: read bandwidth = min(HBF, GPU memory bandwidth)
            link["cap_bytes_per_s"] = gpu_bw
        if entry.get("link") and _leaf(p, entry["link"]) is not None:
            link["bandwidth_bytes_per_s"] = _leaf(p, entry["link"])
        if entry.get("rtt") and _leaf(p, entry["rtt"], 1e9, "ns") is not None:
            link["rtt_ns"] = _leaf(p, entry["rtt"], 1e9, "ns")
        if link:
            arch["link"] = link
        out["architectures"][arch_id] = arch
    latency = _leaf(p, "nvme_read_latency", 1e9, "ns")
    if latency is not None:
        out["nvme"]["read_latency_ns"] = latency
    for name, model_id in MODEL_KEYS_BY_LABEL.items():
        model = (doc.get("models") or {}).get(name)
        if model and (model.get("check") or {}).get("total_bytes_expected"):
            check = model["check"]
            out["models"][model_id] = {"hf_id": model.get("hf_id"), "total_weight_bytes": {
                "value": int(check["total_bytes_expected"]), "unit": "B",
                "source_key": f"params:models.{name}.check", "status": "measured",
                "source_quote_or_note": check.get("source", "")}}
    return out


def _sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_param(node: Any) -> bool:
    return isinstance(node, dict) and "value" in node


def _mark(node: Any, origin: str) -> Any:
    if _is_param(node):
        result = dict(node)
        result["origin"] = origin
        return result
    if isinstance(node, dict):
        return {key: _mark(value, origin) for key, value in node.items()}
    if isinstance(node, (int, float, str, bool)) or node is None:
        return node
    return copy.deepcopy(node)


def _merge(base: Any, top: Any) -> Any:
    if isinstance(base, dict) and isinstance(top, dict) and not _is_param(top):
        result = dict(base)
        for key, value in top.items():
            result[key] = _merge(base.get(key), value) if key in base else value
        return result
    return top


def pv(node: Any, default: Any = ParamError) -> Any:
    """Value of a parameter leaf (dict with value, or raw)."""
    if _is_param(node):
        return node["value"]
    if node is None:
        if default is ParamError:
            raise ParamError("missing parameter")
        return default
    return node


def prov(node: Any, field: str) -> dict:
    if _is_param(node):
        return {"field": field, "value": node.get("value"), "unit": node.get("unit"),
                "status": node.get("status", "assumed"),
                "source_key": node.get("source_key"),
                "note": node.get("source_quote_or_note"),
                "origin": node.get("origin", "params")}
    return {"field": field, "value": node, "status": "assumed",
            "note": "raw value without provenance record", "origin": "unknown"}


def arch_spec(params: dict, arch_id: str) -> dict:
    """Uniform view of one architecture (NVMe variants folded in)."""
    if arch_id.startswith("nvme-"):
        nvme = params["nvme"]
        variant = nvme["variants"][arch_id]
        return {"id": arch_id, "name": variant["name"], "label": variant["label"],
                "kind": "nvme", "nvme": nvme, "variant": variant}
    spec = dict(params["architectures"][arch_id])
    spec["id"] = arch_id
    return spec


def model_bytes(params: dict, model: str) -> tuple[int, dict]:
    node = params["models"][model]["total_weight_bytes"]
    return int(pv(node)), prov(node, f"models.{model}.total_weight_bytes")


def build_profile(arch_id: str, params: dict, model: str = "qwen3-30b",
                  overrides: dict | None = None) -> tuple[dict, dict]:
    """Return (profile, provenance) for one architecture.

    overrides (EQ4/EQ5 sweeps): read_latency_ns, per_stack_bandwidth_bytes_per_s,
    stacks, link_bandwidth_bytes_per_s, link_rtt_ns, hbm_budget_fraction.
    """
    if arch_id not in ARCH_IDS:
        raise ParamError(f"unknown architecture {arch_id}")
    overrides = dict(overrides or {})
    unknown = set(overrides) - {"read_latency_ns", "per_stack_bandwidth_bytes_per_s",
                                "stacks", "link_bandwidth_bytes_per_s", "link_rtt_ns",
                                "hbm_budget_fraction", "native_tsv_utilization"}
    if unknown:
        raise ParamError(f"unknown overrides {sorted(unknown)}")
    d = params["defaults"]
    spec = arch_spec(params, arch_id)
    if "native_tsv_utilization" in overrides and spec["kind"] != "interleaved":
        raise ParamError("native_tsv_utilization requires an interleaved pool")
    records: list[dict] = []

    def take(node: Any, field: str, key: str | None = None) -> Any:
        if key is not None and key in overrides:
            records.append({"field": field, "value": overrides[key], "status": "assumed",
                            "note": "sweep override", "origin": "override"})
            return overrides[key]
        records.append(prov(node, field))
        return pv(node)

    time_scale = int(take(d["time_scale"], "time_scale"))
    budget_fraction = (0.0 if spec["kind"] == "hbf_only" else
                       float(take(d["hbm_budget_fraction"], "hbm_budget_fraction",
                                  "hbm_budget_fraction")))
    if not 0.0 <= budget_fraction <= 1.0:
        raise ParamError("hbm_budget_fraction must be in [0, 1]")
    weights, weights_prov = model_bytes(params, model)
    records.append(weights_prov)
    budget_bytes = int(weights * budget_fraction)

    kind = spec["kind"]
    pools: list[dict] = []
    if kind == "native":
        page = int(take(d["page_bytes"], "page_bytes"))
        latency = int(pv(d["hbf_read_latency_ns"]))
        aggregate = int(pv(d["hbf_per_stack_bandwidth_bytes_per_s"]))
        capacity = 1 << 40
        link = None
    elif kind == "nvme":
        nvme, variant = spec["nvme"], spec["variant"]
        page = int(take(nvme["page_bytes"], "nvme.page_bytes"))
        latency = int(take(nvme["read_latency_ns"], "nvme.read_latency_ns", "read_latency_ns"))
        drives = int(variant["drives"])
        per_drive = int(take(variant["per_drive_bandwidth_bytes_per_s"],
                             f"nvme.{arch_id}.per_drive_bandwidth", "per_stack_bandwidth_bytes_per_s"))
        aggregate = drives * per_drive
        capacity = drives * int(take(nvme["drive_capacity_bytes"], "nvme.drive_capacity_bytes"))
        link_bw = aggregate
        if "link_bandwidth_bytes_per_s" in overrides:
            link_bw = int(overrides["link_bandwidth_bytes_per_s"])
        elif "link_bandwidth_bytes_per_s" in variant:
            link_bw = int(take(variant["link_bandwidth_bytes_per_s"], f"nvme.{arch_id}.link_bandwidth"))
        link = {"rtt_ns": 0, "bandwidth_bytes_per_s": link_bw, "shared_with_native": False}
        records.append({"field": "nvme.link.rtt_ns", "value": 0, "status": "assumed", "origin": "generator",
                        "note": "drive read latency already includes the drive's PCIe traversal"})
        pools.append({"id": 0, "kind": "nvme", "read_latency_ns": latency,
                      "bandwidth_bytes_per_s": aggregate, "stacks": drives,
                      "page_bytes": page, "link": link})
    else:
        pool = spec["pool"]
        page = int(take(d["page_bytes"], "page_bytes"))
        latency = int(take(pool.get("read_latency_ns", d["hbf_read_latency_ns"]),
                           f"{arch_id}.read_latency_ns", "read_latency_ns"))
        stacks = int(take(pool["stacks"], f"{arch_id}.stacks", "stacks"))
        per_stack = int(take(pool.get("per_stack_bandwidth_bytes_per_s",
                                      d["hbf_per_stack_bandwidth_bytes_per_s"]),
                             f"{arch_id}.per_stack_bandwidth_bytes_per_s",
                             "per_stack_bandwidth_bytes_per_s"))
        aggregate = stacks * per_stack
        capacity = stacks * int(take(pool.get("stack_capacity_bytes", d["hbf_stack_capacity_bytes"]),
                                     f"{arch_id}.stack_capacity_bytes"))
        link = None
        if "link" in spec:
            raw = spec["link"]
            link_bw = take(raw["bandwidth_bytes_per_s"], f"{arch_id}.link.bandwidth_bytes_per_s",
                           "link_bandwidth_bytes_per_s")
            link_bw = aggregate if link_bw is None else int(link_bw)
            if "cap_bytes_per_s" in raw and "link_bandwidth_bytes_per_s" not in overrides:
                link_bw = min(link_bw, int(take(raw["cap_bytes_per_s"], f"{arch_id}.link.cap_bytes_per_s")))
            link = {
                "rtt_ns": int(take(raw["rtt_ns"], f"{arch_id}.link.rtt_ns", "link_rtt_ns")),
                "bandwidth_bytes_per_s": int(link_bw),
                "shared_with_native": bool(take(raw["shared_with_native"],
                                                f"{arch_id}.link.shared_with_native")),
            }
        entry = {"id": 0, "kind": pool["kind"], "read_latency_ns": latency,
                 "bandwidth_bytes_per_s": aggregate, "stacks": stacks, "page_bytes": page}
        if kind == "interleaved":
            entry["native_tsv_utilization"] = take(pool["native_tsv_utilization"],
                                                   f"{arch_id}.native_tsv_utilization",
                                                   "native_tsv_utilization")
        if link is not None:
            entry["link"] = link
        pools.append(entry)

    cached = kind in CACHED_KINDS
    legacy_latency = latency + (link["rtt_ns"] if link else 0)
    legacy_bw = min(aggregate, link["bandwidth_bytes_per_s"]) if link else aggregate
    cache_bytes = (budget_bytes // page) * page if cached else 0
    profile: dict[str, Any] = {
        "name": f"arch-{arch_id}",
        "capacity_bytes": capacity,
        "page_bytes": page,
        "read_latency_ns": legacy_latency,
        "program_latency_ns": int(take(d["hbf_program_latency_ns"], "program_latency_ns")),
        **LEGACY_GEOMETRY,
        "queue_depth": int(take(d["queue_depth"], "queue_depth")),
        "aggregate_bandwidth_bytes_per_s": legacy_bw,
        "hbm_cache_bytes": cache_bytes,
        "reference_sample_rate": 0.01,
        "reference_warmup_requests": 1024,
        "time_scale": time_scale,
        "timing_tolerance_ns": 10000,
        "pools": pools,
        # The runtime parser rejects an empty "pools" array and a charge_filter other
        # than "none" without pools, so the native reference carries neither.
        "charge_filter": ("none" if kind == "native"
                          else str(take(d["charge_filter"], "charge_filter"))),
    }
    if not pools:
        del profile["pools"]
    if cached:
        profile["hbm_cache"] = {
            "bytes": cache_bytes, "page_bytes": page,
            "ways": int(take(d["hbm_cache_ways"], "hbm_cache.ways")),
            "policy": str(take(d["hbm_cache_policy"], "hbm_cache.policy")),
        }
    profile["hbfsim_arch"] = {
        "id": arch_id, "name": spec["name"], "label": spec["label"], "kind": kind,
        "model": model, "hbm_budget_fraction": budget_fraction,
        "hbm_budget_bytes": budget_bytes,
        "native_reference": kind == "native",
        "legacy_approximation": {
            "read_latency_ns": "pool read_latency_ns + link rtt_ns",
            "aggregate_bandwidth_bytes_per_s": "min(pool, link)",
            "valid": "only as a single-pool approximation on builds without per-pool support",
        },
        "overrides": overrides,
    }
    validate_profile(profile)
    statuses = {r.get("status", "assumed") for r in records}
    provenance = {"arch": arch_id, "model": model, "records": records,
                  "status": "assumed" if "assumed" in statuses else "spec_vendor_measured"}
    return profile, provenance


def validate_profile(profile: dict) -> None:
    """Python mirror of src/profile/profile.cpp validate_profile and the per-pool keys."""
    page = profile["page_bytes"]
    if page < 512 or page & (page - 1):
        raise ParamError("page_bytes must be a power of two >= 512")
    for key in ("capacity_bytes", "read_latency_ns", "program_latency_ns", "queue_depth",
                "aggregate_bandwidth_bytes_per_s", "time_scale", *LEGACY_GEOMETRY):
        if int(profile[key]) <= 0:
            raise ParamError(f"{key} must be positive")
    if profile["hbm_cache_bytes"] > profile["capacity_bytes"]:
        raise ParamError("hbm_cache_bytes must not exceed capacity_bytes")
    denominator = page * profile["channels"] * profile["dies_per_channel"] * \
        profile["planes_per_die"] * profile["pages_per_block"]
    if profile["capacity_bytes"] % denominator:
        raise ParamError("capacity geometry must contain an integral number of blocks per plane")
    if profile["charge_filter"] not in ("none", "per_launch_page"):
        raise ParamError("charge_filter must be none or per_launch_page")
    if "pools" in profile and not profile["pools"]:
        raise ParamError("pools must be a non-empty array of at most 8 pools")
    if not profile.get("pools"):
        if profile["charge_filter"] != "none":
            raise ParamError("charge_filter requires pools")
        if "hbm_cache" in profile:
            raise ParamError("hbm_cache requires pools")
    for pool in profile.get("pools", []):
        for key in ("id", "kind", "read_latency_ns", "bandwidth_bytes_per_s", "stacks", "page_bytes"):
            if key not in pool:
                raise ParamError(f"pool lacks {key}")
        if pool["kind"] not in ("hbf", "nvme", "link_remote"):
            raise ParamError("pool kind must be hbf|nvme|link_remote")
        if "native_tsv_utilization" in pool:
            u = pool["native_tsv_utilization"]
            if type(u) not in (int, float) or not 0 <= u < 1:
                raise ParamError("native_tsv_utilization must be in [0, 1)")
        if "link" in pool and set(pool["link"]) != {"rtt_ns", "bandwidth_bytes_per_s", "shared_with_native"}:
            raise ParamError("link keys must be rtt_ns, bandwidth_bytes_per_s, shared_with_native")
    if "hbm_cache" in profile:
        cache = profile["hbm_cache"]
        if set(cache) != {"bytes", "page_bytes", "ways", "policy"}:
            raise ParamError("hbm_cache keys must be bytes, page_bytes, ways, policy")
        if cache["bytes"] % cache["page_bytes"]:
            raise ParamError("hbm_cache.bytes must be a multiple of page_bytes")


def build_eq1_profile(latency_us: int) -> dict:
    """Latency-only FAST profile for the EQ1 microkernel (4 KiB, time_scale 1)."""
    latency = int(latency_us * 1000)
    profile = {
        "name": f"eq1-L{latency_us}us", "capacity_bytes": 1 << 40, "page_bytes": 4096,
        "read_latency_ns": latency, "program_latency_ns": 100000, **LEGACY_GEOMETRY,
        "queue_depth": 4096, "aggregate_bandwidth_bytes_per_s": EQ1_BANDWIDTH,
        "hbm_cache_bytes": 0, "reference_sample_rate": 0.01,
        "reference_warmup_requests": 1024, "time_scale": 1, "timing_tolerance_ns": 10000,
        "pools": [{"id": 0, "kind": "hbf", "read_latency_ns": latency,
                   "bandwidth_bytes_per_s": EQ1_BANDWIDTH, "stacks": 1, "page_bytes": 4096}],
        "charge_filter": "none",
        "hbfsim_arch": {"id": f"eq1-L{latency_us}us", "kind": "eq1_latency_only",
                        "note": "bandwidth 1 PB/s and queue depth 4096 are test-fixture values chosen so the run measures latency exposure only"},
    }
    validate_profile(profile)
    return profile


def dump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def generate(out_dir: pathlib.Path, params_path: str | None = None,
             model: str = "qwen3-30b", eq1: bool = True,
             fallback_only: bool = False, option: str | None = None) -> dict[pathlib.Path, str]:
    params, info = load_params(params_path, fallback_only=fallback_only)
    files: dict[pathlib.Path, str] = {}
    index = {"generator": "scripts/eval/arch/gen_profiles.py", "model": model,
             "params_source": info, "profiles": {}}
    for arch_id in ((placement.PROFILES[option],) if option else ARCH_IDS):
        profile, provenance = build_profile(arch_id, params, model)
        provenance["params_source"] = info
        path = out_dir / f"{arch_id}.json"
        files[path] = dump(profile)
        files[out_dir / f"{arch_id}.provenance.json"] = dump(provenance)
        index["profiles"][arch_id] = {
            "file": path.name, "sha256": hashlib.sha256(files[path].encode()).hexdigest(),
            "status": provenance["status"]}
    if eq1 and not option:
        for latency in EQ1_LATENCIES_US:
            files[out_dir / "eq1" / f"eq1-L{latency}us.json"] = dump(build_eq1_profile(latency))
    # A selection in the checked-in tree must not truncate the full index.
    if not option or out_dir.resolve() != DEFAULT_OUT:
        files[out_dir / "INDEX.json"] = dump(index)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--params", help="parameter file (default: $HBFSIM_ARCH_PARAMS, else "
                        "scripts/eval/arch/params/architectures.json); a missing file is an error")
    source.add_argument("--fallback-only", action="store_true",
                        help="use only fallback_architectures.json (every value status 'assumed')")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default="qwen3-30b")
    parser.add_argument("--no-eq1", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="exit 1 if files on disk differ from what would be generated")
    args = placement.parse(parser, argv)
    try:
        files = generate(args.out_dir, args.params, args.model, eq1=not args.no_eq1,
                         fallback_only=args.fallback_only, option=args.placement)
    except ParamError as error:
        print(f"gen_profiles: error: {error}", file=sys.stderr)
        return 2
    if args.check:
        stale = [str(p) for p, text in files.items()
                 if not p.is_file() or p.read_text() != text]
        if stale:
            print("stale profiles:\n  " + "\n  ".join(stale), file=sys.stderr)
            return 1
        print(f"{len(files)} profile files up to date")
        return 0
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    print(f"wrote {len(files)} files to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
