"""Tests for scripts/eval/arch/gen_profiles.py.

Requirement: one timing profile per architecture in the per-pool format of
docs/reference/arch-pools.md, built from the parameter file with a provenance
record for every value.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import gen_profiles as gp  # noqa: E402

QWEN_BYTES = 61064245248


@pytest.fixture()
def params():
    merged, _ = gp.load_params(fallback_only=True)
    return merged


def test_every_architecture_has_a_profile_with_per_pool_keys(params):
    for arch in gp.ARCH_IDS:
        profile, provenance = gp.build_profile(arch, params)
        assert "charge_filter" in set(profile)
        assert ("pools" in profile) == (arch != "a0")
        assert profile["charge_filter"] in ("none", "per_launch_page")
        for pool in profile.get("pools", []):
            assert set(pool) - {"link", "native_tsv_utilization"} == {"id", "kind", "read_latency_ns",
                                            "bandwidth_bytes_per_s", "stacks", "page_bytes"}
        assert provenance["records"], arch


def test_a0_is_native_without_pools(params):
    profile, _ = gp.build_profile("a0", params)
    # The runtime profile parser (src/profile/profile.cpp) rejects "pools": []
    # and a charge_filter without pools.
    assert "pools" not in profile
    assert profile["charge_filter"] == "none"
    assert profile["hbfsim_arch"]["native_reference"] is True
    assert "hbm_cache" not in profile


def test_only_cached_architectures_carry_an_hbm_cache(params):
    cached = {"a1", "a5-hbf-pool", "a4-pcie", "a4-nvlink", "nvme-1x20", "nvme-4x20", "nvme-1x100"}
    for arch in gp.ARCH_IDS:
        profile, _ = gp.build_profile(arch, params)
        assert ("hbm_cache" in profile) == (arch in cached), arch


def test_hbm_cache_is_half_the_model_rounded_to_pages(params):
    profile, _ = gp.build_profile("a1", params, model="qwen3-30b")
    page = profile["hbm_cache"]["page_bytes"]
    assert profile["hbm_cache"]["bytes"] == (QWEN_BYTES // 2 // page) * page
    assert profile["hbm_cache_bytes"] == profile["hbm_cache"]["bytes"]


def test_side_by_side_budget_is_recorded_for_the_adapter(params):
    profile, _ = gp.build_profile("a2", params, model="qwen3-30b")
    assert profile["hbfsim_arch"]["hbm_budget_bytes"] == QWEN_BYTES // 2
    assert profile["hbm_cache_bytes"] == 0


def test_hbf_only_has_no_hbm_budget(params):
    profile, _ = gp.build_profile("a3", params)
    arch = profile["hbfsim_arch"]
    assert arch["hbm_budget_fraction"] == arch["hbm_budget_bytes"] == 0


def test_legacy_single_pool_fields_approximate_link_and_pool(params):
    profile, _ = gp.build_profile("a4-pcie", params)
    pool = profile["pools"][0]
    link = pool["link"]
    assert profile["read_latency_ns"] == pool["read_latency_ns"] + link["rtt_ns"]
    assert profile["aggregate_bandwidth_bytes_per_s"] == min(
        pool["bandwidth_bytes_per_s"], link["bandwidth_bytes_per_s"])


def test_nvme_array_bandwidth_is_drives_times_per_drive(params):
    profile, _ = gp.build_profile("nvme-4x20", params)
    assert profile["pools"][0]["bandwidth_bytes_per_s"] == 4 * 20_000_000_000
    assert profile["pools"][0]["kind"] == "nvme"


def test_pool_bandwidth_is_stacks_times_per_stack(params):
    profile, _ = gp.build_profile("a3", params)
    pool = profile["pools"][0]
    per_stack = gp.pv(params["defaults"]["hbf_per_stack_bandwidth_bytes_per_s"])
    assert pool["bandwidth_bytes_per_s"] == pool["stacks"] * per_stack


def test_sweep_overrides_change_the_pool_and_are_recorded(params):
    profile, provenance = gp.build_profile(
        "a3", params, overrides={"read_latency_ns": 2000, "per_stack_bandwidth_bytes_per_s": 1_536_000_000_000})
    assert profile["pools"][0]["read_latency_ns"] == 2000
    assert profile["pools"][0]["bandwidth_bytes_per_s"] == profile["pools"][0]["stacks"] * 1_536_000_000_000
    assert any(r.get("origin") == "override" for r in provenance["records"])


def test_unknown_override_is_rejected(params):
    with pytest.raises(gp.ParamError):
        gp.build_profile("a3", params, overrides={"warp_speed": 9})


def test_params_file_wins_key_by_key(tmp_path):
    params_file = tmp_path / "architectures.json"
    params_file.write_text(json.dumps({"defaults": {"hbf_read_latency_ns": {
        "value": 7000, "unit": "ns", "source_key": "spec:x", "source_quote_or_note": "q",
        "status": "spec"}}}))
    merged, info = gp.load_params(params_file)
    profile, provenance = gp.build_profile("a3", merged)
    assert profile["pools"][0]["read_latency_ns"] == 7000
    record = next(r for r in provenance["records"] if r["field"] == "a3.read_latency_ns")
    assert record["origin"] == "params" and record["status"] == "spec"
    assert info["params"] == "architectures.json"  # portable name; host paths differ
    # keys the parameter file does not define still come from the fallback
    stacks = next(r for r in provenance["records"] if r["field"] == "a3.stacks")
    assert stacks["origin"] == "fallback" and stacks["status"] == "assumed"


def test_fallback_values_are_never_labelled_better_than_assumed(params):
    for arch in gp.ARCH_IDS:
        _, provenance = gp.build_profile(arch, params)
        for record in provenance["records"]:
            if record.get("origin") == "fallback" and "models." not in record["field"]:
                assert record["status"] == "assumed", record


def test_invalid_capacity_geometry_is_caught():
    profile, _ = gp.build_profile("a3", gp.load_params(fallback_only=True)[0])
    profile["capacity_bytes"] += 4096
    with pytest.raises(gp.ParamError):
        gp.validate_profile(profile)


def test_eq1_profiles_isolate_latency():
    profile = gp.build_eq1_profile(20)
    assert profile["page_bytes"] == 4096 and profile["time_scale"] == 1
    assert profile["read_latency_ns"] == 20000
    assert profile["pools"][0]["bandwidth_bytes_per_s"] >= 10 ** 15


def test_check_mode_detects_stale_files(tmp_path):
    out = tmp_path / "arch"
    assert gp.main(["--out-dir", str(out), "--fallback-only"]) == 0
    assert gp.main(["--out-dir", str(out), "--fallback-only", "--check"]) == 0
    (out / "a3.json").write_text("{}\n")
    assert gp.main(["--out-dir", str(out), "--fallback-only", "--check"]) == 1


PARAMS_TABLE_DOC = {
    "_meta": {"purpose": "fixture in the parameter-table schema of params/architectures.json"},
    "params": {
        "gpu_mem_bw": {"value": 1597000000000, "unit": "B/s", "status": "vendor", "source": {"quote": "1597 GB/s"}},
        "hbf_bw_sg1": {"value": 384000000000, "unit": "B/s per cube", "status": "spec"},
        "hbf_bw_sg2": {"value": 1536000000000, "unit": "B/s per cube", "status": "spec"},
        "hbf_bw_sg3": {"value": 3072000000000, "unit": "B/s per cube", "status": "spec"},
        "hbf_cube_capacity": {"value": 549755813888, "unit": "B", "status": "spec"},
        "hbf_page_bytes": {"value": 4096, "unit": "B", "status": "spec"},
        "hbf_read_latency": {"value": 0.00002, "unit": "s", "status": "assumed", "note": "n"},
        "hbf_stacks_default": {"value": 1, "unit": "stacks", "status": "assumed"},
        "hbf_grade_default": {"value": "sg2", "unit": "key", "status": "assumed"},
        "pcie6_x16_bw_dir": {"value": 128000000000, "unit": "B/s per direction", "status": "spec"},
        "nvlink_c2c_bw_dir": {"value": 450000000000, "unit": "B/s per direction", "status": "vendor"},
        "pcie_link_rtt": {"value": 0.000001, "unit": "s", "status": "assumed"},
        "nvlink_link_rtt": {"value": 5e-7, "unit": "s", "status": "assumed"},
        "nvme_read_latency": {"value": 0.00007, "unit": "s", "status": "vendor"},
        "nvme_drive_bw_20": {"value": 20000000000, "unit": "B/s per drive", "status": "scenario"},
        "nvme_drive_bw_100": {"value": 100000000000, "unit": "B/s per drive", "status": "scenario"},
        "hbm_budget_default": {"value": 0.5, "unit": "fraction", "status": "scenario"},
    },
    "models": {
        "Qwen3-30B": {"status": "vendor", "hf_id": "Qwen/Qwen3-30B-A3B",
                      "check": {"total_bytes_expected": 61064245248, "source": "s"}},
        "OLMoE-1B-7B": {"status": "vendor", "hf_id": "allenai/OLMoE-1B-7B-0924",
                        "check": {"total_bytes_expected": 13838323712, "source": "s"}},
    },
    "architectures": {
        "_note": "n",
        "A0": {"label": "A0 All-HBM", "hbm": "all", "far": None, "policy": "none"},
        "A1": {"label": "A1 HBM-cached HBF", "hbm": "cache", "far": "hbf_onpkg_chain", "policy": "lru_cache"},
        "A2": {"label": "A2 Side-by-side", "hbm": "static", "far": "hbf_onpkg_direct", "policy": "static_hot"},
        "A3": {"label": "A3 HBF-only", "hbm": "none", "far": "hbf_onpkg_direct", "policy": "all_far"},
        "A4-PCIe": {"label": "A4-PCIe", "hbm": "cache", "far": "hbf_offpkg", "link": "pcie6_x16_bw_dir",
                    "rtt": "pcie_link_rtt", "policy": "lru_cache"},
        "A4-NVLink": {"label": "A4-NVLink", "hbm": "cache", "far": "hbf_offpkg", "link": "nvlink_c2c_bw_dir",
                      "rtt": "nvlink_link_rtt", "policy": "lru_cache"},
        "NVMe-1x20": {"label": "NVMe-1x20", "hbm": "cache", "far": "nvme", "drives": 1,
                      "drive_bw": "nvme_drive_bw_20", "link": "pcie6_x16_bw_dir", "policy": "lru_cache"},
        "NVMe-4x20": {"label": "NVMe-4x20", "hbm": "cache", "far": "nvme", "drives": 4,
                      "drive_bw": "nvme_drive_bw_20", "link": "pcie6_x16_bw_dir", "policy": "lru_cache"},
        "NVMe-1x100": {"label": "NVMe-1x100", "hbm": "cache", "far": "nvme", "drives": 1,
                       "drive_bw": "nvme_drive_bw_100", "link": "pcie6_x16_bw_dir", "policy": "lru_cache"},
    },
}


@pytest.fixture()
def params_table(tmp_path):
    path = tmp_path / "architectures.json"
    path.write_text(json.dumps(PARAMS_TABLE_DOC))
    merged, info = gp.load_params(path)
    return merged, info


def test_params_table_schema_sets_pool_from_default_grade_and_stacks(params_table):
    merged, info = params_table
    profile, provenance = gp.build_profile("a3", merged)
    pool = profile["pools"][0]
    assert pool["stacks"] == 1 and pool["bandwidth_bytes_per_s"] == 1536000000000
    assert pool["read_latency_ns"] == 20000 and pool["page_bytes"] == 4096
    record = next(r for r in provenance["records"] if r["field"] == "a3.per_stack_bandwidth_bytes_per_s")
    assert record["status"] == "spec" and record["origin"] == "params"
    assert info["schema"] == "params_table_v1"


def test_params_table_chain_link_is_min_of_hbf_and_gpu_memory(params_table):
    profile, _ = gp.build_profile("a1", params_table[0])
    link = profile["pools"][0]["link"]
    assert link["bandwidth_bytes_per_s"] == min(1536000000000, 1597000000000)
    assert link["shared_with_native"] is True


def test_params_table_off_package_and_nvme_links(params_table):
    merged = params_table[0]
    a4, _ = gp.build_profile("a4-pcie", merged)
    assert a4["pools"][0]["link"] == {"rtt_ns": 1000, "bandwidth_bytes_per_s": 128000000000,
                                      "shared_with_native": False}
    nv, prov = gp.build_profile("nvme-4x20", merged)
    pool = nv["pools"][0]
    assert pool["read_latency_ns"] == 70000 and pool["bandwidth_bytes_per_s"] == 80000000000
    assert pool["link"]["bandwidth_bytes_per_s"] == 128000000000
    nv100, _ = gp.build_profile("nvme-1x100", merged)
    assert nv100["aggregate_bandwidth_bytes_per_s"] == 100000000000


def test_params_table_model_bytes_come_from_the_check_block(params_table):
    profile, _ = gp.build_profile("a1", params_table[0], model="olmoe-1b-7b")
    assert profile["hbfsim_arch"]["hbm_budget_bytes"] == 13838323712 // 2


def test_checked_in_profiles_match_the_generator():
    assert gp.main(["--check"]) == 0


def test_validator_mirrors_runtime_rules_for_pool_less_profiles(params):
    profile, _ = gp.build_profile("a3", params)
    bare = {k: v for k, v in profile.items() if k != "pools"}
    with pytest.raises(gp.ParamError):
        gp.validate_profile({**profile, "pools": []})
    with pytest.raises(gp.ParamError):
        gp.validate_profile({**bare, "charge_filter": "per_launch_page"})


def test_recorded_sources_are_portable_across_hosts():
    # Profiles are synced between servers through git, so recorded source paths
    # must not name the authoring host's directories.
    import json, pathlib
    index = json.loads((pathlib.Path(gp.DEFAULT_OUT) / "INDEX.json").read_text())
    src = index["params_source"]
    assert not src["fallback"].startswith("/"), src["fallback"]
    assert src["params"] is None or not src["params"].startswith("/"), src["params"]


def test_default_params_file_is_tracked_in_the_repository():
    # The default parameter file must be part of this repository, so a fresh
    # clone on any host regenerates the checked-in profiles byte for byte.
    import pathlib
    path = pathlib.Path(gp.DEFAULT_PARAMS)
    assert path.is_file(), path
    assert path.resolve().is_relative_to(pathlib.Path(gp.REPO).resolve()), path


def test_checked_in_provenance_names_no_host_directory():
    # Provenance records cite repository files and public URLs only.
    import pathlib
    for path in sorted(pathlib.Path(gp.DEFAULT_OUT).glob("*.json")):
        text = path.read_text()
        for host_dir in ("/root/", "/home/", "/tmp/"):
            assert host_dir not in text, (path.name, host_dir)

def test_missing_params_is_an_error(tmp_path):
    # A parameter file that does not exist must stop the generator.  Falling
    # back silently rebuilt every checked-in profile from the assumed values
    # once (A2 went from 1 stack at 1.536 TB/s to 6 stacks at 2.304 TB/s).
    missing = tmp_path / "missing.json"
    with pytest.raises(gp.ParamError, match="parameter file not found"):
        gp.load_params(missing)
    out = tmp_path / "arch"
    assert gp.main(["--out-dir", str(out), "--params", str(missing)]) == 2
    assert not out.exists()


def test_missing_params_named_by_the_environment_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HBFSIM_ARCH_PARAMS", str(tmp_path / "missing.json"))
    with pytest.raises(gp.ParamError, match="parameter file not found"):
        gp.load_params()


def test_fallback_only_run_must_be_requested_explicitly(tmp_path):
    merged, info = gp.load_params(fallback_only=True)
    assert info["params"] is None
    profile, provenance = gp.build_profile("a3", merged)
    assert all(r.get("origin") != "params" for r in provenance["records"])
    with pytest.raises(gp.ParamError):
        gp.load_params(tmp_path / "x.json", fallback_only=True)
    out = tmp_path / "arch"
    assert gp.main(["--out-dir", str(out), "--fallback-only"]) == 0
    assert (out / "a3.json").is_file()


INTERNAL_LABELS = re.compile(r"track ?P\b|trackP|track_p|\bHc\b|\bHh\b|PLAN|notes\s+B|standing-rule|user\s+rule")


def test_parameter_and_profile_files_carry_no_internal_labels():
    # Every source_key and note must be readable without the authors' private
    # planning notes: cite a repository file, a public document, or say
    # "assumed" in plain words.
    paths = [gp.FALLBACK_PARAMS, gp.DEFAULT_PARAMS,
             *sorted(pathlib.Path(gp.DEFAULT_OUT).glob("*.json"))]
    for path in paths:
        hits = INTERNAL_LABELS.findall(path.read_text())
        assert not hits, (path.name, sorted(set(hits)))


def test_generated_source_keys_name_the_parameter_file_not_a_team(params_table):
    _, provenance = gp.build_profile("a3", params_table[0])
    keys = [r.get("source_key") or "" for r in provenance["records"]]
    assert any(k.startswith("params:") for k in keys), keys
    assert not any(INTERNAL_LABELS.search(k) for k in keys), keys
