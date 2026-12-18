#!/usr/bin/env python3
"""CPU tests of scripts/perf/fastpath/run_tiers.py (record writer, env capture,
analytic delays) and of the phase timers of adapters/vllm/run.py.

Run: python3 -B -m unittest -v scripts/perf/fastpath/test_run_tiers.py
(ctest: fastpath_run_tiers, labels tier-fast and tier-native)."""

import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
FIXTURE = REPO / "docs/perf/access-cost-runs/7-header-copy-295047d.json"
A3 = REPO / "configs/profiles/arch/a3.json"
FLASH = REPO / "configs/profiles/hbf-flash-application16k-2tib.json"


def load_module():
    spec = importlib.util.spec_from_file_location("run_tiers", HERE / "run_tiers.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module       # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


CASE_FIELDS = ("name", "mode", "launches", "native_ms", "median_ms", "p10_ms", "p90_ms",
               "dilation", "ns_per_in_range_lane", "ns_per_out_of_range_lane", "requests",
               "charged_pages", "expected_added_ns", "measured_added_ns", "outputs_equal",
               "contended")
RECORD_FIELDS = ("schema", "tier", "package", "commit", "dirty", "build", "bpftime_build",
                 "env", "profile", "cases", "verdict")


def meta(rt, **overrides):
    values = dict(round="b0", package="i0", commit="0123456789abcdef", dirty=False,
                  build={"dir": "<scratch>/build/i0/fast", "cmake_flags": {}, "build_type": ""},
                  bpftime_build="<scratch>/build/int-w2/bpftime",
                  env={"gpu": "NVIDIA RTX PRO 6000", "compute_apps": ""})
    values.update(overrides)
    return rt.RecordMeta(**values)


class MicroRecordTest(unittest.TestCase):
    def setUp(self):
        self.rt = load_module()
        self.runner = json.loads(FIXTURE.read_text())

    def test_record_schema(self):
        record = self.rt.micro_record(self.runner, meta(self.rt), profile_path=FLASH)
        for field in RECORD_FIELDS:
            self.assertIn(field, record)
        self.assertEqual(record["schema"], "hbfsim.fastpath.v1")
        self.assertEqual(record["tier"], "micro")
        self.assertEqual(record["raw"], self.runner)        # runner JSON kept verbatim
        names = {(c["name"], c["mode"]) for c in record["cases"]}
        self.assertEqual(names, {(k, "zero_injected") for k in
                                 ("K1", "K2", "K3", "K4", "K5", "K6")})
        # The flash profile charges per warp instruction: no page count to check.
        self.assertTrue(all(c["charged_pages"] is None for c in record["cases"]))
        self.assertIsNone(record["verdict"]["charged_pages_match"])
        lanes = self.runner["summary"]["lane_accesses_per_launch"]
        for case in record["cases"]:
            for field in CASE_FIELDS:
                self.assertIn(field, case, (case["name"], field))
            source = self.runner["summary"]["modes"]["zero_injected"]["cases"][case["name"]]
            self.assertEqual(case["native_ms"], source["native_median_ms"])
            self.assertEqual(case["median_ms"], source["median_ms"])
            self.assertAlmostEqual(case["dilation"], case["median_ms"] / case["native_ms"])
            added_ns = (case["median_ms"] - case["native_ms"]) * 1e6
            if case["name"] in ("K3", "K6"):        # unregistered buffer: out of range
                self.assertIsNone(case["ns_per_in_range_lane"])
                self.assertAlmostEqual(case["ns_per_out_of_range_lane"], added_ns / lanes)
            else:
                self.assertAlmostEqual(case["ns_per_in_range_lane"], added_ns / lanes)
                self.assertIsNone(case["ns_per_out_of_range_lane"])
            self.assertTrue(case["outputs_equal"])
            self.assertFalse(case["contended"])
        k1 = next(c for c in record["cases"] if c["name"] == "K1")
        self.assertAlmostEqual(k1["ns_per_in_range_lane"], 0.58947, places=4)

    def test_contended_marked(self):
        self.assertFalse(self.rt.contended(""))
        self.assertFalse(self.rt.contended("No running processes found"))
        self.assertTrue(self.rt.contended("4242, python3, 5120 MiB"))
        runner = json.loads(json.dumps(self.runner))
        runner["raw"]["zero_injected"]["gpu_before_per_process"][0]["compute_apps"] = (
            "4242, python3, 5120 MiB")
        record = self.rt.micro_record(runner, meta(self.rt), profile_path=FLASH)
        self.assertTrue(all(c["contended"] for c in record["cases"]))
        self.assertTrue(record["verdict"]["contended"])

    def test_nominal_added_time_against_the_a3_analytic_delay(self):
        runner = json.loads(json.dumps(self.runner))
        zero = runner["summary"]["modes"]["zero_injected"]["cases"]
        nominal = json.loads(json.dumps(zero))
        nominal["K1"]["median_ms"] = zero["K1"]["median_ms"] + 0.080     # +80 us
        nominal["K2"]["median_ms"] = zero["K2"]["median_ms"] + 0.010     # far below
        runner["summary"]["modes"]["nominal"] = {"cases": nominal}
        record = self.rt.micro_record(runner, meta(self.rt), profile_path=A3)
        by = {(c["name"], c["mode"]): c for c in record["cases"]}
        k1 = by[("K1", "nominal")]
        self.assertAlmostEqual(k1["measured_added_ns"], 80000.0, places=3)
        self.assertAlmostEqual(k1["expected_added_ns"], 80000.0)          # 4 pages x 20 us
        self.assertTrue(k1["delay_within_tolerance"])
        k2 = by[("K2", "nominal")]
        self.assertAlmostEqual(k2["expected_added_ns"], 16384 * 4096 / 1.536e12 * 1e9)
        # 10 us added against 43.7 us expected: outside +-10 %, but the zero-wait
        # cost of K2 (58 ms) is the larger tolerance, so it still passes.
        self.assertTrue(k2["delay_within_tolerance"])
        # per_launch_page: each request is one charged (page, launch); the
        # fixture is a flash-profile run (one request per warp instruction),
        # so its requests do not match the 16,384 distinct pages of a3.
        for name in ("K1", "K2"):
            for mode in ("zero_injected", "nominal"):
                case = by[(name, mode)]
                self.assertEqual(case["charged_pages"], case["requests"])
                self.assertEqual(case["expected_charged_pages"], 16384)
                self.assertFalse(case["charged_pages_match"])
        k3 = by[("K3", "nominal")]
        self.assertEqual(k3["expected_added_ns"], 0.0)
        self.assertEqual(k3["expected_charged_pages"], 0)
        self.assertTrue(k3["charged_pages_match"])
        self.assertFalse(record["verdict"]["charged_pages_match"])
        self.assertIsNotNone(record["verdict"]["correctness_c"])


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.rt = load_module()

    def brute(self, layout, warps, iterations, profile_page):
        """Page statistics by enumerating every lane access of the layout:
        distinct pages of the launch, and the longest per-warp chain, i.e. the
        number of iterations at which a warp touches a page it has not touched
        before in this launch."""
        words_per_page = 32 * iterations
        pages_total = warps
        seen = set()
        chains = []
        for warp in range(warps):
            mine = set()
            steps = 0
            for k in range(iterations):
                new = False
                for lane in range(32):
                    thread = warp * 32 + lane
                    if layout == 0:
                        word = warp * words_per_page + k * 32 + lane
                    else:
                        word = ((thread % pages_total) * words_per_page +
                                (thread // pages_total) * iterations + k)
                    page = word * 4 // profile_page
                    if page not in mine:
                        mine.add(page)
                        new = True
                    seen.add(page)
                steps += new
            chains.append(steps)
        return {"distinct_pages": len(seen), "max_chain": max(chains)}

    def test_closed_form_matches_enumeration(self):
        for layout in (0, 1):
            for warps in (8, 16):
                for profile_page in (4096, 16384):
                    got = self.rt.layout_page_stats(layout, warps=warps, iterations=128,
                                                    profile_page_bytes=profile_page)
                    self.assertEqual(got, self.brute(layout, warps, 128, profile_page),
                                     (layout, warps, profile_page))

    def test_full_shape(self):
        self.assertEqual(self.rt.layout_page_stats(0, warps=4096, iterations=128,
                                                   profile_page_bytes=4096),
                         {"distinct_pages": 16384, "max_chain": 4})
        self.assertEqual(self.rt.layout_page_stats(1, warps=4096, iterations=128,
                                                   profile_page_bytes=4096),
                         {"distinct_pages": 16384, "max_chain": 1})


class WrapExistingTest(unittest.TestCase):
    def test_wrapping_raw_results_says_when_the_environment_was_captured(self):
        rt = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            code = rt.main(["micro", "--from-runner-json", str(FIXTURE), "--build-dir", tmp,
                            "--docs-dir", tmp, "--profile", str(FLASH), "--round", "t",
                            "--package", "x"])
            self.assertEqual(code, 0)
            records = list((pathlib.Path(tmp) / "fastpath").glob("t-x-*-micro-flash.json"))
            self.assertEqual(len(records), 1)
            record = json.loads(records[0].read_text())
            self.assertEqual(record["env"]["captured"], "wrap")
            self.assertIn("| t | x |", (pathlib.Path(tmp) / "fastpath.md").read_text())


class GitStateTest(unittest.TestCase):
    def test_records_being_written_do_not_make_the_tree_dirty(self):
        rt = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            def git(*argv):
                subprocess.run(["git", "-C", str(root), *argv], check=True,
                               capture_output=True, text=True)
            git("init", "-q")
            (root / "a.txt").write_text("a\n")
            git("add", "a.txt")
            git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
            (root / "docs/perf/fastpath").mkdir(parents=True)
            (root / "docs/perf/fastpath/r.json").write_text("{}")
            (root / "docs/perf/fastpath.md").write_text("rows\n")
            self.assertFalse(rt.git_state(root)[1])
            (root / "a.txt").write_text("b\n")
            self.assertTrue(rt.git_state(root)[1])


class SanitizeTest(unittest.TestCase):
    def test_private_prefixes_and_host_are_replaced(self):
        rt = load_module()
        value = {"a": "/scratch/root/build/x", "b": ["/models/q/config.json", 3],
                 "c": "ran on gpuhost01"}
        clean = rt.sanitize(value, {"/scratch/root": "<scratch>", "/models": "<models>",
                                    "gpuhost01": "<host>"})
        self.assertEqual(clean, {"a": "<scratch>/build/x", "b": ["<models>/q/config.json", 3],
                                 "c": "ran on <host>"})


class TableRowTest(unittest.TestCase):
    def test_rows_are_appended_once(self):
        rt = load_module()
        record = rt.micro_record(json.loads(FIXTURE.read_text()), meta(rt), profile_path=FLASH)
        with tempfile.TemporaryDirectory() as tmp:
            table = pathlib.Path(tmp) / "fastpath.md"
            table.write_text("# t\n\n" + rt.TABLE_HEADER)
            rows = rt.table_rows(record, "fastpath/b0-i0-0123456-micro-flash.json")
            self.assertEqual(len(rows), 6)
            rt.append_rows(table, rows)
            rt.append_rows(table, rows)
            text = table.read_text()
            self.assertEqual(text.count("| K1 |"), 1)
            self.assertIn("b0-i0-0123456-micro-flash.json", text)


class ModelRecordTest(unittest.TestCase):
    def make_smoke(self, root, repeat, gens, tokens=None, critical_ns=2_000_000_000):
        out = root / f"r{repeat}"
        cells = [
            {"id": f"native.r{repeat}", "kind": "native", "model": "m", "batch": 1, "repeat": 0},
            {"id": f"zero.r{repeat}", "kind": "zero", "model": "m", "batch": 1, "repeat": 0},
            {"id": f"nominal.r{repeat}", "kind": "nominal", "model": "m", "batch": 1,
             "repeat": 0, "control_id": f"zero.r{repeat}"},
        ]
        (out / "matrix").mkdir(parents=True)
        (out / "matrix" / "manifest.json").write_text(json.dumps({"cells": cells}))
        for cell in cells:
            directory = out / "matrix" / "cells" / cell["id"]
            (directory / "report").mkdir(parents=True)
            (directory / "status.json").write_text(json.dumps(
                {"state": "DONE", "started": "2026-01-01T00:00:00+00:00",
                 "finished": "2026-01-01T00:00:30+00:00"}))
            (directory / "lock-acquired").write_text("2026-01-01T00:00:10.000000000+00:00\n")
            result = {"generation_seconds": gens[cell["kind"]], "load_seconds": 20.0,
                      "warmup_seconds": 1.0, "request_terminal_status": "success",
                      "output_token_ids": (tokens or {}).get(cell["kind"], [[7, 8]]),
                      "phases": {name: 0.5 for name in (
                          "process_start", "imports", "weight_load", "registration",
                          "init_engine", "warmup", "request", "teardown")}}
            if cell["kind"] != "native":
                result["access_accounting"] = {"access": {"aggregate": {
                    "in_range_accesses": 1_000_000, "native_out_of_range_accesses": 10,
                    "modeled_admitted_accesses": 1_000_000, "service_requests": 1000}}}
                result["wait_stats"] = {"status": "AVAILABLE", "wait_events": 5,
                                        "charged_wait_ns": critical_ns,
                                        "critical_wait_ns": critical_ns,
                                        "realized_wait_ns": 0 if cell["kind"] == "zero"
                                        else critical_ns}
            (directory / "report" / "result.json").write_text(json.dumps(result))
        return out

    def test_model_record_medians_tokens_and_check(self):
        rt = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            dirs = [self.make_smoke(root, r, {"native": 0.1, "zero": 3.0 + r / 10,
                                              "nominal": 5.0 + r / 10}) for r in range(3)]
            record = rt.model_record(dirs, meta(rt), profile_path=A3, registration="all")
        self.assertEqual(record["tier"], "model")
        by = {c["mode"]: c for c in record["cases"]}
        self.assertEqual(set(by), {"native", "zero_injected", "nominal"})
        zero = by["zero_injected"]
        self.assertAlmostEqual(zero["median_s"], 3.1)
        self.assertEqual((zero["min_s"], zero["max_s"]), (3.0, 3.2))
        self.assertAlmostEqual(zero["dilation"], 31.0)
        self.assertAlmostEqual(zero["ns_per_in_range_lane"], (3.1 - 0.1) * 1e9 / 1_000_000)
        self.assertTrue(zero["tokens_equal"])
        self.assertEqual(zero["cell_wall_after_lock_s"], 20.0)
        self.assertEqual(len(zero["phases"]), 8)
        nominal = by["nominal"]
        self.assertAlmostEqual(nominal["measured_added_ns"], 2.0e9, delta=1.0)
        self.assertAlmostEqual(nominal["expected_added_ns"], 2.0e9, delta=1.0)
        self.assertAlmostEqual(record["verdict"]["model_check_ratio"], 1.0, places=6)
        self.assertTrue(record["verdict"]["correctness_a"])

    def test_token_mismatch_fails_correctness_a(self):
        rt = load_module()
        with tempfile.TemporaryDirectory() as tmp:
            out = self.make_smoke(pathlib.Path(tmp), 0, {"native": 0.1, "zero": 3, "nominal": 5},
                                  tokens={"zero": [[7, 9]]})
            record = rt.model_record([out], meta(rt), profile_path=A3, registration="all")
        self.assertFalse(record["verdict"]["correctness_a"])


class PhaseTimerTest(unittest.TestCase):
    PHASES = ("process_start", "imports", "weight_load", "registration", "init_engine",
              "warmup", "request", "teardown")

    def test_dry_run_reports_eight_non_negative_phases(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = pathlib.Path(tmp) / "model"
            model.mkdir()
            env = dict(os.environ, HBFSIM_VLLM_CACHE=str(pathlib.Path(tmp) / "cache"))
            proc = subprocess.run(
                [sys.executable, str(REPO / "adapters/vllm/run.py"), "--mode", "baseline",
                 "--model", str(model), "--report-dir", str(pathlib.Path(tmp) / "report"),
                 "--dry-run"], text=True, capture_output=True, env=env, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        manifest = json.loads(proc.stdout)
        phases = manifest["phases"]
        self.assertEqual(set(phases), set(self.PHASES))   # result.json sorts keys
        for name, value in phases.items():
            self.assertIsInstance(value, float, name)
            self.assertGreaterEqual(value, 0.0, name)
        self.assertGreater(phases["process_start"], 0.0)


if __name__ == "__main__":
    unittest.main()
