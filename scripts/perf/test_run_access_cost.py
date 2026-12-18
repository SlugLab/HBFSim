#!/usr/bin/env python3
"""CPU tests of the access-cost runner (scripts/perf/run_access_cost.py).

The runner turns the raw JSON written by benchmarks/cuda/access_cost_bench into
per-case costs and checks them against the M1 thresholds of the device-helper
fix: with request accounting on, K1 (all 32 lanes on one page) must need at
most one service request per 16 in-range lane accesses; against a recorded
"before" run, ns per lane access must drop to <= 0.25x on K1, <= 0.5x on K2,
and <= 0.1x on K3 (out of range).
"""

import importlib.util
import json
import os
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("run_access_cost", HERE / "run_access_cost.py")
run_access_cost = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(run_access_cost)

LANES = 4096 * 32 * 128


def bench_case(name, kernel_ms, *, in_range=0, service_requests=0,
               fast_before=0, fast_after=0, accounting=True, launches=35):
    counters = None
    if accounting:
        counters = {"in_range_accesses": in_range, "service_requests": service_requests,
                    "supported_accesses": in_range, "native_out_of_range_accesses": 0}
    return {
        "name": name, "layout": 1 if name == "K2" else 0,
        "registered": name != "K3", "accounting": accounting,
        "checksum_mismatches": 0, "kernel_ms": kernel_ms,
        "stats_before": {"fast_requests": fast_before, "fast_modeled_ns": 0},
        "stats_after": {"fast_requests": fast_after, "fast_modeled_ns": 0},
        "access_accounting": None if counters is None else {"aggregate": counters},
    }


def bench_run(mode, cases, warmup=5, timed=30):
    return {"schema_version": 1, "mode": mode, "warps": 4096,
            "lane_accesses_per_launch": LANES, "warmup_launches": warmup,
            "timed_launches": timed, "cases": cases}


def summary_with(ns_per_lane, ratio_k1):
    """A summary in the runner's output shape for one instrumented mode."""
    cases = {}
    for name, ns in ns_per_lane.items():
        cases[name] = {"ns_per_lane_access": ns,
                       "service_requests_per_in_range_access":
                           ratio_k1 if name == "K1" else 1.0}
    return {"modes": {"floor": {"cases": cases}}}


class CaseMetricsTest(unittest.TestCase):
    def test_costs_are_differences_of_medians_per_lane_and_per_warp_call(self):
        native = bench_case("K1", [1.0, 1.0, 1.0], accounting=False)
        instrumented = bench_case("K1", [3.0, 2.0, 100.0],
                                  in_range=35 * LANES, service_requests=35 * LANES // 32,
                                  fast_before=10, fast_after=10 + 35 * LANES // 32)
        metrics = run_access_cost.case_metrics(native, instrumented, LANES, 35)
        self.assertAlmostEqual(metrics["median_ms"], 3.0)
        self.assertAlmostEqual(metrics["native_median_ms"], 1.0)
        self.assertAlmostEqual(metrics["ns_per_lane_access"], 2.0e6 / LANES)
        self.assertAlmostEqual(metrics["ns_per_warp_call"], 32 * 2.0e6 / LANES)
        self.assertAlmostEqual(metrics["service_requests_per_in_range_access"], 1 / 32)
        self.assertEqual(metrics["fast_requests_per_launch"], LANES // 32)
        self.assertAlmostEqual(metrics["fast_requests_per_lane_access"], 1 / 32)

    def test_case_without_accounting_still_reports_fast_requests(self):
        native = bench_case("K4", [1.0], accounting=False)
        instrumented = bench_case("K4", [2.0], accounting=False,
                                  fast_before=0, fast_after=35 * LANES)
        metrics = run_access_cost.case_metrics(native, instrumented, LANES, 35)
        self.assertIsNone(metrics["service_requests_per_in_range_access"])
        self.assertAlmostEqual(metrics["fast_requests_per_lane_access"], 1.0)

    def test_checksum_mismatch_is_an_error(self):
        native = bench_case("K1", [1.0], accounting=False)
        bad = bench_case("K1", [2.0])
        bad["checksum_mismatches"] = 1
        with self.assertRaises(RuntimeError):
            run_access_cost.case_metrics(native, bad, LANES, 35)

    def test_per_case_launch_counts_override_run_counts(self):
        native = bench_run("native", [bench_case("K1", [1.0], accounting=False)])
        case = bench_case("K1", [2.0], in_range=3 * LANES, service_requests=3 * LANES,
                          fast_before=0, fast_after=3 * LANES)
        case["warmup_launches"] = 1
        case["timed_launches"] = 2
        summary = run_access_cost.summarize(native, {"nominal": bench_run("instrumented", [case])})
        metrics = summary["modes"]["nominal"]["cases"]["K1"]
        self.assertEqual(metrics["launches"], 3)
        self.assertAlmostEqual(metrics["fast_requests_per_lane_access"], 1.0)
        self.assertAlmostEqual(metrics["accounting_per_launch"]["in_range_accesses"], LANES)

    def test_summarize_pairs_cases_by_name(self):
        native = bench_run("native", [bench_case(n, [1.0], accounting=False)
                                      for n in ("K1", "K2")])
        instrumented = bench_run("instrumented", [
            bench_case("K2", [5.0], in_range=35 * LANES, service_requests=35 * LANES),
            bench_case("K1", [2.0], in_range=35 * LANES, service_requests=35 * LANES)])
        summary = run_access_cost.summarize(native, {"nominal": instrumented})
        cases = summary["modes"]["nominal"]["cases"]
        self.assertAlmostEqual(cases["K2"]["ns_per_lane_access"], 4.0e6 / LANES)
        self.assertAlmostEqual(cases["K1"]["ns_per_lane_access"], 1.0e6 / LANES)



class WaitDeliveryTest(unittest.TestCase):
    """Per-launch wait counters of instrumented cases (bench field "wait_per_launch").

    The delay a nominal run adds over its zero-injected twin, launch for launch,
    is compared with the critical wait the device reports for the same launches;
    a ratio far below 1 means the waits were hidden (absorbed) inside the
    instrumented kernel, a ratio far above 1 that the kernel was lengthened by
    more than the model's longest per-warp chain."""

    @staticmethod
    def with_waits(case, critical_ns, realized_ns=None):
        case["wait_per_launch"] = [
            {"events": 1, "charged_ns": value, "critical_ns": value,
             "realized_ns": 0 if realized_ns is None else realized_ns[index]}
            for index, value in enumerate(critical_ns)]
        return case

    def test_case_metrics_report_median_critical_and_realized_wait_per_launch(self):
        native = bench_case("K1", [1.0], accounting=False)
        instrumented = self.with_waits(bench_case("K1", [3.0, 3.0, 3.0]),
                                       [1_000_000, 5_000_000, 2_000_000],
                                       [10, 30, 20])
        metrics = run_access_cost.case_metrics(native, instrumented, LANES, 35)
        self.assertAlmostEqual(metrics["critical_wait_ms_per_launch"], 2.0)
        self.assertAlmostEqual(metrics["realized_wait_ms_per_launch"], 20e-6)

    def test_case_without_wait_counters_reports_none(self):
        native = bench_case("K1", [1.0], accounting=False)
        metrics = run_access_cost.case_metrics(native, bench_case("K1", [2.0]), LANES, 35)
        self.assertIsNone(metrics["critical_wait_ms_per_launch"])
        self.assertIsNone(metrics["realized_wait_ms_per_launch"])

    def test_summary_compares_nominal_added_time_with_critical_wait(self):
        native = bench_run("native", [bench_case("K1", [1.0], accounting=False)])
        zero = bench_run("instrumented", [self.with_waits(
            bench_case("K1", [10.0, 10.0, 10.0]), [800_000] * 3)])
        nominal = bench_run("instrumented", [self.with_waits(
            bench_case("K1", [10.4, 10.4, 10.4]), [800_000] * 3)])
        summary = run_access_cost.summarize(
            native, {"zero_injected": zero, "nominal": nominal})
        delivery = summary["wait_delivery"]["K1"]
        self.assertAlmostEqual(delivery["nominal_added_ms"], 0.4)
        self.assertAlmostEqual(delivery["nominal_critical_wait_ms"], 0.8)
        self.assertAlmostEqual(delivery["added_over_critical"], 0.5)

    def test_summary_without_both_modes_has_no_wait_delivery(self):
        native = bench_run("native", [bench_case("K1", [1.0], accounting=False)])
        nominal = bench_run("instrumented", [bench_case("K1", [2.0])])
        summary = run_access_cost.summarize(native, {"nominal": nominal})
        self.assertEqual(summary["wait_delivery"], {})

class ThresholdTest(unittest.TestCase):
    def test_k1_one_request_per_lane_violates_m1(self):
        violations = run_access_cost.check_m1(summary_with({"K1": 10.0}, 1.0))
        self.assertEqual(len(violations), 1)
        self.assertIn("K1", violations[0])

    def test_k1_one_request_per_sixteen_lanes_meets_m1(self):
        self.assertEqual(run_access_cost.check_m1(summary_with({"K1": 10.0}, 1 / 16)), [])

    def test_missing_k1_counters_is_a_violation(self):
        summary = summary_with({"K1": 10.0}, None)
        self.assertNotEqual(run_access_cost.check_m1(summary), [])

    def test_comparison_thresholds_per_case(self):
        before = summary_with({"K1": 100.0, "K2": 100.0, "K3": 100.0}, 1.0)
        good = summary_with({"K1": 25.0, "K2": 50.0, "K3": 10.0}, 1 / 32)
        self.assertEqual(run_access_cost.check_m1(good, before), [])
        bad = summary_with({"K1": 25.1, "K2": 50.1, "K3": 10.1}, 1 / 32)
        violations = run_access_cost.check_m1(bad, before)
        self.assertEqual(sorted(v.split(":")[0] for v in violations), ["K1", "K2", "K3"])


class FloorProfileTest(unittest.TestCase):
    def test_floor_profile_keeps_shape_and_removes_modeled_wait(self):
        source = {"name": "nominal", "page_bytes": 16384, "read_latency_ns": 10000,
                  "aggregate_bandwidth_bytes_per_s": 512000000000, "time_scale": 1}
        floor = run_access_cost.floor_profile(source)
        self.assertEqual(floor["read_latency_ns"], 1)
        self.assertGreaterEqual(floor["aggregate_bandwidth_bytes_per_s"], 10**18)
        self.assertEqual(floor["page_bytes"], 16384)
        self.assertEqual(floor["time_scale"], 1)
        self.assertNotEqual(floor["name"], source["name"])
        self.assertEqual(source["read_latency_ns"], 10000)


class ZeroInjectedModeTest(unittest.TestCase):
    """zero_injected runs the nominal profile with the FAST wait switched off.

    The runtime skips the modeled wait when HBFSIM_HBF_WAIT_MODE=zero_injected
    (src/cuda_runtime/context.cpp), so (zero_injected - native) is the helper's
    own cost at the real profile; it replaces the floor-latency stand-in.
    """

    def test_zero_injected_uses_nominal_profile_and_wait_mode(self):
        nominal = pathlib.Path("/profiles/nominal.json")
        floor = pathlib.Path("/profiles/floor.json")
        profile, environment = run_access_cost.mode_settings("zero_injected", nominal, floor)
        self.assertEqual(profile, nominal)
        self.assertEqual(environment, {"HBFSIM_HBF_WAIT_MODE": "zero_injected"})

    def test_nominal_sets_the_wait_mode_explicitly(self):
        nominal = pathlib.Path("/profiles/nominal.json")
        profile, environment = run_access_cost.mode_settings(
            "nominal", nominal, pathlib.Path("/f.json"))
        self.assertEqual(profile, nominal)
        self.assertEqual(environment, {"HBFSIM_HBF_WAIT_MODE": "nominal"})

    def test_floor_keeps_its_profile(self):
        floor = pathlib.Path("/profiles/floor.json")
        profile, _ = run_access_cost.mode_settings("floor", pathlib.Path("/n.json"), floor)
        self.assertEqual(profile, floor)

    def test_instrumented_run_names_its_profile_for_the_fast_implementation(self):
        # The PTX pass picks settle or the helper from HBFSIM_FAST_PROFILE
        # (include/hbfsim/fast_impl.hpp): the default flash profile gets the
        # helper, an a3-like pool profile settle.
        environment = run_access_cost.bench_environment(
            pathlib.Path("/b"), pathlib.Path("/bpf"), pathlib.Path("/profiles/a3.json"),
            pathlib.Path("/w"))
        self.assertEqual(environment["HBFSIM_FAST_PROFILE"], "/profiles/a3.json")
        self.assertEqual(environment["HBFSIM_PASS_MANIFEST_PATH"], "/w/pass-manifests.jsonl")

    def test_default_modes_measure_zero_injected(self):
        self.assertIn("zero_injected", run_access_cost.DEFAULT_MODES.split(","))
        self.assertNotIn("floor", run_access_cost.DEFAULT_MODES.split(","))

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            run_access_cost.mode_settings("fast", pathlib.Path("/n"), pathlib.Path("/f"))


class ProcessPerCaseTest(unittest.TestCase):
    """--process-per-case runs one benchmark process per case (one GPU-lock
    hold each) and joins their results into one run record."""

    def test_join_keeps_cases_in_order_and_checks_shape(self):
        first = bench_run("instrumented", [bench_case("K1", [2.0])])
        second = bench_run("instrumented", [bench_case("K2", [3.0])])
        first["command"] = ["a"]
        second["command"] = ["b"]
        joined = run_access_cost.join_case_runs([first, second])
        self.assertEqual([c["name"] for c in joined["cases"]], ["K1", "K2"])
        self.assertEqual(joined["lane_accesses_per_launch"], LANES)
        self.assertEqual(joined["commands"], [["a"], ["b"]])

    def test_case_groups_keep_unregistered_cases_with_a_registered_one(self):
        # K3/K6 touch no registered buffer; run_with_bpftime rejects a process
        # in which no launch was modeled, so they share a process with K1/K4.
        groups = run_access_cost.case_groups("K1,K2,K3,K4,K5,K6")
        self.assertEqual(groups, ["K1,K3", "K2", "K4,K6", "K5"])
        self.assertEqual(run_access_cost.case_groups("K3"), ["K3"])
        self.assertEqual(run_access_cost.case_groups("K2,K5"), ["K2", "K5"])
        self.assertEqual(run_access_cost.case_groups("K6,K4"), ["K4,K6"])

    def test_join_rejects_different_shapes(self):
        first = bench_run("instrumented", [bench_case("K1", [2.0])])
        second = bench_run("instrumented", [bench_case("K2", [3.0])])
        second["lane_accesses_per_launch"] = LANES // 2
        with self.assertRaises(RuntimeError):
            run_access_cost.join_case_runs([first, second])


class BaselineSampleTest(unittest.TestCase):
    """The recorded baseline run exists and fails M1 only for the K1 ratio.

    Guards the WILL_FAIL gate in ctest against passing for a wrong reason
    (missing or unreadable sample).
    """

    def test_baseline_sample_fails_m1_on_per_lane_requests(self):
        sample = HERE.parents[1] / "docs/perf/access-cost-baseline.json"
        summary = json.loads(sample.read_text())["summary"]
        violations = run_access_cost.check_m1(summary)
        self.assertEqual(len(violations), 1)
        self.assertTrue(violations[0].startswith("K1: service_requests / in_range_accesses"))


class RecordedSampleGate(unittest.TestCase):
    """The M1 gate of the device-helper fix, applied to recorded runs.

    Default: the run of the fixed helper (docs/perf/access-cost-runs/
    7-header-copy-295047d.json) against the run of integration/main 98fa924 in the
    same zero-injected mode (docs/perf/access-cost-runs/0-before-98fa924.json).
    HBFSIM_ACCESS_COST_RESULT / HBFSIM_ACCESS_COST_BEFORE point it at other
    runs; the baseline record still fails (BaselineSampleTest).
    """

    def test_recorded_sample_meets_m1(self):
        runs = HERE.parents[1] / "docs/perf/access-cost-runs"
        result = pathlib.Path(os.environ.get(
            "HBFSIM_ACCESS_COST_RESULT", runs / "7-header-copy-295047d.json"))
        before_path = pathlib.Path(os.environ.get(
            "HBFSIM_ACCESS_COST_BEFORE", runs / "0-before-98fa924.json"))
        after = json.loads(result.read_text())["summary"]
        before = json.loads(before_path.read_text())["summary"]
        self.assertEqual(run_access_cost.check_m1(after, before), [])

    def test_gate_compares_zero_injected_runs(self):
        runs = HERE.parents[1] / "docs/perf/access-cost-runs"
        for name in ("7-header-copy-295047d.json", "0-before-98fa924.json"):
            summary = json.loads((runs / name).read_text())["summary"]
            self.assertEqual(run_access_cost._cost_mode(summary), "zero_injected", name)


if __name__ == "__main__":
    unittest.main()