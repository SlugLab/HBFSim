"""CPU checks for the two-token deployment fixture in a minimal checkout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PublicSmoke(unittest.TestCase):
    def test_standalone_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smoke = root / "scripts/smoke"
            shutil.copytree(ROOT / "scripts/smoke", smoke)
            (root / "adapters").symlink_to(ROOT / "adapters")
            # The native entry point must reach the worker without CUDA imports.
            launcher = smoke / "run_fused_moe.sh"
            env = dict(os.environ, HBFSIM_BUILD_DIR=tmp, HBFSIM_VLLM_CACHE=tmp)
            native = subprocess.run([launcher, "native", "--help"], cwd=root, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(native.returncode, 0, native.stderr)
            for mode in ("zero_injected", "nominal"):
                result = subprocess.run([launcher, mode], cwd=root, env=env,
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Triton cache", result.stderr)

    def test_a_lone_pool_client_is_attached_and_reserves_nothing(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from placement_smoke import check_lone_client
        finally:
            sys.path.pop(0)
        check_lone_client({"shared_link_launches": 0, "shared_link_queued_ns": 0})
        with self.assertRaisesRegex(ValueError, "not attached"):
            check_lone_client({"pages": 1})
        with self.assertRaisesRegex(ValueError, "lone client"):
            check_lone_client({"shared_link_launches": 1})

    def test_page_service_follows_the_pipelining_rule(self):
        # docs/reference/arch-pools.md: read latency + max(stack transfer, link transfer) + round trip.
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from placement_smoke import page_service_ns
        finally:
            sys.path.pop(0)
        expected = {"a3": 20003, "a2": 20003, "a1": 20003, "a4-interleaved": 20043, "a5-hbf-pool": 20386}
        for name, service in expected.items():
            pool = json.loads((ROOT / f"configs/profiles/arch/{name}.json").read_text())["pools"][0]
            self.assertEqual(page_service_ns(pool), service, name)

    def test_zero_wait_control_reports_pages_but_no_stall(self):
        # docs/perf/fast-timing-modes.md: a zero-injected run with the in-kernel wait never waits.
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            from placement_smoke import check_stacks, check_wait
        finally:
            sys.path.pop(0)
        run = {"profile": "/a3.json", "triton_exact_bindings": 2}
        still, waited = [{"critical_wait_ns": ns, "realized_wait_ns": ns} for ns in (0, 114200)]
        check_wait(run, still, "/a3.json", True)
        check_wait(run, waited, "/a3.json", False)
        for counters, zero in ((waited, True), (still, False), (None, True)):
            with self.assertRaises(ValueError):
                check_wait(run, counters, "/a3.json", zero)
        # The in-kernel wait queues per stack and keeps no per-launch maximum.
        report = {"stacks": 8, "stack_transfer_ps": 42667, "pages": 16, "wait_pages": 16, "busiest_stack_pages": 0}
        check_stacks(report)
        check_stacks({**report, "wait_pages": 0, "busiest_stack_pages": 2})
        for change in ({"wait_pages": 0}, {"stacks": 1}, {"pages": 0}, {"stack_transfer_ps": 21334}):
            with self.assertRaises(ValueError):
                check_stacks({**report, **change})

    def test_registered_suffix(self):
        sys.path.insert(0, str(ROOT / "scripts/smoke"))
        try:
            from fused_moe import resident_experts, routed_pages
        finally:
            sys.path.pop(0)
        # Experts 0..63 are in HBM. Repeated routes to expert 64 count once.
        for name, resident in (("a2", 64), ("a4-interleaved", 64), ("a5-hbf-pool", 0)):
            self.assertEqual(resident_experts(name, 128, 0.5), resident)
        routes = [[0, 64], [64, 127]]
        self.assertEqual(routed_pages(routes, 64, 8192, 4096), 4)
        self.assertEqual(routed_pages(routes, 0, 8192, 4096), 6)


if __name__ == "__main__":
    unittest.main()
