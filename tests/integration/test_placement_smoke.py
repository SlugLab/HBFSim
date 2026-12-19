"""CPU checks for the two-token deployment fixture in a minimal checkout."""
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
