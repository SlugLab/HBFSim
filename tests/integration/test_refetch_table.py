"""Tests of refetch_table.py: the table of native DRAM read bytes per
(kernel, grid) signature that the FAST re-fetch option reads
(HBFSIM_FAST_REFETCH=measure, HBFSIM_FAST_REFETCH_TABLE)."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
import refetch_table  # noqa: E402

HEADER = ('"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream",'
          '"Block Size","Grid Size","Device","CC","dram__bytes_op_read.sum"\n'
          '"","","","","","","","","","","","Mbyte"\n')


def row(i, kernel, grid, value):
    return f'"{i}","1","p","h","{kernel}","1","7","(128, 1, 1)","{grid}","0","12.0","{value}"\n'


class RefetchTableTest(unittest.TestCase):
    def write(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False)
        f.write(text)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_median_per_signature_in_bytes(self):
        path = self.write(HEADER + row(0, "fused_moe_kernel", "(768, 1, 1)", "100.0")
                          + row(1, "fused_moe_kernel", "(768, 1, 1)", "102.0")
                          + row(2, "fused_moe_kernel", "(768, 1, 1)", "101.0")
                          + row(3, "fused_moe_kernel", "(1024, 1, 1)", "50.5"))
        table = refetch_table.build_table([path], {})
        entries = {(e["kernel"], tuple(e["grid"])): e for e in table["entries"]}
        self.assertEqual(entries[("fused_moe_kernel", (768, 1, 1))]["dram_read_bytes"], 101_000_000)
        self.assertEqual(entries[("fused_moe_kernel", (1024, 1, 1))]["dram_read_bytes"], 50_500_000)
        self.assertEqual(entries[("fused_moe_kernel", (768, 1, 1))]["launches"], 3)

    def test_units_and_non_weight_bytes(self):
        text = HEADER.replace("Mbyte", "Kbyte") + row(0, "k", "(4, 2, 1)", "8.192")
        table = refetch_table.build_table([self.write(text)], {"k": 1024})
        (entry,) = table["entries"]
        self.assertEqual(entry["dram_read_bytes"], 8192)
        self.assertEqual(entry["non_weight_bytes"], 1024)
        self.assertEqual(entry["grid"], [4, 2, 1])

    def test_kernel_hash_matches_the_device(self):
        # FNV-1a 32-bit, low 21 bits (include/hbfsim/fast_settle.hpp).
        self.assertEqual(refetch_table.kernel_hash(""), 2166136261 & 0x1FFFFF)
        self.assertEqual(refetch_table.kernel_hash("a"), 0xE40C292C & 0x1FFFFF)

    def test_main_writes_json(self):
        path = self.write(HEADER + row(0, "k", "(1, 1, 1)", "1.0"))
        out = path + ".json"
        self.addCleanup(lambda: os.path.exists(out) and os.unlink(out))
        refetch_table.main([path, "-o", out, "--non-weight", "k=10"])
        with open(out) as f:
            doc = json.load(f)
        self.assertEqual(doc["schema"], "hbfsim-refetch-table-v1")
        self.assertEqual(doc["entries"][0]["non_weight_bytes"], 10)


if __name__ == "__main__":
    unittest.main()
