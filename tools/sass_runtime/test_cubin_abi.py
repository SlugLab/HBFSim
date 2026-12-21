"""Host-only kernel ABI checks using a real CUDA assembler and disassembler."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cubin_abi import cubin_entries, verify_cubin_abi


@unittest.skipUnless(shutil.which("cuobjdump") and shutil.which("ptxas"), "requires CUDA binary tools")
class CubinParameterTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.sm = os.environ.get("HBFSIM_TEST_SM", "sm_120")

    def assemble(self, name, params="", entry="example", directive="", extra="", body="ret;"):
        path = self.root / (name + ".ptx")
        path.write_text(f".version 8.7\n.target {self.sm}\n.address_size 64\n"
                        f".visible .entry {entry}({params}) {directive} {{ {body} }}\n{extra}\n")
        output = path.with_suffix(".cubin")
        subprocess.run(["ptxas", "-arch=" + self.sm, path, "-o", output], check=True)
        return output

    def test_device_only_member_has_no_launch_entries(self):
        source = self.root / "helper.ptx"
        source.write_text(f".version 8.7\n.target {self.sm}\n.address_size 64\n"
                          ".visible .func helper() { ret; }\n")
        cubin = source.with_suffix(".cubin")
        subprocess.run(["ptxas", "-arch=" + self.sm, "-c", source, "-o", cubin], check=True)
        with self.assertRaisesRegex(ValueError, "no CUDA launch"):
            cubin_entries("cuobjdump", cubin)
        self.assertEqual(cubin_entries("cuobjdump", cubin, allow_empty=True), set())

    def test_indirect_branch_targets_do_not_hide_parameter_bank(self):
        # cuobjdump prints EIATTR_INDIRECT_BRANCH_TARGETS with empty lines inside the
        # attribute; the parameter bank attributes that follow must still be read.
        body = (".reg .u32 %r<2>; .reg .u64 %rd<2>; "
                "ld.param.u32 %r0, [sel]; ld.param.u64 %rd0, [out]; "
                "ts: .branchtargets L0, L1, L2; brx.idx %r0, ts; "
                "L0: st.global.u32 [%rd0], 0; ret; "
                "L1: st.global.u32 [%rd0], 1; ret; "
                "L2: st.global.u32 [%rd0], 2; ret;")
        cubin = self.assemble("indirect", ".param .u32 sel, .param .u64 out", body=body)
        dump = subprocess.run(["cuobjdump", "--dump-elf", cubin], check=True,
                              capture_output=True, text=True).stdout
        self.assertIn("EIATTR_INDIRECT_BRANCH_TARGETS", dump)
        verify_cubin_abi("cuobjdump", cubin, cubin, ["example"], recovered_entries=set())

    def test_scalar_and_aligned_aggregate(self):
        params = ".param .u32 first, .param .align 8 .b8 second[12]"
        first = self.assemble("first", params)
        second = self.assemble("second", params.replace("first", "arg0"))
        self.assertEqual(cubin_entries("cuobjdump", first), {"example"})
        verify_cubin_abi("cuobjdump", first, second, ["example"])

    def test_missing_unused_parameter_or_repacked_aggregate_is_rejected(self):
        original = self.assemble("original", ".param .u64 ptr, .param .u64 unused")
        for params in (".param .u64 ptr", ".param .align 8 .b8 arg[16]"):
            changed = self.assemble("changed", params)
            with self.assertRaisesRegex(ValueError, "example"):
                verify_cubin_abi("cuobjdump", original, changed, ["example"])

    def test_module_data_uses_symbol_identity_and_contents(self):
        data = ".visible .const .u32 table[2] = {17,19};\n.visible .global .u32 value = 5;"
        original = self.assemble("original", extra=data)
        relocated = self.assemble("relocated", extra=".visible .global .u32 helper = 3;\n" + data)
        verify_cubin_abi("cuobjdump", original, relocated, ["example"], recovered_entries=set())
        for extra in ("", data.replace("19", "23"), data.replace("table[2]", "table[3]")):
            rebuilt = self.assemble("changed", extra=extra)
            with self.assertRaisesRegex(ValueError, "module data"):
                verify_cubin_abi("cuobjdump", original, rebuilt, ["example"], recovered_entries=set())
        with self.assertRaisesRegex(ValueError, "SASS.*data"):
            verify_cubin_abi("cuobjdump", original, relocated, ["example"])

    def test_exported_object_keeps_guaranteed_alignment_across_relocation(self):
        strong = self.assemble("strong", extra=".visible .global .align 256 .u32 aligned = 11;")
        weak = self.assemble("weak", extra=".visible .global .align 256 .u32 first = 1;\n"
                             ".visible .global .align 4 .u32 aligned = 11;")
        with self.assertRaisesRegex(ValueError, "alignment.*aligned"):
            verify_cubin_abi("cuobjdump", strong, weak, ["example"], recovered_entries=set())
        weak_only = self.assemble("weak_only", extra=".visible .global .align 4 .u32 aligned = 11;")
        verify_cubin_abi("cuobjdump", weak_only, strong, ["example"], recovered_entries=set())

    def test_pointer_initializer_tracks_its_symbolic_target(self):
        data = (".visible .global .align 8 .u64 first = 1;\n"
                ".visible .global .align 8 .u64 second = 1;\n"
                ".visible .global .align 8 .u64 ptr = first;")
        original = self.assemble("original", extra=data)
        changed = self.assemble("changed", extra=data.replace("ptr = first", "ptr = second"))
        with self.assertRaisesRegex(ValueError, "module data object ptr"):
            verify_cubin_abi("cuobjdump", original, changed, ["example"], recovered_entries=set())

    def test_static_shared_allocation_survives(self):
        original = self.assemble("original", body=".shared .b32 ring[32];\n"
                                "st.volatile.shared.u32 [ring], 17; ret;")
        rebuilt = self.assemble("lost")
        with self.assertRaisesRegex(ValueError, "shared"):
            verify_cubin_abi("cuobjdump", original, rebuilt, ["example"], recovered_entries=set())

    def test_entry_names_and_launch_bounds_survive(self):
        original = self.assemble("original", directive=".reqntid 32,1,1")
        with self.assertRaisesRegex(ValueError, "example"):
            verify_cubin_abi("cuobjdump", original, self.assemble("lost"), ["example"])
        cluster = self.assemble("cluster", directive=".reqnctapercluster 2,1,1")
        with self.assertRaisesRegex(ValueError, "example"):
            verify_cubin_abi("cuobjdump", cluster, self.assemble("unclustered"), ["example"])
        rebuilt = self.assemble("both", directive=".reqntid 32,1,1", extra=".visible .entry extra() { ret; }")
        with self.assertRaisesRegex(ValueError, "extra"):
            verify_cubin_abi("cuobjdump", original, rebuilt, ["example"])
        verify_cubin_abi("cuobjdump", original, rebuilt, ["example"], allow_extra_entries=True)
        with self.assertRaisesRegex(ValueError, "extra"):
            verify_cubin_abi("cuobjdump", original, rebuilt, ["example", "extra"], allow_extra_entries=True)


if __name__ == "__main__":
    unittest.main()
