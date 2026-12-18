import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from cubin_abi import verify_cubin_abi
from fatbinary import recover_fatbin
from sass_recovery import SassRecovery


HEADER = ".version 8.7\n.target sm_120\n.address_size 64\n"


def entry(name):
    return f"""
.visible .entry {name}(.param .u64 ptr) {{
    .reg .b64 %rd1;
    .reg .b32 %word;
    ld.param.u64 %rd1, [ptr];
    ld.global.u32 %word, [%rd1];
    add.u32 %word, %word, 4;
    st.global.u32 [%rd1], %word;
    ret;
}}
"""


class FatbinaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ptxas = shutil.which("ptxas")
        cls.fatbinary = shutil.which("fatbinary")
        cls.cuobjdump = shutil.which("cuobjdump")
        cls.lifter = shutil.which(os.environ.get("HBFSIM_SASS_LIFTER",
                                                  "hbfsim_sass_recovery_diagnostic"))
        if not all((cls.ptxas, cls.fatbinary, cls.cuobjdump, cls.lifter)):
            raise unittest.SkipTest("requires CUDA toolkit for sm_120 and built SASS lifter")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.temp = Path(tmp.name)
        self.ptx = self.temp / "float.ptx"
        self.ptx.write_text(HEADER + entry("native_only") + entry("both"))
        compiled = self.temp / "compiled.ptx"
        compiled.write_text(HEADER + entry("both") + entry("sass_only"))
        self.cubin = self.temp / "compiled.cubin"
        self.assemble(compiled, self.cubin)

    def assemble(self, source, output):
        subprocess.run([self.ptxas, "-arch=sm_120", str(source), "-o", str(output)], check=True)

    def archive(self, images):
        path = self.temp / "combined.fatbin"
        args = [f"--image3=kind={kind},sm={sm},file={artifact}" for kind, sm, artifact in images]
        subprocess.run([self.fatbinary, "--64", "--create", str(path), *args], check=True)
        return path

    def recover(self, source, sm=None):
        with tempfile.TemporaryDirectory(dir=self.temp) as tmp:
            lift = SassRecovery(self.lifter, tmp).lift
            ptx, arch, originals, origins = recover_fatbin(source, sm, self.cuobjdump, Path(tmp), lift)
            for original, kernels in originals:
                self.assertEqual(original.read_bytes(), self.cubin.read_bytes())
                self.assertEqual(set(kernels), {"both", "sass_only"})
            return ptx, arch, origins

    def test_prefers_native_and_preserves_cubin_only_kernel(self):
        fatbin = self.archive([("ptx", 120, self.ptx), ("elf", 120, self.cubin)])
        result, arch, origins = self.recover(fatbin)
        self.assertEqual(arch, "sm_120")
        self.assertEqual(origins, {"both": "ptx", "native_only": "ptx", "sass_only": "sass"})
        module = self.temp / "stitched.ptx"
        module.write_text(result)
        binary = self.temp / "stitched.cubin"
        self.assemble(module, binary)
        verify_cubin_abi(self.cuobjdump, self.cubin, binary, ["both", "sass_only"],
                         allow_extra_entries=True)

    def test_multiple_native_members_and_cubin(self):
        extra = self.temp / "second.ptx"
        extra.write_text(HEADER + entry("second"))
        fatbin = self.archive([("ptx", 120, self.ptx), ("ptx", 120, extra), ("elf", 120, self.cubin)])
        text, _, origins = self.recover(fatbin)
        self.assertEqual(origins, {"both": "ptx", "native_only": "ptx", "second": "ptx", "sass_only": "sass"})
        module = self.temp / "joined.ptx"
        module.write_text(text)
        self.assemble(module, self.temp / "joined.cubin")
        verify_cubin_abi(self.cuobjdump, self.cubin, self.temp / "joined.cubin",
                         ["both", "sass_only"], allow_extra_entries=True)

    def test_native_members_reject_duplicated_names_or_linker_requirements(self):
        second = self.temp / "second.ptx"
        for source, error in [
                (HEADER + entry("both"), "duplicate"),
                (HEADER + ".extern .global .b32 weight;\n" + entry("second"), "entry-only"),
                (HEADER.replace("8.7", "9.0") + entry("second"), "headers"),
                (HEADER + entry("second").replace("ret;", "mov.u64 %rd1, both; ret;"), "references"),
        ]:
            with self.subTest(source=source):
                second.write_text(source)
                fatbin = self.archive([("ptx", 120, self.ptx), ("ptx", 120, second)])
                with self.assertRaisesRegex(ValueError, error):
                    self.recover(fatbin)

    def test_multitarget_requires_selection(self):
        older = self.temp / "older.ptx"
        older.write_text(self.ptx.read_text().replace("sm_120", "sm_90"))
        fatbin = self.archive([("ptx", 90, older), ("ptx", 120, self.ptx)])
        with self.assertRaisesRegex(ValueError, "target"):
            self.recover(fatbin)
        _, arch, origins = self.recover(fatbin, "sm_120")
        self.assertEqual(arch, "sm_120")
        self.assertEqual(origins, {"both": "ptx", "native_only": "ptx"})

    def test_duplicate_binary_entry_rejected(self):
        fatbin = self.archive([("elf", 120, self.cubin), ("elf", 120, self.cubin)])
        with self.assertRaisesRegex(ValueError, "multiple cubin"):
            self.recover(fatbin)

    def test_cubin_only(self):
        arch = self.archive([("elf", 120, self.cubin)])
        _, _, origins = self.recover(arch)
        self.assertEqual(origins, {"both": "sass", "sass_only": "sass"})


if __name__ == "__main__":
    unittest.main()
