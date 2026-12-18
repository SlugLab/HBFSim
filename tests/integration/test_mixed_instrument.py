"""Exercise mixed instrumentation through the public CLI with real host tools."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / "tools/sass_runtime/instrument.py"

NATIVE = """\
.version 8.8
.target sm_120
.address_size 64
.visible .entry copy(.param .u64 buffer)
{
    .reg .b64 %rd1;
    .reg .b32 %word;
    ld.param.u64 %rd1, [buffer];
    ld.global.u32 %word, [%rd1];
    st.global.u32 [%rd1+4], %word;
    ret;
}
"""

COMPACT = """\
.version 8.8
.target sm_120
.address_size 64
.func (.param .b32 result) get_word(.param .b64 src) {
.reg .b64 %ptr; .reg .b32 %x; ld.param.u64 %ptr,[src]; L_read: ld.global.u32 %x,[%ptr];
st.param.b32 [result],%x; ret; }
.visible .entry copy(.param .u64 buf) { .reg .b64 %ptr; .reg .b32 %x;
ld.param.u64 %ptr,[buf]; { .param .b64 arg; .param .b32 value; st.param.b64 [arg],%ptr;
call.uni (value),get_word,(arg); ld.param.u32 %x,[value]; }
st.global.u32 [%ptr+4],%x; ret; }
"""

MIXED_BODY = """\
    .reg .b32 %middle, %finish;
.sass_begin in(R2=%word) out(R3=%middle)
/*0000*/ MOV R3, R2 ;
/*0010*/ BRA 0x30 ;
/*0020*/ MOV R3, 0x55 ;
/*0030*/ MOV R3, R3 ;
.sass_end
.sass_begin in(R2=%middle) out(R3=%finish)
/*0000*/ MOV R3, R2 ;
.sass_end
"""

MIXED = NATIVE.replace("    st.global", MIXED_BODY + "    st.global")
MIXED = MIXED.replace("[%rd1+4], %word", "[%rd1+4], %finish")

SASS_KERNEL = """\
Function : copy
/*0000*/ LDC.64 R2, c[0x0][0x380] ;
/*0010*/ LDCU.64 UR4, c[0x0][0x358] ;
/*0020*/ LDG.E R4, desc[UR4][R2.64] ;
/*0030*/ STG.E desc[UR4][R2.64+0x4], R4 ;
/*0040*/ EXIT ;
"""
SASS = "code for sm_120\n" + SASS_KERNEL


def joined_word(ptx):
    """Follow the MOV/BRA-only fragment from its PTX load to its consumer."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", ptx, flags=re.S)
    start = code.index(";", code.index("ld.global.u32")) + 1
    end = code.index("st.global.u32", start)
    body = code[start:end]
    instructions = []
    labels = {}
    for token in re.split(r"(?<=;)|(?<=:)|[{}]", body):
        line = token.strip()
        if not line or line.startswith(".reg "):
            continue
        if line.endswith(":"):
            assert line[:-1] not in labels, line
            labels[line[:-1]] = len(instructions)
        else:
            instructions.append(line)

    values = {"%word": 12345}
    pc = 0
    for _ in range(2 * len(instructions) + 1):
        if pc == len(instructions):
            return values["%finish"]
        line = instructions[pc]
        move = re.fullmatch(r"mov\.[bsu]32\s+(%[\w$]+),\s*([%\w$]+);", line)
        branch = re.fullmatch(r"bra(?:\.uni)?\s+([\w$]+);", line)
        if move:
            dst, src = move.groups()
            values[dst] = values[src] if src.startswith("%") else int(src, 0)
            pc += 1
        elif branch:
            pc = labels[branch.group(1)]
        else:
            raise AssertionError("unexpected instruction in MOV/BRA fixture: " + line)
    raise AssertionError("stitched fragment never reached its PTX consumer")


class MixedInstrumentation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not hasattr(cls, "ptxpass"):
            raise unittest.SkipTest("Run this script with the four real tool paths.")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.out = self.directory / "result"

    def invoke(self, name, source=None):
        path = self.directory / name
        if source is not None:
            path.write_text(source)
        return subprocess.run(
            [sys.executable, str(ENTRY), str(path), "--output", str(self.out),
             "--ptxpass", self.ptxpass, "--ptxas", self.ptxas,
             "--lifter", self.lifter, "--cuobjdump", self.cuobjdump],
            capture_output=True, text=True, timeout=180,
        )

    def verify_artifacts(self, result, *, hooks, blocks):
        self.assertEqual(result.returncode, 0, result.stderr)
        receipt = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(receipt["coverage"]["rewritten_instructions"], hooks)
        self.assertEqual(receipt["coverage"]["unsupported_instructions"], 0)
        self.assertEqual(receipt["inline_blocks"], blocks)
        instrumented = (self.out / "instrumented.ptx").read_text()
        resolver_calls = re.findall(
            r"\bcall(?:\.uni)?\s+\(%hbfsim_ret_\d+\),\s*__hbfsim_resolve,",
            instrumented,
        )
        self.assertEqual(len(resolver_calls), hooks)
        cubin = self.out / "instrumented.cubin"
        self.assertEqual(cubin.read_bytes()[:4], b"\x7fELF")
        if self.gpu:
            # Without HBF registration the helper preserves normal device memory accesses.
            import cupy

            words = cupy.array([12345, 0], dtype=cupy.uint32)
            module = cupy.RawModule(path=str(cubin))
            module.get_function("copy")((1,), (1,), (words,))
            self.assertEqual(words.get().tolist(), [12345, 12345])
        return (self.out / "stitched.ptx").read_text()

    def test_native(self):
        stitched = self.verify_artifacts(self.invoke("copy.ptx", NATIVE), hooks=2, blocks=0)
        self.assertIn(".entry copy", stitched)

    def test_compact_native_entry_and_return_valued_device_function(self):
        self.verify_artifacts(self.invoke("compact.ptx", COMPACT), hooks=2, blocks=0)

    def test_predicates_and_debug_locations_share_a_line_with_accesses(self):
        source = NATIVE.replace(".visible .entry", '.file 1 "copy.cu"\n.visible .entry')
        source = source.replace("    ld.global.u32", '''    .reg .pred %q;
    setp.ne.u64 %q, %rd1, 0;
    .pragma "nounroll";
    .loc 1 10 0 @ ! %q ld.global.u32 %word, [%rd1];
    .loc 1 11 0 @ /* compiler annotation */ %q ld.global.u32''')
        self.verify_artifacts(self.invoke("predicates.ptx", source), hooks=3, blocks=0)
        kernel = (self.out / "instrumented.ptx").read_text().split(".entry copy", 1)[1]
        self.assertRegex(kernel, r"@%q bra \$L__hbfsim_skip_1;")
        self.assertRegex(kernel, r"@!%q bra \$L__hbfsim_skip_2;")

    def test_offsets_preserve_radix_and_sign(self):
        source = NATIVE.replace("    ld.global.u32 %word, [%rd1];", '''    .reg .b64 %rd2;
    add.s64 %rd2, %rd1, -8;
    ld.global.u32 %word, [%rd2+010];
    ld.global.u32 %word, [%rd2+0b1000];
    add.s64 %rd2, %rd1, 8;
    ld.global.u32 %word, [%rd2 + -010];''')
        self.verify_artifacts(self.invoke("offsets.ptx", source), hooks=4, blocks=0)
        kernel = (self.out / "instrumented.ptx").read_text().split(".entry copy", 1)[1]
        for site, expected in enumerate((8, 8, -8, 4), 1):
            self.assertIn(f"add.s64 %hbfsim_addr_{site}, %hbfsim_addr_{site}, {expected};", kernel)

    def test_mixed_values_branch_and_repeated_addresses(self):
        stitched = self.verify_artifacts(self.invoke("mixed.ptx", MIXED), hooks=2, blocks=2)
        self.assertNotIn(".sass_begin", stitched)
        self.assertEqual(joined_word(stitched), 12345)

    def test_inline_global_load_and_native_store(self):
        fragment = """.sass_begin in(R2:R3=%rd1) out(R4=%word)
/*0000*/ LDG.E R4, [R2.64] ;
.sass_end"""
        program = NATIVE.replace("    ld.global.u32 %word, [%rd1];", fragment)
        stitched = self.verify_artifacts(self.invoke("inline-load.ptx", program), hooks=2, blocks=1)
        self.assertLess(stitched.index("ld.param.u64"), stitched.index("ld.global.u32"))
        self.assertLess(stitched.index("ld.global.u32"), stitched.index("st.global.u32"))

    def test_every_kernel_in_single_architecture_dump(self):
        dump = SASS + SASS_KERNEL.replace("Function : copy", "Function : other")
        stitched = self.verify_artifacts(self.invoke("two.sass", dump), hooks=4, blocks=0)
        self.assertRegex(stitched, r"\.entry\s+copy\(")
        self.assertRegex(stitched, r"\.entry\s+other\(")

    def test_real_cubin(self):
        source = self.directory / "copy.ptx"
        source.write_text(NATIVE)
        binary = self.directory / "copy.cubin"
        subprocess.run([self.ptxas, "-arch=sm_120", str(source), "-o", str(binary)],
                       check=True, capture_output=True, text=True, timeout=60)
        stitched = self.verify_artifacts(self.invoke(binary.name), hooks=2, blocks=0)
        self.assertRegex(stitched, r"\.entry\s+copy\(")

    def test_rejects_partial_results(self):
        cases = (
            ("unknown.sass", SASS.replace("EXIT", "UNKNOWN_OPCODE")),
            ("bad-target.ptx", MIXED.replace("BRA 0x30", "BRA 0x1230")),
            ("unmapped-constant.sass", SASS.replace("EXIT", "LDC R7, c[0x3][0x10]")),
            ("live-launch-metadata.sass", SASS.replace("EXIT", "LDC R9, c[0x0][0x37c] ;\n/*0050*/ MOV R4, R9 ;\n/*0060*/ EXIT")),
            ("dropped-addend.sass", SASS.replace("EXIT", "IMAD.HI.U32 R5, R6, R7, R4")),
            ("dropped-ftz.sass", SASS.replace("EXIT", "FSETP.GEU.FTZ.AND P0, PT, R2, R3, PT")),
            ("dropped-operand.sass", SASS.replace("EXIT", "HFMA2 R5, R2, R3, R4")),
            ("two-rows.sass", SASS.replace("EXIT", "MOV R2, R3 ; MOV R5, R4")),
            ("unbound-input.ptx", MIXED.replace("MOV R3, R2", "MOV R3, R9", 1)),
            ("bad-ptx.ptx", NATIVE.replace("ld.param.u64 %rd1", "ld.param.u64 %absent")),
            ("uncovered.ptx", NATIVE.replace("ld.global.u32 %word, [%rd1]",
                                              "atom.global.add.u32 %word, [%rd1], 1")),
            ("missing-end.ptx", MIXED.replace(".sass_end", "", 1)),
            ("two-images.sass", SASS + "\ncode for sm_90\n" + SASS_KERNEL),
            ("bad-directive.ptx", NATIVE.replace("    ld.global", '    .pragma "foo" ld.global')),
            ("bad-octal.ptx", NATIVE.replace("[%rd1+4]", "[%rd1+08]")),
            ("declaration-only.ptx", NATIVE.split(".visible .entry")[0] + ".extern .entry nothing();"),
        )
        for name, source in cases:
            with self.subTest(name=name):
                result = self.invoke(name, source)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(result.stderr.strip())
                self.assertFalse(self.out.exists())

    def test_sass_body_from_stdin(self):
        rows = SASS_KERNEL.splitlines()[1:]
        body = '\n'.join(re.sub(r'^/\*[0-9a-fA-F]+\*/ ', '', row) for row in rows)
        run = subprocess.run(
            [sys.executable, str(ENTRY), '-', '--format', 'sass-body', '--sm', 'sm_120',
             '--entry', 'copy', '--output', str(self.out), '--ptxpass', self.ptxpass,
             '--ptxas', self.ptxas, '--lifter', self.lifter], input=body, text=True,
            capture_output=True, timeout=180)
        self.verify_artifacts(run, hooks=2, blocks=0)

    def test_existing_result_survives(self):
        self.out.mkdir()
        previous = self.out / "instrumented.ptx"
        previous.write_text("previous result")
        self.assertNotEqual(self.invoke("copy.ptx", NATIVE).returncode, 0)
        self.assertEqual(previous.read_text(), "previous result")
        self.assertEqual(list(self.out.iterdir()), [previous])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true",
                        help="also launch each copy kernel on sm_120 with CuPy and check its output")
    for tool in ("ptxpass", "ptxas", "lifter", "cuobjdump"):
        parser.add_argument("--" + tool, required=True)
    tools, remaining = parser.parse_known_args()
    for name, path in vars(tools).items():
        setattr(MixedInstrumentation, name, path)
    unittest.main(argv=[sys.argv[0], *remaining])
