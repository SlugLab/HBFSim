"""Run the carry and 64-bit register paths on a Blackwell GPU."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/sass_runtime'))
from admission import Cuda, assemble


def main():
    # a+b, a+lo(b)*hi(b), carry of the latter, unsigned max, float round trip.
    ops = [
        'LDC.64 R20, c[0x0][0x380]', 'LDG.E.64 R2, desc[UR4][R20.64]',
        'LDG.E.64 R6, desc[UR4][R20.64+0x8]', 'IADD3 R4, P0, PT, R2, R6, RZ',
        'IADD3.X R5, PT, PT, R3, R7, RZ, P0, !PT',
        'IMAD.WIDE.U32 R8, P1, R6, R7, R2',
        'IADD3.X R10, PT, PT, RZ, RZ, RZ, P1, !PT',
        'ISETP.GE.U64.AND P2, PT, R2, R6, PT', 'SEL.64 R12, R2, R6, P2',
        'I2F.U64 R14, R6', 'F2I.U64.TRUNC R14, R14',
        'STG.E.64 desc[UR4][R20.64+0x10], R4', 'STG.E.64 desc[UR4][R20.64+0x18], R8',
        'STG.E desc[UR4][R20.64+0x20], R10', 'STG.E.64 desc[UR4][R20.64+0x28], R12',
        'STG.E.64 desc[UR4][R20.64+0x30], R14', 'EXIT',
    ]
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        listing, ptx = root / 'input.sass', root / 'kernel.ptx'
        listing.write_text('code for sm_120\nFunction : wide\n' + ''.join(
            f'/*{i*16:04x}*/ {op};\n' for i, op in enumerate(ops)))
        subprocess.run([os.environ['HBFSIM_SASS_LIFTER'], '--strict', '--sm', 'sm_120',
                        '--kernel', 'wide', '--input', listing, '--ptx-out', ptx,
                        '--diagnostics-out', root / 'diag.json', '--ptxas', 'off'], check=True)
        image, errors = assemble(os.environ.get('HBFSIM_PTXAS', 'ptxas'), ptx, 'sm_120', work)
        if not image:
            raise RuntimeError(errors)
    cuda = Cuda()
    fn = cuda.function(cuda.load(image), 'wide')
    addr = cuda.map_buffer(64, False)
    mask = (1 << 64) - 1
    for a, b in [(0, 0), (0xffffffff, 1), (mask, 0x100000001),
                 (1, 0x7000000012345678), (mask - 1, 0x200000003)]:
        buf = bytearray([0x5a] * 64)
        struct.pack_into('<QQ', buf, 0, a, b)
        cuda.write(addr, bytes(buf))
        cuda.launch(fn, [1]*3, [1]*3, 0, [struct.pack('<Q', addr)])
        total = a + (b >> 32) * (b & 0xffffffff)
        rounded = int(struct.unpack('f', struct.pack('f', b))[0])
        struct.pack_into('<QQI', buf, 16, (a+b) & mask, total & mask, total >> 64)
        struct.pack_into('<QQ', buf, 40, max(a, b), rounded)
        actual = cuda.read(addr, 64)
        if actual != buf:
            raise AssertionError((a, b, actual.hex(), buf.hex()))
    print('PASS: wide arithmetic, carry propagation and guard bytes')


if __name__ == '__main__':
    main()
