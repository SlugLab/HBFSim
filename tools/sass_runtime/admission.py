#!/usr/bin/env python3
"""Admission test for recovered kernels (SASS -> PTX).

A recovered kernel may be bound in place of the original only after it has
produced the same bytes as the original kernel. For one case this tool loads
the original kernel from its module image and the recovered kernel from its
PTX (assembled with ptxas), launches both on the GPU with the same parameter
bytes and the same deterministic buffer contents, and compares every buffer,
including guard bytes on both sides, byte for byte. An optional case field
"bf16_output_ulps": {"out": 1} allows finite BF16 values of that output to
differ by one representable step when the modified elements agree. Guards
and all other buffers still require exact equality.

A case names the original image and kernel, the launch geometry, the packed
parameter bytes of a real launch and the device buffers those parameters
point to (their historical base addresses and sizes). Pointers inside the
parameter bytes are moved to fresh buffers; the recovered kernel receives the
same bytes through the parameter byte map of param_map.py: a parameter the
lifter named after a constant-bank slot reads the bytes of that slot, so an
aggregate split into slots, or two u32 slots packed 4 bytes apart, still see
the original bytes.

Each input set fills the buffers from a seed. An input set can place buffers
so that a 4 GiB boundary of the virtual address falls inside them; address
arithmetic on such a buffer carries out of the low 32 bits, which exercises
the carry of 64-bit multiply-add and add sequences.

Commands:
  run      run one case (JSON) against one recovered PTX file; prints a result JSON
  record   copy admission results into recovered-variants.json
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import param_map  # noqa: E402

GUARD_BYTES = 4096
GUARD_FILL = 0xA5
FOUR_GIB = 1 << 32
RESULT_SCHEMA = 'hbfsim.sass_admission_result.v1'


# ---------------------------------------------------------------- pure helpers

def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def parse_address(value):
    return int(value, 16) if isinstance(value, str) else int(value)


def relocate(template, buffers, new_bases):
    """Move every 8-byte aligned pointer of template into the new buffers.

    buffers: list of {name, historical_base, bytes}. A value v belongs to a
    buffer when base <= v < base + bytes; a value equal to base + bytes (an
    end pointer) belongs to it only when no buffer contains v. A value that
    belongs to two buffers is an error. Returns (bytes, relocations).
    """
    data = bytearray(template)
    regions = [(b['name'], parse_address(b['historical_base']), int(b['bytes'])) for b in buffers]
    relocations = []
    for offset in range(0, len(data) - len(data) % 8, 8):
        value = struct.unpack_from('<Q', data, offset)[0]
        inside = [r for r in regions if r[1] <= value < r[1] + r[2]]
        if not inside:
            inside = [r for r in regions if value == r[1] + r[2]]
        if not inside:
            continue
        if len(inside) > 1:
            raise ValueError(f'parameter offset {offset:#x}: value {value:#x} lies in buffers '
                             + ', '.join(r[0] for r in inside))
        name, base, _ = inside[0]
        moved = new_bases[name] + (value - base)
        struct.pack_into('<Q', data, offset, moved)
        relocations.append({'offset': offset, 'buffer': name, 'delta': value - base})
    return bytes(data), relocations


def unread_ranges(layout, loaded, pointer_offsets):
    """[[offset, bytes], ...]: parameter bytes the recovered kernel cannot read and that hold no pointer."""
    kept = set(loaded).union(*(range(o, o + 8) for o in pointer_offsets))
    ranges = []
    for byte in sorted({b for offset, size in layout for b in range(offset, offset + size)} - kept):
        if ranges and sum(ranges[-1]) == byte:
            ranges[-1][1] += 1
        else:
            ranges.append([byte, 1])
    return ranges


def scramble(packed, ranges, seed):
    """packed with every byte of the ranges replaced by a different value."""
    data = bytearray(packed)
    noise = hashlib.shake_256(f'{seed}:unread'.encode()).digest(len(data))
    for offset, size in ranges:
        for i in range(offset, offset + size):
            data[i] ^= noise[i] or 0xFF
    return bytes(data)


def launch_domain(template, relocations, grid, block, shared, ignored=()):
    """The launch an admission result holds for.

    Recovered kernels can be correct only for the launch shape they were
    checked with (the lifter marks such kernels DOMAIN_RESTRICTED_REQUIRED).
    The domain is the grid, block and dynamic shared size, and every parameter
    byte except the pointer slots, which differ from launch to launch, and
    the ignored ranges: padding and unused fields of structs passed by value,
    which neither kernel reads.
    """
    data = bytearray(template)
    offsets = sorted(r['offset'] for r in relocations)
    for offset in offsets:
        data[offset:offset + 8] = bytes(8)
    for offset, size in ignored:
        data[offset:offset + size] = bytes(size)
    domain = {'grid': list(grid), 'block': list(block), 'shared_bytes': shared,
              'pointer_offsets': offsets, 'parameters_hex': bytes(data).hex()}
    if ignored:
        domain['ignored_ranges'] = [list(r) for r in ignored]
    return domain


# Lifter reasons that the admission test answers: the lifter lowered every
# instruction but cannot prove a lowering (BSSY/BSYNC/BAR) or says the result
# holds only for a launch domain. Any other reason (an instruction it could
# not lower, for example) keeps the kernel out even if the bytes matched,
# because the input sets may not have reached that instruction.
ANSWERED_BY_ADMISSION = frozenset({'REQUIRES_SEMANTIC_PROOF', 'DOMAIN_RESTRICTED_REQUIRED'})


def decide(lifter_rc, reason_codes, status):
    """(admitted, why) for one recovered kernel."""
    if status != 'passed':
        return False, f'admission test {status}'
    if lifter_rc == 0 and not reason_codes:
        return True, 'lifter accepted; byte-equal'
    if not reason_codes:
        return False, 'lifter failed without a diagnostic'
    other = sorted(set(reason_codes) - ANSWERED_BY_ADMISSION)
    if other:
        return False, 'lifter reasons not answered by the admission test: ' + ', '.join(other)
    return True, ('byte-equal; lifter reasons ' + ', '.join(sorted(set(reason_codes)))
                  + ' answered for the tested domain')


def slice_arguments(packed, layout):
    """Arguments of a kernel whose parameters are at layout [(offset, size)]."""
    arguments = []
    for index, (offset, size) in enumerate(layout):
        if offset + size > len(packed):
            raise ValueError(f'parameter {index} at {offset:#x}+{size} lies outside the '
                             f'{len(packed)} parameter bytes of the original launch')
        arguments.append(packed[offset:offset + size])
    return arguments


def bf16_close(original, recovered, ulps):
    """Allow at most one representable step on finite, same-sign BF16 outputs."""
    if len(original) != len(recovered) or len(original) % 2 or ulps not in (0, 1):
        return False
    for (a,), (b,) in zip(struct.iter_unpack('<H', original), struct.iter_unpack('<H', recovered)):
        if (a & 0x7f80) == 0x7f80 or (b & 0x7f80) == 0x7f80:
            return False
        if (a ^ b) & 0x8000 or abs(a - b) > ulps:
            return False
    return True


def compare_buffers(case, contents, original, recovered):
    """Only explicitly typed numerical outputs can use a specified tolerance."""
    tolerance = case.get('bf16_output_ulps', {})
    if not isinstance(tolerance, dict) or not set(tolerance) <= set(contents):
        raise ValueError('unknown BF16 output buffer')
    differences, tolerated = [], []
    for name, initial in contents.items():
        left, right = original[name], recovered[name]
        guard = bytes([GUARD_FILL]) * GUARD_BYTES
        for sample in (left, right):
            if (len(sample) != len(initial) + 2 * GUARD_BYTES or
                    sample[:GUARD_BYTES] != guard or sample[-GUARD_BYTES:] != guard):
                raise ValueError(f'guard or buffer size changed: {name}')
        a, b = left[GUARD_BYTES:-GUARD_BYTES], right[GUARD_BYTES:-GUARD_BYTES]
        if name in tolerance:
            if type(tolerance[name]) is not int or tolerance[name] != 1:
                raise ValueError('only one BF16 ULP is supported')
            if a == initial or b == initial:
                raise ValueError(f'declared BF16 output not written: {name}')
            if bf16_close(a, b, tolerance[name]):
                if a != b:
                    for offset in range(0, len(a), 2):
                        word = slice(offset, offset + 2)
                        if (a[word] == initial[word]) != (b[word] == initial[word]):
                            raise ValueError(f'BF16 write set differs: {name} at {offset}')
                    tolerated.append(name)
                continue
            if a == b:
                raise ValueError(f'nonfinite or malformed BF16 output: {name}')
        diff = first_difference(left, right)
        if diff is not None:
            offset, x, y, count = diff
            differences.append({'buffer': name, 'offset': offset - GUARD_BYTES,
                                'original_byte': x, 'recovered_byte': y, 'differing_bytes': count})
    return differences, tolerated


def first_difference(original, recovered):
    """None when equal, else (offset, original byte, recovered byte, differing count)."""
    if len(original) != len(recovered):
        raise ValueError('buffers of different length')
    if original == recovered:
        return None
    first = next(i for i in range(len(original)) if original[i] != recovered[i])
    count = sum(1 for a, b in zip(original, recovered) if a != b)
    return first, original[first], recovered[first], count


def _exponent_table(low, high):
    """translate() table for the top byte of a bf16/f32: sign kept, exponent>>1 in [low, high]."""
    span = high - low + 1
    return bytes((b & 0x80) | (low + (b & 0x7F) % span) for b in range(256))


BF16_TABLE = _exponent_table(60, 64)  # biased exponent 120..129: 2^-7 <= |x| < 8


def fill_bytes(init, seed, name, size):
    """Deterministic contents of one buffer for one input set."""
    if init in (None, 'zero'):
        return bytes(size)
    kind = init['kind'] if isinstance(init, dict) else init
    raw = hashlib.shake_256(f'{seed}:{name}:{kind}'.encode()).digest(size) if size else b''
    if kind == 'random_bytes':
        return raw
    if kind == 'bf16':
        data = bytearray(raw)
        data[1::2] = bytes(data[1::2]).translate(BF16_TABLE)
        return bytes(data)
    if kind == 'f32':
        data = bytearray(raw)
        data[3::4] = bytes(data[3::4]).translate(BF16_TABLE)
        return bytes(data)
    if kind in ('int64_range', 'int32_range'):
        width = 8 if kind == 'int64_range' else 4
        low, high = int(init['low']), int(init['high'])
        out = bytearray()
        for i in range(size // width):
            word = int.from_bytes(raw[i * width:(i + 1) * width], 'little')
            out += (low + word % (high - low)).to_bytes(width, 'little', signed=True)
        return bytes(out) + bytes(size - len(out))
    if kind == 'fill':
        return bytes([int(init['byte']) & 0xFF]) * size
    raise ValueError(f'unknown buffer init kind {kind!r}')


def placement(reserve_start, reserve_bytes, size, granularity, straddle):
    """Where to map a buffer inside a VA reservation.

    Returns (data_base, map_start, map_bytes). The buffer has GUARD_BYTES on
    both sides. With straddle, the first 4 GiB boundary above reserve_start
    falls in the middle of the buffer (256-byte aligned data base).
    """
    def down(x):
        return x - x % granularity

    def up(x):
        return down(x + granularity - 1)

    if straddle:
        boundary = (reserve_start // FOUR_GIB + 1) * FOUR_GIB
        align = 256 if size >= 512 else 16
        half = (size // 2) - (size // 2) % align
        # A buffer smaller than two alignment units cannot straddle; it ends
        # right below the boundary instead.
        data_base = boundary - half if half else boundary - align
    else:
        data_base = reserve_start + GUARD_BYTES
    map_start = down(data_base - GUARD_BYTES)
    map_end = up(data_base + size + GUARD_BYTES)
    if map_start < reserve_start or map_end > reserve_start + reserve_bytes:
        raise ValueError('placement does not fit the reservation')
    return data_base, map_start, map_end - map_start


def reservation_bytes(size, granularity, straddle):
    span = (size + 2 * GUARD_BYTES + granularity - 1) // granularity * granularity + granularity
    return FOUR_GIB + 2 * span if straddle else span


def input_sets(case):
    return case.get('input_sets') or [
        {'name': 'seed1', 'seed': 1},
        {'name': 'seed2', 'seed': 2},
        {'name': 'straddle4g', 'seed': 3, 'straddle_4g': 'all'},
    ]


# ---------------------------------------------------------------- CUDA driver

class Cuda:
    def __init__(self):
        self.lib = ctypes.CDLL('libcuda.so.1')
        self.check(self.lib.cuInit(0), 'cuInit')
        device = ctypes.c_int()
        self.check(self.lib.cuDeviceGet(ctypes.byref(device), 0), 'cuDeviceGet')
        self.device = device.value
        ctx = ctypes.c_void_p()
        self.check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), device), 'cuDevicePrimaryCtxRetain')
        self.check(self.lib.cuCtxSetCurrent(ctx), 'cuCtxSetCurrent')
        prop = CUmemAllocationProp()
        prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = 1  # CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = self.device
        self.prop = prop
        gran = ctypes.c_size_t()
        self.check(self.lib.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0),
                   'cuMemGetAllocationGranularity')
        self.granularity = gran.value
        self.mappings = []

    def check(self, code, what):
        if code != 0:
            name = ctypes.c_char_p()
            self.lib.cuGetErrorName(code, ctypes.byref(name))
            raise CudaError(what, code, name.value.decode() if name.value else str(code))

    def load(self, image):
        module = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(image, len(image))
        self.check(self.lib.cuModuleLoadData(ctypes.byref(module), buf), 'cuModuleLoadData')
        return module

    def function(self, module, symbol):
        func = ctypes.c_void_p()
        self.check(self.lib.cuModuleGetFunction(ctypes.byref(func), module, symbol.encode()),
                   'cuModuleGetFunction')
        return func

    def param_layout(self, func):
        layout = []
        for index in range(4096):
            offset = ctypes.c_size_t()
            size = ctypes.c_size_t()
            code = self.lib.cuFuncGetParamInfo(func, ctypes.c_size_t(index), ctypes.byref(offset),
                                               ctypes.byref(size))
            if code == 1:  # CUDA_ERROR_INVALID_VALUE past the last parameter
                return layout
            self.check(code, 'cuFuncGetParamInfo')
            layout.append((offset.value, size.value))
        raise ValueError('parameter query did not terminate')

    def map_buffer(self, size, straddle):
        reserve = reservation_bytes(size, self.granularity, straddle)
        start = ctypes.c_uint64()
        self.check(self.lib.cuMemAddressReserve(ctypes.byref(start), ctypes.c_size_t(reserve),
                                                ctypes.c_size_t(0), ctypes.c_uint64(0),
                                                ctypes.c_uint64(0)), 'cuMemAddressReserve')
        data_base, map_start, map_bytes = placement(start.value, reserve, size, self.granularity, straddle)
        handle = ctypes.c_uint64()
        self.check(self.lib.cuMemCreate(ctypes.byref(handle), ctypes.c_size_t(map_bytes),
                                        ctypes.byref(self.prop), ctypes.c_uint64(0)), 'cuMemCreate')
        self.check(self.lib.cuMemMap(ctypes.c_uint64(map_start), ctypes.c_size_t(map_bytes),
                                     ctypes.c_size_t(0), handle, ctypes.c_uint64(0)), 'cuMemMap')
        access = CUmemAccessDesc()
        access.location.type = 1
        access.location.id = self.device
        access.flags = 3  # CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.check(self.lib.cuMemSetAccess(ctypes.c_uint64(map_start), ctypes.c_size_t(map_bytes),
                                           ctypes.byref(access), ctypes.c_size_t(1)), 'cuMemSetAccess')
        self.mappings.append((start.value, reserve, map_start, map_bytes, handle))
        return data_base

    def write(self, address, data):
        self.check(self.lib.cuMemcpyHtoD_v2(ctypes.c_uint64(address), data, ctypes.c_size_t(len(data))),
                   'cuMemcpyHtoD')

    def read(self, address, size):
        out = ctypes.create_string_buffer(size)
        self.check(self.lib.cuMemcpyDtoH_v2(out, ctypes.c_uint64(address), ctypes.c_size_t(size)),
                   'cuMemcpyDtoH')
        return out.raw

    def launch(self, func, grid, block, shared, arguments):
        holders = [ctypes.create_string_buffer(bytes(a), max(len(a), 1)) for a in arguments]
        params = (ctypes.c_void_p * max(len(holders), 1))(*[ctypes.cast(h, ctypes.c_void_p) for h in holders])
        if shared > 48 * 1024:
            self.check(self.lib.cuFuncSetAttribute(func, 8, ctypes.c_int(shared)), 'cuFuncSetAttribute')
        self.check(self.lib.cuLaunchKernel(func, *[ctypes.c_uint(x) for x in grid],
                                           *[ctypes.c_uint(x) for x in block], ctypes.c_uint(shared),
                                           None, params, None), 'cuLaunchKernel')
        self.check(self.lib.cuCtxSynchronize(), 'cuCtxSynchronize')


class CudaError(RuntimeError):
    def __init__(self, what, code, name):
        super().__init__(f'{what} failed: {name} ({code})')
        self.code = code
        self.name = name


class CUmemLocation(ctypes.Structure):
    _fields_ = [('type', ctypes.c_int), ('id', ctypes.c_int)]


class CUmemAllocFlags(ctypes.Structure):
    _fields_ = [('compressionType', ctypes.c_ubyte), ('gpuDirectRDMACapable', ctypes.c_ubyte),
                ('usage', ctypes.c_ushort), ('reserved', ctypes.c_ubyte * 4)]


class CUmemAllocationProp(ctypes.Structure):
    _fields_ = [('type', ctypes.c_int), ('requestedHandleTypes', ctypes.c_int),
                ('location', CUmemLocation), ('win32HandleMetaData', ctypes.c_void_p),
                ('allocFlags', CUmemAllocFlags)]


class CUmemAccessDesc(ctypes.Structure):
    _fields_ = [('location', CUmemLocation), ('flags', ctypes.c_int)]


# ---------------------------------------------------------------- one case

def assemble(ptxas, ptx_path, arch, workdir):
    out = Path(workdir) / 'recovered.cubin'
    result = subprocess.run([ptxas, f'-arch={arch}', str(ptx_path), '-o', str(out)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return None, (result.stderr or result.stdout).strip().splitlines()[:5]
    return out.read_bytes(), []


def run_case(case, image_path, ptx_path, ptxas, arch='sm_120', only_sets=None):
    image = Path(image_path).read_bytes()
    ptx = Path(ptx_path).read_bytes()
    result = {
        'schema': RESULT_SCHEMA, 'case': case['name'], 'kernel': case['kernel'],
        'image_sha256': sha256_bytes(image), 'recovered_ptx_sha256': sha256_bytes(ptx),
        'grid': case['grid'], 'block': case['block'], 'shared_bytes': case.get('shared_bytes', 0),
        'input_sets': [],
    }
    expected = case.get('image_sha256')
    if expected and expected != result['image_sha256']:
        result.update(status='error', reason='image sha256 differs from the case')
        return result
    with tempfile.TemporaryDirectory() as work:
        cubin, errors = assemble(ptxas, ptx_path, arch, work)
    if cubin is None:
        result.update(status='failed', reason='ptxas rejected the recovered PTX', ptxas_errors=errors)
        return result
    cuda = Cuda()
    original = cuda.function(cuda.load(image), case['kernel'])
    recovered = cuda.function(cuda.load(cubin), case['kernel'])
    packed_template = bytes.fromhex(case['parameters_hex'])
    original_layout = cuda.param_layout(original)
    recovered_layout = cuda.param_layout(recovered)
    end = max((o + s for o, s in original_layout), default=0)
    if end != len(packed_template):
        result.update(status='error', reason=f'original parameters end at {end} bytes, '
                      f'the case holds {len(packed_template)}')
        return result
    result['original_layout'] = original_layout
    result['recovered_layout'] = recovered_layout
    # The recovered kernel gets the original bytes through the parameter byte
    # map; its declared offsets must be the ones the driver reports.
    byte_map = param_map.byte_map(ptx.decode(), case['kernel'])
    if [(r['recovered_offset'], r['bytes']) for r in byte_map] != [tuple(x) for x in recovered_layout]:
        result.update(status='error', reason='parameter byte map does not match the recovered entry')
        return result
    result['parameter_byte_map'] = byte_map
    grid, block, shared = case['grid'], case['block'], case.get('shared_bytes', 0)
    loaded = param_map.loaded_bytes(ptx.decode(), case['kernel'])
    all_passed = True
    unread_holds = True
    for spec in input_sets(case):
        if only_sets and spec['name'] not in only_sets:
            continue
        record = {'name': spec['name'], 'seed': spec['seed']}
        straddle = spec.get('straddle_4g')
        bases = {}
        for buf in case['buffers']:
            wants = straddle == 'all' or (isinstance(straddle, list) and buf['name'] in straddle)
            bases[buf['name']] = cuda.map_buffer(int(buf['bytes']), bool(wants))
        packed, relocations = relocate(packed_template, case['buffers'], bases)
        record['relocations'] = len(relocations)
        # A stale pointer in an unused field is not an argument.
        relocations = [r for r in relocations if loaded.intersection(range(r['offset'], r['offset'] + 8))]
        ignored = unread_ranges(original_layout, loaded, [r['offset'] for r in relocations])
        result['domain'] = launch_domain(packed_template, relocations, grid, block, shared, ignored)
        strict_domain = launch_domain(packed_template, relocations, grid, block, shared)
        record['straddles'] = sorted(n for n, b in bases.items()
                                     if (b // FOUR_GIB) != ((b + int(next(x['bytes'] for x in case['buffers'] if x['name'] == n)) - 1) // FOUR_GIB))
        contents = {buf['name']: fill_bytes(buf.get('init'), spec['seed'], buf['name'], int(buf['bytes']))
                    for buf in case['buffers']}

        def reset():
            for buf in case['buffers']:
                base = bases[buf['name']]
                cuda.write(base - GUARD_BYTES, bytes([GUARD_FILL]) * GUARD_BYTES)
                cuda.write(base, contents[buf['name']])
                cuda.write(base + int(buf['bytes']), bytes([GUARD_FILL]) * GUARD_BYTES)

        def snapshot():
            return {buf['name']: cuda.read(bases[buf['name']] - GUARD_BYTES,
                                           int(buf['bytes']) + 2 * GUARD_BYTES)
                    for buf in case['buffers']}

        try:
            reset()
            cuda.launch(original, grid, block, shared, slice_arguments(packed, original_layout))
            first = snapshot()
            reset()
            cuda.launch(original, grid, block, shared, slice_arguments(packed, original_layout))
            second = snapshot()
            if ignored:
                reset()
                cuda.launch(original, grid, block, shared,
                            slice_arguments(scramble(packed, ignored, spec['seed']), original_layout))
                record['original_ignores_unread_bytes'] = snapshot() == first
        except CudaError as error:
            record.update(status='error', reason=f'original kernel: {error}')
            result['input_sets'].append(record)
            all_passed = False
            break
        if first != second:
            record.update(status='inconclusive', reason='original kernel is not deterministic')
            result['input_sets'].append(record)
            all_passed = False
            continue
        # If the original reacts to a byte the recovered kernel cannot read, the
        # results agree only for the recorded value of that byte.
        unread_holds = unread_holds and record.get('original_ignores_unread_bytes', True)
        if not unread_holds:
            result['domain'] = strict_domain
        record['changed_buffers'] = sorted(n for n in first
                                           if first[n][GUARD_BYTES:-GUARD_BYTES] != contents[n])
        try:
            reset()
            cuda.launch(recovered, grid, block, shared, param_map.arguments(packed, byte_map))
            third = snapshot()
        except (CudaError, ValueError) as error:
            record.update(status='failed', reason=f'recovered kernel: {error}')
            result['input_sets'].append(record)
            all_passed = False
            break  # a fault leaves the context unusable
        differences, tolerated = compare_buffers(case, contents, first, third)
        if case.get('bf16_output_ulps'):
            record['bf16_output_ulps'] = case['bf16_output_ulps']
            record['tolerated_buffers'] = tolerated
        record['status'] = 'passed' if not differences else 'failed'
        if differences:
            record['first_difference'] = differences[0]
            record['differences'] = differences
            all_passed = False
        result['input_sets'].append(record)
    result['status'] = 'passed' if all_passed and result['input_sets'] else 'failed'
    return result


# ---------------------------------------------------------------- record

def record_results(variants_path, results):
    """Write admission results into recovered-variants.json (tools/sass_runtime/instrument.py).

    results are admission results (run_case), optionally with 'lifter_rc' and
    'lifter_reason_codes' (default: accepted). Results are grouped by the entry
    they were run for (kernel, recovered PTX sha256); an entry is admitted for
    the launch domain of every result that admission.decide() admits.
    Returns the number of entries written.
    """
    variants = json.loads(Path(variants_path).read_text())
    grouped = {}
    for r in results:
        grouped.setdefault((r['kernel'], r['recovered_ptx_sha256']), []).append(r)
    touched = 0
    for entry in variants.get('variants', []):
        rows = grouped.get((entry.get('kernel'), entry.get('recovered_ptx_sha256')))
        if not rows:
            continue
        cases, domains, byte_map = [], [], None
        for r in rows:
            admitted, why = decide(r.get('lifter_rc', 0), r.get('lifter_reason_codes', []), r['status'])
            if admitted and any(s.get('tolerated_buffers') for s in r.get('input_sets', [])):
                why = 'within declared BF16 output tolerance; all other bytes equal'
            cases.append({'case': r.get('case'), 'status': r['status'], 'admitted': admitted, 'decision': why,
                          'image_sha256': r.get('image_sha256'),
                          'input_sets': [{k: s[k] for k in ('name', 'seed', 'status', 'first_difference',
                                                       'bf16_output_ulps', 'tolerated_buffers')
                                          if k in s} for s in r.get('input_sets', [])],
                          'result_sha256': sha256_bytes(json.dumps(r, sort_keys=True).encode())})
            if admitted and r.get('image_sha256') == entry.get('source_image_sha256'):
                domains.append(r['domain'])
                byte_map = r['parameter_byte_map']
        entry['admission'] = {'status': 'passed' if domains else 'failed', 'domains': domains,
                              'parameter_byte_map': byte_map, 'cases': cases}
        touched += 1
    Path(variants_path).write_text(json.dumps(variants, indent=2, sort_keys=True) + '\n')
    return touched


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--case', required=True, help='case JSON file, or cases file with --name')
    run.add_argument('--name')
    run.add_argument('--image', required=True)
    run.add_argument('--ptx', required=True)
    run.add_argument('--ptxas', default=os.environ.get('HBFSIM_PTXAS', 'ptxas'))
    run.add_argument('--arch', default='sm_120')
    run.add_argument('--input-set', action='append')
    run.add_argument('--out')
    rec = sub.add_parser('record')
    rec.add_argument('--variants', required=True)
    rec.add_argument('results', nargs='+')
    args = parser.parse_args(argv)
    if args.command == 'run':
        data = json.loads(Path(args.case).read_text())
        case = data
        if 'cases' in data:
            matches = [c for c in data['cases'] if c['name'] == args.name]
            if len(matches) != 1:
                parser.error(f'case {args.name!r} not found exactly once')
            case = matches[0]
        result = run_case(case, args.image, args.ptx, args.ptxas, args.arch, args.input_set)
        text = json.dumps(result, indent=1, sort_keys=True)
        if args.out:
            Path(args.out).write_text(text + '\n')
        print(text)
        return 0 if result['status'] == 'passed' else 1
    touched = record_results(args.variants, [json.loads(Path(p).read_text()) for p in args.results])
    print(f'recorded admission results into {touched} variant(s)')
    return 0 if touched else 1


if __name__ == '__main__':
    sys.exit(main())
