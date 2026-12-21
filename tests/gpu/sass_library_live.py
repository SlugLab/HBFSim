#!/usr/bin/env python3
"""Launch an unmodified CUDA library image with recorded argument layouts."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/sass_runtime'))
import admission


class Options(ct.Structure):
    _fields_ = [('profile', ct.c_char_p), ('report', ct.c_char_p), ('mode', ct.c_uint32),
                ('capacity', ct.c_uint32), ('timeout', ct.c_uint64)]


def launch(args):
    image = args.image.read_bytes()
    cases = json.loads(args.cases.read_text())['cases']
    if not cases or any(c['image_sha256'] != hashlib.sha256(image).hexdigest() for c in cases):
        raise ValueError('recorded case does not match library image')
    cuda = admission.Cuda()
    ctx = ct.c_void_p()
    if not args.native:
        cuda.lib.cuLaunchKernel = ct.CDLL(None).cuLaunchKernel
        lib = ct.CDLL(str(Path(os.environ['HBFSIM_BUILD_DIR']) / 'libhbfsim.so'))
        options = Options(os.fsencode(args.profile), os.fsencode(args.out.parent), 1, 256, 30_000_000_000)
        if lib.hbfsim_context_create(ct.byref(options), ct.byref(ctx)):
            raise RuntimeError('hbfsim_context_create')
    # Private driver lookups bypass the global launch-gate wrappers. A
    # recycled CUfunction must get a fresh binding after every unload.
    for _ in range(args.reloads):
        module = ct.c_void_p()
        cuda.check(cuda.lib.cuModuleLoadDataEx(ct.byref(module), image, 0, None, None), 'cuModuleLoadDataEx')
        for symbol in dict.fromkeys(c['kernel'] for c in cases):
            cuda.function(module, symbol)
        cuda.check(cuda.lib.cuModuleUnload(module), 'cuModuleUnload')
    module = cuda.load(image)
    records = []
    launches = []
    for c in cases:
        fn = cuda.function(module, c['kernel'])
        buffers = c['buffers']
        bases = {}
        for b in buffers:
            address = ct.c_uint64()
            cuda.check(cuda.lib.cuMemAlloc_v2(ct.byref(address), ct.c_size_t(b['bytes'])), 'cuMemAlloc')
            bases[b['name']] = address.value
        packed, relocations = admission.relocate(bytes.fromhex(c['parameters_hex']), buffers, bases)
        if len(relocations) != len(buffers):
            raise RuntimeError('pointer relocations')
        raw = {}
        for b in buffers:
            name = b['name']
            raw[name] = admission.fill_bytes(b['init'], 1, name, b['bytes'])
            cuda.write(bases[name], raw[name])
        launches.append((c, fn, bases, raw, packed))
        if ctx:
            opt = (ct.c_uint32 * 4)(1, 1, 0, 0)
            rc = lib.hbfsim_register_device(ctx, ct.c_void_p(bases['weight']), ct.c_size_t(len(raw['weight'])), opt)
            if rc:
                raise RuntimeError(f'register weight failed: {rc}')
    for c, fn, bases, raw, packed in launches:
        stats = (ct.c_uint64 * 5)()
        waits = (ct.c_uint64 * 4)()
        if ctx and (lib.hbfsim_get_stats(ctx, stats) or lib.hbfsim_get_wait_stats(ctx, waits)):
            raise RuntimeError('before launch')
        before = list(stats) + list(waits)
        launch_args = admission.slice_arguments(packed, cuda.param_layout(fn))
        cuda.launch(fn, c['grid'], c['block'], c['shared_bytes'], launch_args)
        result = {n: cuda.read(bases[n], len(data)) for n, data in raw.items()}
        if ctx and (lib.hbfsim_get_stats(ctx, stats) or lib.hbfsim_get_wait_stats(ctx, waits)):
            raise RuntimeError('after launch')
        delta = [x - y for x,y in zip(list(stats)+list(waits), before)]
        records.append(dict(case=c['name'], weight=bases['weight'], fast_requests=delta[2],
                            fast_ns=delta[4], waits=delta[5], charged_ns=delta[6], realized_ns=delta[7],
                            changed=sorted(k for k in raw if raw[k] != result[k]),
                            buffers={k: hashlib.sha256(v).hexdigest() for k,v in result.items()}))
        args.out.write_text(json.dumps(records,indent=2)+'\n')
    if ctx:
        lib.hbfsim_context_destroy(ctx)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', type=Path, required=True)
    ap.add_argument('--image', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reloads', type=int, default=0)
    ap.add_argument('--native', action='store_true')
    ap.add_argument('--profile', type=Path, default=ROOT/'configs/profiles/nominal.json')
    launch(ap.parse_args())
