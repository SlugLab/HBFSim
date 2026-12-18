#!/usr/bin/env python3
"""Compile PTX, inline SASS, cuobjdump SASS, CUDA cubins or fatbins with HBF hooks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from cubin_abi import verify_cubin_abi
from fatbinary import recover_fatbin
from inline_sass import repair_flat_addresses, sass_rows, splice_inline
from ptx_input import coverage_for_pass, prepare_ptx, ptx_code
from sass_recovery import ISA, SassRecovery, append_recovered, entry_names, ptx_target, split_dump


ROOT = Path(__file__).resolve().parents[2]
FATBIN_MAGIC = bytes.fromhex('50 ed 55 ba')
TRANSFORM_ONE = ROOT / 'adapters/vllm/prepare_triton_ptx.py'
INLINE_MARK = '__hbf_inline_'
PARAM = re.compile(r'\.param\s+(?:\.align\s+(\d+)\s+)?\.([busf])(\d+)\s+[A-Za-z_$%][\w$]*(?:\[(\d+)\])?')
SCALAR_BYTES = {'8': 1, '16': 2, '32': 4, '64': 8}


def tool(name, override, *locations):
    if override:
        return override
    return next((str(p) for p in locations if p.is_file()), None) or shutil.which(name) or name


def cuda_tool_dirs(build):
    if os.environ.get('HBFSIM_CUDA_ROOT'):
        yield Path(os.environ['HBFSIM_CUDA_ROOT']) / 'bin'
    cache = build / 'CMakeCache.txt'
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith('CMAKE_CUDA_COMPILER:') and '=' in line:
                yield Path(line.split('=', 1)[1]).parent
                break


def command(argv, **kwargs):
    result = subprocess.run(argv, capture_output=True, text=True, **kwargs)
    if result.returncode:
        raise ValueError(f'{Path(argv[0]).name}: {result.stderr.strip() or result.stdout.strip()}')
    return result.stdout


def source_text(payload):
    return payload.decode('utf-8-sig').replace('\r\n', '\n').replace('\r', '\n')


def detect(payload):
    if payload.startswith(FATBIN_MAGIC):
        return 'fatbin'
    if payload.startswith(b'\x7fELF'):
        if int.from_bytes(payload[18:20], 'little') != 190:  # EM_CUDA
            raise ValueError('expected a CUDA cubin; extract the fatbin from the host ELF first')
        return 'cubin'
    text = source_text(payload)
    if ISA.search(ptx_code(text)):
        return 'ptx'
    if re.search(r'(?m)^\s*code for sm_', text):
        return 'sass'
    raise ValueError('expected a PTX module or a cuobjdump listing; for a kernel body use --format ptx-body --sm sm_XX')


def entry_parts(ptx, kernel):
    """Return (parameter list text, body text) of one .entry in a PTX module."""
    match = re.search(r'\.entry\s+' + re.escape(kernel) + r'\s*\(([^)]*)\)[^{]*\{', ptx)
    if not match:
        raise ValueError(f'{kernel}: entry not found in the recovered module')
    depth, start = 1, match.end()
    for index in range(start, len(ptx)):
        depth += {'{': 1, '}': -1}.get(ptx[index], 0)
        if depth == 0:
            return match[1], ptx[start:index]
    raise ValueError(f'{kernel}: unterminated entry body')


def ptx_parameter_layout(parameters):
    """Byte offset and size of each .param, with PTX natural alignment."""
    layout, offset = [], 0
    for index, match in enumerate(PARAM.finditer(parameters)):
        align, _, bits, count = match.groups()
        element = SCALAR_BYTES.get(bits)
        if element is None:
            raise ValueError(f'unsupported parameter declaration {match[0]}')
        size = element * int(count or 1)
        alignment = int(align or element)
        offset = (offset + alignment - 1) // alignment * alignment
        layout.append({'index': index, 'offset': offset, 'size': size})
        offset += size
    return layout


def cubin_parameter_layout(disassembler, cubin, kernel):
    from cubin_abi import _layouts
    _, _, rows, _ = _layouts(disassembler, cubin, {kernel})[kernel]
    layout = []
    for ordinal in sorted(rows):
        record = rows[ordinal][1]
        match = re.search(r'Offset : (0x[0-9a-fA-F]+) Size : (0x[0-9a-fA-F]+)', record)
        layout.append({'index': ordinal, 'offset': int(match[1], 16), 'size': int(match[2], 16)})
    return layout


def transform_for_runtime(plugin, module, kernel, manifest_path):
    """Run the HBF pass plugin as the runtime would, appending its manifest line."""
    environment = dict(os.environ, HBFSIM_PASS_MANIFEST_PATH=str(manifest_path))
    result = subprocess.run([sys.executable, '-B', str(TRANSFORM_ONE), '--transform-one',
                             '--pass-library', str(plugin), '--kernel', kernel],
                            input=module.encode(), capture_output=True, env=environment)
    if result.returncode:
        raise ValueError(f'{kernel}: HBF pass plugin failed: {result.stderr.decode(errors="replace").strip()}')


def write_runtime_files(directory, joined, origins, payload, lifter, plugin, disassembler, binary_abis):
    """Files the runtime binds recovered kernels from; see docs/reference/sass-recovery.md."""
    recovered = {}
    for kernel, origin in origins.items():
        if origin == 'sass':
            recovered[kernel] = 'sass'
        elif INLINE_MARK in entry_parts(joined, kernel)[1]:
            recovered[kernel] = 'inline_sass'
    if not recovered:
        raise ValueError('--runtime-out: the module has no recovered kernel')
    directory.mkdir()
    data = joined.encode()
    digest = hashlib.sha256(data).hexdigest()
    module_name = f'{digest}.recovered.ptx'
    (directory / module_name).write_bytes(data)
    lifter_path = shutil.which(lifter) or lifter
    lifter_digest = hashlib.sha256(Path(lifter_path).read_bytes()).hexdigest() if Path(lifter_path).is_file() else None
    binaries = {name: path for path, names in binary_abis for name in names}
    variants = []
    for kernel, recovery in recovered.items():
        transform_for_runtime(plugin, joined, kernel, directory / 'pass-manifests.jsonl')
        layout = ptx_parameter_layout(entry_parts(joined, kernel)[0])
        if recovery == 'inline_sass':
            # The entry and its parameter list are the native PTX ones.
            parameters = {'original': layout, 'recovered': layout,
                          'map': [[p['index'], p['index']] for p in layout], 'checked_against_binary': False}
        elif kernel in binaries:
            # verify_cubin_abi has already required identical launch layouts.
            original = cubin_parameter_layout(disassembler, binaries[kernel], kernel)
            if [(p['offset'], p['size']) for p in original] != [(p['offset'], p['size']) for p in layout]:
                raise ValueError(f'{kernel}: recovered parameters do not match the binary launch ABI')
            parameters = {'original': original, 'recovered': layout,
                          'map': [[p['index'], p['index']] for p in layout], 'checked_against_binary': True}
        else:
            # A text listing has no launch ABI to compare against.
            parameters = {'original': None, 'recovered': layout, 'map': None, 'checked_against_binary': False}
        variants.append({'kernel': kernel, 'recovery': recovery, 'sm': ptx_target(joined),
                         'source_image_sha256': hashlib.sha256(payload).hexdigest(),
                         'recovered_ptx': module_name, 'recovered_ptx_sha256': digest,
                         'lifter_sha256': lifter_digest, 'parameter_layout': parameters})
    lines = (directory / 'pass-manifests.jsonl').read_text().splitlines()
    if len(lines) != len(recovered):
        raise ValueError('HBF pass plugin wrote an unexpected number of manifest lines')
    (directory / 'recovered-variants.json').write_text(json.dumps(
        {'schema': 'hbfsim.sass_recovered_variants.v1', 'variants': variants}, indent=2) + '\n')


def run(args):
    out = args.output.absolute()
    if os.path.lexists(out):
        raise ValueError(f'output already exists: {out}')
    runtime_out = args.runtime_out.absolute() if args.runtime_out else None
    if runtime_out and os.path.lexists(runtime_out):
        raise ValueError(f'runtime output already exists: {runtime_out}')
    payload = sys.stdin.buffer.read() if args.input == '-' else Path(args.input).read_bytes()
    fmt = detect(payload) if args.format == 'auto' else args.format
    if args.sm and not re.fullmatch(r'sm_\d+[af]?', args.sm):
        raise ValueError('--sm expects a target such as sm_120')
    if fmt.endswith('-body') and not args.sm:
        raise ValueError('a headerless body requires --sm')
    if args.entry and (not fmt.endswith('-body') or not re.fullmatch(r'[A-Za-z_][\w$]*', args.entry)):
        raise ValueError('--entry names the generated entry in a headerless body')
    build = Path(os.environ.get('HBFSIM_BUILD_DIR', ROOT / 'build'))
    cuda_bins = list(cuda_tool_dirs(build))
    assembler = tool('ptxas', args.ptxas, *(p / 'ptxas' for p in cuda_bins))
    disassembler = tool('cuobjdump', args.cuobjdump, *(p / 'cuobjdump' for p in cuda_bins))
    ptxpass = tool('ptxpass_hbf', args.ptxpass, build / 'src/ptxpass_hbf/ptxpass_hbf')
    lifter = tool('hbfsim_sass_recovery_diagnostic', args.lifter,
                  build / 'sass-lifter/release/hbfsim_sass_recovery_diagnostic')
    plugin = Path(args.pass_library or build / 'libptxpass_hbf.so')
    if runtime_out and not plugin.is_file():
        raise ValueError(f'--runtime-out needs the HBF pass plugin: {plugin}')
    with tempfile.TemporaryDirectory(prefix='.hbfsim-', dir=out.parent) as staging:
        tmp = Path(staging)
        artifacts = tmp / 'artifacts'
        artifacts.mkdir()
        recovery = SassRecovery(lifter, tmp)
        binary_abis = []
        blocks = 0

        def whole_entry(dump, kernel, sm):
            # Repair only flat register-pair addressing. The inline path also
            # binds live registers to its enclosing PTX and handles its own repair.
            return repair_flat_addresses(recovery.lift(dump, kernel, sm), dump)

        if fmt in ('cubin', 'fatbin'):
            # All tools see the same snapshot, including the ABI check, even
            # if the original file is replaced during compilation.
            binary = tmp / ('input.' + fmt)
            binary.write_bytes(payload)
        if fmt == 'fatbin':
            joined, sm, binary_abis, origins = recover_fatbin(
                binary, args.sm, disassembler, tmp, whole_entry)
        elif fmt in ('sass', 'sass-body', 'cubin'):
            listing = (command([disassembler, '--dump-sass', str(binary)])
                       if fmt == 'cubin' else source_text(payload))
            if fmt == 'sass-body':
                _, rows = sass_rows(listing.splitlines())
                listing = f'code for {args.sm}\nFunction : {args.entry or "snippet"}\n{rows}\n'
            sm, functions = split_dump(listing)
            joined = ''
            for name, dump in functions.items():
                module = whole_entry(dump, name, sm)
                joined = append_recovered(joined, module, name) if joined else module
            origins = dict.fromkeys(functions, 'sass')
            if fmt == 'cubin':
                binary_abis.append((binary, list(functions)))
        else:
            source = source_text(payload)
            if fmt == 'ptx-body':
                source = (f'.version 8.7\n.target {args.sm}\n.address_size 64\n'
                          f'.visible .entry {args.entry or "snippet"}()\n{{\n'
                          + source + '\n}\n')
            sm = ptx_target(source)
            joined, blocks = splice_inline(source, sm, recovery.lift)
            origins = dict.fromkeys(entry_names(joined), 'ptx')
        if args.sm and sm != args.sm:
            raise ValueError(f'input target {sm} differs from requested {args.sm}')
        if not origins:
            raise ValueError('the module has no kernel entry point')
        prepared, sites = prepare_ptx(joined)
        response = json.loads(command([ptxpass], input=json.dumps({'full_ptx': prepared})))
        coverage = coverage_for_pass(response['coverage'], sites)
        if response['modified'] != bool(sites):
            raise ValueError('ptxpass modification flag disagrees with the coverage')
        patched = artifacts / 'instrumented.ptx'
        cubin = artifacts / 'instrumented.cubin'
        (artifacts / 'stitched.ptx').write_text(joined)
        patched.write_text(response['output_ptx'])
        command([assembler, '-arch=' + sm, str(patched), '-o', str(cubin)])
        with cubin.open('rb') as stream:
            if detect(stream.read(64)) != 'cubin':
                raise ValueError('ptxas did not produce a CUDA ELF')
        for original, entries in binary_abis:
            verify_cubin_abi(disassembler, original, cubin, entries,
                             allow_extra_entries=fmt == 'fatbin',
                             recovered_entries={name for name in entries if origins[name] == 'sass'})
        manifest = {'format': fmt, 'sm': sm, 'entries': origins, 'inline_blocks': blocks,
                    'coverage': coverage, 'sass_recovery': recovery.records,
                    'input_sha256': hashlib.sha256(payload).hexdigest(),
                    'checked_cubin_abi': [list(names) for _, names in binary_abis],
                    'gpu_executed': False}
        (artifacts / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        if runtime_out:
            write_runtime_files(tmp / 'runtime', joined, origins, payload, lifter, plugin,
                                disassembler, binary_abis)
        if os.path.lexists(out):
            raise ValueError(f'output already exists: {out}')
        if runtime_out and os.path.lexists(runtime_out):
            raise ValueError(f'runtime output already exists: {runtime_out}')
        artifacts.rename(out)
        if runtime_out:
            (tmp / 'runtime').rename(runtime_out)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', metavar='INPUT', help="input file, or '-' for stdin")
    parser.add_argument('--output', '-o', required=True, type=Path,
                        help='new directory for stitched PTX, instrumented PTX, cubin and coverage')
    parser.add_argument('--format', choices=('auto', 'ptx', 'ptx-body', 'sass', 'sass-body', 'cubin', 'fatbin'),
                        default='auto')
    parser.add_argument('--sm', help='exact target for a fatbin or headerless body')
    parser.add_argument('--entry', help='entry name for a headerless body')
    parser.add_argument('--ptxpass', help='ptxpass_hbf executable built with the matching device helper')
    parser.add_argument('--lifter', help='hbfsim_sass_recovery_diagnostic executable')
    parser.add_argument('--ptxas', help='NVIDIA PTX assembler')
    parser.add_argument('--cuobjdump', help='NVIDIA CUDA binary utility')
    parser.add_argument('--runtime-out', type=Path,
                        help='new directory for the recovered module, its pass manifest lines and '
                             'recovered-variants.json')
    parser.add_argument('--pass-library', type=Path,
                        help='HBF pass plugin used for the manifest lines (default: build/libptxpass_hbf.so)')
    args = parser.parse_args()
    try:
        manifest = run(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f'instrument: {error}\n')
    print(f"{args.output}: {manifest['coverage']['rewritten_instructions']} HBF memory sites, "
          f"{manifest['inline_blocks']} inline SASS blocks, {manifest['sm']}")


if __name__ == '__main__':
    main()
