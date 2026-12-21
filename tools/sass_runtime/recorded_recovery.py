"""Recover individual discovered entries for GPU admission, never for direct launch."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import instrument
import param_map
from cubin_abi import cubin_entries
from sass_recovery import entry_names, ptx_target


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()


def checked_candidate(report, kernel, sass_hash):
    """Approximate synchronization needs a launch-specific GPU comparison.

    Reject missing rows and unknown address/control lowerings even on a zero
    tool exit. Strict mode is also consumed by the lifter itself.
    """
    if (report['kernel'] != kernel or report['source']['sass_sha256'] != sass_hash
            or report['observed_sm'] != 'sm_120' or not report['raw_instruction_rows']
            or report['raw_instruction_rows'] != report['parsed_selected_instructions']
            or report['reasons'] or report['upstream_diagnostics'] or report['rejected_rows']
            or report['ptxas']['status'] != 'PASSED'):
        return False
    if report['status'] == 'RECOVERED_EXACT':
        return not report['approximations']
    if report['status'] != 'RECOVERED_APPROXIMATE' or os.getenv('HBFSIM_SASS_LIFTER_STRICT') == '1':
        return False
    return bool(report['approximations']) and all(
        row['class'] in ('synchronization', 'domain') for row in report['approximations'])


def complete_rewrite(variant, manifest):
    return (manifest['kernel'] == variant['kernel'] and
            manifest['module_id'] == 'ptx:sha256:' + variant['recovered_ptx_sha256'] and
            manifest['instrumented'] and manifest['rewritten_instructions'] > 0 and
            manifest['unsupported_instructions'] == 0 and not manifest['unsupported_parameters'])


def check_rewrite(runtime, variant, build, path):
    """Check the annotated candidate with the same plugin used at binding."""
    source = runtime / variant['recovered_ptx']
    if digest(source) != variant['recovered_ptx_sha256']:
        raise ValueError('candidate PTX changed before admission')
    instrument.transform_for_runtime(build / 'libptxpass_hbf.so', source.read_text(), variant['kernel'], path)
    if not complete_rewrite(variant, json.loads(path.read_text())):
        raise ValueError('incomplete rewrite of recovered PTX')


def selected_images(image, cuobjdump, scratch, selected):
    """Keep only a unique SM120 definition with no matching embedded PTX."""
    with image.open('rb') as stream:
        kind = instrument.detect(stream.read(64))
    if kind == 'cubin':
        return {name: image for name in selected}
    if kind != 'fatbin':
        raise ValueError('expected cubin or fatbin')
    instrument.command([cuobjdump, '-xelf', 'sm_120', str(image)], cwd=scratch)
    instrument.command([cuobjdump, '-xptx', 'all', str(image)], cwd=scratch)
    native = set()
    for path in scratch.glob('*.ptx'):
        native.update(entry_names(path.read_text()))
    members = {}
    for path in scratch.glob('*.sm_120.cubin'):
        for name in (cubin_entries(cuobjdump, path, allow_empty=True) & selected) - native:
            if name in members:
                raise ValueError(f'duplicate binary entry {name}')
            members[name] = path
    return members


def recover(image, output, build, names, assembler):
    """Write a candidate per observed entry. Admission checks the driver ABI."""
    if image.stem != digest(image):
        raise ValueError('discovery image digest changed')
    dirs = list(instrument.cuda_tool_dirs(build))
    cuobjdump = instrument.tool('cuobjdump', None, *(d / 'cuobjdump' for d in dirs))
    lifter = instrument.tool('hbfsim_sass_recovery_diagnostic', os.getenv('HBFSIM_SASS_LIFTER'),
                             build / 'sass-lifter/release/hbfsim_sass_recovery_diagnostic')
    runtime = output / 'runtime'
    runtime.mkdir()
    variants, errors = [], {}
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        members = selected_images(image, cuobjdump, Path(tmp), names)
        listings = {}
        for index, kernel in enumerate(sorted(names)):
            if kernel not in members:
                errors[kernel] = 'no unique PTX-less SM120 entry'
                continue
            try:
                if not re.fullmatch(r'[A-Za-z_$][\w$.]*', kernel):
                    raise ValueError('invalid kernel name')
                d = output / str(index)
                d.mkdir()
                ptx, diag = d / 'candidate.ptx', d / 'diagnostics.json'
                member = members[kernel]
                sass = d / 'input.sass'
                sass.write_text(instrument.command([cuobjdump, '--dump-sass', '--function', kernel,
                                                    str(member)]))
                def lift(source, diagnostics):
                    return subprocess.run([lifter, '--input', str(source), '--kernel', kernel,
                                           '--sm', 'sm_120', '--ptx-out', str(ptx),
                                           '--diagnostics-out', str(diagnostics), '--ptxas', assembler],
                                          capture_output=True, text=True).returncode

                if lift(sass, diag):
                    # cuobjdump --function can change instruction column spacing.
                    # Some exact fingerprints were recorded from whole members.
                    # Let the same lifter check that rendering of this entry.
                    if not diag.is_file():
                        raise ValueError('lifter failed without diagnostics')
                    diag.rename(d / 'filtered-diagnostics.json')
                    if member not in listings:
                        path = output / f'{digest(member)}.sass'
                        with path.open('wb') as stream:
                            disasm = subprocess.run([cuobjdump, '--dump-sass', str(member)],
                                                    stdout=stream, stderr=subprocess.PIPE)
                        if disasm.returncode:
                            raise ValueError(disasm.stderr.decode(errors='replace'))
                        listings[member] = path
                    sass = listings[member]
                    if lift(sass, diag):
                        raise ValueError(f'recovery rejected; see {diag}')
                sass_hash = digest(sass)
                report = json.loads(diag.read_text())
                if not checked_candidate(report, kernel, sass_hash):
                    raise ValueError('unverified recovery rows')
                text = ptx.read_text()
                if entry_names(text) != [kernel] or ptx_target(text) != 'sm_120':
                    raise ValueError('recovered entry or architecture changed')
                layout = instrument.cubin_parameter_layout(cuobjdump, members[kernel], kernel)
                original = digest(ptx)
                text = param_map.restore_layout(text, kernel, [(p['offset'], p['size']) for p in layout])
                sha = hashlib.sha256(text.encode()).hexdigest()
                target = runtime / f'{sha}.recovered.ptx'
                target.write_text(text)
                variants.append(dict(kernel=kernel, recovery='sass', sm='sm_120',
                                     source_image_sha256=image.stem, source_cubin_sha256=digest(members[kernel]),
                                     lifted_ptx_sha256=original,
                                     sass_sha256=sass_hash, lifter_sha256=digest(shutil.which(str(lifter))),
                                     recovery_status=report['status'], recovered_ptx=target.name,
                                     recovered_ptx_sha256=sha, parameter_byte_map=param_map.byte_map(text, kernel)))
            except (ValueError, OSError, KeyError) as exc:
                errors[kernel] = str(exc)
    (runtime / 'recovered-variants.json').write_text(json.dumps(
        {'schema': 'hbfsim.sass_recovered_variants.v1', 'variants': variants}, indent=2) + '\n')
    return dict(image_sha256=image.stem, kernels=[v['kernel'] for v in variants],
                rejected=errors, exit=0 if variants else 1)
