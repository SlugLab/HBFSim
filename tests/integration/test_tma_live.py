"""Check the real plugin before loading its PTX on the GPU."""
import ctypes as ct
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

def transform(plugin, source, name):
    buf = ct.create_string_buffer(16 << 20)
    payload = dict(input=dict(full_ptx=source, to_patch_kernel=name,
                              global_ebpf_map_info_symbol='map_info',
                              ebpf_communication_data_symbol='constData'), ebpf_instructions=[])
    process = ct.CDLL(str(plugin)).process_input
    rc = process(json.dumps(payload).encode(), len(buf), buf)
    assert not rc, buf.value[:500]
    return json.loads(buf.value)['output_ptx']

def check(directory):
    p = Path(__file__).resolve().parents[1] / 'fixtures/ptx/tma_tiled_live.ptx'
    manifest = directory / 'manifest.jsonl'
    os.environ['HBFSIM_PASS_MANIFEST_PATH'] = str(manifest)
    os.environ['HBFSIM_COVERAGE_PATH'] = str(directory / 'coverage.jsonl')
    s = transform(sys.argv[1], p.read_text(), p.stem)
    record = json.loads(manifest.read_text())
    assert record["tensor_map"] and record["instrumented"] and not record["unsupported_instructions"]
    k = s[s.index('.visible .entry ' + p.stem):]
    assert k.index('__hbfsim_tma_issue') < k.index('cp.async.bulk.tensor.')
    assert k.index('mbarrier.try_wait') < k.index('__hbfsim_tma_barrier_poll') < k.index('ld.shared.u32')
    rc = 0
    if len(sys.argv) > 2:
        output = directory / 'live.ptx'
        output.write_text(s)
        env = dict(os.environ, LD_PRELOAD=sys.argv[3])
        rc = subprocess.call([sys.argv[2], p, output, '2'], env=env, timeout=90)
        if rc == 0:
            launches = [json.loads(row) for row in (directory / 'coverage.jsonl').read_text().splitlines()]
            live = [row for row in launches if row['module_id'] == record['module_id']]
            assert live and all(row['allowed'] and row['requires_instrumented_execution'] for row in live)
    ignored = p.read_text().replace('@!%p1 bra poll;', '')
    assert '__hbfsim_tma_issue' not in transform(sys.argv[1], ignored, p.stem)
    return rc


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='tma-test-') as tmp:
        sys.exit(check(Path(tmp)))
