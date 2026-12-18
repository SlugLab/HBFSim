"""Parameter byte map between an original kernel launch and a recovered entry.

A recovered kernel is launched with the parameter bytes of the original launch.
Each parameter of the recovered entry takes its bytes from one range of the
original packed parameter block:

- The SASS lifter names a parameter after the 8-byte constant-bank slot it was
  read from: 'out' is slot 0, 'in' slot 1, 'paramN' slot N. Its bytes start at
  8 * N of the original block, whatever offset PTX packing gives it in the
  recovered entry (two u32 parameters are packed 4 bytes apart).
- Any other parameter name (native PTX) keeps its declared offset.

The map is a list of {recovered_index, recovered_offset, source_offset, bytes}.
"""

import re

ENTRY = re.compile(r'\.entry\s+([A-Za-z_$][\w$.]*)\s*\(([^)]*)\)', re.S)
PARAM = re.compile(r'\.param\s+(?:\.align\s+(\d+)\s+)?\.([busf])(\d+)\s+'
                   r'(?:\.ptr\s+(?:\.(?:global|const|local|shared)\s+)?(?:\.align\s+\d+\s+)?)?'
                   r'([A-Za-z_$%][\w$]*)(?:\[(\d+)\])?')
SLOT = re.compile(r'param(\d+)$')


def entry_parameters(ptx, kernel):
    for match in ENTRY.finditer(ptx):
        if match[1] == kernel:
            return match[2]
    raise ValueError(f'no entry {kernel} in the PTX')


def byte_map(ptx, kernel):
    rows, offset = [], 0
    for index, match in enumerate(PARAM.finditer(entry_parameters(ptx, kernel))):
        width = int(match[3]) // 8
        count = int(match[5]) if match[5] else 1
        align = int(match[1]) if match[1] else width
        size = width * count
        offset = (offset + align - 1) // align * align
        name = match[4]
        if name == 'out':
            source = 0
        elif name == 'in':
            source = 8
        elif SLOT.match(name):
            source = 8 * int(SLOT.match(name)[1])
        else:
            source = offset
        rows.append({'recovered_index': index, 'recovered_offset': offset,
                     'source_offset': source, 'bytes': size})
        offset += size
    return rows


def arguments(packed, rows):
    """Bytes of each recovered parameter, taken from the original parameter block."""
    out = []
    for row in rows:
        start, size = row['source_offset'], row['bytes']
        if start + size > len(packed):
            raise ValueError(f"recovered parameter {row['recovered_index']} reads {start:#x}+{size}, "
                             f'outside the {len(packed)} parameter bytes of the original launch')
        out.append(packed[start:start + size])
    return out

def annotate_pointers(ptx, kernel, pointer_offsets):
    """Mark the parameters whose source bytes held a device pointer as .ptr .global.

    The HBF pass reports a u64 parameter as a pointer only when it is declared
    .ptr or flows through ld.param.u64 and cvta.to.global into an address; the
    lifter loads 64-bit parameters as two u32 halves, so neither holds and the
    launch gate would treat every pointer argument as an opaque scalar. The
    admission test knows which 8-byte slots of the original launch held
    pointers (they were relocated). The qualifier does not change the
    parameter layout. pointer_offsets are source offsets in the original block.
    """
    match = next((m for m in ENTRY.finditer(ptx) if m[1] == kernel), None)
    if match is None:
        raise ValueError(f'no entry {kernel} in the PTX')
    rows = byte_map(ptx, kernel)
    params = list(PARAM.finditer(match[2]))
    wanted = set(pointer_offsets)
    text = match[2]
    for row, param in reversed(list(zip(rows, params))):
        if row['source_offset'] not in wanted:
            continue
        wanted.discard(row['source_offset'])
        if param[2] not in 'bu' or param[3] != '64' or param[5] or param[1]:
            raise ValueError(f"parameter {param[4]} at {row['source_offset']:#x} is not a 64-bit parameter")
        replacement = f'.param .{param[2]}64 .ptr .global .align 1 {param[4]}'
        text = text[:param.start()] + replacement + text[param.end():]
    if any(o in {r['source_offset'] for r in rows} for o in wanted):
        raise ValueError('pointer offsets could not be applied')
    start, end = match.span(2)
    return ptx[:start] + text + ptx[end:]
