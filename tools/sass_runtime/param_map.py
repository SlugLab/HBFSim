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


def loaded_bytes(ptx, kernel):
    """Source offsets, in the original parameter block, of every byte the entry can read.

    Parameters are read by ld.param with a constant offset. Any other mention
    of a parameter (its address, for example) counts as reading all of it.
    """
    match = next((m for m in ENTRY.finditer(ptx) if m[1] == kernel), None)
    if match is None:
        raise ValueError(f'no entry {kernel} in the PTX')
    rows = {p[4]: r for p, r in zip(PARAM.finditer(match[2]), byte_map(ptx, kernel))}
    following = ENTRY.search(ptx, match.end())
    body = re.sub(r'//[^\n]*|/\*.*?\*/', '', ptx[match.end():following.start() if following else None], flags=re.S)
    loaded = set()

    def take(load):
        row = rows.get(load[4])
        if row is None:
            return load[0]
        start, size = int(load[5] or 0), int(load[2] or 1) * int(load[3]) // 8
        if start + size > row['bytes']:
            raise ValueError(f'{load[0]} reads past the parameter')
        loaded.update(range(row['source_offset'] + start, row['source_offset'] + start + size))
        return ''

    rest = re.sub(r'ld\.param(\.align\s+\d+)?(?:\.v([24]))?\.[busf](\d+)\s+[^;\[]*\[\s*([A-Za-z_$%][\w$]*)'
                  r'\s*(?:\+\s*(\d+))?\s*\]', take, body)
    for name in set(re.findall(r'[A-Za-z_$%][\w$]*', rest)) & rows.keys():
        row = rows[name]
        loaded.update(range(row['source_offset'], row['source_offset'] + row['bytes']))
    return loaded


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


def restore_layout(ptx, kernel, layout):
    """Keep unused ABI slots so the gate can inspect the original argument list.

    A split aggregate uses the launcher's byte map instead. All bytes read
    by the lifted PTX must be present in the packed original arguments.
    """
    entry = next(m for m in ENTRY.finditer(ptx) if m[1] == kernel)
    rows = byte_map(ptx, kernel)
    used = {(r['source_offset'], r['bytes']): decl[0]
            for r, decl in zip(rows, PARAM.finditer(entry[2]))}
    if any(size > 8 for _, size in layout):
        # The lifter may read two adjacent u32 fields as one u64, or omit
        # unused bytes at the end of a structure. Never read inter-field padding.
        if len(used) != len(rows) or any(
                not any(start <= byte < start + width for start, width in layout)
                for offset, size in used for byte in range(offset, offset + size)):
            raise ValueError('aggregate parameter map references missing bytes')
        return ptx
    if len(used) != len(rows) or not set(used).issubset(layout):
        raise ValueError('recovered fields do not match the binary parameter layout')
    declarations = []
    for index, field in enumerate(layout):
        if field in used:
            declarations.append(used[field])
        elif field[1] in (1, 2, 4, 8):
            declarations.append(f'.param .u{field[1] * 8} unused_scalar_{index}')
        else:
            raise ValueError('cannot restore an omitted aggregate')
    start, end = entry.span(2)
    text = ptx[:start] + '\n    ' + ',\n    '.join(declarations) + '\n' + ptx[end:]
    restored = byte_map(text, kernel)
    if ([(r['source_offset'], r['bytes']) for r in restored] != layout or
            any(r['source_offset'] != r['recovered_offset'] for r in restored)):
        raise ValueError('restored parameter offsets do not match original')
    return text
