"""Splice address-labelled Concordia PTX into an enclosing native PTX function."""

from collections import deque
import re


REGISTER = re.compile(r'%(?:rd|ur|up|r|p)[0-9]+\b')
ADDRESS = re.compile(r'/\*\s*([\da-fA-F]+)\s*\*/\s*')
ROW = re.compile(r'(?:@!?(?:U?P)(?:\d+|T)\s+)?([A-Z][A-Z0-9_.]*)\b(.*?);'
                 r'\s*(?:/\*\s*0x[0-9a-fA-F]+\s*\*/\s*)*')
LABEL = re.compile(r'L_([0-9a-fA-F]+)')
BEGIN = re.compile(r'\.sass_begin(?:\s+in\(([^()]*)\))?(?:\s+out\(([^()]*)\))?')
PHYSICAL = r'(?:U?[RP])(?:0|[1-9]\d*)'
BINDING = re.compile(rf'({PHYSICAL})(?::({PHYSICAL}))?\s*=\s*(%?[a-zA-Z_$][\w$]*)')
DECL = re.compile(r'\.reg\s+\.(?:b32|b64|pred)\s+%(rd|ur|up|r|p)<(\d+)>;')
# Mask non-code while retaining line boundaries and offsets for surgical replacement.
IGNORED = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/')


def _bindings(spec, output=False):
    bindings = []
    seen = set()
    outputs = set()
    for item in spec.split(',') if spec and spec.strip() else []:
        match = BINDING.fullmatch(item.strip())
        if not match:
            raise ValueError(f'invalid register binding {item!r}')
        lo, hi, host = match.groups()
        words = (lo,) if hi is None else (lo, hi)
        if hi and not (lo.startswith('R') and hi == 'R' + str(int(lo[1:]) + 1)):
            raise ValueError(f'expected consecutive R registers in {item!r}')
        if seen.intersection(words) or (output and host in outputs):
            raise ValueError(f'duplicate register binding {item!r}')
        seen.update(words)
        outputs.add(host)
        registers = tuple('%' + word.lower() for word in words)
        bindings.append((registers, host))
    return bindings


def sass_rows(lines):
    """Retain original PCs/encodings; synthesize PCs only for wholly unaddressed blocks."""
    rows = {}
    dump = []
    addressed = None
    for original in lines:
        line = original.partition('//')[0].strip()
        if not line:
            continue
        if re.fullmatch(r'/\*\s*0x[0-9a-fA-F]+\s*\*/', line):
            if not rows:
                raise ValueError('encoding before first SASS instruction')
            dump.append(line)
            continue
        address = ADDRESS.match(line)
        if addressed is None:
            addressed = bool(address)
        if addressed != bool(address):
            raise ValueError('mixed explicit and implicit SASS instruction addresses')
        pc = int(address[1], 16) if address else len(rows) * 16
        instruction = line[address.end():] if address else line
        match = ROW.fullmatch(instruction)
        if not match:
            raise ValueError(f'expected one SASS instruction per line, got {line!r}')
        if rows and pc <= next(reversed(rows)):
            raise ValueError('SASS instruction addresses must increase within a block')
        opcode, operands = match.groups()
        rows[pc] = opcode, operands
        dump.append(line if address else f'/*{pc:04x}*/ {line}')
    if not rows:
        raise ValueError('empty SASS block')
    return rows, '\n'.join(dump)


def _binding_move(regs, host, output):
    ty = 'b64' if len(regs) == 2 else ('pred' if 'p' in regs[0] else 'b32')
    operand = '{' + ', '.join(regs) + '}' if len(regs) == 2 else regs[0]
    dest, src = (host, operand) if output else (operand, host)
    return f'    mov.{ty} {dest}, {src};'


def _memory_address(line, opcode, operands, scratch):
    # The snapshot emits [%rN] for [RN.64]. Its physical high word must be read
    # at each use, since previous instructions can change either word.
    modifiers = set(opcode.split('.')[1:])
    widths = modifiers - {'E'}
    if len(widths) > 1 or widths - {'U8', 'S8', 'U16', 'S16', '32', 'U32', 'S32'}:
        raise ValueError(f'unsupported flat global-memory semantics for {opcode}')
    width = next(iter(widths), 'U32').lower()
    width = 'u32' if width == '32' else width
    operation = 'ld' if opcode.partition('.')[0] == 'LDG' else 'st'
    instruction = re.fullmatch(r'(@!?%\w+\s+)?' + operation + r'\.global\.' + width + r'\s+.+;', line)
    if not instruction:
        raise ValueError(f'memory type mismatch for {opcode} in {line!r}')
    address = re.search(r'\[\s*R(\d+)(\.64)?\s*([+-]\s*(?:0x[\da-fA-F]+|\d+))?\s*\]', operands)
    if not address:
        raise ValueError(f'unsupported SASS address in {operands!r}')
    number = int(address[1])
    offset = int(address[3].replace(' ', ''), 0) if address[3] else 0
    lowered = f'[%r{number}' + (f'{offset:+}' if offset else '') + ']'
    if lowered not in line:
        raise ValueError(f'address mismatch in recovered PTX instruction {line!r}')
    if address[2] or 'E' in modifiers:
        setup = f'mov.b64 {scratch}, {{%r{number}, %r{number + 1}}};'
        high = number + 1
    else:
        setup = f'cvt.u64.u32 {scratch}, %r{number};'
        high = None
    return (instruction[1] or '') + setup, line.replace(lowered, lowered.replace(f'%r{number}', scratch)), high


def _repair_flat_rows(module, rows):
    expected = {pc for pc, (op, args) in rows.items()
                if op.partition('.')[0] in {'LDG', 'STG', 'ST'} and 'desc[' not in args}
    if not expected:
        return module
    scratch = '%rdaddr'
    while scratch in module:
        scratch += '_'
    lines = []
    pc = None
    packed = set()
    # Preserve provenance by matching on original instruction labels, never on
    # the ordinal of a PTX statement (one SASS row can emit several statements).
    rewritten = set()
    used_by_row = {}
    for original in module.splitlines(keepends=True):
        code = original.partition('//')[0].strip()
        label = LABEL.fullmatch(code.removesuffix(':')) if code.endswith(':') else None
        if label:
            pc = int(label[1], 16)
        elif pc is not None and code and code != '}':
            used_by_row.setdefault(pc, set()).update(int(n) for n in re.findall(r'%r(\d+)\b', code))
            if pc in expected:
                if pc in rewritten:
                    raise ValueError(f'ambiguous recovered flat memory operation at {pc:#x}')
                setup, memory, high = _memory_address(code, *rows[pc], scratch)
                if high is not None:
                    packed.add(high)
                rewritten.add(pc)
                lines.extend(('    ' + setup + '\n', '    ' + memory + '\n'))
                continue
        lines.append(original)
    if rewritten != expected:
        raise ValueError('missing recovered flat global-memory instruction')
    # A high word absent from all SASS operands may have been allocated as a
    # lifter temporary. Retain real implicit pair operations and reject overlap.
    explicit = {int(n) for _, args in rows.values() for n in re.findall(r'\bR(\d+)\b', args)}
    for pc, used in used_by_row.items():
        for high in (packed - explicit) & used:
            opcode, args = rows[pc]
            if not (set(opcode.split('.')[1:]) & {'64', 'WIDE'} and
                    re.search(rf'\bR{high - 1}\b', args)):
                raise ValueError(f'implicit R{high} overlaps a recovered temporary at {pc:#x}')
    result = ''.join(lines)
    count = re.search(r'(?m)^([ \t]*\.reg \.b32 %r<)(\d+)(>;)', result)
    if not count:
        raise ValueError('missing physical register declarations for flat global address')
    size = max([int(count[2]), *(number + 1 for number in packed)])
    return (result[:count.start()] + count[1] + str(size) + count[3] +
            f'\n    .reg .b64 {scratch};' + result[count.end():])


def repair_flat_addresses(module, dump_rows):
    """Repair flat global addresses in one recovered entry, preserving its ABI."""
    rows = {}
    for original in dump_rows.splitlines():
        line = original.strip()
        address = ADDRESS.match(line)
        if address:
            pc = int(address[1], 16)
            match = ROW.fullmatch(line[address.end():])
            if not match or pc in rows:
                raise ValueError('expected unique cuobjdump instructions from one selected entry')
            rows[pc] = match.groups()
    return _repair_flat_rows(module, rows)


def repair_integer_add3(module, dump):
    """Lower three original words modulo 2**32, writing the destination last."""
    rows = {}
    for raw in dump.splitlines():
        line = raw.strip()
        address = ADDRESS.match(line)
        if not address:
            continue
        text = line[address.end():]
        match = ROW.fullmatch(text)
        if match and match[1].partition('.')[0] in {'IADD3', 'UIADD3'}:
            pc = int(address[1], 16)
            # cuobjdump may append scheduling annotations to the operand list.
            operands = re.split(r'\s+(?=[?&])', match[2].strip(), maxsplit=1)[0]
            fields = [part.strip() for part in operands.split(',')]
            uniform = match[1].startswith('U')
            discarded = 'UPT' if uniform else 'PT'
            dst = fields[0]
            if (match[1] not in {'IADD3', 'UIADD3'} or len(fields) not in {4, 5, 6}
                    or any(pred != discarded for pred in fields[1:-3])
                    or not re.fullmatch(r'UR\d+' if uniform else r'R\d+', dst)):
                raise ValueError(f'unsupported carry, destination or modifier in {text}')
            terms = []
            for operand in fields[-3:]:
                term = operand.removesuffix('.reuse')
                negative = term.startswith('-')
                term = term.removeprefix('-')
                if term in {'RZ', 'URZ'}:
                    term = '0'
                elif re.fullmatch(r'UR\d+' if uniform else r'U?R\d+', term):
                    term = '%' + term.lower()
                elif re.fullmatch(r'0[xX][0-9a-fA-F]{1,8}|[0-9]{1,10}', term):
                    value = int(term, 16 if term.lower().startswith('0x') else 10)
                    if value > 0xffffffff:
                        raise ValueError(f'IADD3 immediate exceeds 32 bits: {operand}')
                    term = str(value)
                else:
                    raise ValueError(f'unsupported IADD3 source {operand}')
                terms.append((negative, term))
            guard = text.split(None, 1)[0] if text.startswith('@') else ''
            if guard:
                if not re.fullmatch(r'@!?U?P\d+', guard):
                    raise ValueError(f'unsupported IADD3 predicate {guard}')
                guard = re.sub(r'U?P\d+', lambda m: '%' + m[0].lower(), guard) + ' '
            rows[pc] = ('%' + dst.lower(), guard, terms)
    if not rows:
        return module

    # Reuse one PTX temporary. Leave one extra word beyond the largest original
    # R operand for implicit .64 address pairs before allocating the temporary.
    count = re.search(r'(?m)^(\s*\.reg \.b32 %r<)(\d+)(>;)', module)
    existing = [int(reg) for reg in re.findall(r'%r(\d+)\b', module)]
    index = max([int(count[2]) + 1 if count else 0, *(n + 2 for n in existing)])
    scratch = f'%r{index}'
    if count:
        module = module[:count.start(2)] + str(index + 1) + module[count.end(2):]
    else:
        module, n = re.subn(r'(?m)^\{\s*$', '{\n    .reg .b32 %r<' + str(index + 1) + '>;',
                            module, count=1)
        if n != 1:
            raise ValueError('missing kernel body for IADD3 lowering')

    replaced = set()

    def lower(match):
        pc = int(match[1], 16)
        if pc not in rows:
            return match[0]
        replaced.add(pc)
        dst, guard, terms = rows[pc]
        negative, first = terms[0]
        instructions = [f'sub.u32 {scratch}, 0, {first};' if negative else f'mov.b32 {scratch}, {first};']
        for (negative, src), out in zip(terms[1:], (scratch, dst)):
            instructions.append(f'{"sub" if negative else "add"}.u32 {out}, {scratch}, {src};')
        comments = [line for line in match[2].splitlines() if line.lstrip().startswith('//')]
        return match[0].splitlines()[0] + '\n' + ''.join(
            line + '\n' for line in comments + ['    ' + guard + inst for inst in instructions])

    module = re.sub(r'(?m)^L_([0-9a-fA-F]+):\n((?:[ \t]+[^\n]*\n)*)', lower, module)
    if replaced != rows.keys():
        raise ValueError('IADD3 PCs do not match recovered labels')
    return module


def _def_use(code, inputs, outputs):
    """Require a definition on every reaching path, including block fall-through."""
    labels = {line[:-1]: i for i, line in enumerate(code) if line.endswith(':')}
    states = {0: {(reg, None) for reg in inputs}}
    pending = deque([0])
    while pending:
        i = pending.popleft()
        defined = states[i].copy()
        if i == len(code):
            needed = {reg for reg in outputs if (reg, None) not in defined}
            if needed:
                raise ValueError(f'uninitialized SASS output(s): {sorted(needed)}')
            continue
        line = code[i]
        edges = [i + 1]
        if not line.endswith(':'):
            guard = None
            if line.startswith('@'):
                guard, line = line.split(None, 1)
            op, _, args = line.removesuffix(';').partition(' ')
            read = set()
            predicate = guard.lstrip('@!') if guard else None
            if predicate and (predicate, None) not in defined:
                raise ValueError(f'missing SASS predicate binding/definition {predicate}')
            writes = set()
            if op == 'bra':
                if args not in labels:
                    raise ValueError(f'SASS branch escapes its block: {args}')
                edges = [labels[args], i + 1] if guard else [labels[args]]
            elif op.startswith('st.'):
                read.update(REGISTER.findall(args))
            else:
                # All other opcodes emitted in this subset have a first
                # destination (which may be a vector or a pair of predicates).
                dst = re.match(r'\{[^}]*\}|[^,]+', args)
                if not dst:
                    raise ValueError(f'unsupported lifted PTX statement {line!r}')
                writes.update(REGISTER.findall(dst[0]))
                read.update(REGISTER.findall(args[dst.end():]))
            missing = {reg for reg in read if (reg, None) not in defined and (reg, guard) not in defined}
            if missing:
                raise ValueError(f'missing SASS input binding/definition {sorted(missing)} at {line}')
            # A multi-instruction lowering may use a scratch register defined
            # under the same guard. Changing that predicate invalidates such facts.
            defined = {(reg, cond) for reg, cond in defined if not cond or cond.lstrip('@!') not in writes}
            for reg in writes:
                if guard is None:
                    defined.add((reg, None))
                elif predicate not in writes:
                    inverse = ('@' if guard.startswith('@!') else '@!') + predicate
                    defined.add((reg, None if (reg, inverse) in defined else guard))
        for successor in edges:
            joined = defined if successor not in states else states[successor] & defined
            if states.get(successor) != joined:
                states[successor] = joined
                pending.append(successor)
    if len(code) not in states:
        raise ValueError('SASS block has no fall-through to the enclosing PTX')


def _splice_block(lines, begin, sm, prefix, lift):
    inputs = _bindings(begin[1])
    outputs = _bindings(begin[2], output=True)
    rows, dump = sass_rows(lines)
    for opcode, operands in rows.values():
        base = opcode.partition('.')[0]
        if base in {'CALL', 'CAL', 'JCAL', 'RET', 'EXIT', 'JMP', 'JMX', 'JMXU',
                    'BRX', 'PRET', 'BRK', 'CONT', 'LDS', 'STS', 'LDL', 'STL', 'LDC', 'LDCU'}:
            raise ValueError(f'{opcode} requires the enclosing SASS kernel context')
        if base == 'BRA' and not re.fullmatch(r'\s*0x[0-9a-fA-F]+\s*', operands):
            raise ValueError('inline SASS branch requires an explicit instruction address')
        if 'desc[' in operands or 'c[' in operands:
            raise ValueError('descriptor and constant-bank accesses need an explicit kernel ABI')
    kernel = prefix + 'entry'
    module = lift(f'code for {sm}\nFunction : {kernel}\n{dump}\n', kernel, sm)
    module = _repair_flat_rows(module, rows)
    # Only standalone register declarations from a zero-parameter recovered
    # entry are transplantable. A parameter/shared/ABI prelude needs its caller.
    body = re.search(r'\.visible\s+\.entry\s+' + kernel +
                     r'\s*\(\s*\)\s*\{(.*)\}\s*\Z', module, re.S)
    if not body:
        raise ValueError('recovered inline block requires its own parameter ABI')
    declarations = {}
    code = []
    pcs = []
    uses_address = False
    for original in body[1].splitlines():
        line = original.partition('//')[0].strip()
        if not line:
            continue
        if line == '.reg .b64 %rdaddr;' and not code:
            uses_address = True
            continue
        decl = DECL.fullmatch(line)
        if decl and not code:
            declarations[decl[1]] = int(decl[2])
            continue
        label = LABEL.fullmatch(line.removesuffix(':')) if line.endswith(':') else None
        if label:
            pcs.append(int(label[1], 16))
            if pcs[-1] not in rows:
                raise ValueError(f'unexpected label {line} in recovered PTX')
            code.append(line)
            continue
        if not pcs or line.startswith('.') or not line.endswith(';'):
            raise ValueError(f'unsupported inline PTX from lifter: {line!r}')
        code.append(line)
    if pcs != list(rows):
        raise ValueError('SASS and recovered instruction labels differ')
    live_in = {reg for regs, _ in inputs for reg in regs}
    live_out = {reg for regs, _ in outputs for reg in regs}
    _def_use(code, live_in, live_out)

    # Lifter temporaries share PTX register names with physical registers.
    # Expose only words named by SASS or implied by an actual pair operand.
    physical = {'%' + reg.lower() for reg in re.findall(r'\b(?:U?R|U?P)\d+\b', dump)}
    for opcode, operands in rows.values():
        if opcode.split('.')[0] in {'LDG', 'STG', 'ST'} and 'E' in opcode.split('.')[1:]:
            words = re.findall(r'\[(R\d+)\b', operands)
        elif '64' in opcode.split('.')[1:]:
            words = re.findall(r'\b(U?R\d+)\b', operands)
        elif 'WIDE' in opcode.split('.')[1:]:
            words = re.findall(r'^\s*(R\d+)\b', operands)
        else:
            words = []
        words += re.findall(r'\b(R\d+)\.64\b', operands)
        for word in words:
            kind, number = re.fullmatch(r'(U?R)(\d+)', word).groups()
            physical.add(f'%{kind.lower()}{int(number) + 1}')
    unbound = (live_in | live_out) - physical
    if unbound:
        raise ValueError(f'binding does not refer to a physical SASS operand: {sorted(unbound)}')

    used = set(REGISTER.findall('\n'.join(code)))
    if (live_in | live_out) - used:
        raise ValueError(f'binding does not refer to an inline register: {sorted((live_in | live_out) - used)}')
    for reg in used:
        kind, number = re.fullmatch(r'%(\D+)(\d+)', reg).groups()
        declarations[kind] = max(declarations.get(kind, 0), int(number) + 1)

    def localize(text):
        text = re.sub(r'%(rdaddr|rd|ur|up|r|p)(?=[\d<]|\b)', lambda m: m[0] + prefix, text)
        return re.sub(r'\bL_[0-9a-fA-F]+\b', lambda m: prefix + m[0], text)

    block = ['{']
    for kind, count in declarations.items():
        ty = {'rd': 'b64', 'p': 'pred', 'up': 'pred'}.get(kind, 'b32')
        block.append(localize(f'    .reg .{ty} %{kind}<{count}>;'))
    if uses_address:
        block.append(localize('    .reg .b64 %rdaddr;'))
    for regs, host in inputs:
        block.append(_binding_move(tuple(map(localize, regs)), host, False))
    block.extend(localize(line) for line in code)
    for regs, host in outputs:
        block.append(_binding_move(tuple(map(localize, regs)), host, True))
    block.append('}')
    return '\n'.join(block) + '\n'


def splice_inline(source, sm, lift):
    """Return (stitched PTX, number of inline blocks), calling lift(dump,kernel,sm)."""
    if '.sass_' not in source:
        return source, 0
    prefix = '__hbf_inline_'
    while prefix in source:
        prefix += '_'
    masked = IGNORED.sub(lambda m: re.sub(r'[^\n]', ' ', m[0]), source)
    lines = source.splitlines(keepends=True)
    result = []
    pending_function = False
    depth = blocks = 0
    start = None
    for i, code in enumerate(masked.splitlines(keepends=True)):
        marker = code.strip()
        if start is not None:
            if marker.startswith('.sass_begin'):
                raise ValueError(f'nested SASS block at line {i + 1}')
            if marker == '.sass_end':
                try:
                    result.append(_splice_block(lines[start + 1:i], begin, sm,
                                                f'{prefix}{blocks}_', lift))
                except ValueError as exc:
                    raise ValueError(f'inline SASS at line {start + 1}: {exc}') from exc
                blocks += 1
                start = None
            continue
        if marker.startswith('.sass_'):
            begin = BEGIN.fullmatch(marker)
            if not begin or depth < 1:
                raise ValueError(f'invalid inline SASS marker at line {i + 1}')
            start = i
            continue
        # Braces for vector operands balance within the current function. Recognize
        # a body only after an .entry/.func, clearing forward declarations at ';'.
        for token in re.findall(r'\.(?:entry|func)\b|[{};]', code):
            if not depth and token in ('.entry', '.func'):
                pending_function = True
            elif token == '{' and (depth or pending_function):
                depth += 1
                pending_function = False
            elif token == '}' and depth:
                depth -= 1
            elif token == ';':
                pending_function = False
        result.append(lines[i])
    if start is not None:
        raise ValueError(f'unterminated SASS block at line {start + 1}')
    return ''.join(result), blocks
