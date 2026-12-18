"""Prepare complete PTX modules for the line-oriented synchronous HBF pass."""

import re


# Quotes protect punctuation in PTX metadata (e.g. .file and .pragma).
_QUOTED = r'"(?:\\[^\n]|[^"\\\n])*"'
_LEXICAL = re.compile(_QUOTED + r'|//[^\n]*|/\*[\s\S]*?\*/|/\*|"')
_SYMBOL = r'[A-Za-z_$%][A-Za-z0-9_$%]*'
_FUNCTION = re.compile(r'(?<![\w$.])\.(?:entry|func)\b')
_HEADER_END = re.compile(r'[;{]')
_BRACE = re.compile(r'[{}]')
_RESERVED = re.compile(r'(?<![\w$])(?:__hbfsim_|__bpftime_|\$L__hbfsim_skip_|%hbfsim_)')
_INTEGER = r'(?:0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9][0-9]*)'
_ADDRESS = re.compile(r'\[\s*(' + _SYMBOL + r')(?:\s*\+\s*(-?)\s*(' + _INTEGER + r')U?)?\s*\]')
_OPCODE = re.compile(r'(?:@\s*(!?)\s*(' + _SYMBOL + r')\s+)?([A-Za-z][\w.:]*)(?=[\s;\[{(])')
_LOCATION = r'(?<![\w$.%])\.loc\s+[0-9]+\s+[0-9]+\s+[0-9]+(?![\w.])'
_BODY_TOKEN = re.compile(_LOCATION + r'|[{};:]')
_DIRECTIVES = {'reg', 'param', 'local', 'shared', 'global', 'const', 'extern',
               'callprototype', 'calltargets', 'branchtargets'}
_NON_HBF_SPACES = {'param', 'shared', 'const', 'local'}
_MEMORY_FAMILIES = {
    'atom', 'red', 'multimem', 'ldu', 'tex', 'tld4', 'suld', 'sust',
    'sured', 'prefetch', 'prefetchu', 'discard', 'applypriority',
    'tensormap', 'ldmatrix', 'stmatrix',
}


def _remove_comments(source):
    def replace(match):
        token = match.group()
        if token in ('/*', '"'):
            raise ValueError("unterminated PTX comment or string")
        if token.startswith('"'):
            return token
        return ' ' + '\n' * token.count('\n')
    return _LEXICAL.sub(replace, source)


def _mask_strings(text):
    return re.sub(_QUOTED, lambda match: ' ' * len(match.group()), text)


def ptx_code(source):
    """Return searchable PTX code with quoted strings and comments removed."""
    return _mask_strings(_remove_comments(source))


def module_target(source):
    """Read the module's exact target, ignoring comments and metadata strings."""
    code = ptx_code(source)
    targets = re.findall(r'(?<![\w$.])\.target\s+(sm_[0-9]+[af]?)(?=[,\s]|$)', code)
    if len(targets) != 1:
        raise ValueError("PTX requires one .target sm_XX directive")
    return targets[0]


def _body_lines(body, mask):
    """Split scopes, labels and statements without splitting vector operands."""
    begin = 0
    aggregate = 0
    for match in _BODY_TOKEN.finditer(mask):
        pos = match.start()
        char = match.group()
        if char.startswith('.loc'):
            if aggregate or mask[begin:pos].strip():
                raise ValueError("unexpected .loc within PTX statement")
            yield ' '.join(char.split())
            begin = match.end()
        elif char == '{' and (aggregate or mask[begin:pos].strip()):
            aggregate += 1
        elif char == '}' and aggregate:
            aggregate -= 1
        elif aggregate:
            continue
        elif char == ';':
            yield re.sub(r'[ \t]*\n\s*', ' ', body[begin:pos + 1].strip())
            begin = pos + 1
        elif char in '{}':
            if mask[begin:pos].strip():
                raise ValueError("unterminated PTX statement before scope boundary")
            yield char
            begin = pos + 1
        elif char == ':' and re.fullmatch(_SYMBOL, mask[begin:pos].strip()):
            yield body[begin:pos].strip() + ':'
            begin = pos + 1
    if aggregate or mask[begin:].strip():
        raise ValueError("unterminated statement in PTX function")


def _spaces(opcode):
    return {part.split('::')[0] for part in opcode.split('.')[1:]}


def _private_access(opcode):
    base = opcode.split('.')[0]
    spaces = _spaces(opcode)
    return base in ('ld', 'st') and bool(spaces & _NON_HBF_SPACES) and 'global' not in spaces


def _prepare_line(line, site, prefix):
    if line in ('{', '}') or re.fullmatch(_SYMBOL + ':', line) or re.fullmatch(_LOCATION, line):
        return [line], False
    if line.startswith('.'):
        if re.fullmatch(r'\.pragma\s+' + _QUOTED + r'\s*;', line):
            return [line], False
        directive = re.match(r'\.(\w+)\b', line)
        if (not directive or directive[1] not in _DIRECTIVES
                or re.search(r'(?<![\w$%.])(?:@|[a-z]\w*\s*\.)', _mask_strings(line))):
            raise ValueError(f"unsupported or ambiguous PTX directive: {line}")
        return [line], False
    match = _OPCODE.match(line)
    if not match:
        raise ValueError(f"unrecognized PTX statement: {line}")
    negation, guard_reg, opcode = match.groups()
    predicate = (negation + guard_reg) if guard_reg else ''
    if guard_reg:
        line = f'@{predicate} ' + line[match.start(3):]
    base = opcode.split('.')[0]
    spaces = _spaces(opcode)
    if _private_access(opcode):
        return [line], False
    if base not in ('ld', 'st') or 'global' not in spaces:
        sync_only = opcode in {'cp.async.commit_group', 'cp.async.bulk.commit_group'} or (
            opcode.startswith(('cp.async.wait_', 'cp.async.bulk.wait_')) and '[' not in line)
        if (base in ('ld', 'st') or base in _MEMORY_FAMILIES or '[' in line
                or (base == 'cp' and not sync_only) or base == 'asm'):
            raise ValueError(f"unsupported memory instruction {opcode}")
        return [line], False

    # The pass accounts for scalar/v2/v4 accesses. Do not let newer vector
    # widths fall through to its scalar byte count.
    if any(re.fullmatch(r'v\d+', part) and part not in ('v2', 'v4') for part in spaces):
        raise ValueError(f"unsupported global access width in {opcode}")
    addresses = list(_ADDRESS.finditer(line))
    if len(addresses) != 1:
        raise ValueError(f"unsupported address expression: {line}")
    address = addresses[0]
    base_reg, minus, literal = address.groups()
    offset = ''
    if literal is not None:
        # PTX follows C octal notation for a leading zero. The existing pass
        # accepts a signed decimal offset, so canonicalize before invoking it.
        radix = 8 if literal.startswith('0') and literal[:2].lower() not in ('0x', '0b') else 0
        value = int(literal, radix) * (-1 if minus else 1)
        if not -(2**63) <= value < 2**63:
            raise ValueError(f"PTX byte offset outside signed 64-bit range: {literal}")
        offset = f'+{value}'
    prelude = []
    # The synchronous pass expects register names starting with %rd. PTX
    # permits arbitrary names and global symbols. Materialize those addresses
    # using an ordinary 64-bit move, confined to this instruction.
    if not base_reg.startswith('%rd'):
        temp = f'%rd{prefix}{site}'
        guard = f'@{predicate} ' if predicate else ''
        prelude.extend([f'.reg .b64 {temp};', f'{guard}mov.b64 {temp}, {base_reg};'])
        base_reg = temp
    line = line[:address.start()] + f'[{base_reg}{offset}]' + line[address.end():]
    if predicate and not predicate.lstrip('!').startswith('%'):
        temp = f'%p{prefix}{site}'
        prelude[0:0] = [f'.reg .pred {temp};', f"mov.pred {temp}, {predicate.lstrip('!')};"]
        line = f"@{'!' if predicate.startswith('!') else ''}{temp}" + line[len(predicate) + 1:]
    return prelude + [line], True


def prepare_ptx(source):
    """Return pass input and the number of identifiable explicit global sites."""
    text = _remove_comments(source)
    code = _mask_strings(text)
    if collision := _RESERVED.search(code):
        raise ValueError(f"input uses a reserved HBF symbol at offset {collision.start()}")
    prefix = '__hbf_input_'
    while prefix in code:
        prefix += '_'
    output = []
    cursor = 0
    sites = 0
    while function := _FUNCTION.search(code, cursor):
        end = _HEADER_END.search(code, function.end())
        if not end:
            raise ValueError("unterminated PTX function header")
        opening = end.start()
        output.append(text[cursor:function.start()])
        output.append(re.sub(r'[ \t]*\n\s*', ' ', text[function.start():opening].strip()))
        if code[opening] == ';':  # An external declaration has no body.
            output.append(';\n')
            cursor = opening + 1
            continue
        depth = 1
        for brace in _BRACE.finditer(code, opening + 1):
            depth += 1 if brace.group() == '{' else -1
            if not depth:
                break
        else:
            raise ValueError("unterminated PTX function body")
        closing = brace.start()
        output.append('\n{\n')
        for line in _body_lines(text[opening + 1:closing], code[opening + 1:closing]):
            lines, global_access = _prepare_line(line, sites + 1, prefix)
            output.extend(part + '\n' for part in lines)
            sites += global_access
        output.append('}\n')
        cursor = closing + 1
    output.append(text[cursor:])
    return ''.join(output), sites


def coverage_for_pass(coverage, expected_count):
    """Check the real pass covered every input site, discounting private spaces."""
    opcodes = coverage['unsupported_opcodes']
    if coverage['unsupported_instructions'] != len(opcodes):
        raise ValueError("inconsistent unsupported opcode count from ptxpass")
    unsupported = [opcode for opcode in opcodes if not _private_access(opcode)]
    if unsupported:
        raise ValueError("unsupported memory instructions: " + ', '.join(unsupported))
    actual = coverage['rewritten_instructions']
    if actual != expected_count or coverage['excluded_functions']:
        raise ValueError(f"PTX coverage mismatch: expected {expected_count}, rewrote {actual}, "
                         f"excluded {coverage['excluded_functions']} functions")
    return {**coverage, 'unsupported_instructions': 0, 'unsupported_opcodes': [],
            'non_hbf_space_instructions': len(opcodes)}
