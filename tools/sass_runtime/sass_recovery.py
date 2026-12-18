"""Recover exact functions from single-image cuobjdump listings with the shipped lifter."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from inline_sass import repair_integer_add3
from ptx_input import module_target as ptx_target, ptx_code


IMAGE = re.compile(r'^[ \t]*code for (sm_\w+)[ \t]*$', re.M)
FUNCTION = re.compile(r'^[ \t]*(?:Function|function)\s*:[ \t]*(\S+)[ \t]*$', re.M)
ENTRY = re.compile(r'(?<![\w$.])\.entry\s+([A-Za-z_$][\w$.]*)(?![\w$.])(?=[^;{}]*\{)')
ISA = re.compile(r'(?m)^[ \t]*\.version[ \t]+(\d+)\.(\d+)[ \t]*$')
# Only strip headers from modules emitted by the pinned lifter. Preserve the
# original module's architecture, PTX version and address size when joining.
RECOVERED_HEADER = re.compile(
    r'\A\.version \d+\.\d+\s+\.target (sm_\d+)\s+\.address_size 64\s+'
)
ROW = re.compile(r'^\s*/\*\s*([0-9a-fA-F]+)\s*\*/\s*'
                 r'(?:@!?U?P(?:\d+|T)\s+)?([A-Z][A-Z0-9_.]*)\b(.*?);', re.M)


def entry_names(source):
    return ENTRY.findall(ptx_code(source))


def append_recovered(native, recovered, kernel):
    header = RECOVERED_HEADER.match(recovered)
    if not header or header[1] != ptx_target(native) or entry_names(recovered) != [kernel]:
        raise ValueError(f'{kernel}: incompatible recovered PTX module')
    original = ptx_code(native)
    if not re.search(r'(?m)^\s*\.address_size\s+64\s*$', original):
        raise ValueError('SASS recovery requires .address_size 64')
    if kernel in entry_names(native):
        raise ValueError(f'duplicate kernel {kernel}')
    return native.rstrip() + '\n\n' + recovered[header.end():]


def split_dump(text):
    """Enumerate every function in source order and retain all instruction encodings."""
    images = IMAGE.findall(text)
    functions = list(FUNCTION.finditer(text))
    if len(images) != 1 or not functions:
        raise ValueError('expected one cuobjdump architecture image and at least one Function header')
    if len({f[1] for f in functions}) != len(functions):
        raise ValueError('duplicate function name in SASS image')
    sm = images[0]
    listings = {}
    ends = [f.start() for f in functions[1:]] + [len(text)]
    for header, end in zip(functions, ends):
        listings[header[1]] = f'code for {sm}\n' + text[header.start():end]
    return sm, listings


def check_constant_loads(dump, kernel, sm):
    # The shipped SM120 recovery knows the launch dimensions and parameter
    # bank. Other LDC forms can silently become zero or a 32-bit load.
    placeholders = {}
    for row in ROW.finditer(dump):
        opcode, args = row[2], row[3]
        base = opcode.split('.')[0]
        if base in {'LDS', 'STS', 'LDL', 'STL'}:
            raise ValueError(f'{kernel}: {opcode} requires the original shared or local storage layout')
        if not re.search(r'\bc\[', args) and base not in {'LDC', 'LDCU'}:
            continue
        addr = re.fullmatch(r'\s*(U?R\d+),\s*c\[0x0\]\[(0x[\da-fA-F]+)\]\s*', args)
        if (not addr or sm != 'sm_120' or base not in {'LDC', 'LDCU'}
                or opcode not in {base, base + '.64'}):
            raise ValueError(f'{kernel}: no constant-bank mapping for {opcode} {args}')
        offset = int(addr[2], 16)
        wide = opcode.endswith('.64')
        if offset >= 0x380 and offset % (8 if wide else 4) == 0:
            continue
        if not wide and offset in {0x360, 0x364, 0x368, 0x370, 0x374, 0x378}:
            continue
        descriptor = wide and offset == 0x358 and addr[1].startswith('UR')
        if not descriptor and (wide or offset != 0x37c):
            raise ValueError(f'{kernel}: unmapped constant-bank offset {offset:#x}')
        # The lifter substitutes zero for the unused launch word and erases
        # the default descriptor from desc[URn][Rm.64] global addresses.
        placeholders.setdefault(row.start(), set()).add(addr[1])
        if descriptor:
            placeholders[row.start()].add('UR' + str(int(addr[1][2:]) + 1))
    if placeholders:
        reserved = set.union(*placeholders.values())
        # ptxas reuses registers: a placeholder register may hold other data
        # before the load that makes it a placeholder. Without a backward
        # branch (the halting 'BRA <own pc>' after EXIT aside) a row earlier in
        # program order cannot run after that load, so only later uses count.
        # With a backward branch every use in the kernel counts.
        backward = any(row[2] == 'BRA' and re.fullmatch(r'\s*0x[\da-fA-F]+\s*', row[3])
                       and int(row[3], 16) < int(row[1], 16)
                       for row in ROW.finditer(dump))
        first_def = {}
        for start, registers in sorted(placeholders.items()):
            for register in registers:
                first_def.setdefault(register, start)
        for row in ROW.finditer(dump):
            args = row[3]
            if row[2].split('.')[0] in {'LDG', 'STG', 'ST'}:
                args = re.sub(r'desc\[UR\d+\](?=\[R\d+\.64)', '', args)
            uses = set(re.findall(r'\bU?R\d+\b', args)) - placeholders.get(row.start(), set())
            live = reserved if backward else {r for r in reserved if first_def[r] < row.start()}
            if uses & live:
                raise ValueError(f'{kernel}: original launch metadata is used as data at PC {row[1]}')


def check_sass_rows(dump, kernel, sm):
    # The diagnostic already rejects unparsed rows and unsupported opcodes.
    # These forms can be simplified without a diagnostic in its frozen emitter.
    check_constant_loads(dump, kernel, sm)
    previous = -1
    for match in ROW.finditer(dump):
        pc = int(match[1], 16)
        if pc <= previous:
            raise ValueError(f'{kernel}: duplicate or out-of-order SASS PC 0x{pc:x}')
        previous = pc
        opcode = match[2]
        newline = dump.find('\n', match.end())
        tail = dump[match.end():newline if newline >= 0 else len(dump)]
        operands = match[3].strip()
        fields = [field.strip() for field in operands.split(',')]
        base, *modifiers = opcode.split('.')
        accepted = True
        if base in {'LDG', 'STG', 'ST'}:
            accepted = set(modifiers) <= {'E', 'U8', 'S8', 'U16', 'S16', '32', 'U32', 'S32'}
        elif base in {'BRX', 'JMX', 'JMXU', 'JMP'}:
            accepted = False
        elif base == 'BRA':
            accepted = not modifiers and re.fullmatch(r'0x[\da-fA-F]+', operands)
        elif base == 'IMAD' and 'HI' in modifiers:
            # mad.hi with a scalar addend loses the carry from the low half
            # of a SASS pair. Only the zero-addend form has this PTX mapping.
            accepted = (modifiers == ['HI', 'U32'] and
                        re.fullmatch(r'R\d+,\s*R\d+,\s*(?:U?R\d+|0x[\da-fA-F]+),\s*RZ', operands))
        elif base == 'HFMA2':
            # The pinned lifter only emits a packed immediate for this opcode.
            accepted = (not modifiers and re.fullmatch(r'R\d+,\s*-RZ,\s*RZ,\s*0,\s*0', operands)
                        and '/* 0x' in tail)
        elif base == 'F2FP':
            accepted = not (set(modifiers) - {'BF16', 'F16', 'F32', 'PACK_AB', 'RN'})
        elif base in {'ISETP', 'FSETP'}:
            comparisons = {'EQ', 'NE', 'LT', 'LE', 'GT', 'GE'}
            comparisons.update({'GEU'} if base == 'FSETP' else {'U32', 'HI', 'HS', 'LO', 'LS'})
            accepted = (len(fields) == 5 and fields[1] == fields[4] == 'PT'
                        and 'AND' in modifiers and set(modifiers) <= comparisons | {'AND'})
        if not accepted or not re.fullmatch(r'(?:\s*/\*\s*0x[\da-fA-F]+\s*\*/)*\s*', tail):
            raise ValueError(f'{kernel} at 0x{pc:x}: unsupported SASS form {opcode} {operands}')


class SassRecovery:
    def __init__(self, executable, scratch):
        self.executable = executable
        self.scratch = scratch
        self.records = []

    def lift(self, dump, kernel, sm):
        # Fatbins can have several functions in their text listing. Hand the
        # diagnostic exactly one, even for names treated as wildcards upstream.
        image, functions = split_dump(dump)
        if image != sm or kernel not in functions:
            raise ValueError(f'{kernel}: no exact SASS function for {sm}')
        selected = functions[kernel]
        check_sass_rows(selected, kernel, sm)
        with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
            path = Path(directory)
            source = path / 'input.sass'
            source.write_text(selected, encoding='utf-8')
            recovered = path / 'recovered.ptx'
            diagnostics = path / 'diagnostics.json'
            argv = [self.executable, '--kernel', kernel, '--sm', sm, '--input', str(source),
                    '--ptx-out', str(recovered), '--diagnostics-out', str(diagnostics),
                    # The PTX is repaired below (repair_integer_add3, flat addresses)
                    # and assembled later; the diagnostic's own ptxas check would
                    # see the unrepaired text. Only exact recovery is accepted here.
                    '--ptxas', 'off']
            result = subprocess.run(argv, capture_output=True, text=True)
            report = json.loads(diagnostics.read_text()) if diagnostics.is_file() else {}
            if result.returncode:
                details = [r['detail'] for r in report.get('reasons', [])]
                details.extend(d['message'] for d in report.get('upstream_diagnostics', []))
                detail = ', '.join(details) or result.stderr.strip()
                raise ValueError(f'{kernel}: SASS recovery failed: {detail}')
            digest = hashlib.sha256(selected.encode()).hexdigest()
            if (report['status'] != 'RECOVERED_EXACT' or report['kernel'] != kernel
                    or report['observed_sm'] != sm or report['source']['sass_sha256'] != digest
                    or report['reasons'] or report['upstream_diagnostics']
                    or not report['raw_instruction_rows']
                    or report['raw_instruction_rows'] != report['parsed_selected_instructions']):
                raise ValueError(f'{kernel}: incomplete SASS recovery')
            module = repair_integer_add3(recovered.read_text(), selected)
            if entry_names(module) != [kernel] or ptx_target(module) != sm:
                raise ValueError(f'{kernel}: recovered entry name or architecture changed')
            self.records.append({'entry': kernel, 'sm': sm, 'sass_sha256': digest,
                                 'rows': report['raw_instruction_rows'], 'status': report['status']})
            return module
