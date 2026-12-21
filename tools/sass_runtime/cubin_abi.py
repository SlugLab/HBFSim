"""Check the CUDA launch entry symbols and parameter layouts of two cubins."""
from collections import defaultdict
import hashlib
from math import gcd
from pathlib import Path
import re
import subprocess


def _dump(cuobjdump, option, cubin):
    # A dump may contain large constant sections. Read one line at a time.
    with subprocess.Popen([cuobjdump, option, str(cubin)], text=True, errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        last = ""
        for line in proc.stdout:
            if line.strip():
                last = line.strip()
            yield line.rstrip()
        if proc.wait():
            raise ValueError(f"cuobjdump {option} failed for {cubin}: {last}")


def cubin_entries(cuobjdump: str, cubin: Path, *, allow_empty=False) -> set[str]:
    names = set()
    for line in _dump(cuobjdump, "--dump-elf-symbols", cubin):
        fields = line.split()
        if fields[:1] == ["STT_FUNC"] and "STO_ENTRY" in fields:
            name = fields[-1]
            if name in names:
                raise ValueError(f"duplicate cubin entry {name} in {cubin}")
            names.add(name)
    if not names and not allow_empty:
        raise ValueError(f"no CUDA launch entry symbols found in {cubin}")
    return names


# Launch bounds affect whether a host launch with particular dimensions is legal.
def _launch_attribute(key):
    return key in {"EIATTR_MAX_THREADS", "EIATTR_REQNTID"} or "CLUSTER" in key


def _layouts(cuobjdump, cubin, entries):
    sections = {}
    decoded = set()
    section = None
    attribute = None
    for line in _dump(cuobjdump, "--dump-elf", cubin):
        if not line.strip():
            # Multi-line attributes such as EIATTR_INDIRECT_BRANCH_TARGETS contain empty
            # lines; only an unindented line starts a new section.
            continue
        if not line[0].isspace():
            section = None
            name = line.removeprefix(".nv.info.")
            if line.startswith(".nv.info.") and name in entries:
                if name in sections:
                    raise ValueError(f"duplicate kernel metadata for {name}")
                section = sections[name] = defaultdict(list)
            attribute = None
        elif section is not None:
            key, _, value = line.strip().partition(":")
            if key == "Attribute":
                attribute = value.strip()
                if attribute.startswith("EIATTR_"):
                    decoded.add(name)
                if _launch_attribute(attribute) or "PARAM" in attribute:
                    section[attribute].append([])
                else:
                    attribute = None
            elif attribute is not None and key == "Value":
                section[attribute][-1].append(value.strip())
            elif attribute is not None and line.startswith("\t\t"):
                section[attribute][-1].append(line.strip())

    result = {}
    for name in entries:
        if name not in decoded:
            raise ValueError(f"missing or unreadable CUDA parameter metadata for {name}")
        attrs = sections[name]
        rows = {}
        for lines in attrs.pop("EIATTR_KPARAM_INFO", []):
            record = " ".join(" ".join(lines).split())
            match = re.search(r"Ordinal : (0x[0-9a-fA-F]+) Offset : (0x[0-9a-fA-F]+) "
                              r"Size : (0x[0-9a-fA-F]+)\b", record)
            if not match:
                raise ValueError(f"unrecognized parameter in {name}: {record}")
            ordinal, offset, size = (int(item, 16) for item in match.groups())
            if ordinal in rows or not size:
                raise ValueError(f"invalid parameter {ordinal} in {name}")
            rows[ordinal] = (offset + size, record)
        if set(rows) != set(range(len(rows))):
            raise ValueError(f"non-contiguous parameter ordinals in {name}")

        bank_size = attrs.pop("EIATTR_CBANK_PARAM_SIZE", [])
        bank = attrs.pop("EIATTR_PARAM_CBANK", [])
        if rows or bank_size or bank:
            if len(bank_size) != 1 or len(bank_size[0]) != 1 or len(bank) != 1 or len(bank[0]) != 1:
                raise ValueError(f"incomplete parameter bank metadata in {name}")
            size = int(bank_size[0][0], 16)
            # The first word is an ELF symbol index, which changes at link time.
            # The second encodes the bank's byte size and base offset.
            words = bank[0][0].split()
            if len(words) != 2:
                raise ValueError(f"unrecognized parameter bank in {name}")
            packed = int(words[1], 16)
            if (size != packed >> 16 or (size != 0 and not rows) or
                    any(end > size for end, _ in rows.values())):
                raise ValueError(f"inconsistent parameter bank size in {name}")
        else:
            size = packed = 0

        unknown = [key for key in attrs if not _launch_attribute(key)]
        if unknown:
            raise ValueError(f"unrecognized parameter attributes for {name}: {sorted(unknown)}")
        result[name] = (size, packed, rows, dict(attrs))
    return result


_OBJECT_SECTIONS = {".nv.global", ".nv.global.init", ".nv.constant3"}


def _storage(cuobjdump, cubin, entries, recovered):
    # cuobjdump decodes CUDA ELF section/symbol tables. st_value is an offset
    # within its own section; the linker may reorder both objects and sections.
    sections = {}
    objects = {}
    shared = {}
    relocations = defaultdict(list)
    state = ""
    saw_symbols = False
    for line in _dump(cuobjdump, "--dump-elf", cubin):
        words = line.split()
        if not words:
            state = ""
        elif line == "Sections:":
            state = "sections"
        elif line == ".section .symtab":
            state = "symbols"
            saw_symbols = True
        elif line.startswith(".section .rel") and len(words) >= 2:
            state = re.sub(r"^\.rela?", "", words[1])
        elif state == "sections" and words[0] != "Index":
            if len(words) != 10:
                raise ValueError(f"unrecognized CUDA ELF section in {cubin}: {line}")
            index, offset, size, _, alignment, kind, _, _, _, name = words
            size = int(size, 16)
            sections[int(index, 16)] = (name, int(offset, 16), size, kind, int(alignment, 16))
            kernel = name.removeprefix(".nv.shared.")
            if name.startswith(".nv.shared.") and kernel in entries and size:
                shared[kernel] = (size, int(alignment, 16))
                if kernel in recovered:
                    raise ValueError(f"SASS recovery cannot preserve static shared data in {kernel}")
            constant_bank = re.fullmatch(r"\.nv\.constant(\d+)(?:\.(.+))?", name)
            reads_bank = (constant_bank and constant_bank[1] != "0" and
                          (constant_bank[2] not in entries or constant_bank[2] in recovered))
            if recovered and size and (name.startswith(".nv.global") or reads_bank):
                raise ValueError(f"SASS recovery cannot reconnect module data in {name}")
        elif state == "symbols" and words[0] != "index":
            if len(words) != 7:
                raise ValueError(f"unrecognized CUDA ELF symbol in {cubin}: {line}")
            _, offset, size, info, other, section_index, name = words
            section = sections.get(int(section_index, 16))
            if (int(info, 16) & 15) == 1 and section and section[0] in _OBJECT_SECTIONS:
                offset, size = int(offset, 16), int(size, 16)
                if name in objects or offset + size > section[2]:
                    raise ValueError(f"ambiguous module data object {name} in {cubin}")
                objects[name] = (section, offset, size, info, other)
        elif state in _OBJECT_SECTIONS:
            if len(words) not in (3, 4):
                raise ValueError(f"unrecognized module data relocation in {cubin}: {line}")
            relocations[state].append((int(words[0], 16), tuple(words[1:])))

    if not sections or not saw_symbols:
        raise ValueError(f"unreadable CUDA ELF section or symbol table in {cubin}")
    used = {section[0] for section, *_ in objects.values()}
    for name, _, size, _, _ in sections.values():
        if name in _OBJECT_SECTIONS and size and name not in used:
            raise ValueError(f"no module data symbols for {name} in {cubin}")

    signatures = {}
    with cubin.open("rb") as stream:
        for name, (section, start, size, info, other) in objects.items():
            space, file_offset, _, kind, section_alignment = section
            content = None
            if kind != "NOBITS":
                stream.seek(file_offset + start)
                digest = hashlib.sha256()
                remaining = size
                while remaining:
                    block = stream.read(min(remaining, 65536))
                    if not block:
                        raise ValueError(f"truncated module data object {name} in {cubin}")
                    digest.update(block)
                    remaining -= len(block)
                content = digest.digest()
            fixups = [(where - start, target) for where, target in relocations[space]
                      if start <= where < start + size]
            # Only externally bound objects expose their address alignment to callers.
            alignment = gcd(max(1, section_alignment), start) if int(info, 16) >> 4 else 1
            signatures[name] = ((space, size, info, other, content, sorted(fixups)), alignment)
    return signatures, shared


def verify_cubin_abi(cuobjdump: str, original: Path, instrumented: Path,
                     kernels: list[str], *, allow_extra_entries=False, recovered_entries=None) -> None:
    entries = cubin_entries(cuobjdump, original)
    requested = set(kernels)
    if requested != entries or len(kernels) != len(requested):
        raise ValueError(f"SASS kernel list {kernels} differs from launch entries {sorted(entries)}")
    rebuilt = cubin_entries(cuobjdump, instrumented)
    if entries - rebuilt or (not allow_extra_entries and rebuilt != entries):
        raise ValueError(f"cubins have different launch entries: {sorted(entries)} vs {sorted(rebuilt)}")
    recovered = entries if recovered_entries is None else set(recovered_entries)
    if not recovered <= entries:
        raise ValueError(f"unknown SASS entries in {original}: {sorted(recovered - entries)}")
    objects, shared = _storage(cuobjdump, original, entries, recovered)
    if objects or shared:
        rebuilt_objects, rebuilt_shared = _storage(cuobjdump, instrumented, entries, set())
        for name, (layout, alignment) in objects.items():
            if name not in rebuilt_objects or rebuilt_objects[name][0] != layout:
                raise ValueError(f"missing or changed module data object {name}")
            if rebuilt_objects[name][1] < alignment:
                raise ValueError(f"weaker alignment for module data object {name}: "
                                 f"{alignment} reduced to {rebuilt_objects[name][1]}")
        for name, layout in shared.items():
            if rebuilt_shared.get(name) != layout:
                raise ValueError(f"static shared allocation changed for {name}")

    before = _layouts(cuobjdump, original, entries)
    after = _layouts(cuobjdump, instrumented, entries)
    for name in sorted(entries):
        if before[name] != after[name]:
            raise ValueError(f"CUDA launch ABI changed for {name}: {before[name]} vs {after[name]}")
