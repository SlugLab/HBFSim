"""Extract a single target from a CUDA fatbinary and recover its missing PTX entries."""

from pathlib import Path
import re
import shutil
import subprocess

from cubin_abi import cubin_entries
from ptx_input import _mask_strings, _remove_comments
from sass_recovery import append_recovered, entry_names, ptx_target, split_dump


def _cuobjdump(tool, *args, cwd=None):
    result = subprocess.run([tool, *args], cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"cuobjdump {args[0]} failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout


def _members(cuobjdump, source, kind):
    listing = _cuobjdump(cuobjdump, f"--list-{kind}", str(source))
    extension = "ptx" if kind == "ptx" else "cubin"
    members = {}
    for line in listing.splitlines():
        if not line.strip() or line.startswith(f"cuobjdump info    : No {kind.upper()} file found"):
            continue
        row = re.fullmatch(rf"{kind.upper()} file\s+\d+:\s*(.+)", line.strip())
        if not row:
            raise ValueError(f"unrecognized {kind} member listing: {line}")
        name = row[1]
        suffix = re.search(rf"\.(sm_\d+[af]?)\.{extension}$", name)
        if not suffix or Path(name).name != name or name in members:
            raise ValueError(f"ambiguous {kind} member name: {name}")
        members[name] = suffix[1]
    return members


_MODULE_HEADER = re.compile(
    r"\A\s*\.version[ \t]+(\d+\.\d+)\s*?\n"
    r"\s*\.target[ \t]+([^\n]+)\n"
    r"\s*\.address_size[ \t]+(32|64)[ \t]*\n"
)
_ENTRY_HEADER = re.compile(r"\s*(?:\.visible\s+)?\.entry\s+[A-Za-z_$][\w$]*\b[^;{}]*")
_LINKAGE_OR_DEBUG = re.compile(r"(?<![\w$.])\.(?:extern|weak|common|alias|func|file|loc|section)\b")


def _entry_only_member(source, peer_names):
    # Keep string contents in the returned code, even when a comment spans the
    # header/body boundary. Mask strings at identical offsets for the scan.
    source = _remove_comments(source)
    code = _mask_strings(source)
    header = _MODULE_HEADER.match(code)
    if not header:
        raise ValueError("multiple native PTX members need explicit module headers")
    body = code[header.end():]
    if _LINKAGE_OR_DEBUG.search(body):
        raise ValueError("multiple native PTX members require entry-only modules without linkage or debug directives")
    top = depth = 0
    for brace in re.finditer(r"[{}]", body):
        if not depth and not _ENTRY_HEADER.fullmatch(body[top:brace.start()]):
            raise ValueError("multiple native PTX members require entry-only modules")
        depth += 1 if brace[0] == "{" else -1
        if depth < 0:
            raise ValueError("unbalanced PTX entry")
        if not depth:
            top = brace.end()
    if depth or not top or body[top:].strip():
        raise ValueError("multiple native PTX members require complete entry-only modules")
    if any(token[0] in peer_names for token in re.finditer(r"[.\w$%]+", body)):
        raise ValueError("entry-only PTX member references another member's entry name")
    signature = tuple("".join(field.split()) for field in header.groups())
    return signature, source[header.end():]


def _join_native(paths, sm):
    modules = []
    names = set()
    for path in paths:
        source = path.read_text()
        if ptx_target(source) != sm:
            raise ValueError(f"embedded PTX target disagrees with member target {sm}")
        local_names = entry_names(source)
        if len(set(local_names)) != len(local_names) or names.intersection(local_names):
            raise ValueError("duplicate entry in native PTX members")
        names.update(local_names)
        modules.append((source, set(local_names)))
    if len(modules) <= 1:
        return (modules[0][0] if modules else ""), dict.fromkeys(sorted(names), "ptx")

    sections = []
    headers = set()
    for source, local_names in modules:
        signature, body = _entry_only_member(source, names - local_names)
        headers.add(signature)
        sections.append(body if sections else source)
    if len(headers) != 1:
        raise ValueError("multiple native PTX member headers must match")
    return "\n".join(sections), dict.fromkeys(sorted(names), "ptx")


def recover_fatbin(source, sm, cuobjdump, tmp, lift):
    """Return one stitched module, target, original ABI inputs, and per-entry origins.

    Multiple PTX images can share one module when their kernels are self-contained
    and their module headers agree.
    """
    source = Path(source).resolve()
    executable = shutil.which(cuobjdump)
    if executable is None:
        raise ValueError(f"cuobjdump executable not found: {cuobjdump}")
    cuobjdump = str(Path(executable).resolve())
    images = {kind: _members(cuobjdump, source, kind) for kind in ("ptx", "elf")}
    targets = set(images["ptx"].values()) | set(images["elf"].values())
    if sm is None:
        if len(targets) != 1:
            raise ValueError(f"fatbinary target selection requires --sm; available: {sorted(targets)}")
        sm = next(iter(targets))
    elif sm not in targets:
        raise ValueError(f"fatbinary has no exact target {sm}; available: {sorted(targets)}")

    selected = {}
    for kind, members in images.items():
        chosen = [name for name, target in members.items() if target == sm]
        directory = Path(tmp) / kind
        selected[kind] = [directory / name for name in chosen]
        if chosen:
            directory.mkdir()
            for name in chosen:
                _cuobjdump(cuobjdump, f"--extract-{kind}", name, str(source), cwd=directory)
            if {path.name for path in directory.iterdir() if path.is_file()} != set(chosen):
                raise ValueError(f"extracted {kind} members differ from cuobjdump listing")

    module, origins = _join_native(selected["ptx"], sm)

    originals = []
    binary_names = set()
    for cubin in selected["elf"]:
        names = sorted(cubin_entries(cuobjdump, cubin))
        overlap = binary_names.intersection(names)
        if overlap:
            raise ValueError(f"multiple cubin definitions for entries {sorted(overlap)}")
        binary_names.update(names)
        originals.append((cubin, names))
        missing = [name for name in names if name not in origins]
        if missing:
            dump = _cuobjdump(cuobjdump, "--dump-sass", str(cubin))
            image, functions = split_dump(dump)
            if image != sm or not set(missing) <= functions.keys():
                raise ValueError(f"disassembly does not contain the requested {sm} entries")
            for name in missing:
                ptx = lift(functions[name], name, sm)
                if entry_names(ptx) != [name] or ptx_target(ptx) != sm:
                    raise ValueError(f"lifted module identity mismatch for {name}")
                module = append_recovered(module, ptx, name) if module else ptx
                origins[name] = "sass"
    if not origins:
        raise ValueError(f"fatbinary target {sm} contains no kernel entries")
    return module, sm, originals, origins
