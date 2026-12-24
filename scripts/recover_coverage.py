#!/usr/bin/env python3
"""Move records left in coverage queues into the coverage file.

The launch gate queues the records of repeated launches in
<coverage>.queue-<pid> and writes them to the coverage file as text in the
background (src/reporting/coverage_writer.cpp).  A process that is killed, or
that leaves through _exit, can leave entries behind.  This appends them to the
coverage file, in order, and removes the queue files.

usage: recover_coverage.py <coverage.jsonl>
"""

import glob
import mmap
import os
import pathlib
import struct
import sys

MAGIC = 0x3151564F43464248
ENTRIES = 192  # offset of the entries: the header and the two counters


def recover(queue_path: pathlib.Path, coverage: pathlib.Path) -> int:
    """Append the waiting entries of one queue; returns how many there were."""
    with queue_path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            magic, entry_count, text_count, _ = struct.unpack_from("<4Q", data, 0)
            if magic != MAGIC:
                raise ValueError(f"{queue_path}: not a coverage queue")
            (stored,), (written,) = (struct.unpack_from("<Q", data, at) for at in (64, 128))
            if not written <= stored <= written + entry_count:
                raise ValueError(f"{queue_path}: inconsistent counters")
            texts = ENTRIES + 16 * entry_count
            begin = texts + 16 * text_count
            lines = []
            for index in range(written, stored):
                text, address = struct.unpack_from(
                    "<2Q", data, ENTRIES + 16 * (index % entry_count))
                offset, length = struct.unpack_from("<2Q", data, texts + 16 * text)
                lines.append(b'{"address":%d' % address +
                             data[begin + offset:begin + offset + length])
    if lines:
        with coverage.open("ab") as sink:
            sink.write(b"".join(lines))
            sink.flush()
            os.fsync(sink.fileno())
    queue_path.unlink()
    return len(lines)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 64
    coverage = pathlib.Path(sys.argv[1])
    for name in sorted(glob.glob(glob.escape(str(coverage)) + ".queue-*")):
        pid = name.rsplit("-", 1)[1]
        if pid.isdigit() and pathlib.Path("/proc", pid).exists():
            continue  # still in use
        count = recover(pathlib.Path(name), coverage)
        print(f"recover_coverage: {count} record(s) from {name}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
