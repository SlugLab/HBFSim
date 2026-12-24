#!/usr/bin/env python3
"""Split a mixture-of-experts checkpoint for a resident capacity space.

Writes into --output
  experts.bin        routed-expert weights in vLLM's layout, layer after layer:
                     w13 [experts, 2 * intermediate, hidden] (gate_proj then
                     up_proj), then w2 [experts, hidden, intermediate]
  experts.json       shapes and byte offsets
  model.safetensors  every other tensor, unchanged
  config and tokenizer files, copied

Tensor bytes are copied, never converted.
"""
import argparse
import json
import mmap
import os
import pathlib
import re
import shutil
import struct
from concurrent.futures import ProcessPoolExecutor

EXPERT = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight$")
CHUNK = 2 << 20


def read_headers(model):
    """name -> (file, absolute offset, bytes, dtype, shape)."""
    out = {}
    for path in sorted(model.glob("*.safetensors")):
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        for name, item in header.items():
            if name == "__metadata__":
                continue
            begin, end = item["data_offsets"]
            if name in out:
                raise ValueError(f"duplicate tensor {name}")
            out[name] = (str(path), 8 + size + begin, end - begin, item["dtype"], item["shape"])
    return out


def plan(tensors):
    """Layout of experts.bin and the copies (source tensor -> offset)."""
    groups = {}
    for name in tensors:
        match = EXPERT.match(name)
        if match:
            layer, expert, kind = int(match[1]), int(match[2]), match[3]
            groups.setdefault(layer, {})[expert, kind] = name
    if not groups:
        raise ValueError("no routed experts in the checkpoint")
    layers, copies, offset, common = {}, {}, 0, None
    for layer in sorted(groups):
        names = groups[layer]
        count = 1 + max(e for e, _ in names)
        if len(names) != 3 * count:
            raise ValueError(f"layer {layer}: missing expert tensors")
        shape = {k: tuple(tensors[names[0, k]][4]) for k in ("gate", "up", "down")}
        dtype = tensors[names[0, "gate"]][3]
        inter, hidden = shape["gate"]
        key = (count, inter, hidden, dtype)
        if shape["up"] != (inter, hidden) or shape["down"] != (hidden, inter) or common not in (None, key):
            raise ValueError(f"layer {layer}: unexpected shapes {shape}")
        common = key
        one = tensors[names[0, "gate"]][2]
        w13, w2 = offset, offset + 2 * count * one
        layers[layer] = {"w13": w13, "w2": w2}
        for e in range(count):
            for k, at in (("gate", w13 + 2 * e * one), ("up", w13 + (2 * e + 1) * one), ("down", w2 + e * one)):
                if tensors[names[e, k]][2] != one or tensors[names[e, k]][3] != dtype:
                    raise ValueError(f"{names[e, k]}: size or type differs")
                copies.setdefault(layer, []).append((names[e, k], at))
        offset = (w2 + count * one + CHUNK - 1) // CHUNK * CHUNK
    count, inter, hidden, dtype = common
    meta = {"schema": "hbfsim.experts.v1", "dtype": dtype, "experts": count, "intermediate": inter,
            "hidden": hidden, "bytes": offset, "layers": layers,
            "w13_expert_bytes": 2 * one, "w2_expert_bytes": one}
    return meta, copies


def write_layer(job):
    target, items = job
    maps = {}
    fd = os.open(target, os.O_WRONLY)
    try:
        for path, begin, size, at in items:
            if path not in maps:
                with open(path, "rb") as f:
                    maps[path] = memoryview(mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ))
            view = maps[path][begin:begin + size]
            while len(view):
                n = os.pwrite(fd, view, at)
                view, at = view[n:], at + n
        os.fdatasync(fd)
    finally:
        os.close(fd)
    return sum(i[2] for i in items)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    tensors = read_headers(args.model)
    index = args.model / "model.safetensors.index.json"
    if index.exists() and set(json.loads(index.read_text())["weight_map"]) != set(tensors):
        raise ValueError("the shards do not hold the tensors of the index")
    meta, copies = plan(tensors)
    target = args.output / "experts.bin"
    with target.open("wb") as f:
        os.posix_fallocate(f.fileno(), 0, meta["bytes"])
    jobs = [(str(target), [(*tensors[n][:3], at) for n, at in copies[layer]]) for layer in sorted(copies)]
    with ProcessPoolExecutor(args.jobs) as pool:
        done = sum(pool.map(write_layer, jobs))
    (args.output / "experts.json").write_text(json.dumps(meta, indent=1) + "\n")
    # The other tensors as one safetensors file.
    rest = sorted(n for n in tensors if not EXPERT.match(n) and not n.startswith("mtp."))
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name in rest:
        _, _, size, dtype, shape = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    model = args.output / "model.safetensors"
    with model.open("wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        start = f.tell()
        f.truncate(start + offset)
    write_layer((str(model), [(*tensors[n][:3], start + header[n]["data_offsets"][0]) for n in rest]))
    for path in args.model.iterdir():
        if path.is_file() and path.suffix in (".json", ".txt", ".jinja") and path.name != index.name:
            shutil.copy(path, args.output)
    print(json.dumps({"expert_bytes": done, "other_bytes": offset, "experts": meta["experts"],
                      "layers": len(meta["layers"])}))


if __name__ == "__main__":
    main()
