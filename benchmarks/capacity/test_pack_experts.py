import json
import pathlib
import random
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import pack_experts


def save(path, tensors):
    header, offset, body = {}, 0, b""
    for name, (shape, data) in tensors.items():
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        body += data
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + body)


class Pack(unittest.TestCase):
    def test_layout_and_bytes(self):
        random.seed(1)
        with tempfile.TemporaryDirectory() as root:
            root = pathlib.Path(root)
            source = root / "in"
            source.mkdir()
            tensors = {"model.embed.weight": ([3, 2], random.randbytes(12)),
                       "model.layers.0.mlp.experts_gate.weight": ([2, 2], random.randbytes(8)),
                       "mtp.x.weight": ([1], b"zz")}
            for layer in range(2):
                for e in range(4):
                    for kind, shape in (("gate", [3, 8]), ("up", [3, 8]), ("down", [8, 3])):
                        tensors[f"model.layers.{layer}.mlp.experts.{e}.{kind}_proj.weight"] = (
                            shape, random.randbytes(48))
            names = list(tensors)
            random.shuffle(names)
            save(source / "a.safetensors", {n: tensors[n] for n in names[:11]})
            save(source / "b.safetensors", {n: tensors[n] for n in names[11:]})
            (source / "config.json").write_text("{}")
            sys.argv = ["x", "--model", str(source), "--output", str(root / "out"), "--jobs", "2"]
            pack_experts.main()
            meta = json.loads((root / "out/experts.json").read_text())
            data = (root / "out/experts.bin").read_bytes()
            self.assertEqual((meta["experts"], meta["intermediate"], meta["hidden"]), (4, 3, 8))
            for layer in range(2):
                at = meta["layers"][str(layer)]
                self.assertEqual(at["w13"] % pack_experts.CHUNK, 0)
                for e in range(4):
                    name = f"model.layers.{layer}.mlp.experts.{e}."
                    want = tensors[name + "gate_proj.weight"][1] + tensors[name + "up_proj.weight"][1]
                    begin = at["w13"] + e * 96
                    self.assertEqual(data[begin:begin + 96], want)
                    begin = at["w2"] + e * 48
                    self.assertEqual(data[begin:begin + 48], tensors[name + "down_proj.weight"][1])
            rest = pack_experts.read_headers(root / "out")
            self.assertEqual(set(rest), {"model.embed.weight", "model.layers.0.mlp.experts_gate.weight"})
            path, begin, size, _, shape = rest["model.embed.weight"]
            self.assertEqual(pathlib.Path(path).read_bytes()[begin:begin + size], tensors["model.embed.weight"][1])
            self.assertTrue((root / "out/config.json").exists())


if __name__ == "__main__":
    unittest.main()
