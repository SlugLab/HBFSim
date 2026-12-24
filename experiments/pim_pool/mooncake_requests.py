"""Convert a Mooncake FAST'25 trace (JSON lines) to arrival_us,input,output,parent.

parent is the most recent request that holds the longest matching prefix in
512-token blocks, or -1 when fewer than two blocks match (one block is the
system prompt that unrelated requests share). The published timestamps are
multiples of 3 s give or take 3 ms, so the requests of one stamp are spread
evenly, in file order, up to the next stamp or over 3 s, whichever is shorter.
"""
import csv
import json
import sys
from collections import defaultdict

STAMP_S = 3

def load(lines):
    out = []
    for line in lines:
        if not line.strip():
            continue
        d = json.loads(line)  # JSONDecodeError is a ValueError
        try:
            ok = min(d['timestamp'], d['input_length'], d['output_length']) >= 0 and isinstance(d['hash_ids'], list)
        except (KeyError, TypeError) as e:
            raise ValueError(f'bad request: {line[:80]}') from e
        if not ok:
            raise ValueError(f'bad request: {line[:80]}')
        out.append(d)
    if not out:
        raise ValueError('empty trace')
    return out

def convert(data):
    stamps = defaultdict(list)
    for d in data:
        stamps[round(d['timestamp'] / 1000)].append(d)
    order = sorted(stamps)
    owner, out = {}, []
    for i, second in enumerate(order):
        gaps = [STAMP_S] + [t - second for t in order[i + 1:i + 2]]
        width = min(gaps) * 1_000_000
        group = stamps[second]
        for j, d in enumerate(group):
            blocks, depth = d['hash_ids'], 0
            while depth < len(blocks) and blocks[depth] in owner:
                depth += 1
            parent = owner[blocks[depth - 1]] if depth >= 2 else -1
            for b in blocks:
                owner[b] = len(out)
            out.append((second * 1_000_000 + j * width // len(group), d['input_length'], max(1, d['output_length']), parent))
    return out

if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('usage: mooncake_requests.py TRACE.jsonl > requests.csv')
    with open(sys.argv[1]) as f:
        rows = convert(load(f))
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['arrival_us', 'input', 'output', 'parent'])
    w.writerows(rows)
