"""Secondary audit: do the arithmetic steps change an orientation?

Only the two named scores enter these rational calculations. Use the actual
availability mask from the sealed study for every stage, with no fallback.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "june"))
import arithmetic as a


def margins(row, dots):
    products = {token: blocks for token, *blocks in row["terms"]}
    assert set(map(int, dots)) == set(products) == {1919, 17137}
    even, odd = [a.stages(dots[str(i)], products[i], row["dense_" + k], row[k])
                 for i, k in ((1919, "a"), (17137, "b"))]
    values = [x - y for x, y in zip(even, odd)]
    for pos, key in ((0, "dense_best"), (-1, "best")):
        if row[key] in products:
            assert row[key] == (1919 if values[pos] >= 0 else 17137)
    return values


def summarize(sequences):
    def order(v):
        return "withheld" if v is None or v == 0 else "correct" if v > 0 else "reversed"
    counts = [Counter() for _ in range(4)]
    changes = [[] for _ in range(3)]
    for key, gap in sequences.items():
        status = [order(v) for v in gap]
        for j, label in enumerate(status):
            counts[j][label] += 1
            if j and status[j - 1] != label:
                changes[j - 1].append(key)
    return dict(stages=[dict(c) for c in counts], changes=changes)


def audit(root, gguf, record):
    a.r.exact(root, a.p.read(root / "observations.json"))
    a.r.exact(root, a.p.read(root / "review.lock")["hashes"])
    data = a.p.read(root / "projection.json")
    source = HERE / "terms.jsonl"
    if gguf:
        regenerated = a.terms(root, gguf, data)
        content = b"".join(json.dumps(entry, separators=(",", ":")).encode() + b"\n" for entry in regenerated)
        if record:
            with source.open("xb") as f:
                f.write(content)
        assert source.read_bytes() == content
    dots = list(map(json.loads, source.read_bytes().splitlines()))
    ledger = list(map(json.loads, (root / "july.jsonl").read_bytes().splitlines()))
    assert len(ledger) == len(data) == len(dots) == 144
    values, decisions, changes = {}, {}, [[], [], []]
    for line, c in enumerate(ledger, 1):
        point = c["position"]
        j = point["index"]
        v = margins(data[j], dots[j])
        for k in range(3):
            if (v[k] >= 0) != (v[k + 1] >= 0):
                changes[k].append(line)
        if point["margin"] is None:
            v = None
        else:
            assert v[-1] == point["margin"]
        key = c["arm"], c["rule"], c["day"]
        assert key not in values
        values[key] = v
        if "pair" in c:
            decisions[key] = c["pair"]["outcome"]
    adjacent, opposite = {}, {}
    for arm, rule in sorted({(k[0], k[1]) for k in values}):
        for e, o in product(range(2, 10, 2), range(1, 10, 2)):
            left, right = values[arm, rule, e], values[arm, rule, o]
            gap = [x - y for x, y in zip(left, right)] if left and right else [None] * 4
            opposite[arm, rule, e, o] = gap
            if abs(e - o) == 1:
                key = arm, rule, min(e, o)
                adjacent[key] = gap
                assert decisions[key] == ("withheld" if not gap[-1] else "correct" if gap[-1] > 0 else "reversed")
    assert len(adjacent) == 128 and len(opposite) == 320
    print("Named winner changes by stage (ledger lines):", changes)
    print("Adjacent:", summarize(adjacent))
    print("All opposite:", summarize(opposite))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and args.gguf is None:
        parser.error("Recording needs --gguf")
    audit(args.root, args.gguf, args.record)
