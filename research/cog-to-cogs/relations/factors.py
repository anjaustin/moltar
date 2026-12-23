"""Complete six-factor tables. Works from the two compact ledgers alone."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BITS = list(product(range(2), repeat=6))
LABELS = "tqarsp"


def column(b, x):
    return (-1) ** sum(i * j for i, j in zip(b, x))


def expansion(values):
    assert set(values) == set(BITS)
    coefs = {b: sum(column(b, x) * values[x] for x in BITS) / 64 for b in BITS}
    for x in BITS:
        assert sum(column(b, x) * coefs[b] for b in BITS) == values[x]
    assert sum(v*v for v in coefs.values()) * 64 == sum(v*v for v in values.values())
    intercept = coefs.pop(BITS[0])
    variance = sum(c*c for c in coefs.values())
    terms = {"".join(k for k, take in zip(LABELS, b) if take): c for b, c in coefs.items()}
    return dict(mean=float(intercept), coefficients={k: float(c) for k, c in terms.items()},
                aligned_share=float(terms["tq"]**2 / variance) if variance else None)


def edges(points):
    assert set(points) == set(BITS)
    result = {}
    for pos, label in enumerate(LABELS):
        counts, total = Counter(), Fraction()
        for bits in BITS:
            if bits[pos]:
                continue
            other = list(bits)
            other[pos] = 1
            x, y = points[bits], points[tuple(other)]
            counts["pairs"] += 1
            counts["changes"] += x["token"] != y["token"]
            counts["both_ids"] += x["right"] and y["right"]
            for k in ("direct", "dest"):
                counts[k + "_" + str(int(x[k])) + str(int(y[k]))] += 1
            change = abs(x["d"] - y["d"])
            counts["ties"] += change == 0
            total += change
        result[label] = dict(counts, mean_abs=float(total / counts["pairs"]))
    return result


def analyze(turns, scores):
    tables = defaultdict(dict)
    records = {(x["cell"], x["task"]): x for x in turns}
    for row in scores:
        direct = turns[row["i"]]
        assert direct["bits"] == row["bits"] and direct["task"] == row["task"]
        dest = records[direct["cell"], "dest_" + row["task"]]
        panel, i, j, *other = row["bits"]
        key = (panel, min(i, j), max(i, j))
        bits = (int(i > j), int(row["task"] == "last"), *other)
        assert bits not in tables[key]
        tables[key][bits] = dict(token=row["token"], d=Fraction(row["runtime"]),
                                 right=row["token"] == (554 if bits[0] ^ bits[1] else 552),
                                 direct=direct["grade"] == "S", dest=dest["grade"] == "S")
    assert len(tables) == 6
    return [dict(panel=key[0], pair=list(key[1:]), edges=edges(table),
                 **expansion({k: x["d"] for k, x in table.items()})) for key, table in sorted(tables.items())]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory", nargs="?", type=Path, default=HERE)
    base = ap.parse_args().directory
    arrays = [list(map(json.loads, (base / name).read_bytes().splitlines()))
              for name in ("turns.jsonl", "scores.jsonl")]
    print(json.dumps(analyze(*arrays), indent=2))
