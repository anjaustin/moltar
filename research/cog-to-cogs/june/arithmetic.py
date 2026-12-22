"""Post-hoc arithmetic audit of the two named alternatives at all 480 positions.

Compare the original and Q8_K activations **before** rounding the dot products.
This reads the saved final vectors and four rows in the checkpoint. No inference.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bedrock"))
import pathstudy as p
import recount as r


def unpack(block):
    low, high = block[:128], block[128:192]
    scales = struct.unpack_from("<16b", block, 192)
    unit, = struct.unpack_from("<e", block, 208)
    weights = []
    for half in range(2):
        for part in range(4):
            for lane in range(32):
                bits = low[64 * half + 32 * (part % 2) + lane]
                l = bits % 16 if part < 2 else bits // 16
                h = high[32 * half + lane] // (4 ** part) % 4
                weights.append((16 * h + l - 32) * scales[len(weights) // 16])
    return unit, weights


def coefficients(gguf):
    offset = p.directory(gguf)["offset"]  # Includes the model digest check.
    result = {}
    with gguf.open("rb") as stream:
        for token in (31077, 3979, 1919, 17137):
            stream.seek(offset + token * 4 * 210)
            result[token] = [unpack(stream.read(210)) for _ in range(4)]
    return result


def originals(activation, weights, products):
    """Return four exact dot products before their weight scales."""
    terms = []
    dense = 0.0
    for j, ((scale, integers), (recorded, unit, gain)) in enumerate(zip(weights, products)):
        part = activation[256 * j:256 * (j + 1)]
        assert len(part) == len(integers) == 256 and scale == unit
        # Each denominator is a power of two. Accumulate over the largest one.
        ratios = [x.as_integer_ratio() for x in part]
        divisor = max(d for _, d in ratios)
        total = sum(w * n * (divisor // d) for w, (n, d) in zip(integers, ratios))
        terms.append([total, divisor])
        # Also duplicate the binary64 order of the earlier C comparison.
        partial = 0.0
        for w, x in zip(integers, part):
            partial += w * x
        dense += unit * partial
        peak = max(part, key=abs)
        factor = r.f32(-127 / peak) if peak else 0
        assert gain == (r.f32(1 / factor) if peak else 0)
        rounded = [round(r.f32(x * factor)) for x in part]
        assert all(-127 <= z <= 127 for z in rounded)
        assert sum(w * z for w, z in zip(integers, rounded)) == recorded
    return terms, dense


def terms(root, gguf, rows):
    matrices = coefficients(gguf)
    result = []
    with (root / "layers.f32").open("rb") as f:
        for j, row in enumerate(rows):
            f.seek((j * 17 + 16) * 4096)
            vector = struct.unpack("<1024f", f.read(4096))
            assert len(row["terms"]) == 2
            record = {}
            for token, *products in row["terms"]:
                dots, dense = originals(vector, matrices[token], products)
                assert dense == row["dense_a" if token in (31077, 1919) else "dense_b"]
                record[str(token)] = dots
            result.append(record)
        assert not f.read(1)
    return result


def stages(dots, products, dense, observed):
    assert len(dots) == len(products) == 4
    original, q8 = Fraction(), Fraction()
    for (n, d), (integer, scale, gain) in zip(dots, products):
        assert d > 0 and (d & (d - 1)) == 0
        original += Fraction(n, d) * Fraction(scale)
        q8 += integer * Fraction(scale) * Fraction(gain)
    assert r.score(products) == observed
    return Fraction(dense), original, q8, Fraction(observed)


def audit(rows, evidence):
    assert len(rows) == len(evidence) == 480
    changes = [[], [], []]
    maxima = [Fraction()] * 3
    for index, (row, entry) in enumerate(zip(rows, evidence)):
        ids = (31077, 3979) if "31077" in entry else (1919, 17137)
        products = {token: chunks for token, *chunks in row["terms"]}
        assert set(ids) == set(products) == set(map(int, entry))
        left, right = [stages(entry[str(i)], products[i], row["dense_" + label], row[label])
                       for i, label in zip(ids, "ab")]
        margins = [a - b for a, b in zip(left, right)]
        winners = [ids[0] if m > 0 else ids[1] if m < 0 else min(ids) for m in margins]
        assert winners[0] == row["dense_best"] and winners[-1] == row["best"]
        for k in range(3):
            maxima[k] = max(maxima[k], abs(margins[k + 1] - margins[k]))
            if winners[k] != winners[k + 1]:
                changes[k].append(index)
                print("Row", index, "stage", k, "margins", *map(float, margins))
    print("Winner changes at each step:", list(map(len, changes)))
    print("Max absolute effects on the margin:", list(map(float, maxima)))
    return changes


def check(root, gguf=None, record=False):
    assert p.sha(root / "observations.json") == "10d2f39e3f0743e6bc1bf478c42bd4928a283ea10f89b557c7bed215fe2a14f0"
    r.exact(root, p.read(root / "observations.json"))
    rows = p.read(root / "projection.json")
    path = HERE / "terms.jsonl"
    if gguf is not None:
        result = terms(root, gguf, rows)
        data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in result).encode()
        if record:
            with path.open("xb") as out:
                out.write(data)
        assert path.read_bytes() == data
    evidence = list(map(json.loads, path.read_bytes().splitlines()))
    return audit(rows, evidence)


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
    check(args.root, args.gguf, args.record)
