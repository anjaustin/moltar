"""Replay greedy selection, starting with the sealed LFM2 binary32 output rows."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import struct
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pulse import Circuit, bits, number, ones

DEFAULT = HERE.parents[2] / "build/cog-to-cogs/bedrock-evidence.zip"
ARCHIVE = "c9b51a6ba8d1758f91a15b5cbb0fc9edc0b19db96cf94335ae10a000fab3e3e8"
SOURCE = "6e68861b27a9c771d6a5f2838cdbe0d260d032ccb54759129eb9ca6bf548a60d"
FROZEN = "99743782b6fe33719ef497072b46f1a11127eb90a4fec97af625060379681e4d"
LEDGER = "ac4430131a78b7f2598152fcb192b1fed8bc87db621ceb4ac14d8e77818a8046"
N = 65536


def load(path):
    digest = sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == ARCHIVE
    root = "moltar-bedrock/build/cog-to-cogs/bedrock/binding/"
    with ZipFile(path) as z:
        raw, frozen, ledger = (z.read(root+name) for name in
                               ("logits.f32", "freeze.json", "binding.jsonl"))
        shape = json.loads(z.read(root+"shapes.json"))
    assert shape == dict(vocab=N, width=1024, rows=225, layers=16)
    assert len(raw) == shape["rows"]*N*4 and sha256(raw).hexdigest() == SOURCE
    assert sha256(frozen).hexdigest() == FROZEN and sha256(ledger).hexdigest() == LEDGER
    assert ledger == (HERE.parent/"bedrock/observed/binding.jsonl").read_bytes()
    meta, rows = json.loads(frozen), list(map(json.loads, ledger.splitlines()))
    assert len(meta["order"]) == 225 and len(rows) == 133
    for k, (i, tag) in enumerate(meta["order"]):
        row = rows[i]
        record = row["matched"][tag]
        prefix = meta["prefixes"][tag]
        assert record["reached"] == (row["ids"][:len(prefix)] == prefix)
        if record["reached"]:
            assert row["ids"][len(prefix)] == record["winner"]
        yield raw[k*N*4:(k+1)*N*4], record


def comparator():
    """Each input is a finite binary32 word followed by its 16-bit token ID."""
    c = Circuit(96)

    def ordered(word):
        # Negative numbers reverse the magnitude order. Treat both zeros as +0.
        sign = c.AND(word[31], c.greater(word[:31], (0,)*31))
        return tuple(c.XOR(bit, sign) for bit in word[:31]) + (c.NOT(sign),)

    left, right = c.pins[:48], c.pins[48:]
    take_right = c.greater(ordered(right), ordered(left))
    c.outputs = c.select(take_right, right, left)
    return c


# The host rearranges bits and wires adjacent tournament entries. It never
# chooses an entry by score. Each byte in a plane is one independent lane.
BITS = tuple(bytes((j >> k) & 1 for j in range(256)) for k in range(8))
IDS = [((b"\0" * (1 << b)) + (b"\1" * (1 << b))) * (N >> (b+1)) for b in range(16)]


def tournament(c, raw):
    assert len(raw) == 4*N
    rows = [raw[i::4].translate(table) for i in range(4) for table in BITS] + IDS
    for level in range(16):
        lanes = N >> (level+1)
        values = [int.from_bytes(r[side::2], "little") for side in (0, 1) for r in rows]
        rows = [p.to_bytes(lanes, "little") for p in c.run(values, ones(lanes))]
    return number(b[0] for b in rows[32:]), number(b[0] for b in rows[:32])


def refine(c, raw, candidates):
    """Consult full precision only at IDs sharing the largest truncated score."""
    if len(candidates) == 1:
        return candidates[0]

    def entry(i):
        return bits(struct.unpack_from("<I", raw, i*4)[0], 32) + bits(i, 16)

    best = entry(candidates[0])
    for i in candidates[1:]:
        best = c.run(best + entry(i))
    return number(best[32:])


def analyze(path):
    c = comparator()
    totals, ties, changed = Counter(), Counter(), []
    for j, (raw, record) in enumerate(load(path)):
        data = struct.unpack("<65536f", raw)
        if not all(map(isfinite, data)):
            raise ValueError("finite logits required")
        winner, word = tournament(c, raw)
        assert word == struct.unpack_from("<I", raw, 4*winner)[0]
        assert winner == record["winner"] == data.index(max(data))
        totals["natural" if record["reached"] else "diagnostic"] += 1
        totals["full_precision_ties"] += data.count(data[winner]) > 1
        totals.update(rows=1, scores=N, comparisons=N-1)
        # Intervention: remove 16 low fraction bits, retaining sign and exponent.
        coarse = bytearray(raw)
        coarse[0::4] = coarse[1::4] = bytes(N)
        first, _ = tournament(c, coarse)
        short = struct.unpack("<65536f", coarse)
        top = max(short)
        candidates = [k for k, x in enumerate(short) if x == top]
        assert first == candidates[0] and winner in candidates
        ties[len(candidates)] += 1
        if first != winner:
            changed.append(dict(row=j, full=winner, truncated=first, natural=record["reached"]))
        totals["refinement_reads"] += len(candidates) if len(candidates) > 1 else 0
        assert refine(c, raw, candidates) == winner
    assert totals["rows"] == 225
    return dict(archive=ARCHIVE, logits=SOURCE, comparator=c.size(), totals=totals,
                coarse_maxima=ties, changed=changed)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("usage: python3 -IB scores.py [bedrock-evidence.zip]")
    data = analyze(Path(sys.argv[1]) if sys.argv[1:] else DEFAULT)
    print(json.dumps(data, indent=2, sort_keys=True))
