"""Post-collection arithmetic check of study 20. Reads three GGUF rows, no inference."""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "june"))
import arithmetic as a

OPTIONS = (552, 554, 22531)  # K, M and Bus: union of winners at the two endpoints.


def products(folder, model, audit):
    offset = a.p.directory(model)["offset"]
    weights = {}
    with model.open("rb") as f:
        for token in OPTIONS:
            f.seek(offset + 840*token)
            weights[token] = [a.unpack(f.read(210)) for _ in range(4)]
    raw = []
    with (folder / "final.f32").open("rb") as states:
        for row in audit:
            vector = a.r.vec(states)
            terms = {i: blocks for i, *blocks in row["terms"]}
            # Regenerate products for the third candidate from the same activation.
            extra = []
            for j, (unit, weight) in enumerate(weights[22531]):
                x = vector[j*256:(j+1)*256]
                peak = max(x, key=abs)
                factor = a.r.f32(-127/peak)
                integers = [round(a.r.f32(v*factor)) for v in x]
                extra.append([sum(w*z for w, z in zip(weight, integers)), unit, a.r.f32(1/factor)])
            terms[22531] = extra
            dots = {}
            for token, label in zip(OPTIONS, ("a", "b", "third")):
                dots[str(token)], dense = a.originals(vector, weights[token], terms[token])
                if token != 22531:
                    assert dense == row["dense_" + label]
                else:
                    dots.update(extra=extra, dense=dense)
            raw.append(dots)
        assert not states.read(1)
    return b"".join((json.dumps(d, separators=(",", ":")) + "\n").encode() for d in raw)


def verify(root, model=None, record=False):
    folder = root / "scores"
    path = folder / "products.jsonl"
    rows = list(map(json.loads, (folder / "scores.jsonl").read_bytes().splitlines()))
    audit = list(map(json.loads, (folder / "scalar.jsonl").read_bytes().splitlines()))
    assert set(i for x in rows for i in (x["runtime_best"], x["dense_best"])) == set(OPTIONS)
    if model:
        data = products(folder, model, audit)
        if record:
            with path.open("xb") as f:
                f.write(data)
        assert path.read_bytes() == data
    terms = list(map(json.loads, path.read_bytes().splitlines()))
    assert len(terms) == len(audit) == len(rows) == 384
    table, changes = {}, Counter()

    def compare(values, metric):
        for j in range(3):
            changes[metric + str(j)] += values[j] != values[j+1]

    with (folder / "logits.f32").open("rb") as f:
        for row, sc, dots in zip(rows, audit, terms):
            _, logits = a.r.vocab(f)
            stages = {}
            chunks = {i: blocks for i, *blocks in sc["terms"]}
            chunks[22531] = dots["extra"]
            for i, dense in zip(OPTIONS, (sc["dense_a"], sc["dense_b"], dots["dense"])):
                stages[i] = a.stages(dots[str(i)], chunks[i], dense, logits[i])
            winners = [max(OPTIONS, key=lambda i: stages[i][j]) for j in range(4)]
            assert winners[0] == row["dense_best"] and winners[-1] == row["runtime_best"]
            compare(winners, "winner")
            d = [x-y for x, y in zip(stages[552], stages[554])]
            assert float(d[0]) == row["dense"] and float(d[-1]) == row["runtime"]
            table[tuple(row["bits"]), row["task"]] = d
        assert not f.read(1)
    assert len(table) == 384
    for panel, *settings in product(range(2), repeat=5):
        for task in ("first", "last"):
            for start, end in (((0, 1), (2, 1)), ((1, 0), (1, 2))):
                a1, b1 = [table[(panel, *point, *settings), task] for point in (start, end)]
                compare([(x > y) - (x < y) for x, y in zip(a1, b1)], "direction")
    return dict(changes)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.record and not args.gguf:
        ap.error("--record requires a verified --gguf")
    print("PASS: three-candidate changes by numerical step", verify(args.root, args.gguf, args.record))
