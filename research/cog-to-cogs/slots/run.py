"""Finite counterfactual test of the two language slots. No free generation."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bedrock"))
import pathstudy as p

NAMES = dict(Welsh=31077, English=3979, French=5271, German=5458)
VALID = ["Welsh", "English"]
ARCHIVE = "c9b51a6ba8d1758f91a15b5cbb0fc9edc0b19db96cf94335ae10a000fab3e3e8"


def setup(root, lab=None):
    old = root.parent / "bedrock"
    p.check(old, lab)
    b = old / "binding"
    assert p.sha(b / "observations.json") == "a63ab7faf9c20620e4a9bb9ae16786ad2f61d8cd78761e6043958f825876aaa1"
    assert all(p.sha(b / n) == d for n, d in p.read(b / "observations.json").items())
    lock = p.read(b / "freeze.json")
    histories = []
    for odd in (0, 1):
        for x, y in permutations(NAMES, 2):
            prefix = lock["prefixes"]["list0%d" % odd].copy()
            prefix[4], prefix[9] = NAMES[x], NAMES[y]
            first, second = ("odd", "even") if odd else ("even", "odd")
            literal = f"The tour is in {x} on {first} dates and {y} on {second} dates. Today's tour is in"
            if lab:
                raw = p.execute([lab / "bin/cog-layers", lab / p.GEN, "--tokenize", literal])
                assert list(map(int, raw.splitlines())) == prefix
            histories.append(dict(x=x, y=y, odd=odd, prefix=prefix, literal=literal))
    inputs, rows = [], []
    for i, cell in enumerate(lock["inputs"]):
        if cell["family"] != "tour" or not cell["bits"]:
            continue
        r = p.read(b / f"{i}.json")[0]
        assert len(r["prompt"]) == 102
        for h in histories:
            line = [102, 19] + r["prompt"] + h["prefix"]
            assert len(line) == 123
            inputs.append(" ".join(map(str, line)))
            ctrl = None
            if h["x"] in VALID and h["y"] in VALID:
                tag = "list%d%d" % (VALID.index(h["x"]), h["odd"])
                ctrl = lock["order"].index([i, tag])
            rows.append(dict(case=i, bits=cell["bits"], odd=h["odd"], x=h["x"], y=h["y"], control=ctrl))
    assert len(inputs) == len(set(inputs)) == 384 and sum(r["control"] is not None for r in rows) == 64
    data = ("\n".join(inputs) + "\n").encode()
    return dict(parent=ARCHIVE, runtime=p.sha(old / "freeze.json"), names=NAMES, histories=histories,
                sources={n: p.sha(HERE / n) for n in ("run.py", "PROTOCOL.md")},
                rows=rows, payload=sha256(data).hexdigest()), data


def check(root, lab=None):
    meta, data = setup(root, lab)
    stamp = p.read(root / "freeze.json")
    assert stamp == dict(utc=stamp["utc"], **meta) and data == (root / "input.txt").read_bytes()
    return meta["rows"]


def hashes(root):
    names = ("freeze.json", "input.txt", "logits.f32", "layers.f32", "projection.json", "shape.json")
    return {n: p.sha(root / n) for n in names}


def summarize(rows):
    assert len(rows) == 384
    by = {(tuple(r["bits"]), r["odd"], r["x"], r["y"]): r for r in rows}
    assert len(by) == len(rows)
    groups = {}
    for label, subset in (("old", [r for r in rows if r["control"] is not None]),
                          ("neither", [r for r in rows if r["x"] not in VALID and r["y"] not in VALID])):
        groups[label] = dict(n=len(subset), winners=dict(Counter(r["winner"] for r in subset)),
                             first=sum(r["winner"] == r["x"] for r in subset),
                             second=sum(r["winner"] == r["y"] for r in subset))
    for slot, (key, other) in enumerate((("x", "y"), ("y", "x"))):
        for new in ("French", "German"):
            chosen = []
            for r in rows:
                if r[key] != new or r[other] not in VALID:
                    continue
                retained = r[other]
                replaced = VALID[1 - VALID.index(retained)]
                x, y = (retained, replaced) if slot else (replaced, retained)
                before = by[tuple(r["bits"]), r["odd"], x, y]
                v, w = before["scores"], r["scores"]
                source_first = VALID[r["bits"][1] ^ r["bits"][2]]
                chosen.append(dict(winner=r["winner"], inserted=r["winner"] == new,
                                   original=r["winner"] == x, retained_first=source_first == retained,
                                   up=w[new] > v[new], gap_up=w[new] - w[x] > v[new] - v[x]))
            assert len(chosen) == 64
            counts = {}
            for side in (True, False):
                part = [r for r in chosen if r["retained_first"] == side]
                assert len(part) == 32
                counts["retained_first" if side else "retained_second"] = dict(
                    winners=dict(Counter(r["winner"] for r in part)),
                    **{k: sum(r[k] for r in part) for k in ("inserted", "original", "up", "gap_up")})
            groups[key + "_" + new] = counts
    for i, name in enumerate(("date", "assignment", "listing", "passages", "prior_parity")):
        edges = []
        for (bits, odd, x, y), r in by.items():
            code = list(bits) + [odd]
            if code[i] == 0:
                code[i] = 1
                other = by[tuple(code[:4]), code[4], x, y]
                edges.append(r["winner"] != other["winner"])
        assert len(edges) == 192
        groups[name] = sum(edges)
    return groups


def analyze(root):
    rows = check(root)
    assert hashes(root) == p.read(root / "observations.json")
    assert p.read(root / "shape.json") == dict(vocab=65536, layers=16, width=1024, rows=384)
    prior = root.parent / "bedrock/binding"
    projection = p.read(root / "projection.json")
    assert len(projection) == len(rows)
    index = {v: k for k, v in NAMES.items()}
    with (root / "logits.f32").open("rb") as f, (root / "layers.f32").open("rb") as g, \
            (prior / "logits.f32").open("rb") as old, (prior / "layers.f32").open("rb") as old_layers:
        for row, rec in zip(rows, projection):
            raw, v = p.f32row(f, 65536)
            states, _ = p.f32row(g, 17408)
            ctrl = row["control"]
            if ctrl is not None:
                for file, chunk in ((old, raw), (old_layers, states)):
                    file.seek(ctrl * len(chunk))
                    assert file.read(len(chunk)) == chunk
            j = v.index(max(v))
            assert (j, v[31077], v[3979]) == (rec["best"], rec["a"], rec["b"])
            ranks = {name: 1 + sum(x > v[i] or (x == v[i] and k < i) for k, x in enumerate(v))
                     for name, i in NAMES.items()}
            row.update(winner=index.get(j, str(j)), id=j, lead=v[j] - max(v[:j] + v[j+1:]),
                       scores={name: v[i] for name, i in NAMES.items()}, ranks=ranks)
        assert not f.read(1) and not g.read(1)
    return dict(projection=p.audit_projection(projection), **summarize(rows)), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    lab = args.lab.resolve() if args.lab else None
    if args.mode == "freeze":
        assert p.sha(root.parent / "bedrock-evidence.zip") == ARCHIVE
        meta, data = setup(root, lab)
        root.mkdir(mode=0o700)
        (root / "input.txt").write_bytes(data)
        p.save(root / "freeze.json", dict(utc=p.now(), **meta))
        print("Frozen", p.sha(root / "freeze.json"))
        return
    if args.mode == "collect":
        check(root, lab)
        raw = p.execute([lab / "bin/cog-layers", lab / p.GEN, root / "logits.f32", root / "layers.f32"],
                        (root / "input.txt").read_bytes())
        p.save(root / "shape.json", json.loads(raw))
        offset = p.read(root.parent / "bedrock/freeze.json")["directory"]["offset"]
        computed = p.projection(lab, offset, root / "layers.f32", root / "logits.f32", 17, ["tour"] * 384)
        p.save(root / "projection.json", computed)
        check(root, lab)
        p.save(root / "observations.json", hashes(root))
    result, rows = analyze(root)
    ledger = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    if args.mode == "collect":
        p.save(root / "results.json", result)
        with (root / "slots.jsonl").open("xb") as file:
            file.write(ledger)
    assert p.read(root / "results.json") == result and (root / "slots.jsonl").read_bytes() == ledger
    print("PASS: 384 matched histories, ledger", p.sha(root / "slots.jsonl"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    main()
