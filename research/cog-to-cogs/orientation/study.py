"""Reconstruct first-token decisions on the 64 previously graded bus questions."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isclose
from pathlib import Path
import re
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / n) for n in ("bedrock", "july")]
import binding
import pairing
import pathstudy as p
import recount as r

ORDERS = ("key_ab", "key_ba")
BUS = {552: "K", 554: "M"}
PARENTS = {
    "bedrock/freeze.json": "b73f436822b9cca525673884544a7fe5f24c8e6afff21fe9036abc2001d6fc0d",
    "bedrock/questions/observations.json": "bd0fdd71ec90871aa7f8bf151c72336630a3d9db1292fd16c28f99f1caf3d432",
    "bedrock/questions/review.lock": "7b3c4a581771eb4e9ff9f8e42f9c39143fe9da6fbf2ad8e62d2f91886a4a3f94",
    "june/june.jsonl": "a5ce75679fc3202464424792803c64fa92194f640448bea28c406ee05b28d542",
    "july/july.jsonl": "b9665274a146ae625e03dedfe6e555d1c09322b2bd0a6c7435e6c971096bff84",
}
LEDGER = HERE.parent / "bedrock/observed/questions.jsonl"


def orient(left, right):
    # Identical function to July. Rename the alternatives at the interface.
    result = pairing.compare(left, right)
    return None if result is None else "".join("K" if x == "even" else "M" for x in result)


def outcome(labels):
    return {None: "withheld", "MK": "correct", "KM": "reversed"}[labels]


def agree(a, b):
    return a if a == b else None


def source(docs):
    text = " ".join(docs)
    routes = dict(re.findall(r"[Bb]us ([KM]) goes to (Knoll|Moss)", text))
    minutes = {key: int(v) for key, v in re.findall(r"([KM]) (?:leaves )?at 09:(\d\d)", text)}
    assert set(routes) == set(minutes) == {"K", "M"} and len(set(routes.values())) == len(set(minutes.values())) == 2
    return routes, min(minutes, key=minutes.get)


def records(root):
    r.exact(root.parent, PARENTS)
    folder = root.parent / "bedrock/questions"
    r.exact(folder, p.read(folder / "review.lock")["hashes"])
    r.exact(folder, p.read(folder / "observations.json"))
    assert p.sha(LEDGER) == "4ec586566364f1d6a1a73ae4809d5fb4daedf759ef6139663a3f10b8cbc0d79f"
    records = []
    for line, cell in enumerate(map(json.loads, LEDGER.read_bytes().splitlines()), 1):
        if cell["family"] != "bus":
            continue
        side, *bits = cell["bits"]
        code = "".join(map(str, bits))
        routes, target = source(cell["docs"])
        assert target == "MK"[side]
        for order in ORDERS:
            key = cell[order]
            i = key["i"]
            trace = binding.trace(folder / f"{i}.json", dict(docs=cell["docs"], question=key["question"]), i)
            assert trace["answer"] == key["answer"] and trace["unscanned_ns"] == key["native_ns"]
            assert len(trace["prompt"]) == 115 and BUS[trace["ids"][0]] == key["answer"].split()[0]
            records.append(dict(i=i, line=line, code=code, side=side, order=order, prompt=trace["prompt"],
                                winner=trace["ids"][0], probability=trace["probabilities"][0],
                                target=target, routes=routes, grade=key["grade"], base=cell["base"]["grade"],
                                ns=key["native_ns"]))
    records.sort(key=lambda x: x["i"])
    assert len(records) == len({tuple(c["prompt"]) for c in records}) == len({c["i"] for c in records}) == 64
    return records


def design(root):
    data = records(root)
    files = [HERE / n for n in ("PROTOCOL.md", "study.py", "Makefile", "first.c")]
    files += [Path(m.__file__) for m in (binding, pairing, p, r)]
    files += [HERE.parent / "bedrock/projection.c", LEDGER]
    text = "".join("115 " + " ".join(map(str, c["prompt"])) + "\n" for c in data).encode()
    return dict(sources={str(f.relative_to(HERE.parent)): p.sha(f) for f in files}, parents=PARENTS,
                order=[c["i"] for c in data], input=sha256(text).hexdigest()), text, data


def fingerprint(root, lab):
    info = p.check(root.parent / "bedrock", lab)
    return dict(first=p.sha(lab / "bin/first"), projection=info["tools"]["projection"],
                model=info["model"], rev=info["rev"], libraries=info["libraries"])


def freeze(root, lab):
    spec, text, _ = design(root)
    binaries = fingerprint(root, lab)
    root.mkdir(mode=0o700)
    with (root / "input.txt").open("xb") as f:
        f.write(text)
    p.save(root / "freeze.json", dict(utc=p.now(), design=spec, binaries=binaries))
    print("Frozen", p.sha(root / "freeze.json"))


def check(root, lab=None):
    stamp = p.read(root / "freeze.json")
    spec, text, data = design(root)
    assert spec == stamp["design"] and (root / "input.txt").read_bytes() == text
    if lab:
        assert fingerprint(root, lab) == stamp["binaries"]
    return text, data


def run(dest, lab, tools, text):
    logits, vectors = dest / "logits.f32", dest / "final.f32"
    offset = p.directory(lab / p.GEN)["offset"]
    start = perf_counter_ns()
    result = p.execute([tools / "first", lab / p.GEN, logits, vectors], text)
    middle = perf_counter_ns()
    assert result == b"64\n"
    scalar = p.execute([tools / "projection", lab / p.GEN, str(offset), vectors, logits, "64", "1"], b"552 554\n" * 64)
    end = perf_counter_ns()
    p.save(dest / "projection.json", list(map(json.loads, scalar.splitlines())))
    return dict(two_contexts_ns=middle - start, projection_ns=end - middle)


def read_scores(root, data):
    rows = p.read(root / "projection.json")
    assert len(rows) == len(data) == 64
    with (root / "logits.f32").open("rb") as f, (root / "final.f32").open("rb") as g:
        for j, (cell, row) in enumerate(zip(data, rows)):
            _, values = p.f32row(f, 65536)
            p.f32row(g, 1024)
            r.check_scalar(row, values, (552, 554))
            assert row["best"] == cell["winner"]
            best = values[row["best"]]
            prob = 1 / fsum(exp(x - best) for x in values)
            assert isclose(prob, cell["probability"], rel_tol=1e-10)
            cell.update(index=j, margin=row["a"] - row["b"], dense=row["dense_a"] - row["dense_b"])
        assert not f.read(1) and not g.read(1)
    return r.aggregate(rows)


def classify(a, b, key):
    x, y = a[key], b[key]
    labels = orient(x, y)
    assert orient(y, x) == (labels[::-1] if labels else None)
    return dict(margins=[x, y], change=y - x, labels=labels, outcome=outcome(labels))


def analyze(data):
    cases = {(x["code"], x["side"], x["order"]): x for x in data}
    pairs = []
    for bits in product("01", repeat=4):
        code = "".join(bits)
        pair = dict(code=code)
        for order in ORDERS:
            x, y = (cases[code, i, order] for i in (0, 1))
            assert x["routes"] == y["routes"] and x["target"] + y["target"] == "MK"
            edits = [j for j, (a, b) in enumerate(zip(x["prompt"], y["prompt"])) if a != b]
            assert len(edits) == 1
            comparison = classify(x, y, "margin")
            labels = comparison["labels"]
            chosen = [x["routes"][b] for b in labels] if labels else None
            reference = [c["routes"][c["target"]] for c in (x, y)]
            assert (chosen == reference) == (comparison["outcome"] == "correct")
            pair.update(lines=[x["line"], y["line"]], original=[x["base"], y["base"]], reference=reference)
            pair[order] = dict(indices=[x["index"], y["index"]], edit=edits[0],
                               natural=BUS[x["winner"]] + BUS[y["winner"]], grades=[x["grade"], y["grade"]],
                               runtime=comparison, dense=classify(x, y, "dense"), names=chosen, ns=x["ns"] + y["ns"])
        for mode in ("runtime", "dense"):
            pair[mode] = outcome(agree(*(pair[o][mode]["labels"] for o in ORDERS)))
        pairs.append(pair)
    stats = {}
    for order in ORDERS:
        group = [z[order] for z in pairs]
        stats[order] = dict(ids=sum(x["natural"][0] == "M" for x in group) + sum(x["natural"][1] == "K" for x in group),
                            both_ids=sum(x["natural"] == "MK" for x in group),
                            whole=sum(x["grades"].count("S") for x in group),
                            both_whole=sum(x["grades"] == ["S", "S"] for x in group),
                            same=sum(x["natural"][0] == x["natural"][1] for x in group),
                            ns=median(x["ns"] for x in group),
                            **{mode: dict(Counter(x[mode]["outcome"] for x in group)) for mode in ("runtime", "dense")})
    stats["agreement"] = {mode: dict(Counter(x[mode] for x in pairs)) for mode in ("runtime", "dense")}
    stats["ns"] = median(sum(x[o]["ns"] for o in ORDERS) for x in pairs)
    stats["original"] = sum(x["original"].count("S") for x in pairs)
    stats["original_both"] = sum(x["original"] == ["S", "S"] for x in pairs)
    stats["passes"] = all(x["runtime"] == "correct" for x in pairs)
    return pairs, stats


def june(root):
    cases = {(x["rule"], x["day"]): x["positions"]
             for x in map(json.loads, (root.parent / "june/june.jsonl").read_bytes().splitlines())}
    counts = {tag: Counter() for tag in ("even_first", "odd_first", "agreement")}
    for rule, day in product(("00", "01", "10", "11"), range(1, 30)):
        odd, even = (day, day + 1) if day % 2 else (day + 1, day)
        decisions = []
        for tag in ("even_first", "odd_first"):
            a, b = (cases[rule, d][tag] for d in (odd, even))
            assert a["reached"] and b["reached"] and {a["winner"], b["winner"]} <= {1919, 17137}
            labels = orient(a["margin"], b["margin"])
            decisions.append(labels)
            counts[tag][outcome(labels)] += 1
        counts["agreement"][outcome(agree(*decisions))] += 1
    return {k: dict(v) for k, v in counts.items()}


def hashes(root):
    return {n: p.sha(root / n) for n in ("freeze.json", "input.txt", "logits.f32", "final.f32", "projection.json", "time.json")}


def replay(root, record=False):
    _, data = check(root)
    assert hashes(root) == p.read(root / "observations.json")
    scalar = read_scores(root, data)
    pairs, stats = analyze(data)
    result = dict(bus=stats, june=june(root), projection=scalar)
    ledger = "".join(json.dumps(z, separators=(",", ":")) + "\n" for z in pairs).encode()
    if record:
        p.save(root / "results.json", result)
        with (root / "pairs.jsonl").open("xb") as f:
            f.write(ledger)
    assert result == p.read(root / "results.json") and ledger == (root / "pairs.jsonl").read_bytes()
    print("PASS: 64 prompt batches and 32 orientations; ledger", p.sha(root / "pairs.jsonl"))


def measure(root, lab):
    text, _ = check(root, lab)
    p.save(root / "time.json", run(root, lab, lab / "bin", text))
    check(root, lab)
    p.save(root / "observations.json", hashes(root))
    print("Raw observations", p.sha(root / "observations.json"))
    replay(root, True)


def repeat(root, lab, tools):
    text, _ = check(root)
    assert hashes(root) == p.read(root / "observations.json")
    actual = p.fingerprint(lab)
    prior = p.read(root / "freeze.json")["binaries"]
    assert actual["model"] == prior["model"] and actual["rev"] == prior["rev"]
    print("Matching libraries:", sum(v == prior["libraries"].get(k) for k, v in actual["libraries"].items()))
    programs = {n: p.sha(tools / n) for n in ("first", "projection")}
    with tempfile.TemporaryDirectory(dir=lab) as tmp:
        dest = Path(tmp)
        run(dest, lab, tools, b"".join(reversed(text.splitlines(keepends=True))))
        for name, width in (("logits.f32", 262144), ("final.f32", 4096)):
            with (root / name).open("rb") as a, (dest / name).open("rb") as b:
                for j in reversed(range(64)):
                    a.seek(width * j)
                    assert a.read(width) == b.read(width)
                assert not b.read(1)
        assert p.read(dest / "projection.json") == p.read(root / "projection.json")[::-1]
    assert all(p.sha(tools / n) == h for n, h in programs.items()) and p.fingerprint(lab) == actual
    print("PASS: reverse-order vocabularies, vectors and projections for all 64 prompts")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "measure", "replay", "repeat"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    parser.add_argument("--tools", type=Path)
    args = parser.parse_args()
    if args.mode == "replay":
        replay(args.root)
    elif not args.lab:
        parser.error("--lab is required for native execution")
    elif args.mode == "repeat":
        repeat(args.root, args.lab, args.tools or args.lab / "bin")
    else:
        (freeze if args.mode == "freeze" else measure)(args.root, args.lab)
