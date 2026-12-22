"""Recount the bus comparisons from sources and first-position scores.

The optional original checkpoint regenerates the rational products from the
final vectors. No collector or comparator code is used for the recount.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "june"))
import arithmetic as a

r = a.r
ORDERS = ("key_ab", "key_ba")


def products(root, gguf, rows):
    start = a.p.directory(gguf)["offset"]
    weights = {}
    with gguf.open("rb") as model:
        for token in (552, 554):
            model.seek(start + 840 * token)
            weights[token] = [a.unpack(model.read(210)) for _ in range(4)]
    result = []
    with (root / "final.f32").open("rb") as f:
        for row in rows:
            v = r.vec(f)
            entry = {}
            for token, *blocks in row["terms"]:
                raw, dense = a.originals(v, weights[token], blocks)
                assert dense == row["dense_a" if token == 552 else "dense_b"]
                entry[str(token)] = raw
            result.append(entry)
        assert not f.read(1)
    return b"".join(json.dumps(e, separators=(",", ":")).encode() + b"\n" for e in result)


def exact(row, entry):
    assert set(entry) == {"552", "554"}
    terms = {k: values for k, *values in row["terms"]}
    left, right = [a.stages(entry[str(token)], terms[token], row["dense_" + name], row[name])
                   for token, name in zip((552, 554), "ab")]
    result = [x - y for x, y in zip(left, right)]
    assert row["best"] == (552 if result[-1] >= 0 else 554)
    assert row["dense_best"] == (552 if result[0] >= 0 else 554)
    return result


def directions(values):
    return [None if v == 0 else "MK" if v > 0 else "KM" for v in values]


def changed(current, values, label):
    for j in range(3):
        if values[j] != values[j+1]:
            current[j].append(label)


def verdict(x):
    return {"MK": "correct", "KM": "reversed", None: "withheld"}[x]


def sources(docs):
    routes = next(t for t in docs if t.startswith("Bus "))
    times = next(t for t in docs if t.startswith("On today's schedule"))
    names = {routes.split()[1]: routes.split()[4].strip(","), routes.split()[7]: routes.split()[-1].strip(".")}
    departures = {times.split()[3]: times.split()[6], times.split()[8]: times.split()[-1].strip(".")}
    assert set(names) == set(departures) == {"K", "M"}
    assert departures["K"] == "09:15" and departures["M"] in ("09:05", "09:25")
    assert set(names.values()) == {"Moss", "Knoll"}
    code = (names["K"] == "Moss", routes.startswith("Bus M"), docs[0] == times, times.split()[3] == "M")
    return "".join(str(int(x)) for x in code), names, min(departures, key=departures.get)


def trace(folder, cell, key):
    item = cell[key]
    traces = r.load(folder / f"{item['i']}.json")
    off, on = sorted(traces, key=lambda t: t["inspect"])
    for field in ("prompt", "prompt_hex", "snapshot", "passages", "ids", "pieces", "stop", "draft_hex"):
        assert off[field] == on[field]
    assert on["stop"] == 1 and on["ids"][-1] == 7
    assert on["passages"] == [1, 0] and item["native_ns"] == off["native_ns"]
    assert on["draft_hex"] == item["answer"].encode().hex() == "".join(on["pieces"])
    assert on["ids"][0] == {"K": 552, "M": 554}[item["answer"].split()[0]]
    text = bytes.fromhex(on["prompt_hex"]).decode()
    assert text.split("Context:\n")[1].split("\n\nQuestion:")[0].splitlines() == cell["docs"]
    assert text.split("Question: ")[1].splitlines()[0] == item["question"]
    assert item["question"] == "Which bus leaves first, " + ("K or M?" if key == "key_ab" else "M or K?")
    return on


def check_positions(root, spec, gguf, record):
    rows = r.load(root / "projection.json")
    path = HERE / "terms.jsonl"
    if gguf:
        data = products(root, gguf, rows)
        if record:
            with path.open("xb") as out:
                out.write(data)
        assert path.read_bytes() == data
    terms = list(map(json.loads, path.read_bytes().splitlines()))
    batch = (root / "input.txt").read_text().splitlines()
    assert len(set(batch)) == len(batch) == len(terms) == len(rows) == len(spec["order"]) == 64
    assert r.aggregate(rows) == r.load(root / "results.json")["projection"]
    changes = [[], [], []]
    points = {}
    with (root / "logits.f32").open("rb") as logits, (root / "final.f32").open("rb") as states:
        for i, (row, dots, key) in enumerate(zip(rows, terms, spec["order"])):
            _, values = r.vocab(logits)
            r.vec(states)
            r.check_scalar(row, values, (552, 554))
            margins = exact(row, dots)
            changed(changes, [v >= 0 for v in margins], i)
            v = max(values)
            pr = 1 / math.fsum(math.exp(z - v) for z in values)
            ids = list(map(int, batch[i].split()))
            assert ids[0] == len(ids) - 1 == 115
            points[key] = dict(index=i, margins=margins, ids=ids[1:], prob=pr, winner=values.index(v))
        assert not logits.read(1) and not states.read(1)
    print("Changes in winning ID by arithmetic step (0-based projection indices):", changes)
    return points


def check_pair(x, y, row, batch, label, changes):
    left, right = (batch[t["i"]] for t in (x, y))
    assert row["indices"] == [left["index"], right["index"]]
    assert row["ns"] == x["native_ns"] + y["native_ns"]
    assert row["natural"] == x["answer"][0] + y["answer"][0]
    assert row["grades"] == [x["grade"], y["grade"]]
    assert [j for j, (u, v) in enumerate(zip(left["ids"], right["ids"])) if u != v] == [row["edit"]]
    gaps = [b - a for a, b in zip(left["margins"], right["margins"])]
    choices = directions(gaps)
    changed(changes, choices, label)
    for mode, k in (("dense", 0), ("runtime", 3)):
        assert row[mode]["labels"] == choices[k] and row[mode]["outcome"] == verdict(choices[k])
        assert row[mode]["margins"] == [left["margins"][k], right["margins"][k]]
        assert row[mode]["change"] == float(gaps[k])
    return choices


def recount(pairs, summary):
    assert len(pairs) == 16
    original = [c["original"] for c in pairs]
    assert sum(x.count("S") for x in original) == summary["original"]
    assert sum(x == ["S", "S"] for x in original) == summary["original_both"]
    assert summary["ns"] == median(c["key_ab"]["ns"] + c["key_ba"]["ns"] for c in pairs)
    for order in ORDERS:
        values = [z[order] for z in pairs]
        same = sum(x["natural"] in ("KK", "MM") for x in values)
        both = sum(x["natural"] == "MK" for x in values)
        assert summary[order]["ids"] == same + 2 * both
        assert summary[order]["both_ids"] == both and summary[order]["same"] == same
        assert summary[order]["whole"] == sum(x["grades"].count("S") for x in values)
        assert summary[order]["both_whole"] == sum(x["grades"].count("S") == 2 for x in values)
        assert summary[order]["ns"] == median(x["ns"] for x in values)
        for mode in ("runtime", "dense"):
            assert summary[order][mode] == Counter(z[mode]["outcome"] for z in values)
    for mode in ("runtime", "dense"):
        assert summary["agreement"][mode] == Counter(z[mode] for z in pairs)
    assert summary["passes"] == all(z[key]["runtime"]["outcome"] == "correct" for z in pairs for key in ORDERS)


def june(root, counts):
    data = list(map(json.loads, (root.parent / "june/june.jsonl").read_bytes().splitlines()))
    stats = {k: Counter() for k in ("even_first", "odd_first", "agreement")}
    for x, y in zip(data, data[4:]):
        assert x["rule"] == y["rule"] and x["day"] + 1 == y["day"]
        labels = []
        for key in ("even_first", "odd_first"):
            left, right = x["positions"][key], y["positions"][key]
            assert left["reached"] and right["reached"]
            delta = (right["a"] - right["b"]) - (left["a"] - left["b"])
            label = "withheld" if not delta else "correct" if (delta > 0) == (x["day"] % 2 == 1) else "reversed"
            stats[key][label] += 1
            labels.append(label)
        stats["agreement"][labels[0] if labels[0] == labels[1] else "withheld"] += 1
    assert counts == stats and sum(stats["agreement"].values()) == 116


def combined(root):
    """Deduplicate whole prompts and exact (prompt, prefix) computation inputs separately."""
    parents = {
        "bedrock/binding": "a63ab7faf9c20620e4a9bb9ae16786ad2f61d8cd78761e6043958f825876aaa1",
        "bedrock/questions": "bd0fdd71ec90871aa7f8bf151c72336630a3d9db1292fd16c28f99f1caf3d432",
        "slots": "7dfa702bfa906dd3f821834f02271bbfca563947fc42c589d268251c4e47f109",
        "june": "10d2f39e3f0743e6bc1bf478c42bd4928a283ea10f89b557c7bed215fe2a14f0",
        "july": "0a63092b46cc28841efb46be44c7723eee387c1451ba99d0f7b82323ef8afefd",
        "orientation": "a75f5e0420cec1df3573d243b669315c78095c7b44940c143ac8d186914f9f3c",
    }
    prompts, positions, frequency = {}, {}, Counter()
    for tag, ref in parents.items():
        folder = root.parent / tag
        manifest = folder / "observations.json"
        assert r.digest(manifest) == ref
        entries = r.load(manifest)
        r.exact(folder, entries)
        for name in entries:
            if name.endswith(".json") and name[:-5].isdigit():
                t = r.load(folder / name)[0]
                value = tuple(t[k] for k in ("prompt", "passages", "ids", "pieces", "stop", "draft_hex", "snapshot"))
                assert prompts.setdefault(t["prompt_hex"], value) == value
        if tag == "bedrock/questions":
            continue
        first = tag == "orientation"
        lines = (folder / "input.txt").read_bytes().splitlines()
        scalar = r.load(folder / "projection.json")
        assert len(scalar) == len(lines)
        width = 4096 if first else 17 * 4096
        with (folder / "logits.f32").open("rb") as f, (folder / ("final.f32" if first else "layers.f32")).open("rb") as g:
            for line, row in zip(lines, scalar):
                ids = tuple(map(int, line.split()))
                n, k = ids[0], 0 if first else ids[1]
                tokens = ids[1 if first else 2:]
                assert len(tokens) == n + k
                key = tokens[:n], tokens[n:]
                scores, states = f.read(262144), g.read(width)
                assert len(scores) == 262144 and len(states) == width and row["separate_diff"] == 0
                val = sha256(scores + states).hexdigest(), row
                assert positions.setdefault(key, val) == val
                frequency[key] += 1
            assert not f.read(1) and not g.read(1)
    assert len(prompts) == len({tuple(x[0]) for x in prompts.values()}) == 969
    assert Counter(frequency.values()) == {1: 1089, 2: 92, 3: 8}
    changes = sum(row["best"] != row["dense_best"] for _, row in positions.values())
    print("Studies 11–18:", len(prompts), "distinct natural prompts;", len(positions), "distinct positions;",
          65536 * len(positions), "scores;", changes, "changed winners under binary64 projection")


def verify(root, gguf, record):
    assert r.digest(root / "freeze.json") == "566bff05c8ce6623064c0d05a4d2dcb018c44566be010d57c3153780140732c9"
    assert r.digest(root / "observations.json") == "a75f5e0420cec1df3573d243b669315c78095c7b44940c143ac8d186914f9f3c"
    assert r.digest(root / "results.json") == "36f9ea5654565d5a0fb9547257a6cf66e0f1046d1ff99976e977dcbe5f10cf83"
    assert r.digest(root / "pairs.jsonl") == r.digest(HERE / "pairs.jsonl") == \
        "8c228522f06ab23067d43fc615ce6dc1dcd00b2a5a876ce0d37d0fd4804e5ab3"
    spec = r.load(root / "freeze.json")["design"]
    r.exact(root, r.load(root / "observations.json"))
    r.exact(root.parent, spec["parents"])
    r.exact(HERE.parent, spec["sources"])
    folder = root.parent / "bedrock/questions"
    r.exact(folder, r.load(folder / "observations.json"))
    r.exact(folder, r.load(folder / "review.lock")["hashes"])
    assert r.digest(root / "input.txt") == spec["input"]
    batch = check_positions(root, spec, gguf, record)
    items = (HERE.parent / "bedrock/observed/questions.jsonl").read_bytes().splitlines()
    cells = {i: json.loads(line) for i, line in enumerate(items, 1) if json.loads(line)["family"] == "bus"}
    pairs = list(map(json.loads, (HERE / "pairs.jsonl").read_bytes().splitlines()))
    assert sorted(i for x in pairs for i in x["lines"]) == sorted(cells)
    assert len({x["code"] for x in pairs}) == 16
    changes = [[], [], []]
    used = set()
    for i, pair in enumerate(pairs, 1):
        x, y = (cells[k] for k in pair["lines"])
        code, names, early = sources(x["docs"])
        assert sources(y["docs"]) == (code, names, "K") and code == pair["code"] and early == "M"
        assert pair["original"] == [x["base"]["grade"], y["base"]["grade"]]
        assert pair["reference"] == [names["M"], names["K"]]
        choices = []
        for key in ORDERS:
            for cell in (x, y):
                on = trace(folder, cell, key)
                index = cell[key]["i"]
                used.add(index)
                point = batch[index]
                assert point["ids"] == on["prompt"] and point["winner"] == on["ids"][0]
                assert math.isclose(point["prob"], on["probabilities"][0], rel_tol=1e-10)
            labels = check_pair(x[key], y[key], pair[key], batch, (i, key), changes)
            assert pair[key]["names"] == ([names[k] for k in labels[-1]] if labels[-1] else None)
            choices.append(labels)
        for field, index in (("runtime", -1), ("dense", 0)):
            u, v = (values[index] for values in choices)
            assert pair[field] == verdict(u if u == v else None)
    assert used == set(batch) and len(used) == 64
    summary = r.load(root / "results.json")
    recount(pairs, summary["bus"])
    june(root, summary["june"])
    print("Changes in orientation by arithmetic step (1-based ledger lines and option order):", changes)
    print("PASS: 64 first-token scores and probabilities, 32 bus pairs, 232 adjacent June comparisons")
    combined(root)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--gguf", type=Path)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if args.record and args.gguf is None:
        parser.error("--record requires --gguf")
    verify(args.root, args.gguf, args.record)
