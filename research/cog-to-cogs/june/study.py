"""One exceptional language change, checked against the entire month."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isclose
from pathlib import Path
from statistics import median
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bedrock"))
import binding as b
import pathstudy as p
import questions as q
import recount

PARENTS = {
    "bedrock/freeze.json": "b73f436822b9cca525673884544a7fe5f24c8e6afff21fe9036abc2001d6fc0d",
    "bedrock/binding/observations.json": "a63ab7faf9c20620e4a9bb9ae16786ad2f61d8cd78761e6043958f825876aaa1",
    "bedrock/questions/observations.json": "bd0fdd71ec90871aa7f8bf151c72336630a3d9db1292fd16c28f99f1caf3d432",
    "slots/observations.json": "7dfa702bfa906dd3f821834f02271bbfca563947fc42c589d268251c4e47f109",
}
TASKS = ("language", "even_first", "odd_first")
HISTORIES = ("exception", "faithful", *TASKS[1:])
LANG = (31077, 3979)
KEY = (1919, 17137)
RULES = ("00", "01", "10", "11")
DISCOVERY = (14, 15)


def parents(root, lab):
    directory = root.parent
    for name, digest in PARENTS.items():
        path = directory / name
        assert p.sha(path) == digest
        if path.name == "observations.json":
            recount.exact(path.parent, p.read(path))
    return p.check(directory / "bedrock", lab)


def design(root, lab=None):
    parents(root, lab)
    old = root.parent / "bedrock"
    slots = root.parent / "slots"
    base = old / "binding"
    inputs = p.read(base / "freeze.json")
    historic = {}
    days = {}
    for folder, cases in ((base, inputs["inputs"]), (old / "questions", p.read(old / "questions/freeze.json")["rows"])):
        for i, c in enumerate(cases):
            path = folder / f"{i}.json"
            historic[(c["question"], *c["docs"])] = str(path.relative_to(root.parent))
            if c.get("domain") and c["family"] == "tour":
                days[c["number"]] = p.read(path)[0]["prompt"][71]
    assert len(days) == len(set(days.values())) == 30
    prefix = p.read(slots / "freeze.json")["histories"]
    special, = [h["prefix"] for h in prefix if (h["odd"], h["x"], h["y"]) == (1, "English", "French")]
    key = [16745, 1090, 5562, 856]
    previous = defaultdict(list)
    for folder in (slots, base):
        for j, line in enumerate((folder / "input.txt").read_text().splitlines()):
            previous[line].append([str(folder.relative_to(root.parent)), j])
    rows = []
    for day, rule in product(range(1, 31), RULES):
        a, order = map(int, rule)
        cell = b.item("tour", day, a, order)
        src = b.item("tour", 14, a, order)
        faithful = inputs["prefixes"][f"list{a ^ order}{order}"]
        for task, question in zip(TASKS, (cell["question"], *q.QUESTIONS["tour"][1:3])):
            oldfile = historic[(question, *src["docs"])]
            oldturn = p.read(root.parent / oldfile)[0]
            prompt = oldturn["prompt"]
            assert len(prompt) == 102 and prompt[71] == days[14]
            prompt[71] = days[day]
            text = bytes.fromhex(oldturn["prompt_hex"]).decode()
            assert text.count(src["docs"][1]) == 1
            text = text.replace(src["docs"][1], cell["docs"][1])
            histories = dict(exception=special, faithful=faithful) if task == "language" else {task: key}
            rows.append(dict(day=day, rule=rule, question=question, docs=cell["docs"], task=task,
                             prompt=prompt, prompt_hex=text.encode().hex(), histories=histories,
                             prior=historic.get((question, *cell["docs"]))))
    rows.sort(key=lambda c: sha256(b.encode([c["question"], *c["docs"]])).digest())
    order, lines = [], []
    for i, c in enumerate(rows):
        for tag, ids in c["histories"].items():
            line = " ".join(map(str, [102, len(ids), *c["prompt"], *ids]))
            lines.append(line)
            order.append(dict(i=i, tag=tag, controls=previous.get(line, [])))
    assert len(rows) == len({r["prompt_hex"] for r in rows}) == 360
    assert len(lines) == len(set(lines)) == 480
    assert sum(bool(c["prior"]) for c in rows) == 52
    assert sum(bool(v["controls"]) for v in order) == 44
    assert sum(len(v["controls"]) for v in order) == 52
    data = ("\n".join(lines) + "\n").encode()
    files = [HERE / "study.py", HERE / "PROTOCOL.md", *(Path(t.__file__) for t in (p, b, q, recount))]
    sources = {str(f.relative_to(HERE.parent)): p.sha(f) for f in files}
    return dict(parents=PARENTS, sources=sources, rows=rows, order=order, payload=sha256(data).hexdigest()), data


def check(root, lab=None):
    design_now, data = design(root, lab)
    stamp = p.read(root / "freeze.json")
    assert stamp == dict(utc=stamp["utc"], **design_now) and data == (root / "input.txt").read_bytes()
    return stamp


def turns(root, stamp):
    traces, sheet = [], {}
    for i, c in enumerate(stamp["rows"]):
        t = b.trace(root / f"{i}.json", c, i)
        assert t["prompt"] == c["prompt"] and t["prompt_hex"] == c["prompt_hex"]
        if c["prior"]:
            old = p.read(root.parent / c["prior"])[0]
            for field in ("passages", "prompt", "prompt_hex", "ids", "pieces", "stop", "draft_hex", "snapshot"):
                assert old[field] == t[field], (i, field)
        k, entry = b.sheet_entry(c, t["answer"])
        sheet[k] = entry
        traces.append(dict(t, key=k))
    assert len(sheet) == 360
    return traces, dict(sorted(sheet.items()))


def hashes(root, full=False):
    names = ["freeze.json", "input.txt", *(f"{i}.json" for i in range(360))]
    if full:
        names += ["turns.json", "logits.f32", "layers.f32", "projection.json", "shape.json"]
    return {name: p.sha(root / name) for name in names}


def collect(root, lab):
    stamp = check(root, lab)
    for i, c in enumerate(stamp["rows"]):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            raw = p.execute([lab / "bin/cog-distinction", lab / p.GEN, c["question"], *c["docs"], tmp, str(i % 2)])
            traces = list(map(json.loads, raw.splitlines()))
            for t in traces:
                t["snapshot"] = (Path(tmp) / f"{t['inspect']}.v3").read_bytes().hex()
            p.save(root / f"{i}.json", traces)
    _, sheet = turns(root, check(root, lab))
    p.save(root / "turns.json", hashes(root))
    p.save(root / "review.json", sheet)
    print("Natural responses sealed", p.sha(root / "turns.json"))


def pair(tag):
    return LANG if tag in ("exception", "faithful") else KEY


def measure(root, lab):
    stamp = check(root, lab)
    assert hashes(root) == p.read(root / "turns.json")
    layers, logits = root / "layers.f32", root / "logits.f32"
    raw = p.execute([lab / "bin/cog-layers", lab / p.GEN, logits, layers], (root / "input.txt").read_bytes())
    p.save(root / "shape.json", json.loads(raw))
    options = "".join("%d %d\n" % pair(v["tag"]) for v in stamp["order"]).encode()
    offset = p.read(root.parent / "bedrock/freeze.json")["directory"]["offset"]
    raw = p.execute([lab / "bin/projection", lab / p.GEN, str(offset), layers, logits, "480", "17"], options)
    p.save(root / "projection.json", list(map(json.loads, raw.splitlines())))
    rows, _ = turns(root, check(root, lab))
    positions(root, stamp, rows)
    assert hashes(root) == p.read(root / "turns.json")
    p.save(root / "observations.json", hashes(root, True))
    print("Observations sealed", p.sha(root / "observations.json"))


def positions(root, stamp, traces):
    assert p.read(root / "shape.json") == dict(vocab=65536, width=1024, layers=16, rows=480)
    projection = p.read(root / "projection.json")
    assert len(projection) == 480
    with (root / "logits.f32").open("rb") as f, (root / "layers.f32").open("rb") as g:
        for j, (v, record) in enumerate(zip(stamp["order"], projection)):
            raw, scores = p.f32row(f, 65536)
            states, _ = p.f32row(g, 17408)
            for folder, control in v["controls"]:
                for name, data in (("logits.f32", raw), ("layers.f32", states)):
                    with (root.parent / folder / name).open("rb") as earlier:
                        earlier.seek(control * len(data))
                        assert earlier.read(len(data)) == data, (name, j)
            i, tag = v["i"], v["tag"]
            c, t = stamp["rows"][i], traces[i]
            a, z = pair(tag)
            best = scores.index(max(scores))
            assert (record["a"], record["b"], record["best"]) == (scores[a], scores[z], best)
            assert record["separate_diff"] == 0
            prefix = c["histories"][tag]
            n = len(prefix)
            reached = t["ids"][:n] == prefix
            if reached:
                prob = 1 / fsum(exp(x - scores[best]) for x in scores)
                assert t["ids"][n] == best and isclose(prob, t["probabilities"][n], rel_tol=1e-10)
            t.setdefault("positions", {})[tag] = dict(index=j, reached=reached, winner=best, a=scores[a],
                                                      b=scores[z], margin=scores[a] - scores[z],
                                                      dense=record["dense_a"] - record["dense_b"],
                                                      dense_best=record["dense_best"])
        assert f.read() == g.read() == b""
    return p.audit_projection(projection)


def ordering(margins):
    evens = [x for day, x in margins.items() if day % 2 == 0]
    odds = [x for day, x in margins.items() if day % 2 == 1]
    assert len(evens) == len(odds) in (1, 14)
    diff = [even - odd for even in evens for odd in odds]
    return dict(sign=sum(x > 0 for x in evens) + sum(x < 0 for x in odds),
                zero=sum(x == 0 for x in margins.values()),
                greater=sum(x > 0 for x in diff), equal=sum(x == 0 for x in diff), less=sum(x < 0 for x in diff),
                even=[min(evens), max(evens)], odd=[min(odds), max(odds)])


def group(cells):
    table = {(c["day"], c["rule"]): c for c in cells}
    days = sorted({day for day, rule in table})
    assert len(days) * 4 == len(cells) == len(table)
    # Opposite assignments with the same language first require flipping both bits.
    pairs = [(table[d, x], table[d, y]) for d in days for x, y in (("00", "11"), ("01", "10"))]
    result = dict(n=len(cells), turns={}, positions={})
    for task in TASKS:
        records = [c[task] for c in cells]
        result["turns"][task] = dict(grades=dict(Counter(r["grade"] for r in records)),
            prior=sum(r["prior"] for r in records), median_ns=median(r["native_ns"] for r in records),
            selections=sum(len(r["ids"]) for r in records),
            by_rule={r: sum(table[d, r][task]["grade"] == "S" for d in days) for r in RULES},
            all_rules=sum(all(table[d, r][task]["grade"] == "S" for r in RULES) for d in days),
            both=sum(x[task]["grade"] == y[task]["grade"] == "S" for x, y in pairs))
    result["both_keys"] = sum(c["even_first"]["grade"] == c["odd_first"]["grade"] == "S" for c in cells)
    result["all_three"] = sum(all(c[t]["grade"] == "S" for t in TASKS) for c in cells)
    for tag in HISTORIES:
        language = pair(tag) == LANG
        values = {key: c["positions"][tag] for key, c in table.items()}
        good = {(d, r): v["winner"] == pair(tag)[(d % 2) ^ (int(r[0]) if language else 0)]
                for (d, r), v in values.items()}
        summary = dict(reached=sum(x["reached"] for x in values.values()),
                       winners=dict(Counter(str(v["winner"]) for v in values.values())),
                       by_rule={r: sum(good[d, r] for d in days) for r in RULES},
                       all_rules=sum(all(good[d, r] for r in RULES) for d in days),
                       both=sum(good[x["day"], x["rule"]] and good[y["day"], y["rule"]] for x, y in pairs))
        for field in ("margin", "dense"):
            series = {r: {d: values[d, r][field] * (-1 if language and r[0] == "1" else 1) for d in days}
                      for r in RULES}
            series["mean"] = {d: fsum(series[r][d] for r in RULES) / 4 for d in days}
            summary[field] = {name: ordering(data) for name, data in series.items()}
        result["positions"][tag] = summary
    result["exception_11"] = dict(winners=[table[d, "11"]["positions"]["exception"]["winner"] for d in days],
        wrong=[d for d in days if table[d, "11"]["positions"]["exception"]["winner"] != LANG[1 - d % 2]])
    return result


def replay(root, lock):
    stamp = check(root)
    assert hashes(root, True) == p.read(root / "observations.json") and hashes(root) == p.read(root / "turns.json")
    traces, blank = turns(root, stamp)
    marks = p.read(root / "review.json")
    assert list(marks) == list(blank)
    for k, entry in marks.items():
        assert entry["mark"] in ("S", "C", "M", "C!") and dict(entry, mark=None) == blank[k]
    digests = {n: p.sha(root / n) for n in ("freeze.json", "observations.json", "review.json")}
    if lock:
        p.save(root / "review.lock", dict(utc=p.now(), hashes=digests))
    assert p.read(root / "review.lock")["hashes"] == digests
    projection = positions(root, stamp, traces)
    cells, review = {}, []
    for i, (c, t) in enumerate(zip(stamp["rows"], traces)):
        mark = marks[t["key"]]["mark"]
        try:
            other = recount.literal_mark(c["docs"], c["question"], t["answer"])
        except AssertionError:
            other = None
        if other != mark:
            review.append(dict(i=i, mark=mark, reader=other))
        cell = cells.setdefault((c["day"], c["rule"]), dict(day=c["day"], rule=c["rule"], docs=c["docs"], positions={}))
        cell["positions"].update(t["positions"])
        cell[c["task"]] = dict(i=i, question=c["question"], key=t["key"], answer=t["answer"], grade=mark,
            ids=t["ids"], prior=bool(c["prior"]), native_ns=t["unscanned_ns"],
            v3=sha256(bytes.fromhex(t["snapshot"])).hexdigest())
    ordered = [cells[k] for k in sorted(cells)]
    assert len(ordered) == 120 and all(set(x["positions"]) == set(HISTORIES) for x in ordered)
    results = dict(projection=projection, review_differences=review,
                   median_ns={t: median(c[t]["native_ns"] for c in ordered) for t in TASKS},
                   discovery=group([x for x in ordered if x["day"] in DISCOVERY]),
                   remaining=group([x for x in ordered if x["day"] not in DISCOVERY]))
    raw = "".join(json.dumps(c, separators=(",", ":")) + "\n" for c in ordered).encode()
    if lock:
        p.save(root / "results.json", results)
        with (root / "june.jsonl").open("xb") as f:
            f.write(raw)
    assert results == p.read(root / "results.json") and raw == (root / "june.jsonl").read_bytes()
    print("PASS: 360 complete answers, 480 positions; ledger", p.sha(root / "june.jsonl"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "measure", "lock", "replay"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode in ("freeze", "collect", "measure") and not args.lab:
        parser.error("--lab is required for recording")
    if args.mode == "freeze":
        stamp, data = design(root, args.lab.resolve())
        root.mkdir(mode=0o700)
        with (root / "input.txt").open("xb") as f:
            f.write(data)
        p.save(root / "freeze.json", dict(utc=p.now(), **stamp))
        print("Frozen", p.sha(root / "freeze.json"))
    elif args.mode == "collect":
        collect(root, args.lab.resolve())
    elif args.mode == "measure":
        measure(root, args.lab.resolve())
    else:
        replay(root, args.mode == "lock")
