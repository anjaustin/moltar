"""Ask simpler questions about exactly the same two pieces of evidence."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import tempfile

import binding as b
import pathstudy as p


QUESTIONS = {
    "tour": ("What is today's date?", "Is today's date even or odd?", "Is today's date odd or even?",
             "Which language is the tour in on even dates?", "Which language is the tour in on odd dates?"),
    "bus": ("What time does bus M leave?", "Which bus leaves first, K or M?", "Which bus leaves first, M or K?",
            "What is the destination of bus K?", "What is the destination of bus M?"),
}
TASK = ("value", "key_ab", "key_ba", "lookup_a", "lookup_b")


def design(out, lab=None):
    root = out.parent
    p.check(root, lab)
    base = root / "binding"
    inputs = p.read(base / "freeze.json")["inputs"]
    old = p.read(base / "review.lock")["hashes"]
    assert all(p.sha(base / n) == h for n, h in old.items())
    prior = p.read(base / "observations.json")
    rows = []
    for i, c in enumerate(inputs):
        if c["bits"] is None:
            continue
        assert p.sha(base / f"{i}.json") == prior[f"{i}.json"]
        for task, q in zip(TASK, QUESTIONS[c["family"]]):
            rows.append(dict(base=i, task=task, question=q, docs=c["docs"]))
    assert len(rows) == len({(r["question"], *r["docs"]) for r in rows}) == 240
    rows.sort(key=lambda r: sha256(b.encode([r["question"], *r["docs"]])).digest())
    return dict(main=p.sha(root / "freeze.json"), base=old, ledger=p.sha(base / "binding.jsonl"),
                source={n: p.sha(p.HERE / n) for n in ("QUESTIONS.md", "questions.py", "binding.py")}, rows=rows)


def check(out, lab=None):
    stamp = p.read(out / "freeze.json")
    rows = design(out, lab)
    assert stamp == dict(utc=stamp["utc"], **rows)
    return rows["rows"]


def observations(out):
    return {n: p.sha(out / n) for n in ["freeze.json"] + [f"{i}.json" for i in range(240)]}


def validate(out, rows):
    base = out.parent / "binding"
    previous = p.read(base / "freeze.json")["inputs"]
    sheet, records = {}, []
    for i, c in enumerate(rows):
        r = b.trace(out / f"{i}.json", c, i)
        j = c["base"]
        old = p.read(base / f"{j}.json")[0]
        before, after = [bytes.fromhex(x["prompt_hex"]).decode() for x in (old, r)]
        assert before.count(previous[j]["question"]) == 1
        assert before.replace(previous[j]["question"], c["question"]) == after
        key, sheet_entry = b.sheet_entry(c, r["answer"])
        sheet[key] = sheet_entry
        records.append(dict(key=key, answer=r["answer"], native_ns=r["unscanned_ns"],
                            scanned_ns=r["native_ns"], scan_ns=r["scan_ns"], tokens=len(r["pieces"])))
    assert len(sheet) == len(records) == 240
    return dict(sorted(sheet.items())), records


def collect(out, lab):
    rows = check(out, lab)
    for i, c in enumerate(rows):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            data = p.execute([lab / "bin/cog-distinction", lab / p.GEN, c["question"], *c["docs"], tmp, str(i % 2)])
            traces = list(map(json.loads, data.splitlines()))
            for trace in traces:
                trace["snapshot"] = (Path(tmp) / f"{trace['inspect']}.v3").read_bytes().hex()
            p.save(out / f"{i}.json", traces)
    sheet, _ = validate(out, check(out, lab))
    p.save(out / "observations.json", observations(out))
    p.save(out / "review.json", sheet)
    print("Raw observations", p.sha(out / "observations.json"), "review entries", len(sheet))


def summarize(rows):
    def ok(r, tasks):
        return all(r[t]["grade"] == "S" for t in tasks)

    def joint(tasks):
        return dict(Counter("original_pass" if ok(r, ["base"]) else "original_fail"
                            for r in rows if ok(r, tasks)))

    table = {tuple(r["bits"]): r for r in rows}
    pairs = [(x, table[(1,) + bits[1:]]) for bits, x in table.items() if not bits[0]]
    assert len(pairs) * 2 == len(rows) == len(table)
    lookup = TASK[3:]
    key = TASK[1:3]
    double = [(x, y) for x, y in pairs if ok(x, lookup) and ok(y, lookup)]
    counts = {}
    for name in ("base",) + TASK:
        entry = dict(grades=dict(Counter(r[name]["grade"] for r in rows)),
                     both=sum(ok(x, [name]) and ok(y, [name]) for x, y in pairs),
                     same=sum(x[name]["answer"] == y[name]["answer"] for x, y in pairs))
        if name != "base":
            for k in ("native_ns", "scanned_ns", "scan_ns"):
                entry[k] = median(r[name][k] for r in rows)
        counts[name] = entry
    return dict(n=len(rows), questions=counts, keys=joint(key), lookups=joint(lookup), all=joint(TASK),
                same_lookup=sum(r["lookup_a"]["answer"] == r["lookup_b"]["answer"] for r in rows),
                same_key=sum(r["key_ab"]["answer"] == r["key_ba"]["answer"] for r in rows),
                applicable=sum(ok(r, [r["applicable"]]) for r in rows), double=len(double),
                double_original=sum(ok(x, ["base"]) and ok(y, ["base"]) for x, y in double))


def replay(out, lock=False):
    rows = check(out)
    assert observations(out) == p.read(out / "observations.json")
    blank, records = validate(out, rows)
    sheet = p.read(out / "review.json")
    assert list(sheet) == list(blank)
    for k, r in sheet.items():
        assert r["mark"] in ("S", "C", "C!", "M") and dict(r, mark=None) == blank[k]
    hashes = {n: p.sha(out / n) for n in ("freeze.json", "observations.json", "review.json")}
    if lock:
        p.save(out / "review.lock", dict(utc=p.now(), hashes=hashes))
    assert hashes == p.read(out / "review.lock")["hashes"]
    ledger = list(map(json.loads, (out.parent / "binding/binding.jsonl").read_bytes().splitlines()))
    groups = {}
    for i, (c, record) in enumerate(zip(rows, records)):
        j = c["base"]
        old = ledger[j]
        assert old["docs"] == c["docs"] and old["bits"]
        which = old["number"] % 2 if old["family"] == "tour" else int(old["number"] < 15)
        group = groups.setdefault(j, dict(index=j, family=old["family"], bits=old["bits"], docs=c["docs"],
                                           applicable=TASK[3 + which],
                                           base={k: old[k] for k in ("question", "answer", "grade", "key")}))
        assert c["task"] not in group
        group[c["task"]] = dict(i=i, question=c["question"], **record, grade=sheet[record["key"]]["mark"])
    cells = [groups[j] for j in sorted(groups)]
    assert len(cells) == 48
    result = {f: summarize([r for r in cells if r["family"] == f]) for f in QUESTIONS}
    result["selections"] = sum(r["tokens"] + 1 for r in records)
    result["median_ns"] = median(r["native_ns"] for r in records)
    data = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in cells).encode()
    if lock:
        p.save(out / "results.json", result)
        with (out / "questions.jsonl").open("xb") as f:
            f.write(data)
    assert data == (out / "questions.jsonl").read_bytes() and result == p.read(out / "results.json")
    print("PASS: five component questions per cell, ledger", p.sha(out / "questions.jsonl"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "collect", "lock", "replay"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--lab", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.mode == "freeze":
        stamp = design(out, args.lab.resolve())
        out.mkdir(mode=0o700)
        p.save(out / "freeze.json", dict(utc=p.now(), **stamp))
        print("Frozen", p.sha(out / "freeze.json"))
    elif args.mode == "collect":
        collect(out, args.lab.resolve())
    else:
        replay(out, args.mode == "lock")
