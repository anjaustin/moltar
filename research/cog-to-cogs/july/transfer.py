"""Prospective transfer of a relative preference measured in June."""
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

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "bedrock")]
import binding as b
import pairing
import pathstudy as p

ARMS = ("month", "names", "digit", "word")
RULES = ("00", "01", "10", "11")
WORDS = "first second third fourth fifth sixth seventh eighth ninth".split()
KEY = {1919: "even", 17137: "odd"}
PREFIX = [16745, 1090, 5562, 856]
QUESTION = "Is today's date even or odd?"
JUNE = "10d2f39e3f0743e6bc1bf478c42bd4928a283ea10f89b557c7bed215fe2a14f0"


def date_text(arm, day):
    if arm == "word":
        return f"Today is the {WORDS[day - 1]} of July."
    return f"Today is {day} July." if arm == "digit" else f"Today is {day:02d} July."


def advance(text):
    """An explicit, bounded transformation of the nine literal forms per format."""
    for arm in ("names", "digit", "word"):
        forms = [date_text(arm, d) for d in range(1, 10)]
        if text in forms[:-1]:
            return forms[forms.index(text) + 1]
    raise ValueError(text)


def lookup(rule):
    entries = re.fullmatch(r"The tour is given in (\w+) on (even|odd) dates and (\w+) on (even|odd) dates\.", rule)
    assert entries and entries[1] != entries[3] and entries[2] != entries[4]
    return {entries[2]: entries[1], entries[4]: entries[3]}


def reference(docs):
    """Evaluator only: read the day and compute the answer directly."""
    text = docs[1].split()[2:]
    d = WORDS.index(text[1]) + 1 if text[0] == "the" else int(text[0])
    parity = "odd" if d % 2 else "even"
    return parity, lookup(docs[0])[parity]


def design(root, lab=None):
    bedrock = root.parent / "bedrock"
    june = root.parent / "june"
    p.check(bedrock, lab)
    history = {}
    for folder, expected in ((bedrock / "binding", "a63ab7faf9c20620e4a9bb9ae16786ad2f61d8cd78761e6043958f825876aaa1"),
                             (bedrock / "questions", "bd0fdd71ec90871aa7f8bf151c72336630a3d9db1292fd16c28f99f1caf3d432"),
                             (june, JUNE)):
        manifest = folder / "observations.json"
        assert p.sha(manifest) == expected
        for name, h in p.read(manifest).items():
            if re.fullmatch(r"\d+\.json", name):
                assert p.sha(folder / name) == h
                t = p.read(folder / name)[0]
                history[t["prompt_hex"]] = t["prompt"]
    assert len(history) == 681
    anchor = p.read(june / "freeze.json")["rows"][0]
    old_text = bytes.fromhex(anchor["prompt_hex"]).decode()
    old_part = "\n".join(anchor["docs"]) + "\n\nQuestion: " + anchor["question"]
    assert old_text.count(old_part) == 1
    rows = []
    for arm, rule, day in product(ARMS, RULES, range(1, 10)):
        c = b.item("tour", day, *map(int, rule))
        clause = c["docs"][0]
        if arm != "month":
            clause = clause.replace("Welsh", "French").replace("English", "German")
        docs = [clause, date_text(arm, day)]
        if day < 9:
            assert advance(docs[1]) == date_text(arm, day + 1)
        for task, text in (("language", c["question"]), ("key", QUESTION)):
            part = "\n".join(docs) + "\n\nQuestion: " + text
            prompt = old_text.replace(old_part, part).encode().hex()
            assert prompt not in history
            rows.append(dict(arm=arm, rule=rule, day=day, task=task, docs=docs, question=text, prompt_hex=prompt))
    assert len(rows) == len({c["prompt_hex"] for c in rows}) == 288
    rows.sort(key=lambda c: sha256(b.encode([c["question"], *c["docs"]])).digest())
    files = (HERE / "PROTOCOL.md", HERE / "transfer.py", HERE / "pairing.py", Path(p.__file__), Path(b.__file__))
    return dict(rows=rows, june=JUNE, runtime=p.sha(bedrock / "freeze.json"),
                sources={str(f.relative_to(HERE.parent)): p.sha(f) for f in files})


def check(root, lab=None):
    meta = p.read(root / "freeze.json")
    assert meta == dict(utc=meta["utc"], **design(root, lab))
    return meta["rows"]


def raw(root, cases):
    sheet, records, lines = {}, [], []
    for i, c in enumerate(cases):
        t = b.trace(root / f"{i}.json", c, i)
        assert t["prompt_hex"] == c["prompt_hex"]
        key, obj = b.sheet_entry(c, t["answer"])
        sheet[key] = obj
        records.append(dict(t, key=key))
        if c["task"] == "key":
            lines.append(" ".join(map(str, [len(t["prompt"]), len(PREFIX), *t["prompt"], *PREFIX])))
    assert len(set(lines)) == len(lines) == 144
    assert len({tuple(t["prompt"]) for t in records}) == len(sheet) == 288
    return records, dict(sorted(sheet.items())), ("\n".join(lines) + "\n").encode()


def hashes(root, full=False):
    names = ["freeze.json", "input.txt", *(f"{i}.json" for i in range(288))]
    if full:
        names += ["turns.json", "logits.f32", "layers.f32", "projection.json", "shape.json"]
    return {name: p.sha(root / name) for name in names}


def collect(root, lab):
    cases = check(root, lab)
    for i, c in enumerate(cases):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            output = p.execute([lab / "bin/cog-distinction", lab / p.GEN, c["question"], *c["docs"], tmp, str(i % 2)])
            traces = list(map(json.loads, output.splitlines()))
            for t in traces:
                t["snapshot"] = (Path(tmp) / f"{t['inspect']}.v3").read_bytes().hex()
            p.save(root / f"{i}.json", traces)
    _, sheet, payload = raw(root, check(root, lab))
    with (root / "input.txt").open("xb") as f:
        f.write(payload)
    p.save(root / "turns.json", hashes(root))
    p.save(root / "review.json", sheet)
    print("Natural turns", p.sha(root / "turns.json"))


def measure(root, lab):
    cases = check(root, lab)
    assert p.read(root / "turns.json") == hashes(root)
    records, _, payload = raw(root, cases)
    assert payload == (root / "input.txt").read_bytes()
    logits, layers = root / "logits.f32", root / "layers.f32"
    shape = p.execute([lab / "bin/cog-layers", lab / p.GEN, logits, layers], payload)
    p.save(root / "shape.json", json.loads(shape))
    offset = p.read(root.parent / "bedrock/freeze.json")["directory"]["offset"]
    scalar = p.execute([lab / "bin/projection", lab / p.GEN, str(offset), layers, logits, "144", "17"],
                       b"1919 17137\n" * 144)
    p.save(root / "projection.json", list(map(json.loads, scalar.splitlines())))
    positions(root, check(root, lab), records)
    assert p.read(root / "turns.json") == hashes(root)
    p.save(root / "observations.json", hashes(root, True))
    print("Measurements", p.sha(root / "observations.json"))


def positions(root, cases, records):
    assert p.read(root / "shape.json") == dict(rows=144, width=1024, layers=16, vocab=65536)
    scalar = p.read(root / "projection.json")
    selected = [t for c, t in zip(cases, records) if c["task"] == "key"]
    assert len(scalar) == len(selected) == 144
    with (root / "logits.f32").open("rb") as f, (root / "layers.f32").open("rb") as g:
        for j, (t, row) in enumerate(zip(selected, scalar)):
            _, scores = p.f32row(f, 65536)
            p.f32row(g, 17408)
            best = scores.index(max(scores))
            assert (best, scores[1919], scores[17137]) == (row["best"], row["a"], row["b"])
            assert not row["separate_diff"]
            k = len(PREFIX)
            reached = t["ids"][:k] == PREFIX
            if reached:
                prob = 1 / fsum(exp(x - scores[best]) for x in scores)
                assert t["ids"][k] == best and isclose(prob, t["probabilities"][k], rel_tol=1e-10)
            usable = reached and best in KEY
            t["position"] = dict(index=j, reached=reached, winner=best, even=row["a"], odd=row["b"],
                                 margin=row["a"] - row["b"] if usable else None, selected=KEY[best] if usable else None)
        assert f.read() == g.read() == b""
    return p.audit_projection(scalar)


def pair_results(group):
    by_source = {tuple(x["docs"]): x for x in group}
    assert len(group) == len(by_source) == 36
    for c in group:
        if c["day"] == 9:
            continue
        original = c["docs"]
        alternate = by_source[original[0], advance(original[1])]
        left, right = c["position"]["margin"], alternate["position"]["margin"]
        decision = pairing.compare(left, right)
        assert pairing.compare(right, left) == (decision[::-1] if decision else None)
        inferred = decision[0] if decision else None
        assignment = lookup(original[0])
        # Predictions above this line cannot use evaluator answers.
        parity, expected = reference(original)
        assert reference(alternate["docs"])[0] != parity
        name = assignment.get(inferred)
        assert (name == expected) == (inferred == parity)
        c["pair"] = dict(next=alternate["key"]["i"], outcome="withheld" if not decision else
                         "correct" if inferred == parity else "reversed", inferred=inferred, name=name,
                         single=assignment.get(c["position"]["selected"]), reference=expected,
                         both=c["key"]["grade"] == alternate["key"]["grade"] == "S",
                         same=c["key"]["answer"] == alternate["key"]["answer"],
                         total_ns=c["key"]["native_ns"] + alternate["key"]["native_ns"])


def counts(group):
    starts = [x for x in group if x["day"] != 9]
    assert len(starts) == 32
    def grades(rows):
        return {k: dict(Counter(t[k]["grade"] for t in rows)) for k in ("language", "key")}
    def ok(x):
        return x["pair"]["outcome"] == "correct"
    table = {rule: Counter() for rule in RULES}
    for x, y in product(group, repeat=2):
        if x["rule"] == y["rule"] and x["day"] % 2 == 0 and y["day"] % 2 == 1:
            z = pairing.compare(x["position"]["margin"], y["position"]["margin"])
            table[x["rule"]]["withheld" if z is None else "correct" if z[0] == "even" else "reversed"] += 1
    assert all(sum(counter.values()) == 20 for counter in table.values())
    return dict(complete=grades(group), original=grades(starts),
                outcomes=dict(Counter(t["pair"]["outcome"] for t in starts)),
                all_rules=[d for d in range(1, 9) if all(ok(t) for t in starts if t["day"] == d)],
                by_rule={rule: sum(ok(t) for t in starts if t["rule"] == rule) for rule in RULES},
                all_opposite={rule: dict(counter) for rule, counter in table.items()},
                reached=sum(t["position"]["reached"] for t in group),
                available=sum(t["position"]["margin"] is not None for t in group),
                same=sum(t["pair"]["same"] for t in starts), both=sum(t["pair"]["both"] for t in starts),
                single=sum(t["pair"]["single"] == t["pair"]["reference"] for t in starts),
                single_missing=sum(t["pair"]["single"] is None for t in starts),
                joint=dict(Counter(x["language"]["grade"] + "/" + x["pair"]["outcome"] for x in starts)),
                ns=timings(starts))


def timings(starts):
    return dict(language=median(t["language"]["native_ns"] for t in starts),
                key=median(t["key"]["native_ns"] for t in starts),
                two=median(t["pair"]["total_ns"] for t in starts),
                delta=median(t["pair"]["total_ns"] - t["language"]["native_ns"] for t in starts))


def replay(root, lock):
    cases = check(root)
    assert p.read(root / "observations.json") == hashes(root, True) and p.read(root / "turns.json") == hashes(root)
    records, blank, lines = raw(root, cases)
    marks = p.read(root / "review.json")
    assert lines == (root / "input.txt").read_bytes() and list(marks) == list(blank)
    for k, v in marks.items():
        assert dict(v, mark=None) == blank[k] and v["mark"] in ("S", "C", "M", "C!")
    seal = {k: p.sha(root / k) for k in ("freeze.json", "observations.json", "review.json")}
    if lock:
        p.save(root / "review.lock", dict(utc=p.now(), hashes=seal))
    assert p.read(root / "review.lock")["hashes"] == seal
    audit = positions(root, cases, records)
    cells = {}
    for i, (c, t) in enumerate(zip(cases, records)):
        item = {k: c[k] for k in ("arm", "rule", "day", "docs")}
        cell = cells.setdefault((c["arm"], c["rule"], c["day"]), item)
        assert c["docs"] == cell["docs"] and c["task"] not in cell
        cell[c["task"]] = dict(i=i, question=c["question"], answer=t["answer"], ids=t["ids"],
                               v3=sha256(bytes.fromhex(t["snapshot"])).hexdigest(), digest=t["key"],
                               grade=marks[t["key"]]["mark"], native_ns=t["unscanned_ns"])
        if "position" in t:
            cell["position"] = t["position"]
    grouped = {}
    output = []
    for arm in ARMS:
        part = [cells[arm, rule, d] for rule, d in product(RULES, range(1, 10))]
        pair_results(part)
        grouped[arm] = counts(part)
        output.extend(part)
    originals = [c for c in output if "pair" in c]
    assert len(originals) == 128
    result = dict(arms=grouped, projection=audit, selections=sum(len(t["ids"]) for t in records),
                  ns=timings(originals), passes=all(t["pair"]["outcome"] == "correct" for t in originals))
    ledger = "".join(json.dumps(t, separators=(",", ":")) + "\n" for t in output).encode()
    if lock:
        p.save(root / "results.json", result)
        with (root / "july.jsonl").open("xb") as f:
            f.write(ledger)
    assert p.read(root / "results.json") == result and (root / "july.jsonl").read_bytes() == ledger
    print("PASS: 288 turns, 144 positions, 128 directed pairs; ledger", p.sha(root / "july.jsonl"))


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
        assert p.sha(root.parent / "june-evidence.zip") == "c1785ef3d33e92c0f9feaaf467295e74ac3523c450eff398f81b47180631f0a8"
        spec = design(root, args.lab.resolve())
        root.mkdir(mode=0o700)
        p.save(root / "freeze.json", dict(utc=p.now(), **spec))
        print("Frozen", p.sha(root / "freeze.json"))
    elif args.mode == "collect":
        collect(root, args.lab.resolve())
    elif args.mode == "measure":
        measure(root, args.lab.resolve())
    else:
        replay(root, args.mode == "lock")
