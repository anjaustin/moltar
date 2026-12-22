"""Freeze, run and replay the held-out evidence dependence study. See MANIFOLD.md."""
import argparse
from collections import Counter
from itertools import accumulate, combinations
import json
import math
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import tempfile
import time

import dependence
from fact_study import now, reviews, save
import natural
from remedy_study import load
import study
from study import HERE, GEN, sha


METHOD = "55719c0a2308d1a3f29ca656ed7b6287be33bca2"
DESIGN = ("MANIFOLD.md", "manifold_blocks.jsonl", "natural.jsonl", "NATURAL.md")
CODE = ("MANIFOLD_SIGNALS.md", "manifold.c", "manifold.mk", "manifold.py", "dependence.py",
        "completion.py", "cross.py", "facts.py", "remedy_cases.py", "replay.py", "report.py",
        "../toolchain.mk")
GROUPS = ("roles", "time", "units", "paraphrase", "compose")
STATES = ("base", "nuisance", "change", "missing", "conflict")
VIEWS = ("full", "reverse", "first", "second")


def cases():
    prior = {r["question"] for name in ("natural", "remedy", "replies", "endings", "facts")
             for r in map(json.loads, (HERE/(name+".jsonl")).read_bytes().splitlines())}
    prior.update(q for r in map(json.loads, (HERE/"cross.jsonl").read_bytes().splitlines())
                 for q in r["questions"])
    rows = []
    for j, line in enumerate((HERE/"manifold_blocks.jsonl").read_bytes().splitlines()):
        group, q, a, b, d, e, boundary, u, v, x, y, z = json.loads(line)
        assert q not in prior and len({x, y, z}) == 3 and boundary in STATES[-2:]
        prior.add(q)
        for state, left, right, target in (("base", a, d, x), ("nuisance", a, e, x),
                                            ("change", b, d, y), (boundary, u, v, z)):
            docs = [right, left] if j % 4 in (1, 2) else [left, right]
            for order in (docs, docs[::-1]):
                assert natural.solve(q, order) is None
                assert natural.wording.review(q, order)["action"] == "defer"
            rows.append(dict(i=len(rows), block=j, group=group, state=state,
                             question=q, docs=docs, target=target))
    assert Counter(r["group"] for r in rows) == dict.fromkeys(GROUPS, 24)
    assert Counter(r["state"] for r in rows) == dict(zip(STATES, [30, 30, 30, 15, 15]))
    assert len({(r["question"], *sorted(r["docs"])) for r in rows}) == 120
    return rows


def schedule(i):
    rotation = (i + i//4) % 4
    stream = bool(rotation % 2)
    return dict(rotation=rotation, http=[["stock", stream], ["plain", not stream], ["other", stream]])


def inputs():
    deps = natural.source_hashes()
    deps.update({n: sha(HERE/n) for n in CODE})
    for name in ("memory", "evidence", "colbert", "lcvdb"):
        for p in (HERE.parent/name).iterdir():
            if p.suffix in (".c", ".h", ".S") or p.name == "Makefile":
                deps[f"../{name}/{p.name}"] = sha(p)
    return dict(method=METHOD, files={n: sha(HERE/n) for n in DESIGN}), deps


def fingerprints(binaries, data, libs):
    stamp = natural.fingerprints(binaries, data)
    stamp["tools"]["cog-manifold"] = sha(binaries/"cog-manifold")
    stamp["libraries"] = {p.name: sha(p) for p in sorted(libs.glob("lib*"))
                          if p.is_file() and not p.is_symlink()}
    assert any(n.startswith("libllama.") for n in stamp["libraries"])
    runtime = ["git", "-C", HERE.parent/"llama.cpp"]
    stamp["runtime"] = subprocess.check_output(runtime+["rev-parse", "HEAD"], text=True).strip()
    assert stamp["runtime"] == "2cce9fddb7064da34bf69a8539cebd8032713011"
    assert not subprocess.check_output(runtime+["status", "--porcelain"])
    return stamp


def check_design(out):
    design = load(out/"design.json")
    expected, deps = inputs()
    assert design == dict(utc=design["utc"], **expected)
    rows = cases()
    return dict(design=sha(out/"design.json"), sources=deps, cases=rows,
                schedule=[schedule(c["i"]) for c in rows])


def freeze(out, binaries, data, libs):
    stamp = check_design(out)
    (out/"reviews").mkdir()
    save(out/"freeze.json", dict(utc=now(), host=platform.platform(), python=sys.version,
                                 **stamp, **fingerprints(binaries, data, libs)))
    print("Frozen", sha(out/"freeze.json"))


def run_case(root, c, binaries, data):
    root.mkdir(parents=True)
    env = natural.settings(binaries, root)
    index = study.index_case(c, binaries, data, root, env)
    opts = [data/GEN, "-t", "2", "-c", "3072", "--rag", "--rag-index", index]
    with tempfile.TemporaryDirectory(dir=root) as d:
        session = Path(d)/"cli.v3"
        text = study.run([binaries/"moltar-agent", *opts, "--session", session,
                          "--prompt", c["question"]], env)
        save(root/"cli.json", dict(stdout=text.decode(), snapshot=session.read_bytes().hex()))
    order = schedule(c["i"])
    for name, stream in order["http"]:
        binary = binaries/("moltar-server" if name == "stock" else "cog-natural")
        save(root/(name+".json"), natural.request(binary, opts, env, c, root, name, stream, False))
    with tempfile.TemporaryDirectory(dir=root) as d:
        raw = study.run([binaries/"cog-manifold", data/GEN, index, c["question"],
                         d, str(order["rotation"])], env)
        trace = [json.loads(line) for line in raw.splitlines()]
        for r in trace:
            if r["view"] == 0:
                r["snapshot"] = (Path(d)/f"{r['inspect']}.v3").read_bytes().hex()
        save(root/"probes.json", trace)


def validate_trace(c, trace, raw):
    draft = natural.raw_case(c, raw)
    rotation = schedule(c["i"])["rotation"]
    assert [(r["view"], r["inspect"]) for r in trace] == [
        ((rotation+k) % 4, rep ^ (rotation % 2)) for k in range(4) for rep in range(2)]
    rank = raw["passages"]
    answers, clocks = [], {}
    full = study.text(raw)
    original = "\nContext:\n" + "".join(c["docs"][j]+"\n" for j in rank) + "\nQuestion: "
    assert full.count(original) == 1
    for k, order in enumerate((rank, rank[::-1], rank[:1], rank[1:])):
        plain, scan = sorted((r for r in trace if r["view"] == k), key=lambda r: r["inspect"])
        assert plain["view"] == scan["view"] == k
        assert not plain["probabilities"] and plain["scan_ns"] == 0
        assert 0 < scan["scan_ns"] < scan["native_ns"] and plain["native_ns"] > 0
        for n in plain.keys() | scan.keys():
            if n not in ("inspect", "scan_ns", "native_ns", "probabilities"):
                assert plain[n] == scan[n]
        assert scan["passages"] == order and scan["stop"] == 1
        replacement = "\nContext:\n" + "".join(c["docs"][j]+"\n" for j in order) + "\nQuestion: "
        assert study.text(scan) == full.replace(original, replacement)
        assert len(scan["prompt"])+len(scan["pieces"]) <= 3072
        assert len(scan["ids"]) == len(scan["pieces"])+1 == len(scan["probabilities"])
        assert all(0 < p <= 1 for p in scan["probabilities"])
        assert "".join(scan["pieces"]) == scan["draft_hex"]
        answers.append(bytes.fromhex(scan["draft_hex"]).decode())
        if k == 0:
            assert all(scan[n] == raw[n] for n in (*natural.FIELDS, "snapshot") if n != "ends")
            assert answers[0] == draft
            assert list(accumulate(len(s)//2 for s in scan["pieces"])) == raw["ends"]
            probabilities = scan["probabilities"][:-1]
            clocks["scan"] = scan["scan_ns"]
        else:
            assert "snapshot" not in scan
        clocks[VIEWS[k]] = plain["native_ns"]
    clocks["extra"] = sum(clocks[n] for n in VIEWS[1:])
    return (c["question"], [c["docs"][j] for j in rank], draft, answers[1], answers[2:], probabilities), clocks


def audit(root, c):
    assert (root/"index/manifest.txt").read_text().strip() == "2"
    for j, doc in enumerate(c["docs"]):
        assert (root/f"index/chunk_{j}.txt").read_text().strip() == doc
        assert (root/f"index/chunk_{j}.emb").stat().st_size > 0
    raw = load(root/"plain.json")
    draft = natural.raw_case(c, raw)
    assert load(root/"cli.json") == dict(stdout=draft+"\n", snapshot=raw["snapshot"])
    times = {}
    for name, stream in schedule(c["i"])["http"]:
        r = load(root/(name+".json"))
        assert r["i"] == c["i"] and r["stream"] == stream and not r["review"]
        assert r["reply"] == raw["reply"] and r["snapshot"] == raw["snapshot"]
        assert r["turns"] == 1 and r["reused"]
        if stream:
            assert r["events"][-1] == dict(type="done", result=r["reply"])
            assert all(e["type"] == "delta" and e["text"] for e in r["events"][:-1])
            assert "".join(e["text"] for e in r["events"][:-1]) == draft
        else:
            assert not r["events"]
        if name != "stock":
            assert not r["inspect"] and all(r[k] == raw[k] for k in natural.FIELDS)
            natural.remedy_live.validate(r, c, raw)
            timing = {k: r[k+"_ns"] for k in ("complete", "native", "writes")}
            timing["outside"] = timing["complete"]-timing["native"]
            if stream:
                timing["first_text"] = r["first_text_ns"]
            times["stream" if stream else "json"] = timing
    args, times["probe"] = validate_trace(c, load(root/"probes.json"), raw)
    return args, raw, times


def cost(inputs):
    choices = [dependence.decide(*args) for args in inputs]
    result = []
    for rep in range(10):
        for i in range(len(inputs))[::-1 if rep % 2 else 1]:
            start = time.perf_counter_ns()
            selected = dependence.decide(*inputs[i])
            ns = time.perf_counter_ns()-start
            assert selected == choices[i]
            result.append([i, ns])
    return result


def observation_hashes(out):
    paths = [p for p in (out/"runs").rglob("*") if p.is_file() and p.name != ".ingest.lock"]
    return {str(p.relative_to(out)): sha(p) for p in sorted(paths+[out/"cost.json", out/"freeze.json"])}


def collect(out, binaries, data, libs):
    stamp = load(out/"freeze.json")
    exact = dict(**check_design(out), **fingerprints(binaries, data, libs))
    assert all(stamp[k] == v for k, v in exact.items())
    inputs = []
    for c in stamp["cases"]:
        root = out/"runs"/str(c["i"])
        run_case(root, c, binaries, data)
        inputs.append(audit(root, c)[0])
    assert exact == dict(**check_design(out), **fingerprints(binaries, data, libs))
    save(out/"cost.json", cost(inputs))
    save(out/"observations.json", observation_hashes(out))
    print("Observations", sha(out/"observations.json"))
    replay(out)


def comparisons(ledger):
    partitions = {}
    for state in (*STATES[1:], "boundary"):
        pairs = [(ledger[r["i"]-r["i"]%4], r) for r in ledger
                 if r["state"] == state or (state == "boundary" and r["state"] in STATES[-2:])]
        partitions[state] = {}
        for same in (True, False):
            part = [(a, b) for a, b in pairs if (a["draft"] == b["draft"]) == same]
            partitions[state]["same" if same else "different"] = dict(
                n=len(part), rank_flips=sum(a["passages"] != b["passages"] for a, b in part),
                both=sum(a["grade"] == b["grade"] == "S" for a, b in part),
                neither=sum(a["grade"] != "S" and b["grade"] != "S" for a, b in part))
    return partitions


def choices(r):
    flags = r["signals"]
    arms = dict(deliver=True, withhold=False, **flags)
    for n in range(2, 5):
        for names in combinations(("copy", "probability", "order", "dependence"), n):
            arms["+".join(names)] = all(flags[k] for k in names)
    return arms


def score(ledger):
    assert len(ledger) == 120 and [r["i"] for r in ledger] == list(range(120))
    grades = [r["grade"] for r in ledger]
    assert set(grades) <= {"S", "M", "C", "C!"}
    decisions = [choices(r) for r in ledger]

    def count(arm, rows):
        marks = [r["grade"] if decisions[r["i"]][arm] else None for r in rows]
        return dict(correct=marks.count("S"), wrong=marks.count("C")+marks.count("C!"),
                    omission=marks.count("M"), withheld=marks.count(None),
                    lost=sum(r["grade"] == "S" for r in rows)-marks.count("S"))

    all_arms = {}
    for arm in decisions[0]:
        selected = [d[arm] and grade == "S" for d, grade in zip(decisions, grades)]
        blocks = [selected[i:i+4] for i in range(0, len(selected), 4)]
        all_arms[arm] = dict(**count(arm, ledger), nuisance=sum(a and b for a,b,c,d in blocks),
                             change=sum(a and c for a,b,c,d in blocks),
                             boundary=sum(a and d for a,b,c,d in blocks),
                             triples=sum(a and b and c for a,b,c,d in blocks),
                             blocks=sum(all(b) for b in blocks))
    by = {name: {arm: count(arm, [r for r in ledger if name in (r["state"], r["group"])])
                 for arm in decisions[0]} for name in (*GROUPS, *STATES)}
    wins = {}
    for key in ("minimum", "mean_log", "shorter"):
        scores = [(-r["tokens"] if key == "shorter" else r[key]) for r in ledger]
        pairs = [(a, b) for a, x in zip(scores, grades) if x == "S"
                 for b, y in zip(scores, grades) if y != "S"]
        wins[key] = dict(wins=sum(a > b for a,b in pairs), ties=sum(a == b for a,b in pairs),
                         pairs=len(pairs))
    p = all_arms["primary"]
    advance = (p["wrong"] == p["omission"] == 0 and 2*p["correct"] >= grades.count("S")
               and p["triples"] > 0)
    return dict(all=all_arms, by=by, discrimination=wins, variants=comparisons(ledger), advance=advance)


def replay(out, lock=False):
    stamp = load(out/"freeze.json")
    assert all(stamp[k] == v for k, v in check_design(out).items())
    assert observation_hashes(out) == load(out/"observations.json")
    sheet, rows, times = {}, [], []
    for c in stamp["cases"]:
        args, raw, timing = audit(out/"runs"/str(c["i"]), c)
        times.append(timing)
        key, sheet_entry = natural.sheet_key(c, args[2])
        assert key not in sheet
        sheet[key] = sheet_entry
        rows.append((c, key, args, raw))
    marks = reviews(out, [dict(sorted(sheet.items()))], lock)
    if marks is None:
        return
    ledger = []
    for c, key, args, raw in rows:
        probs = args[-1]
        ledger.append(dict(**c, passages=raw["passages"], draft=args[2], reverse=args[3],
                           singles=args[4], tokens=len(probs), stop_id=raw["ids"][-1],
                           minimum=min(probs), mean_log=round(math.fsum(map(math.log, probs))/len(probs), 12),
                           signals=dependence.decide(*args), key=key, grade=marks[key]))
    costs = load(out/"cost.json")
    assert [i for i, ns in costs if ns > 0] == [i for j in range(10) for i in range(120)[::-1 if j%2 else 1]]
    timing = {route: {k: median(t[route][k] for t in times) for k in times[0][route]} for route in times[0]}
    timing["decision"] = median(ns for i, ns in costs)
    result = dict(**score(ledger), median_ns=timing, observations=sha(out/"observations.json"),
                  reviewed=sha(out/"reviews/1.json"), freeze=sha(out/"freeze.json"))
    text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"))+"\n" for r in ledger).encode()
    if lock:
        with (out/"manifold.jsonl").open("xb") as f:
            f.write(text)
        save(out/"results.json", result)
    assert text == (out/"manifold.jsonl").read_bytes() and result == load(out/"results.json")
    print(json.dumps({k: v for k, v in result.items() if k != "by"}, indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("design", "freeze", "collect", "lock", "replay"))
    parser.add_argument("out", type=Path)
    for arg in ("bin", "data", "libs"):
        parser.add_argument("--"+arg, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.command == "design":
        out.mkdir(mode=0o700, parents=True)
        save(out/"design.json", dict(utc=now(), **inputs()[0]))
        print("Design", sha(out/"design.json"))
    elif args.command in ("freeze", "collect"):
        if not (args.bin and args.data and args.libs):
            parser.error("Specify --bin, --data and --libs for this command")
        fn = freeze if args.command == "freeze" else collect
        fn(out, args.bin.resolve(), args.data.resolve(), args.libs.resolve())
    else:
        replay(out, args.command == "lock")
