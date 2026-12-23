"""Five-row interventions and their exact continuation tests."""
from collections import Counter
from itertools import product
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import turns
from turns import p

TASKS = ("time_K", "time_M", "first", "last", "dest_first", "dest_last")
PLAN = [(0, -1), (1, -1)] + [(0, i) for i in range(32)] + [(1, i) for i in (0, 1, 30, 31)]
SPAN = 2 * 5 * 1024 * 4


def pairs(root):
    rows = turns.replay(root)
    by_key = {(*x["bits"], x["task"]): x for x in rows if x["kind"] == "ordinary"}
    payload, cases = [], []
    for panel, listing, bus in product((0, 1), (0, 1), "KM"):
        for task in TASKS:
            docs, idx, prompts = [], [], []
            for value in (0, 2):
                k, m = (value, 1) if bus == "K" else (1, value)
                x = by_key[panel, k, m, 0, 0, listing, 0, task]
                idx.append(x["i"])
                docs.append(x["docs"])
                prompts.append(p.read(root / f"raw/{x['i']}.json")[0]["prompt"])
            a, b = prompts
            assert docs[0][0] == docs[1][0] and len(a) == len(b)
            offset, = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            payload.append(" ".join(map(str, [len(a), offset, *a, *b])) + "\n")
            cases.append(dict(panel=panel, listing=listing, bus=bus, task=task, idx=idx, offset=offset))
    assert len(cases) == 48 and len(set(payload)) == 48
    return cases, "".join(payload).encode(), rows


def measure(cube):
    assert len(cube) == 32
    lo, hi = cube[0], cube[31]
    # A subset must suffice in BOTH directions, even if larger subsets can undo it.
    moves = [m for m in range(32) if cube[m] == hi and cube[31-m] == lo]
    minimum = min(bin(m).count("1") for m in moves)
    changes, controls = [], []
    for j in range(5):
        change = [(cube[i], cube[i + (1 << j)]) for i in range(32) if not (i >> j) & 1]
        changes.append(sum(x != y for x, y in change))
        if lo != hi and all(pair == (lo, hi) for pair in change):
            controls.append(j)
    return dict(same=lo == hi, transfers=1 in moves, controls=controls, changes=changes,
                minimum=[m for m in moves if bin(m).count("1") == minimum],
                other=sum(x not in (lo, hi) for x in cube))


def checked(block):
    assert [(x["side"], x["mask"]) for x in block] == PLAN
    for x in block:
        assert x["ns"] > 0 and x["ids"][-1] == 7 and 7 not in x["ids"][:-1]
        assert all(0 <= i < 65536 for i in x["ids"])
        assert math.isfinite(x["K"]) and math.isfinite(x["M"])
        bytes.fromhex(x["text"]).decode()
    cube = block[2:34]
    for x in block[:2] + block[34:]:
        other = cube[x["side"] * 31 if x["mask"] < 0 else x["mask"]]
        assert all(x[k] == other[k] for k in ("ids", "text", "K", "M"))
    return cube


def summarize(records):
    result = {}
    for x in records:
        task = x["task"]
        if task.startswith("time"):
            task = "edited" if task[-1] == x["bus"] else "fixed"
        group = result.setdefault(str(x["panel"]), {}).setdefault(task, Counter())
        group["edges"] += 1
        group["same"] += x["same"]
        group["distinct"] += not x["same"]
        group["zero_correct"] += x["grades"].count("S") == 0
        group["one_correct"] += x["grades"].count("S") == 1
        group["two_correct"] += x["grades"].count("S") == 2
        eligible = not x["same"] and x["grades"] == ["S", "S"]
        group["eligible"] += eligible
        group["passed"] += eligible and x["transfers"]
        group["row_zero"] += 0 in x["controls"]
        group["new_sequences"] += x["other"]
        for j, n in enumerate(x["changes"]):
            group["edges_" + str(j)] += n
    return result


def analyze(root, cases, rows):
    out = root / "splice"
    spans = (out / "spans.f32").read_bytes()
    assert len(spans) == SPAN * len(cases)
    trace = list(map(json.loads, (out / "replies.jsonl").read_bytes().splitlines()))
    assert len(trace) == len(PLAN) * len(cases)
    controls = list(map(json.loads, (out / "san.jsonl").read_bytes().splitlines()))
    assert len(controls) == len(PLAN) * len(TASKS)
    assert (out / "san.f32").read_bytes() == spans[:SPAN * len(TASKS)]
    for x, y in zip(trace, controls):
        assert dict(x, ns=y["ns"]) == y
    records = []
    for j, case in enumerate(cases):
        block = trace[j*len(PLAN):(j+1)*len(PLAN)]
        cube = checked(block)
        span = spans[SPAN*j:SPAN*(j+1)]
        for i in range(5):
            assert span[i*4096:(i+1)*4096] != span[(i+5)*4096:(i+6)*4096]
        for i, entry in zip(case["idx"], block[:2]):
            original = p.read(root / f"raw/{i}.json")[0]
            assert entry["ids"] == original["ids"] and entry["text"] == original["draft_hex"]
        token = [x["ids"][0] for x in cube]
        sequences = [tuple(x["ids"]) for x in cube]
        # The compact record identifies all exact sequences and any new wording.
        texts = {}
        for x, ids in zip(cube, sequences):
            texts.setdefault(ids, bytes.fromhex(x["text"]).decode())
            assert texts[ids] == bytes.fromhex(x["text"]).decode()
        index = {ids: k for k, ids in enumerate(texts)}
        record = dict(**case, span=sha256(span).hexdigest(), grades=[rows[i]["grade"] for i in case["idx"]],
                      replies=list(texts.values()), sequence=[index[ids] for ids in sequences],
                      **measure(sequences))
        if case["task"] in ("first", "last"):
            record.update(winners=token, margins=[x["K"] - x["M"] for x in cube],
                          winner_changes=measure(token)["changes"])
        records.append(record)
    return records


def tools(root, lab):
    assert turns.build(lab) == p.read(root / "freeze.json")["build"]
    return {n: p.sha(lab / n / "splice") for n in ("bin", "san")}


def run(mode, root, lab):
    cases, payload, rows = pairs(root)
    out = root / "splice"
    files = [HERE / n for n in ("CAUSAL.md", "tools.mk", "splice.c", "splices.py")]
    spec = dict(source=turns.sources(files), parent=p.sha(root / "review.lock"), cases=cases,
                payload=sha256(payload).hexdigest())
    if mode == "freeze":
        spec.update(tools=tools(root, lab), utc=p.now())
        out.mkdir()
        (out / "input.txt").write_bytes(payload)
        p.save(out / "freeze.json", spec)
        print("Frozen", p.sha(out / "freeze.json"))
        return
    lock = p.read(out / "freeze.json")
    assert all(lock[k] == v for k, v in spec.items()) and (out / "input.txt").read_bytes() == payload
    if mode == "collect":
        assert tools(root, lab) == lock["tools"]
        durations = {}
        for tool, name, states, count in (("san", "san", "san", 6), ("bin", "replies", "spans", 48)):
            start = perf_counter_ns()
            data = p.execute([lab / tool / "splice", lab / p.GEN, out / (states + ".f32")],
                             b"".join(payload.splitlines(keepends=True)[:count]))
            durations[tool] = perf_counter_ns() - start
            with (out / (name + ".jsonl")).open("xb") as f:
                f.write(data)
        p.save(out / "capture.json", dict(ns=durations, hashes={n: p.sha(out / n) for n in
                                          ("san.jsonl", "san.f32", "replies.jsonl", "spans.f32")}))
    for n, value in p.read(out / "capture.json")["hashes"].items():
        assert p.sha(out / n) == value
    records = analyze(root, cases, rows)
    results = summarize(records)
    data = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in records)
    if mode == "collect":
        p.save(out / "summary.json", results)
        with (out / "cubes.jsonl").open("xb") as f:
            f.write(data)
    assert (out / "cubes.jsonl").read_bytes() == data and p.read(out / "summary.json") == results
    print("PASS: 48 five-position cubes, both starts for four controls each and sanitizer replay",
          p.sha(out / "cubes.jsonl"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("freeze", "collect", "replay"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--lab", type=Path)
    args = ap.parse_args()
    run(args.mode, args.root.resolve(), args.lab.resolve() if args.lab else None)
