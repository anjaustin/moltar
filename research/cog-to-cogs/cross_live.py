"""Check the frozen P0.5 server on the original joint question of every new set."""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile

import cross
import live
from fact_study import now, save
from study import ENC, check_models, sha


def schedule():
    for i in range(len(cross.cases())):
        for j in range(4):
            pos = j ^ (i % 4)
            yield dict(i=i, arm="greedy", stream=bool(pos & 2), policy=("full", "checked")[pos & 1])


def inputs(root):
    meta = cross.check(root)
    trials, sheets = cross.batches(root)
    marks = cross.reviews(root, sheets)
    assert marks
    rows = list(cross.ledger(trials, marks))
    assert rows == [json.loads(s) for s in (root / "cross.jsonl").read_text().splitlines()]
    return meta, trials, rows


def block(args):
    root = args.study.resolve()
    meta, trials, rows = inputs(root)
    setup = dict(freeze=sha(root / "freeze.json"), ledger=sha(root / "cross.jsonl"), order=list(schedule()))
    if args.bin:
        assert meta["models"] == check_models(args.data)
        assert all(sha(args.bin / k) == v for k, v in meta["tools"].items())
        assert sha(args.bin / ENC) == meta["models"][ENC]
        args.out.mkdir(parents=True, mode=0o700)
        save(args.out / "setup.json", dict(utc=now(), **setup))
    recorded = json.loads((args.out / "setup.json").read_text())
    assert all(recorded[k] == v for k, v in setup.items())
    http = []
    for j, key in enumerate(schedule()):
        path = args.out / f"{j}.json"
        i = key["i"]
        r = rows[i]
        case = dict(question=r["questions"][0], docs=r["docs"], greedy=r["joint"])
        if args.bin:
            with tempfile.TemporaryDirectory(dir=args.out.resolve()) as tmp:
                item = live.request(args, root / str(i) / "index", case["question"], "greedy",
                                    key["stream"], key["policy"], Path(tmp))
            save(path, dict(**key, **item))
        item = json.loads(path.read_text())
        assert all(item[k] == v for k, v in key.items())
        live.validate(item, case, trials[i, 0]["observed"])
        http.append(item)
    if args.bin:
        assert meta["models"] == check_models(args.data)
        assert all(sha(args.bin / k) == v for k, v in meta["tools"].items())
    return http


def summarize(http):
    table = {}
    for stream in (False, True):
        group = [dict(r, outside_ns=r["complete_ns"] - r["native_ns"],
                      with_start_ns=r["complete_ns"] + r["verifier"].get("ready_ns", 0))
                 for r in http if r["stream"] == stream]
        a, b = [{r["i"]: r for r in group if r["policy"] == p} for p in ("full", "checked")]
        assert len(a) == len(b) == 40 and a.keys() == b.keys()
        stats = dict(shortened=sum(a[i]["snapshot"] != b[i]["snapshot"] for i in a),
                     accepted=sum(v["accepted"] for v in b.values()))
        for k in ("first_text_ns", "complete_ns", "outside_ns", "decision_ns", "writes_ns", "with_start_ns"):
            stats[k] = dict(full=median(u[k] for u in a.values()), checked=median(v[k] for v in b.values()),
                            paired=median(b[i][k]-a[i][k] for i in a))
        table["stream" if stream else "json"] = stats
    return table


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    if bool(args.bin) != bool(args.data):
        parser.error("Supply --bin and --data together for collection, or neither for replay")
    print(json.dumps(summarize(block(args)), indent=2))
