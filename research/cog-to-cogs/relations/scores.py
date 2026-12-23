"""Directional and role-reversal tests at the intact first selection."""
from collections import Counter
from hashlib import sha256
from itertools import combinations, product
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
import recount


def sign(x):
    return int(x > 0) - int(x < 0)


def analyze(rows, panel, mode):
    table = {tuple(x["bits"]) + (x["task"],): x for x in rows if x["bits"][0] == panel}
    assert len(table) == 192
    counts, data = Counter(), []
    for setting in product(range(2), repeat=4):
        def item(i, j, question):
            return table[(panel, i, j, *setting, question)]

        def d(i, j, question):
            return item(i, j, question)[mode]

        def winner(i, j, question):
            return {552: 1, 554: -1}.get(item(i, j, question)[mode + "_best"], 0)

        signs, choice, cycles, exchange = [], [], [], []
        for task, factor in (("first", 1), ("last", -1)):
            for move, left, right in (("K", (0, 1), (2, 1)), ("M", (1, 2), (1, 0))):
                edge = task + "_" + move
                a, b = item(*left, task), item(*right, task)
                counts["identical_scores"] += a["hash"] == b["hash"]
                delta = factor * (a[mode] - b[mode])
                signs.append(sign(delta))
                counts[edge + "_" + {1: "right", -1: "wrong", 0: "tie"}[sign(delta)]] += 1
                choice.append(winner(*left, task) == factor and winner(*right, task) == -factor)
            cycles.append(math.fsum(z for i, j in ((0, 1), (1, 2), (2, 0))
                                     for z in (d(i, j, task), -d(j, i, task))))
            counts["nonzero_cycle"] += cycles[-1] != 0
            for i, j in combinations(range(3), 2):
                v = sign(factor * (d(i, j, task) - d(j, i, task)))
                exchange.append(v)
                counts["swaps_right"] += v == 1
                counts["swaps_tied"] += v == 0
        counts["all_four"] += signs == [1] * 4
        counts["all_choices"] += all(choice)
        counts["choice_pairs"] += sum(choice)
        counts["signed_pairs"] += signs.count(1)
        counts["ties"] += signs.count(0)
        counts["all_swaps"] += exchange == [1] * 6
        counts["both_swaps"] += sum(x == y == 1 for x, y in zip(exchange[:3], exchange[3:]))
        for i, j in combinations(range(3), 2):
            a = sign(d(i, j, "first") - d(i, j, "last"))
            b = sign(d(j, i, "last") - d(j, i, "first"))
            counts["query_both"] += a == b == 1
            counts["query_right"] += (a, b).count(1)
            counts["query_wrong"] += (a, b).count(-1)
            counts["query_tie"] += (a, b).count(0)
        data.append(dict(setting=list(setting), signs=signs, choice=choice, cycles=cycles, swaps=exchange))
    counts["outside"] = sum(x[mode + "_best"] not in (552, 554) for x in table.values())
    return dict(counts=dict(counts), detail=data)


def inputs(root):
    rows = turns.replay(root)
    records, by_key, payload = [], {}, []
    for x in rows:
        if x["kind"] != "ordinary" or x["task"] not in ("first", "last"):
            continue
        trace = p.read(root / f"raw/{x['i']}.json")[1 - x["i"] % 2]
        ids = trace["prompt"]
        assert len(ids) == 115 and trace["inspect"]
        payload.append("115 " + " ".join(map(str, ids)) + "\n")
        by_key[tuple(x["bits"]) + (x["task"],)] = ids
        records.append(dict(i=x["i"], bits=x["bits"], task=x["task"], token=trace["ids"][0],
                            probability=trace["probabilities"][0]))
    assert len(records) == len(by_key) == 384
    for a, seq in by_key.items():
        panel, i, j, *rest = a
        for b in ((panel, i, 3-i-j, *rest), (panel, 3-i-j, j, *rest)):
            assert sum(x != y for x, y in zip(seq, by_key[b])) == 1
    return "".join(payload).encode(), records


def stamp(root, lab):
    info = turns.build(lab)
    assert info == p.read(root / "freeze.json")["build"]
    return {k: p.sha(lab / "bin" / k) for k in ("first", "projection")}


def run(mode, root, lab):
    out = root / "scores"
    payload, records = inputs(root)
    files = [HERE / f for f in ("SCORES.md", "scores.py")]
    files += [HERE.parent / f for f in ("orientation/first.c", "orientation/Makefile",
                                        "bedrock/projection.c", "bedrock/Makefile", "bedrock/recount.py")]
    spec = dict(source=turns.sources(files), parent=p.sha(root / "review.lock"),
                inputs=turns.design.digest(records))
    if mode == "freeze":
        spec.update(tools=stamp(root, lab), utc=p.now())
        out.mkdir()
        (out / "input.txt").write_bytes(payload)
        p.save(out / "freeze.json", spec)
        print("Frozen", p.sha(out / "freeze.json"))
        return
    lock = p.read(out / "freeze.json")
    assert all(lock[k] == v for k, v in spec.items()) and (out / "input.txt").read_bytes() == payload
    scores, states = out / "logits.f32", out / "final.f32"
    if mode == "collect":
        assert stamp(root, lab) == lock["tools"]
        offset = p.read(root / "freeze.json")["build"]["gguf"]["offset"]
        start = perf_counter_ns()
        assert p.execute([lab / "bin/first", lab / p.GEN, scores, states], payload) == b"384\n"
        mid = perf_counter_ns()
        audit = p.execute([lab / "bin/projection", lab / p.GEN, str(offset), states, scores, "384", "1"],
                          b"552 554\n" * 384)
        (out / "scalar.jsonl").write_bytes(audit)
        p.save(out / "capture.json", dict(first_ns=mid-start, scalar_ns=perf_counter_ns()-mid,
                                          scores=p.sha(scores), vectors=p.sha(states),
                                          scalar=p.sha(out / "scalar.jsonl")))
    saved = p.read(out / "capture.json")
    assert p.sha(scores) == saved["scores"] and p.sha(states) == saved["vectors"]
    assert states.stat().st_size == 4096 * 384 and p.sha(out / "scalar.jsonl") == saved["scalar"]
    audit = list(map(json.loads, (out / "scalar.jsonl").read_bytes().splitlines()))
    assert len(audit) == len(records)
    with scores.open("rb") as f:
        for x, row in zip(records, audit):
            raw, logits = recount.vocab(f)
            recount.check_scalar(row, logits, (552, 554))
            assert row["best"] == x["token"]
            prob = 1 / math.fsum(math.exp(v - logits[x["token"]]) for v in logits)
            assert math.isclose(prob, x["probability"], rel_tol=1e-11)
            x.update(runtime=row["a"] - row["b"], dense=row["dense_a"] - row["dense_b"],
                     runtime_best=row["best"], dense_best=row["dense_best"], hash=sha256(raw).hexdigest())
        assert not f.read(1)
    result = {"scalar": recount.aggregate(audit)}
    for panel in (0, 1):
        data = {key: analyze(records, panel, key) for key in ("runtime", "dense")}
        data["changed_signs"] = sum(x != y for a, b in zip(data["runtime"]["detail"], data["dense"]["detail"])
                                    for x, y in zip(a["signs"], b["signs"]))
        result[str(panel)] = data
    data = b"".join((json.dumps(x, separators=(",", ":")) + "\n").encode() for x in records)
    if mode == "collect":
        p.save(out / "summary.json", result)
        with (out / "scores.jsonl").open("xb") as f:
            f.write(data)
    assert (out / "scores.jsonl").read_bytes() == data and p.read(out / "summary.json") == result
    print("PASS: 384 first positions, scalar terms, time and request reversals", p.sha(out / "scores.jsonl"))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("freeze", "collect", "replay"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--lab", type=Path)
    args = ap.parse_args()
    run(args.mode, args.root.resolve(), args.lab.resolve() if args.lab else None)
