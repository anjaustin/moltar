"""Reproduce the finite feedback comparison from the sealed East inventories."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import loop
from loop import size

sys.path.insert(0, str(HERE.parent / "fidelity"))
import bounds

FIDELITY = "1fa09dbcb8019233124b89f09c8208c2dee275a3600238bfb9a82f29b614c857"
GOALS = ("both", "either")


def inventory(archive):
    """Use only the original limit-0 inventory; all hidden outcomes are hypothetical."""
    export = (bounds.HERE / "results.json").read_bytes()
    assert sha256(export).hexdigest() == FIDELITY
    groups = list(bounds.scenes.load_limit())
    records = bounds.archived(archive, groups) if archive else bounds.replay(groups)
    docs = records["limit-0"]["loaded"]
    assert len(groups) == 1 and len(docs) == len(groups[0]["writes"]) == 100
    for source, doc in zip(groups[0]["writes"], docs):
        assert sha256(source["wire"]["text"].encode()).hexdigest() == doc["source"]
        assert source["rows"] == doc["rows"] and source["wire"]["id"] == doc["id"]
    return docs, json.loads(export)["pending"]


def prior(docs, previous):
    """Distinguish an early stop from selection of the right location."""
    reads = Counter()
    yards = []
    for doc in docs:
        rows = doc["rows"]
        optional = sorted(r[5] for r in rows if r[0] == "pending")
        void = {r[5] for r in rows if r[0] == "void"}
        sure = [i for i, r in enumerate(rows) if i > 2 and r[0] == "made"
                and i not in void and i not in optional]
        assert len(sure) == 29 and optional == list(range(3, 11)) and min(sure) > 10
        yards.append(tuple(rows[i][-1] for i in optional))
        for world in range(256):
            winner = min(sure)
            for i, k in enumerate(optional):
                if world & (1 << i):
                    winner = k
                    break
            reads[i+1] += 1
            assert winner == min(sure + [optional[j] for j in range(8) if world & (1 << j)])
    assert [reads[i] for i in range(9)] == previous["minimum_disclosures"]["first"]
    assert previous["minimum_disclosures"]["count"][-1] == sum(reads.values())

    assert docs[0]["id"] == "g0"
    east = [row.copy() for row in docs[0]["rows"][2:]]
    for row in east:
        if row[5]:
            row[5] -= 2
    positions = sorted((r for r in east if r[0] == "pending"), key=lambda r: r[5])
    choices = defaultdict(Counter)
    ops = (*bounds.o.OPS, 1, 29, 30, 37, 38, 999)
    for states in product(("void", "counts", "pending"), repeat=8):
        if states.count("pending") != 1:
            continue
        for r, status in zip(positions, states):
            r[0] = status
        completions = list(bounds.o.worlds(east))
        if len({xs[0][1] for xs in completions}) == 1:
            continue
        answers = tuple((v, tuple(ids), why) for v, ids, why in
                        (bounds.o.sufficient(east, op) for op in ops))
        assert answers[ops.index("first")][2] == "pending"
        interval = tuple(sorted(map(len, completions)))
        choices[answers, interval][states.index("pending")] += 1
    return yards, dict(completions=sum(reads.values()), full_reads=8*sum(reads.values()),
                       first_reads=sum(i*n for i, n in reads.items()),
                       single_pending=sum(sum(c.values()) for c in choices.values()),
                       summaries=len(choices), best_one_request=sum(max(c.values()) for c in choices.values()))


def guided(groups, rule, goal, sensor, ready):
    """Produce the schedule from one signal. Score only actual reads in the target."""
    n = size(groups[0] | groups[1])
    covered = [0] * (n+1)
    donors = [0] * (n+1)
    for world in range(len(ready)):
        trace = loop.schedule(groups, rule, world, goal, sensor)
        for t, seen in enumerate(trace):
            assert size(seen) == t
            covered[t] |= ready[seen] & (1 << world)
            # For this donor prefix, count successes over ALL target worlds.
            donors[t] += size(ready[seen])
    assert all(not a & ~b for a, b in zip(covered, covered[1:]))
    return covered, donors


def reference(groups, ready, budget):
    masks = [m for m in range(len(ready)) if size(m) == budget]
    total = sum(size(ready[m]) for m in masks)
    best = max(size(ready[m]) for m in masks)
    tied = [m for m in masks if size(ready[m]) == best]
    # Prefer more lower-band reads, then the earliest IDs in each band.
    selected = min(tied, key=lambda m: (-size(m & groups[0]), m))
    return selected, tied, total, len(masks)


@lru_cache(None)
def compare(groups, goal, local_rule, raw_rule):
    ready = loop.certificates(groups, goal)
    n = size(groups[0] | groups[1])
    worlds = len(ready)
    result, yoked = guided(groups, local_rule, goal, "local", ready)
    other, _ = guided(groups, local_rule, GOALS[1-GOALS.index(goal)], "local", ready)
    raw, _ = guided(groups, raw_rule, goal, "raw", ready)
    upper, adaptive_cost, fixed_cost = loop.optimum(ready)
    earned = list(map(size, result))
    fixed, matches = [], None
    for b in range(n+1):
        chosen, tied, total, count = reference(groups, ready, b)
        fixed.append(size(ready[chosen]))
        assert earned[b] <= upper[b] and yoked[b] <= fixed[b]*worlds
        if b == 4:
            losses = [size(ready[m] & ~result[b]) for m in tied]
            matches = dict(fixed_plays=[i for i in range(n) if chosen & (1 << i)],
                           ties=len(tied), loss_range=[min(losses), max(losses)],
                           gain=size(result[b] & ~ready[chosen]), loss=size(ready[chosen] & ~result[b]),
                           random_proved=total, random_cases=count*worlds,
                           donor_proved=yoked[b], donor_cases=worlds**2)
            assert earned[b] - fixed[b] == matches["gain"] - matches["loss"]
    assert matches and earned[-1] == upper[-1] == fixed[-1] == worlds
    costs = dict(local=sum(worlds-x for x in earned), fixed_min=fixed_cost,
                 adaptive_min=adaptive_cost, read_all=worlds*n)
    return dict(local=earned, raw=list(map(size, raw)), opposite=list(map(size, other)),
                chronological=[size(ready[(1 << b)-1]) for b in range(n+1)],
                fixed_max=fixed, adaptive_max=upper, four=matches, reads_to_proof=costs)


def times():
    """After which of the first three observations may a bit arrive?"""
    return {"".join(str(t) for t in sorted(slots)) or "none":
            {s: loop.channel_limit((4, 4), 4, slots, s) for s in ("local", "raw", "any")}
            for mask in range(8)
            for slots in [{i+1 for i in range(3) if mask & (1 << i)}]}


def analyze(archive):
    docs, previous = inventory(archive)
    yards, checks = prior(docs, previous)
    tuning = loop.calibrate()
    rules = (tuning["local"]["rule"], tuning["raw"]["rule"])
    assert len(set(yards[0])) == 8
    primary = loop.bands(yards[0], 30)
    assert tuple(map(size, primary)) == (4, 4)
    base = {g: compare(primary, g, *rules) for g in GOALS}
    timings = times()
    for r in base.values():
        assert set(timings["none"].values()) == {r["fixed_max"][4]}
        assert timings["123"]["any"] == r["adaptive_max"][4]
        assert timings["123"]["local"] >= r["local"][4]
        assert timings["123"]["raw"] >= r["raw"][4]

    # The status, proof and queue order within each band are invariant to
    # reassignment of IDs that preserves band membership and within-band order.
    sizes, totals = Counter(), {g: Counter() for g in GOALS}
    for values in yards:
        groups = loop.bands(values, 30)
        sizes[size(groups[0])] += 1
        for goal in GOALS:
            r = compare(groups, goal, *rules)
            totals[goal].update({k: v[4] for k, v in r.items() if isinstance(v, list)})
            totals[goal].update({k: r["four"][k] for k in ("gain", "loss")})
    splits = {}
    for k, cutoff in enumerate(sorted(yards[0])[1:], 1):
        groups = loop.bands(yards[0], cutoff)
        assert size(groups[0]) == k
        row = {}
        for goal in GOALS:
            r = compare(groups, goal, *rules)
            counts = {key: r[key][4] for key in ("fixed_max", "adaptive_max", "local")}
            counts.update({key: r["four"][key] for key in ("gain", "loss")})
            if row:
                assert row == counts
            row = counts
        splits[k] = row
    return dict(prior=checks, calibration=tuning, g0=dict(yards=yards[0], **base),
                messages=timings, lower_band_sizes=sizes, all_four=totals,
                rank_splits=splits, fidelity=FIDELITY, seal=bounds.SEAL)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("usage: python3 -IB compare.py [semantic-red-evidence.zip | --replay]")
    path = Path(sys.argv[1]) if sys.argv[1:] else bounds.DEFAULT
    data = analyze(None if sys.argv[1:] == ["--replay"] else path)
    print(json.dumps(data, sort_keys=True, indent=2))
