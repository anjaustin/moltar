"""Offline P0 replay. Keep the feedback split separate from both evaluation panels."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
import json
from math import fsum
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as d
from design import HERE, e

RECORDS = HERE/"records"
FILES = ("signals.jsonl", "audit.jsonl")
CONTRASTS = ("full", "focus", "no-state", "text-only", "shuffled")


def ledger(folder):
    return "".join(f"{d.sha(folder/name)}  {name}\n" for name in FILES)


def load(folder=RECORDS):
    freeze = d.locked()
    if ledger(folder) != (folder/"records.sha256").read_text():
        raise ValueError("observations changed")
    rows, controls = d.panels()
    data = []
    for audit, name in enumerate(FILES):
        with (folder/name).open() as f:
            header = json.loads(next(f))
            measured = [json.loads(line) for line in f]
        assert header["freeze"] == freeze and header["base"] == e.BASE
        assert header["audit"] is bool(audit) and header["seconds"] > 0 and header["device"] == "mps"
        idx = [i for i, r in enumerate(rows) if not audit or d.audit_index(r)]
        assert len(idx) == len(measured)
        for i, record in zip(idx, measured):
            e.observe(d.request(rows[i]), record)
        data.append(dict(zip(idx, measured)))
    return rows, controls, *data


def teach(rows, records):
    items = [e.Lesson.verified(d.request(row), records[i], row["gold"])
             for i, row in enumerate(rows) if row["split"] == "lessons"]
    assert len(items) == 128 and len({x.trace.group for x in items}) == 16
    return e.Memory(items)


def literal(case):
    """Handwritten direction control with explicit knowledge of all sixteen phrases."""
    clause = case.sentence.split(" ", 2)[2]
    first = ("moved to ", "has changed its departure to ", "now leaves at ", "will now leave at ",
             "has been rescheduled to ", "currently leaves at ", "is due at ", "will use ")
    second = ("moved from ", "has changed its departure from ", "previously left at ", "was due at ",
              "has been rescheduled from ", "originally left at ", "is no longer due at ", "had ")
    assert clause.startswith(first) != clause.startswith(second)
    return case.clocks[int(clause.startswith(second))]


def policies(case, measured, memory, shuffled):
    trace = e.observe(case, measured)
    assert trace.group not in {t.trace.group for t in memory.lessons}
    full, focus = [case.clocks[j] if j is not None else None for j in (trace.full, trace.focus)]
    raw = {k:fsum(v) for k,v in measured["scores"][0].items()}
    replies = {"all-printed":e.winner(raw, raw), "full":full, "focus":focus,
               "agreement":full if full == focus else None,
               "first":case.clocks[0], "second":case.clocks[1], "cold":None}
    for name, channels, positions in (("text-only", "text", True), ("state-only", "state", True),
                                      ("no-state", "text", False), ("shuffled", "both", False),
                                      ("learned", "both", False)):
        bank = shuffled if name == "shuffled" else memory
        result = e.route(case, trace, bank.lessons, channels, positions)
        replies[name] = result.time
        if name == "learned":
            detail = result
            assert memory.decide(case.route, case.body, lambda _:measured) == result
    replies["literal"] = literal(case)
    return replies, detail


def audit_scores(rows, records, audit, memory):
    out = Counter()
    worst = 0.
    for i, check in audit.items():
        case = d.request(rows[i])
        before, after = [e.observe(case, x) for x in (records[i], check)]
        out["different masks"] += before.state != after.state
        out["different preferences"] += before.actions() != after.actions()
        if rows[i]["split"] != "lessons":
            out["different replies"] += (e.route(case, before, memory.lessons).time !=
                                         e.route(case, after, memory.lessons).time)
        for s, z in zip(records[i]["scores"], check["scores"]):
            for value in s:
                out["sequences"] += 1
                worst = max(worst, *(abs(x-y) for x,y in zip(s[value], z[value])))
    assert out["sequences"] == 560
    return dict(out, max_delta=worst)


def paired(vector):
    """Points in strict swap-pair accuracy. Preserve all contrasts in a numerical block."""
    rng = Random(842261)
    draws = sorted(sum(sum(rng.choices(vector[j::4], k=8)) for j in range(4))
                   for _ in range(10000))
    return [round(100*x/256, 2) for x in (sum(vector), draws[249], draws[9749])]


def summarize(rows, indices, decisions, details):
    # Role reversal: keep both clocks fixed and reverse the statement's direction.
    totals, by_family, contrasts, flips = {}, {}, {}, {}
    blocks = {}
    for method in decisions[indices[0]]:
        counts = Counter()
        sub = [Counter() for _ in range(4)]
        passed = {}
        for i in indices:
            r = rows[i]
            pred = decisions[i][method]
            ok = pred == r["gold"]
            result = "right" if ok else "withheld" if pred is None else "wrong"
            counts[result] += 1
            sub[r["family"]][result] += 1
            passed[r["block"], r["family"], r["role"], r["variant"]] = ok
        vector = []
        for block in range(32):
            hits = 0
            for family in range(4):
                a = (block, family)
                counts["direction"] += passed[a+(0, "base")] and passed[a+(1, "base")]
                for role in range(2):
                    key = a+(role,)
                    hits += passed[key+("base",)] and passed[key+("swap",)]
                    counts["stable"] += passed[key+("base",)] and passed[key+("stable",)]
            vector.append(hits)
        blocks[method] = vector
        counts["swap"] = sum(vector)
        assert sum(counts[k] for k in ("right", "wrong", "withheld")) == len(indices) == 768
        totals[method] = counts
        by_family[method] = sub
    for method in CONTRASTS:
        contrasts[method] = paired([a-b for a,b in zip(blocks["learned"], blocks[method])])
        def status(i, m):
            v = decisions[i][m]
            return "right" if v == rows[i]["gold"] else "withheld" if v is None else "wrong"
        flips[method] = Counter(f"{status(i, method)} -> {status(i, 'learned')}" for i in indices)
    gate = (totals["learned"]["wrong"] == 0 and totals["learned"]["right"] >= .8*len(indices)
            and all(contrasts[method][1] > 0 for method in ("full", "focus", "shuffled")))
    outcomes = Counter((details[i].reason + " / " +
                        ("right" if details[i].time == rows[i]["gold"] else
                         "withheld" if details[i].time is None else "wrong")) for i in indices)
    return dict(totals=totals, by_family=by_family, contrasts=contrasts, changes=flips,
                actions=outcomes, gate=gate,
                signal_gain=contrasts["no-state"][1] > 0)


def evaluate(folder=RECORDS):
    rows, controls, records, audit = load(folder)
    memory = teach(rows, records)
    labels = [x.slot for x in memory.lessons]
    Random(119539).shuffle(labels)
    shuffled = e.Memory(replace(x, slot=y) for x,y in zip(memory.lessons, labels))
    result = dict(snapshot=e.digest(memory.snapshot()), audit=audit_scores(rows, records, audit, memory))
    bypass = Counter()
    for row in controls:
        def forbidden(_):
            raise AssertionError("structural case invoked model")
        answer = memory.decide(row["route"], row["evidence"], forbidden)
        assert (answer.time or answer.status) == row["gold"]
        bypass[answer.status] += 1
    result["controls"] = bypass
    predictions, details = {}, {}
    for split in d.SPLITS[1:]:
        indices = [i for i,r in enumerate(rows) if r["split"] == split]
        for i in indices:
            predictions[i], details[i] = policies(d.request(rows[i]), records[i], memory, shuffled)
        result[split] = summarize(rows, indices, predictions, details)
    result["decisions"] = e.digest([[i, predictions[i], e.asdict(details[i])] for i in predictions])
    return result


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=RECORDS)
    args = parser.parse_args()
    print(e.compact(evaluate(args.folder)))
