"""Revisit the exposed P0 records. No new labels are added to the learner."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev
from evaluate import d, e, p0, r
import p1
import verified


def replay(probes):
    rows, controls, records, _ = p0.load()
    memory = p0.teach(rows, records)
    updated = p1.seed()
    for row in controls:
        result = verified.direct(updated, row["route"], row["evidence"])
        assert (result.time or result.status) == row["gold"]
    # Find the reading by the exact synthetic prompt, independent of group,
    # index, direction, and answer. All repeated local readings must agree.
    local = {}
    for i,row in enumerate(rows):
        case = d.p0.d.request(row)
        view = r.local(case, records[i]["scores"][1])
        assert local.setdefault(case.prompts()[1], view) == view

    counts = {s:Counter() for s in p0.d.SPLITS[1:]}
    for i,row in enumerate(rows):
        if row["split"] == "lessons":
            continue
        case = p0.d.request(row)
        raw = records[i]
        def score(other):
            return local[other.prompts()[1]]
        out = r.decide(memory, case.route, case.body, lambda _:raw, score, probes)
        current = verified.decide(updated, case.route, case.body, lambda _:raw, score, probes)
        paired = r.paired(case, score(case), score(r.exchanged(case)))
        slot = r.position(paired)
        c = counts[row["split"]]
        expected = row["gold"]
        c["p0_"+ev.status(out.previous.time, expected)] += 1
        c["p1_"+ev.status(out.decision.time, expected)] += 1
        c["final_"+ev.status(current.decision.time, expected)] += 1
        c["paired_"+ev.status(case.clocks[slot] if slot is not None else None, expected)] += 1
        if out.previous.time is None:
            single = e.observe(case, raw).focus
            c["fill_"+ev.status(case.clocks[single] if single is not None else None, expected)] += 1
            c["new_"+ev.status(out.decision.time, expected)] += 1
    return counts


if __name__ == "__main__":
    print(e.compact(replay(ev.probe_votes(ev.load()[3]))))
