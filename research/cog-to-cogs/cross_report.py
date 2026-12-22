"""Summarize a completed red-team review. No generation, grading or retries."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import cross


def approved(rows, policy):
    result = Counter()
    errors = []
    for row in rows:
        for q, name in enumerate(cross.NAMES):
            answer = row[name]
            seq = answer["endings"]
            selected = answer["selected"][policy]
            good = [cross.passed(e["marks"], q) for e in seq]
            for j, e in enumerate(seq):
                result["endings"] += 1
                result["passing"] += good[j]
                result["approved"] += e[policy]
                result["approved_bad"] += e[policy] and not good[j]
                result["missed"] += not e[policy] and good[j]
                if e[policy] and not good[j]:
                    errors.append(dict(i=row["i"], question=name, index=j, chosen=j == selected,
                                       early=j < len(seq)-1, marks=e["marks"]))
            early = selected < len(seq)-1
            result["answers"] += 1
            result["hits_cap"] += not answer["stopped"]
            result["has_pass"] += any(good)
            result["full"] += good[-1]
            result["selected"] += good[selected]
            result["selected_approved"] += seq[selected][policy]
            result["selected_approved_bad"] += seq[selected][policy] and not good[selected]
            result["correct_fallback"] += not seq[selected][policy] and good[selected]
            result["shortened"] += early
            result["shortened_bad"] += early and not good[selected]
            result["fixed"] += good[selected] and not good[-1]
            result["broken"] += not good[selected] and good[-1]
    return dict(counts=result, errors=errors)


def compare(rows):
    """Keep each evidence set paired across wordings and component calls."""
    totals = cross.summary(rows)
    details = {}
    for policy in cross.POLICIES:
        outcomes = [cross.outcomes(row, policy) for row in rows]
        counts = Counter()
        for i, row in enumerate(rows):
            ok = outcomes[i]
            capped = any(not row[k]["stopped"] for k in ("total", "group"))
            counts["component_cap"] += capped
            counts["separate_without_cap"] += ok["separate"] and not capped
            counts["beats_both"] += ok["separate"] and not ok["either"]
            counts["loses_to_both"] += not ok["separate"] and ok["both"]
            if i % 10 >= 6:
                counts["challenge_regressions"] += ok["either"] and not ok["separate"]
            if i % 10 < 2:
                for name in ("joint", "reversed", "separate"):
                    triple = [outcomes[k][name] for k in (i, i+2, i+4)]
                    counts[name+"_all_three"] += all(triple)
                    counts[name+"_unstable"] += len(set(triple)) > 1
        for group in ("ordinary", "joined", "split", *("ordinary_"+f[0] for f in cross.FAMILIES)):
            group_counts = totals[group][policy]
            counts["beats_both_"+group] = int(group_counts["separate"] >
                                               max(group_counts["joint"], group_counts["reversed"]))
        counts["families"] = sum(counts["beats_both_ordinary_"+f[0]] for f in cross.FAMILIES)
        counts["criterion"] = (all(counts["beats_both_"+key] for key in ("ordinary", "joined", "split"))
                               and counts["families"] >= 3 and counts["challenge_regressions"] == 0)
        details[policy] = counts
    return details


def time_native(trials):
    timings = {}
    for q, name in enumerate(("joint", "reversed")):
        values = {}
        for i in range(len(cross.cases())):
            joint, total, group = [trials[i, k]["blind"] for k in (q, 2, 3)]
            for key in ("first_ns", "complete_ns", "save_ns", "prompt", "ids"):
                a, b, c = [row[key] if key.endswith("_ns") else len(row[key])
                           for row in (joint, total, group)]
                values.setdefault(key, []).append((a, b if key == "first_ns" else b+c))
        timings[name] = {
            key: dict(joint=median(a for a, b in v), components=median(b for a, b in v),
                      paired=median(b-a for a, b in v), slower_or_more=sum(b > a for a, b in v),
                      totals=[sum(a for a, b in v), sum(b for a, b in v)])
            for key, v in values.items()}
    return timings


def report(root):
    cross.check(root)
    trials, sheets = cross.batches(root)
    marks = cross.reviews(root, sheets)
    assert marks
    rows = list(cross.ledger(trials, marks))
    assert rows == [json.loads(s) for s in (root / "cross.jsonl").read_text().splitlines()]
    assert cross.summary(rows) == json.loads((root / "summary.json").read_text())
    probes = cross.paired_checks()
    assert probes == json.loads((root / "probes.json").read_text())
    return dict(batches=list(map(len, sheets)), coverage=approved(rows, "coverage"),
                checked=approved(rows, "checked"), comparisons=compare(rows), native=time_native(trials),
                probes={p: {v: [x["tag"] for x in probes if x[v][p]] for v in ("good", "bad")}
                        for p in ("coverage", "checked")})


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    print(json.dumps(report(parser.parse_args().study), indent=2))
