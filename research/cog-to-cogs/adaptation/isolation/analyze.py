"""Paired estimates for preservation, utility and evidence sensitivity."""
from collections import Counter
from math import ceil, lcm
from pathlib import Path
from random import Random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import d, load, load_json, RECORDS

POLICIES = (*d.ARMS, "switch-direct", "switch-protected", "both")


def run(out, target, seed, arm):
    if arm == "frozen":
        return out["frozen"]
    if arm == "both":
        return out[f"both.{seed}"]
    return out[f"{target}.{seed}.{arm}"]


def protected(target):
    return ("sum" if target == "bind" else "bind", "copy")


def bootstrap(delta, strata, scale, draws):
    rng = Random(8999)
    values = []
    for _ in range(draws):
        seeds = rng.choices(range(len(delta)), k=len(delta))
        pairs = [j for group in strata.values() for j in rng.choices(group, k=len(group))]
        values.append(median(sum(delta[s][j] for j in pairs) for s in seeds)*scale)
    values.sort()
    return [values[ceil(draws*q)-1] for q in (.025, .975)]


def contrast(rows, out, target, left, right, families, *, metric="accuracy",
             split=None, greedy=False, draws=0):
    """Left minus right, equally weighting the named families even if sizes differ.

    With metric='risk', a positive value means *more* frozen-correct replies
    lost on the left. Put the unprotected arm on the left for error reduction.
    """
    assert metric in ("accuracy", "risk", "changed")
    modes = ["greedy"] if greedy else ["sample1", "sample2"]
    idx = [i for i in range(0, len(rows), 2) if rows[i]["family"] in families
           and (not split or rows[i]["split"] == split) and (metric != "changed" or rows[i]["change"])]
    sizes = Counter(rows[i]["family"] for i in idx)
    assert set(sizes) == set(families) and sizes
    common = lcm(*sizes.values())
    scale = 100 / (len(sizes)*common*len(modes)*(1 if metric == "changed" else 2))
    strata = {}
    for j, i in enumerate(idx):
        r = rows[i]
        strata.setdefault((r["family"], r["version"], r["change"]), []).append(j)
    delta = []
    for seed in d.SEEDS:
        a, b = (run(out, target, seed, arm) for arm in (left, right))
        changes = []
        for i in idx:
            difference = 0
            for mode in modes:
                x = [a[mode][k]["grade"] == "correct" for k in (i, i+1)]
                y = [b[mode][k]["grade"] == "correct" for k in (i, i+1)]
                if metric == "changed":
                    difference += all(x) - all(y)
                elif metric == "risk":
                    difference += sum(y[j]-x[j] for j in (0, 1)
                                      if out["frozen"][mode][i+j]["grade"] == "correct")
                else:
                    difference += sum(x)-sum(y)
            changes.append(difference*(common//sizes[rows[i]["family"]]))
        delta.append(changes)
    values = [sum(v)*scale for v in delta]
    result = dict(median=median(values), seeds=values)
    if draws:
        result["interval"] = bootstrap(delta, strata, scale, draws)
    return result


def effects(rows, out, target, arm, draws=0):
    """All effects against the matching frozen decode, retaining individual seeds."""
    def delta(family=target, **kw):
        return contrast(rows, out, target, arm, "frozen", [family], **kw)
    result = dict(gain=delta(draws=draws), greedy=delta(greedy=True), same=delta(split="same"),
                  reword=delta(split="reword"), changed=delta(metric="changed"))
    for family in (*protected(target), "compare"):
        result[family + "_risk"] = delta(family, metric="risk")
        result[family + "_greedy"] = delta(family, greedy=True)
    return result


def utility(rows, out, target, arm, draws=10000):
    values = effects(rows, out, target, arm, draws)
    gain = values["gain"]
    guard = {f: dict(risk=values[f+"_risk"]["median"], greedy=values[f+"_greedy"]["median"])
             for f in (*protected(target), "compare")}
    measures = {k: values[k]["median"] for k in ("greedy", "same", "reword", "changed")}
    passed = gain["median"] >= 3 and gain["interval"][0] > 0
    passed &= all(measures[k] > 0 for k in ("greedy", "reword", "changed"))
    passed &= all(x["risk"] <= 2 and x["greedy"] >= -2 for x in guard.values())
    return dict(measures, gain=gain, guard=guard, passed=passed)


def decision(rows, out, target):
    def reduction(reference, draws=0):
        return contrast(rows, out, target, reference, "protected", protected(target),
                        metric="risk", draws=draws)
    primary = reduction("direct", 10000)
    sham = reduction("sham")
    cost = contrast(rows, out, target, "protected", "direct", [target])
    useful = utility(rows, out, target, "protected")["passed"]
    passed = useful and primary["interval"][0] > 0 and sham["median"] > 0 and cost["median"] >= -2
    return dict(reduction=primary, sham=sham, target_delta=cost, useful=useful, passed=passed)


def counts(rows, out, target, arm, family, greedy=False, split=None):
    """Pooled replies versus matching frozen decodes. Count the frozen model once."""
    idx = [i for i, r in enumerate(rows) if r["family"] == family and (not split or r["split"] == split)]
    totals = Counter()
    for seed in (d.SEEDS[:1] if arm == "frozen" else d.SEEDS):
        policy = run(out, target, seed, arm)
        for mode in (["greedy"] if greedy else ["sample1", "sample2"]):
            answers, base = policy[mode], out["frozen"][mode]
            for i in idx:
                a, b = answers[i], base[i]
                totals["n"] += 1
                totals[a["grade"]] += 1
                totals["repeat"] += a["repeated"]
                totals["repair"] += a["grade"] == "correct" and b["grade"] != "correct"
                totals["lost"] += a["grade"] != "correct" and b["grade"] == "correct"
                totals["format_repair"] += a["grade"] == "correct" and b["grade"] in ("invalid", "limit")
                totals["format_loss"] += a["grade"] in ("invalid", "limit") and b["grade"] == "correct"
                totals["different"] += a["ids"] != b["ids"]
                if family == "bind":
                    first, second = rows[i]["fields"][2:]
                    if rows[i]["reverse"]:
                        first, second = second, first
                    text = a["text"].strip()
                    selected = "first" if text == str(first) else "second" if text == str(second) else "other"
                    totals[selected] += 1
                    if a["grade"] == "correct":
                        totals["right_" + selected] += 1
            for i in idx[::2]:
                correct = answers[i]["grade"] == answers[i+1]["grade"] == "correct"
                totals["change" if rows[i]["change"] else "stable"] += correct
                totals["identical"] += rows[i]["change"] and answers[i]["text"] == answers[i+1]["text"]
    return totals


def assignment_rewards(folder):
    """Distribution of correct draws per group, by position of Oak's new value."""
    data = d.panels(load_json(folder, "screen")["versions"])
    rows = d.training(data, "bind")
    groups = {arm: [Counter(), Counter()] for arm in d.ARMS}
    for seed in d.SEEDS:
        fit = load_json(folder, f"train-bind-{seed}")
        for arm, log in zip(d.ARMS, fit["steps"]):
            for step in log:
                for i, hits in zip(step["i"], step["hits"]):
                    groups[arm][int(rows[i]["reverse"])][hits] += 1
    return groups


def report(folder, detail):
    rows, outputs, logs = load(folder)
    routes = load_json(folder, "screen")["routes"]
    print("Router", Counter((r["family"], r["split"], route) for r, route in zip(rows, routes)))
    print("Training", sum(logs.values(), Counter()))
    if detail:
        print("Assignment training histograms (correct draws per group, Oak first / second)",
              assignment_rewards(folder))
    for target in d.SKILLS:
        print(target, "static decision", decision(rows, outputs, target))
        for arm in POLICIES:
            x = utility(rows, outputs, target, arm)
            print(arm, "target, interval, greedy, same, reword, changed, new errors (other/copy/compare), useful:",
                  *[round(y, 3) for y in [x["gain"]["median"], *x["gain"]["interval"], x["greedy"],
                                         x["same"], x["reword"], x["changed"],
                                         *[g["risk"] for g in x["guard"].values()]]], x["passed"])
            if detail:
                values = effects(rows, outputs, target, arm)
                print("seed", *values)
                for i, seed in enumerate(d.SEEDS):
                    print(seed, *(round(metric["seeds"][i], 4) for metric in values.values()))
        if detail:
            for arm in ("frozen", *POLICIES):
                for family in (*d.SKILLS, *d.KEEP):
                    for greedy in (False, True):
                        print(target, arm, family, "greedy" if greedy else "sampled",
                              dict(counts(rows, outputs, target, arm, family, greedy)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="?", default=RECORDS)
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    report(args.records, args.detail)
