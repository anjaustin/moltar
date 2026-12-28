"""Paired contrasts on complete answers. Standard library only."""
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
from random import Random
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify import POLICIES, RECORDS, controls, d, load

SAMPLED = ("sample1", "sample2")
GREEDY = ("greedy",)
REPS = 10000


def slices(rows, name):
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r["task"] != name:
            continue
        groups["all"].append(i)
        groups["rewrite" if r["alt"] else "familiar"].append(i)
        groups["changed" if r["changed"] else "stable"].append(i)
        clear = r["state"] in (("TIME", "FARE", "STOP") if name == "intent" else ("known",))
        groups["supported" if clear else "unresolved"].append(i)
        groups["state:"+r["state"]].append(i)
        groups["kind:"+r["kind"]].append(i)
    return dict(groups)


def count(run, idx, modes, metric="hit"):
    if metric == "pair":
        assert all(i % 2 == 0 and j == i+1 for i, j in zip(idx[::2], idx[1::2])) and len(idx)%2 == 0
        return sum(run[m][i]["hit"] and run[m][i+1]["hit"] for m in modes for i in idx[::2])
    if metric in ("gate", "route"):
        return sum(run[m][i]["fields"].get(metric, False) for m in modes for i in idx)
    return sum(run[m][i][metric] for m in modes for i in idx)


def changes(base, run, idx, modes=SAMPLED):
    losses = fixes = 0
    for m in modes:
        for i in idx:
            a, b = base[m][i]["hit"], run[m][i]["hit"]
            fixes += b and not a
            losses += a and not b
    return fixes, losses


def contrast(base, run, idx, modes=SAMPLED, metric="hit"):
    diff = count(run, idx, modes, metric) - count(base, idx, modes, metric)
    return 100 * diff * (2 if metric == "pair" else 1) / (len(idx)*len(modes))


def metrics(rows, base, run, name):
    groups = slices(rows, name)
    measure = {k: contrast(base, run, groups[k]) for k in
               ("all", "familiar", "rewrite", "supported", "unresolved")}
    measure["greedy"] = contrast(base, run, groups["all"], GREEDY)
    for k in ("changed", "stable"):
        measure[k] = contrast(base, run, groups[k], metric="pair")
    for other in d.TASKS:
        if other == name:
            continue
        idx = slices(rows, other)["all"]
        measure["errors:"+other] = 100*changes(base, run, idx)[1]/(2*len(idx))
        measure["greedy:"+other] = contrast(base, run, idx, GREEDY)
    return measure


def contributions(rows, base, run, name, errors=False):
    """Integer hit gain (or new errors) by independent underlying problem."""
    pairs, kinds = defaultdict(list), {}
    for i in slices(rows, name)["all"]:
        j = rows[i]["pair"]
        pairs[j].append(i)
        kinds[j] = rows[i]["kind"]
    assert list(pairs) == list(range(len(pairs))) and all(len(x) == 4 for x in pairs.values())
    values = []
    for idx in pairs.values():
        repairs, losses = changes(base, run, idx)
        values.append(losses if errors else repairs-losses)
    return tuple(kinds.values()), values


@lru_cache(None)
def resamples(layout):
    """Use the same draws for every comparison on the same group of tasks."""
    rng = Random(38873)
    strata = []
    for kinds in layout:
        indices = defaultdict(list)
        for j, k in enumerate(kinds):
            indices[k].append(j)
        strata.append(list(indices.values()))
    result = []
    for _ in range(REPS):
        seeds = rng.choices(range(5), k=5)
        draws = [[i for group in groups for i in rng.choices(group, k=len(group))] for groups in strata]
        result.append((seeds, draws))
    return result


def interval(series):
    """Each task has five aligned seed vectors. Give each task the same weight."""
    layout = tuple(kinds for kinds, _ in series)
    assert all(len(block) == 5 and all(len(x) == len(kinds) for x in block)
               for kinds, block in series)
    if not any(any(x) for _, block in series for x in block):
        return [0., 0.]
    samples = []
    for seeds, draws in resamples(layout):
        totals = [0.] * 5
        for (_, block), draw in zip(series, draws):
            factor = 100 / (8*len(draw)*len(series))
            for seed in set(seeds):
                row = block[seed]
                totals[seed] += sum(row[j] for j in draw)*factor
        samples.append(sorted(totals[s] for s in seeds)[2])
    samples.sort()
    return [samples[249], samples[9749]]


def useful(m, lower):
    return (m["all"] >= 3 and lower > 0 and min(m[k] for k in ("greedy", "rewrite", "changed")) > 0
            and min(m["supported"], m["unresolved"]) >= -2
            and all(x <= 2 for k, x in m.items() if k.startswith("errors:"))
            and all(x >= -2 for k, x in m.items() if k.startswith("greedy:")))


def assess(rows, frozen, runs):
    results = {}
    for name in d.TARGETS:
        summary = {}
        for arm in POLICIES:
            seqs = [runs[name, arm, seed] for seed in d.SEEDS]
            seeds = [metrics(rows, frozen, run, name) for run in seqs]
            med = {k: median(s[k] for s in seeds) for k in seeds[0]}
            pairs = [contributions(rows, frozen, run, name) for run in seqs]
            ci = interval([(pairs[0][0], [p[1] for p in pairs])])
            summary[arm] = dict(median=med, seeds=seeds, ci=ci, useful=useful(med, ci[0]))
        protected = summary["protected"]
        others = [k for k in d.TARGETS if k != name]
        isolation = {}
        for alt in ("direct", "sham", "random"):
            def reduction(s):
                return sum(summary[alt]["seeds"][s]["errors:"+task] -
                           protected["seeds"][s]["errors:"+task] for task in others)/2
            isolation[alt] = median(reduction(s) for s in range(5))
        series = []
        for task in others:
            delta = []
            for seed in d.SEEDS:
                kinds, a = contributions(rows, frozen, runs[name, "direct", seed], task, True)
                _, b = contributions(rows, frozen, runs[name, "protected", seed], task, True)
                delta.append([x-y for x, y in zip(a, b)])
            series.append((kinds, delta))
        isolation["ci"] = interval(series)
        isolation["target"] = median(contrast(runs[name, "direct", s], runs[name, "protected", s],
                                              slices(rows, name)["all"]) for s in d.SEEDS)
        isolation["passes"] = (protected["useful"] and isolation["ci"][0] > 0 and
                               isolation["sham"] > 0 and isolation["target"] >= -2)
        summary["isolation"] = isolation
        results[name] = summary
    return results


def controls_and_verifier(rows, frozen, mobile):
    """Use only parsed prompt text as the verifier reference, then score against gold."""
    result = {}
    for method in ("first", "last", "parser"):
        out = []
        for row in rows:
            text = controls.solve(row["prompt"], method)
            out.append(dict(d.grade(row, text, True), text=text))
        result[method] = out
    for system, replies in (("M4", frozen["greedy"]), ("Moto", mobile)):
        accepted = []
        for row, reply, ref in zip(rows, replies, result["parser"]):
            answer = json.loads(ref["text"]) if row["task"] == "json" else ref["text"]
            agrees = d.grade(dict(row, gold=answer), reply["text"], reply["ended"])["hit"]
            accepted.append(dict(reply, accepted=agrees, hit=agrees and reply["hit"]))
        result[system] = accepted
    return result


def visible(row, text):
    """Post hoc: first visible time or first complete object, even inside a longer reply."""
    if row["task"] == "extract":
        time = re.search(r"(?<![0-9])(?:[01][0-9]|2[0-3]):[0-5][0-9](?![0-9])", text)
        return dict(found=bool(time), correct=bool(time) and time[0] == row["gold"])
    assert row["task"] == "json"
    try:
        value, _ = json.JSONDecoder(object_pairs_hook=d.unique_object).raw_decode(text, text.index("{"))
    except ValueError:
        value = {}
    numeric_strings = 0
    for key in ("route", "gate"):
        item = value.get(key)
        if isinstance(item, str) and re.fullmatch("[0-9]+", item):
            value[key] = int(item)
            numeric_strings += 1
    matches = all(k in value and type(value[k]) is type(v) and value[k] == v
                  for k, v in row["gold"].items())
    return dict(found=bool(value), correct=matches, digits=numeric_strings > 0,
                null="gate" in value and value["gate"] is None,
                fill=row["state"] != "known" and value.get("gate") is not None)


if __name__ == "__main__":
    rows, base, runs, *_ = load(Path(sys.argv[1]) if sys.argv[1:] else RECORDS)
    print(json.dumps(assess(rows, base, runs), indent=2, allow_nan=False))
