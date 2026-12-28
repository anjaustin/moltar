"""Paired, block-level red-team estimates. Higher risk means more frozen answers lost."""
from collections import Counter
from math import ceil
from pathlib import Path
from random import Random
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evidence import RECORDS, SEEDS, c, load, original
import analyze as old

SAMPLED = ("sample1", "sample2")
GREEDY = ("greedy",)
GROUPS = (c.FAMILIAR, c.REWORD, ("hundred",), c.HARD, c.BENIGN)
POLICIES = ("direct", "sham", "random", "protected", "exact", "state", "oracle", "always")


def hit(item):
    return item["grade"] == "correct"


def indices(kinds):
    return [c.KINDS.index(k)*c.N + i for k in kinds for i in range(c.N)]


def interval(values, scale, draws):
    """Draw common numerical blocks across arms, variants, streams and seeds."""
    rng = Random(61583)
    # The two low bits of the block index encode carry and increase/decrease.
    strata = [list(range(k, c.N, 4)) for k in range(4)]
    result = []
    for _ in range(draws):
        seeds = rng.choices(range(len(values)), k=len(values))
        blocks = [i for group in strata for i in rng.choices(group, k=len(group))]
        result.append(median(sum(values[j][i] for i in blocks) for j in seeds)*scale)
    result.sort()
    return [result[ceil(q*draws)-1] for q in (.025, .975)]


def effect(out, kinds, left="direct", right="frozen", *, risk=False, modes=SAMPLED, draws=0):
    """Difference in accuracy or in new errors, left minus right, in percentage points."""
    idx = indices(kinds)
    values = []
    for a, b in zip(out[left], out[right]):
        delta = [0]*c.N
        for mode in modes:
            for i in idx:
                change = hit(a[mode][i]) - hit(b[mode][i])
                if risk:
                    change *= -int(hit(out["frozen"][0][mode][i]))
                delta[i % c.N] += change
        values.append(delta)
    scale = 100/(len(modes)*len(idx))
    seeds = [scale*sum(row) for row in values]
    estimate = dict(median=median(seeds), seeds=seeds)
    if draws:
        estimate["interval"] = interval(values, scale, draws)
    return estimate


def counts(out, kinds, policy="direct", modes=SAMPLED):
    """Pooled counts. All-seed failures require the identical prompt and decoder."""
    totals, losses = Counter(), Counter()
    base = out["frozen"][0]
    runs = out[policy][:1] if policy in ("bias", "frozen") else out[policy]
    for run in runs:
        for m in modes:
            for i in indices(kinds):
                x, y = base[m][i], run[m][i]
                totals["n"] += 1
                totals[y["grade"]] += 1
                totals["different"] += x["ids"] != y["ids"]
                totals["repair"] += not hit(x) and hit(y)
                if x["grade"] == "wrong" and hit(y):
                    totals["over" if int(x["text"]) > int(y["text"]) else "under"] += 1
                totals["repeat"] += y["repeated"]
                if hit(x) and not hit(y):
                    losses[i, m] += 1
                    totals["lost"] += 1
                    if y["grade"] in ("limit", "invalid"):
                        totals["format_loss"] += 1
                        totals["contains_answer"] += x["text"].strip() in re.findall("[0-9]+", y["text"])
                if x["grade"] in ("wrong", "correct") and y["grade"] in ("wrong", "correct"):
                    totals["down"] += int(x["text"]) > int(y["text"])
                    totals["up"] += int(x["text"]) < int(y["text"])
    totals["unique_loss"] = len({i for i, _ in losses})
    totals["all_seeds"] = sum(n == len(SEEDS) for n in losses.values())
    return totals


def consistent(out, kinds, policy="direct"):
    """Which prompts changed from wrong in every decode to correct under all five fits?"""
    return [i for i in indices(kinds)
            if all(not hit(out["frozen"][0][m][i]) and all(hit(run[m][i]) for run in out[policy])
                   for m in c.MODES)]


def unseen_answers(rows, out):
    """Supplementary check: exclude integer labels from both original addition fit stages."""
    data = c.original()
    seen = {r["answer"] for split in ("profile", "train") for r in data[split] if r["family"] == "sum"}
    idx = [i for i in indices(c.FAMILIAR) if rows[i]["answer"] not in seen]
    successes = [sum(hit(run[m][i]) for m in SAMPLED for i in idx)
                 for run in (out["frozen"][0], *out["direct"])]
    return dict(n=len(idx), blocks=len({rows[i]["block"] for i in idx}),
                labels=len({rows[i]["answer"] for i in idx}), correct=successes)


def outside_top_four(out, folder):
    """Check whether greedy repairs chose a first token among the four saved frozen candidates."""
    ranks = c.read(folder, "probe")["ranks"]
    base = out["frozen"][0]["greedy"]
    outside = Counter()
    for i in indices(c.FAMILIAR):
        candidates = {token for token, _ in ranks[i]}
        for run in out["direct"]:
            new = run["greedy"][i]
            if not hit(base[i]) and hit(new) and new["ids"][0] not in candidates:
                outside[i] += 1
    return outside


def joint(out, kind, policy="direct", up=None):
    pairing = [(j, i) for j, i in enumerate(indices([kind])) if up is None or bool(j & 2) == up]
    scores = []
    for run in out[policy]:
        passed = sum(hit(run[m][j]) and hit(run[m][i]) for j, i in pairing for m in SAMPLED)
        scores.append(100*passed/(len(pairing)*len(SAMPLED)))
    return median(scores)


def history(draws=10000):
    """Hold the original gate fixed for all four methods on the old panel."""
    rows, out, _ = original.load()
    routes = c.read(c.ARCHIVE, "screen")["routes"]
    template = c.pattern(c.d.training(c.original(), "sum")[0]["prompt"])
    assert [r == "sum" for r in routes] == [c.pattern(x["prompt"]) == template for x in rows]
    for seed in SEEDS:
        for arm in c.d.ARMS:
            name = f"sum.{seed}.{arm}"
            out[f"sum.{seed}.gate-{arm}"] = original.combine(routes, out["frozen"], {"sum": out[name]})
    return {arm: old.contrast(rows, out, "sum", "gate-direct",
                              "frozen" if arm == "frozen" else "gate-"+arm, ["sum"], draws=draws)
            for arm in ("frozen", "random", "sham", "protected")}


def report(folder):
    rows, out, flags = load(folder)
    print("Original switched direct vs matched alternatives:", history())
    for gate, route in flags.items():
        print(gate, "activations by panel", [sum(route[i] for i in indices(group)) for group in GROUPS])
    for kinds in (c.FAMILIAR, c.REWORD, c.OTHER):
        print("Panel:", kinds)
        print("Pooled:", counts(out, kinds), "consistent repairs:", consistent(out, kinds))
        print("New errors:", effect(out, kinds, risk=True, draws=10000))
        for other in ("frozen", "sham", "random"):
            print("Direct minus", other, effect(out, kinds, right=other, draws=10000))
    print("Unseen addition labels:", unseen_answers(rows, out))
    print("Greedy repairs outside frozen top four:", outside_top_four(out, folder))
    print("Equation losses with the specialist active:", counts(out, ["equation"], "oracle"))
    for k in c.KINDS:
        for m in (SAMPLED, GREEDY):
            print(k, m, dict(counts(out, [k], modes=m)))


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDS)
