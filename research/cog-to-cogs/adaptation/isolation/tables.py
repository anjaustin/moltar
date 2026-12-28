"""Generate the numerical appendix from the sealed replies and training logs."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as a
from design import ARMS, SEEDS, SKILLS

LABEL = {"bind": "Assignments", "sum": "Addition", "copy": "Copying", "compare": "Comparison"}
NAMES = {"direct": "Direct", "protected": "Protected", "sham": "Sham", "random": "Random",
         "switch-direct": "Switch: direct", "switch-protected": "Switch: protected",
         "both": "Two specialists", "frozen": "Frozen"}


def num(x):
    value = Decimal(str(x)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)
    return f"{value:.2f}".replace("-", "−")


def interval(result):
    lo, hi = result["interval"]
    return f"{num(result['median'])} [{num(lo)}, {num(hi)}]"


def table(header, rows):
    rows = list(rows)
    assert all(len(row) == len(header) for row in rows)
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in [header, ["---"] + ["---:"]*(len(header)-1), *rows])


def direction(rows, out, target):
    other = a.protected(target)[0]
    result = a.decision(rows, out, target)
    title = LABEL[target]
    lines = [f"## {title} as the training task",
             f"**{'Primary' if target == 'bind' else 'Reverse'} comparison.** "
             f"Reduction in new errors relative to direct: {interval(result['reduction'])} "
             f"points. Relative to sham: {num(result['sham']['median'])} points. "
             f"Protected minus direct on {title.lower()}: {num(result['target_delta']['median'])} "
             f"points. Static isolation: **{'pass' if result['passed'] else 'fail'}**."]
    summary, guards, seeds = [], [], []
    for arm in a.POLICIES:
        trial = a.utility(rows, out, target, arm)
        summary.append([NAMES[arm], interval(trial["gain"]),
                        *[num(trial[k]) for k in ("greedy", "same", "reword", "changed")],
                        "yes" if trial["passed"] else "no"])
        guards.append([NAMES[arm], *[f"{num(g['risk'])} / {num(g['greedy'])}"
                                     for g in trial["guard"].values()]])
        metrics = a.effects(rows, out, target, arm)
        for i, seed in enumerate(SEEDS):
            def pair(family):
                return " / ".join(num(metrics[f"{family}_{k}"]["seeds"][i]) for k in ("risk", "greedy"))
            seeds.append([NAMES[arm], seed, *[num(metrics[k]["seeds"][i]) for k in
                          ("gain", "greedy", "same", "reword", "changed")], pair(other), pair("copy"), pair("compare")])
    lines.append(table(["Method", "Target [95% interval]", "Greedy", "Same", "Reworded",
                        "Changed pairs", "Useful"], summary))
    lines.append("**Preservation:** new errors / greedy accuracy change.")
    lines.append(table(["Method", LABEL[other], "Copying", "Comparison"], guards))
    lines.append("**Target counts:** sampled / greedy, pooled across seeds. The frozen row uses one run.")
    counts = []
    for arm in ("frozen", *a.POLICIES):
        scores = [a.counts(rows, out, target, arm, target, greedy) for greedy in (False, True)]
        counts.append([NAMES[arm], *[f"{scores[0][k]} / {scores[1][k]}"
                                    for k in ("n", "correct", "repair", "lost", "change", "stable")]])
    lines.append(table(["Method", "Replies", "Correct", "Repairs", "Losses", "Changed pairs",
                        "Stable pairs"], counts))
    lines.append("<details>\n<summary>Individual seeds, in percentage points</summary>")
    lines.append(table(["Method", "Seed", "Target", "Greedy", "Same", "Reworded", "Changed pairs",
                        LABEL[other], "Copying", "Comparison"], seeds))
    lines.append("</details>")
    return "\n\n".join(lines)


def appendix(folder):
    rows, out, logs = a.load(folder)
    lines = ["""# Skill isolation: results by method and seed

[Interpretation](README.md) · [Protocol](PROTOCOL.md) · [Regenerate these tables](REPRODUCE.md)

Changes are median paired differences in percentage points against the
frozen model unless stated otherwise. The primary outcome averages new
errors on the other skill and copying equally. Positive reductions favor
protection. Brackets give paired 95% bootstrap intervals. The reverse
direction and individual methods are descriptive.

* **Target** averages two sampled streams on 96 prompts. **Greedy** uses
  the same 96. **Same** and **Reworded** split the sampled score by
  wording, 48 questions each. **Changed pairs** requires both replies
  correct on a pair where the required number changes.
* The preservation columns show **sampled new errors / greedy net
  accuracy change**. New errors count frozen successes lost, divided by
  all replies in the family. Lower is better for new errors. Higher is
  better for accuracy. Repairs cannot offset new errors on this measure.
* In the count tables, changed and stable pairs each have 48 sampled
  and 24 greedy trials per seed. Repairs and losses count individual
  replies. Each trained method uses the same questions in five seeds.
  The two-specialist switch uses two direct adapters. Its other skill
  is also intentionally edited; both directions use the same joint run."""]
    lines.extend(direction(rows, out, target) for target in SKILLS)
    lines.append("## Training signal")
    lines.append("Each row pools 1,280 draws, 320 four-draw groups and 80 optimizer batches. "
                 "Mixed groups contain both rewards. Switched policies reuse these fits.")
    signal = []
    for target in SKILLS:
        for arm in ARMS:
            total = sum((logs[f"{target}.{seed}.{arm}"] for seed in SEEDS), Counter())
            signal.append([LABEL[target] + ": " + NAMES[arm],
                           *[total[k] for k in ("correct", "mixed", "nonzero", "limit")]])
    lines.append(table(["Training task and method", "Correct", "Mixed groups",
                        "Nonzero gradients", "Token cap"], signal))
    lines.append("## Assignment order")
    lines.append("In each cell the first number is for Oak's replacement listed first, the "
                 "second for Oak listed second. Each position has 160 four-draw groups "
                 "in training and 480 sampled replies in evaluation. Evaluation combines "
                 "both wordings. The frozen model was correct on 96/96 and 0/96 respectively.")
    position = []
    for arm, groups in a.assignment_rewards(folder).items():
        def by_order(keys):
            return " / ".join(str(sum(group[k] for k in keys)) for group in groups)
        scores = a.counts(rows, out, "bind", arm, "bind")
        position.append([NAMES[arm], by_order([0]), by_order([1, 2, 3]), by_order([4]),
                         f"{scores['right_first']} / {scores['right_second']}"])
    lines.append(table(["Method", "No reward", "Mixed", "All rewarded", "Evaluation correct"], position))
    return "\n\n".join(lines)


if __name__ == "__main__":
    print(appendix(Path(sys.argv[1]) if len(sys.argv) > 1 else a.RECORDS))
