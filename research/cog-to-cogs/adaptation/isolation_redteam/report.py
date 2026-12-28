"""Generate the numerical appendix for the red-team audit."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scorecard as s
from challenge import FAMILIAR, REWORD, OTHER, HARD, KINDS

LABELS = {"direct": "Word rule + direct", "sham": "Word rule + sham",
          "random": "Word rule + random", "protected": "Word rule + protected",
          "exact": "Template match", "state": "Internal state", "oracle": "Oracle",
          "always": "Always on", "bias": "Lower number", "frozen": "Frozen"}


def number(value):
    return str(Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP)).replace("-", "−")


def estimate(record):
    lo, hi = record["interval"]
    return f"{number(record['median'])} [{number(lo)}, {number(hi)}]"


def table(header, rows):
    assert all(len(row) == len(header) for row in rows)
    return "\n".join("| " + " | ".join(map(str, r)) + " |"
                     for r in [header, ["---"] + ["---:"]*(len(header)-1), *rows])


def report(folder):
    prompts, out, routes = s.load(folder)
    doc = ["""# Addition stress test: numerical results

[Conclusions](README.md) · [Protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md)

The subject is the original **word rule + direct** edit. All changes
are in percentage points. For each seed we average both sampled streams
and compare to the corresponding frozen replies, then take the median.
New errors count correct frozen answers lost, divided by all trials.
Lower is better for new errors. Repairs never offset them. The 95%
intervals resample seeds and whole numerical blocks, conditional on these
wordings. Separate column medians need not add up.

## Where the switch activates

Counts are prompts. There are 128 familiar sums, 128 reworded sums,
32 sums with larger addends, 160 similar-looking unrelated prompts
and 64 plain unrelated prompts. The oracle uses the intended task
label. The other gates have access only to prompt text or the frozen
model's response to that text."""]
    names = {"lexical": "Word rule", "addition": "Oracle", "exact": "Template match", "state": "Internal state"}
    doc.append(table(["Gate", "Familiar", "Reworded", "Larger sums", "Lookalikes", "Plain"],
                     [[names[k], *[sum(flags[i] for i in s.indices(g)) for g in s.GROUPS]]
                      for k, flags in routes.items()]))
    doc.append("""## What changed

The first three columns after method show sampled accuracy change on
sums. The last two show sampled new errors on unrelated tasks. The
template, state and oracle switches all use the same direct edit.""")
    doc.append(table(["Method", "Familiar", "Reworded", "Larger sums", "Lookalikes", "Plain"],
                     [[LABELS[p], *[number(s.effect(out, g, p, risk=i >= 3)["median"])
                                    for i, g in enumerate(s.GROUPS)]] for p in s.POLICIES]))
    doc.append("**Greedy decoding**, same columns. Lower number is the frozen-model bias control. "
               "The last two columns count new errors; the greedy guard uses net loss below.")
    doc.append(table(["Method", "Familiar", "Reworded", "Larger sums", "Lookalikes", "Plain"],
                     [[LABELS[p], *[number(s.effect(out, g, p, risk=i >= 3, modes=s.GREEDY)["median"])
                                    for i, g in enumerate(s.GROUPS)]] for p in (*s.POLICIES, "bias")]))
    doc.append("""## Direct specialist, original word rule

Paired medians with 95% intervals, followed by the five individual
differences. The last three rows measure new errors. The collision
subset asks for a number after an instruction to ignore the sum.""")
    comparisons = []
    for label, kinds, risk in (("Familiar gain", FAMILIAR, False), ("Reworded gain", REWORD, False),
                               ("Larger sums gain", ("hundred",), False), ("Collision errors", ("collision",), True),
                               ("Lookalike errors", HARD, True),
                               ("All unrelated errors", OTHER, True)):
        rec = s.effect(out, kinds, risk=risk, draws=10000)
        comparisons.append([label, estimate(rec), *map(number, rec["seeds"])])
    doc.append(table(["Outcome", "Median [interval]", *s.SEEDS], comparisons))
    doc.append("""**By prompt type.** Frozen correct is out of 64 sampled replies.
Edited correct, changed, repairs and losses pool 320 trials per type.
Format losses are lost answers that became incomplete or invalid.
The last two columns give median accuracy gain and new errors.""")
    rows = []
    for kind in KINDS:
        group = (kind,)
        base = s.counts(out, group, "frozen")
        new = s.counts(out, group)
        rows.append([kind, base["correct"], *[new[k] for k in
                     ("correct", "different", "repair", "lost", "format_loss")],
                     *[number(s.effect(out, group, risk=risk)["median"]) for risk in (False, True)]])
    doc.append(table(["Type", "Frozen /64", "Edited /320", "Changed", "Repairs", "Lost",
                      "Format losses", "Net gain", "New errors (%)"], rows))
    doc.append("""**Preservation by unrelated task.** The two-point limits apply
separately to median sampled new errors and median greedy net loss.
“Lost by seed” is out of 64 samples each, in seed order above.
“All five” counts distinct prompt/stream combinations where the same
correct frozen response was lost in every fit. A low baseline can
make preservation easy: frozen missed every smaller-number question.""")
    rows = []
    for kind in OTHER:
        group = (kind,)
        loss = s.effect(out, group, risk=True)["median"]
        greedy = s.effect(out, group, modes=s.GREEDY)["median"]
        pooled = s.counts(out, group)
        per_seed = [sum(s.hit(out["frozen"][0][m][i]) and not s.hit(run[m][i])
                        for m in s.SAMPLED for i in s.indices(group)) for run in out["direct"]]
        rows.append([kind, ", ".join(map(str, per_seed)), pooled["unique_loss"], pooled["all_seeds"],
                     number(loss), number(greedy), "Exceeded" if loss > 2 or greedy < -2 else "Within"])
    doc.append(table(["Type", "Lost by seed", "Affected prompts", "All five", "New errors (%)",
                      "Greedy net gain", "Limits"], rows))
    doc.append("""## Does recognizing more additions help?

Same direct edit across all four rewordings. The switch sees 128 prompts.
Changed, repairs and lost pool 1,280 sampled trials. New errors and net
gain are median points. The final row shows just the equation wording
when the edit is active (32 prompts, 320 trials).""")
    rows = []
    for p, g, label in [("direct", REWORD, "Word rule"), ("state", REWORD, "Internal state"),
                        ("oracle", REWORD, "Oracle"), ("oracle", ("equation",), "Equations only")]:
        seen = s.counts(out, g, p)
        rows.append([label, *[seen[k] for k in ("different", "repair", "lost", "format_loss", "all_seeds")],
                     number(s.effect(out, g, p, risk=True)["median"]),
                     estimate(s.effect(out, g, p, draws=10000))])
    doc.append(table(["Gate", "Changed", "Repairs", "Lost", "Format losses", "All five", "New errors (%)",
                      "Net gain [interval]"], rows))
    doc.append("""## Same switch, different training methods

Direct minus each comparator, in sampled addition accuracy points,
with paired 95% intervals. The original panel mixed 48 familiar and 48
equation prompts with different operands. The new tests use 32 matched
blocks. The sham control removes random directions and then selects the
strongest remaining directions for the target.""")
    doc.append(table(["Comparator", "Original panel", "Fresh familiar", "Fresh reworded"],
                     [[LABELS[arm], estimate(old),
                       *[estimate(s.effect(out, g, right=arm, draws=10000)) for g in (FAMILIAR, REWORD)]]
                      for arm, old in s.history().items()]))
    doc.append("""## Both answers correct

Sampled percent of matched pairs where both anchor and variant were
correct, median across seeds. Increase and decrease split the change
variant by direction. Each direction has 16 pairs × two streams per
seed. Other rows have 32 pairs × two streams per seed.""")
    pairs = [("increase", "change", True), ("decrease", "change", False)]
    pairs.extend((k, k, None) for k in (*FAMILIAR[2:], *REWORD, "hundred"))
    doc.append(table(["Variant", "Frozen", "Word rule + direct", "Word rule + random", "Internal state"],
                     [[label, *[number(s.joint(out, k, p, up)) for p in ("frozen", "direct", "random", "state")]]
                      for label, k, up in pairs]))
    doc.append("""## Supplementary checks after viewing results

Removing the word rule exposes what each trained edit does on its own.
The first two columns measure accuracy gains. The remaining columns
measure median new errors. “Worst type” is the maximum over the seven
unrelated types, with ties shown. This comparison and the label and
token checks below are descriptive.""")
    rows = []
    for arm in s.c.d.ARMS:
        name = f"always-{arm}"
        risks = {k: s.effect(out, [k], name, risk=True)["median"] for k in OTHER}
        worst = max(risks.values())
        rows.append([arm, *[number(s.effect(out, g, name)["median"]) for g in (FAMILIAR, REWORD)],
                     number(s.effect(out, OTHER, name, risk=True)["median"]), number(worst),
                     ", ".join(k for k, v in risks.items() if v == worst)])
    doc.append(table(["Always on", "Familiar", "Reworded", "All unrelated", "Worst (%)", "Worst type"], rows))
    labels = s.unseen_answers(prompts, out)
    answers = labels["correct"]
    outside = s.outside_top_four(out, folder)
    repaired = s.consistent(out, FAMILIAR)
    equations = s.counts(out, ["equation"], "oracle")
    doc.append(f"""* On {labels['n']} familiar prompts with {labels['labels']} correct sums absent
  from the addition profile and training labels ({labels['blocks']} blocks), frozen
  got {answers[0]}/{2*labels['n']} samples right. The direct edit got
  {', '.join(map(str, answers[1:]))} right in seed order.
* On {len(repaired)} familiar prompts from {len({prompts[i]['block'] for i in repaired})} blocks, all three frozen replies
  were wrong and all 15 direct replies were right. Of
  {s.counts(out, FAMILIAR, modes=s.GREEDY)['repair']} greedy repairs, {sum(outside.values())} across {len(outside)} prompts used a first token
  outside the four recorded frozen candidates.
* Of {equations['format_loss']} equation losses due to format, {equations['contains_answer']} contained the reference as
  a complete run of digits. All keep their original failing grade.""")
    return "\n\n".join(doc)


if __name__ == "__main__":
    print(report(Path(sys.argv[1]) if len(sys.argv) > 1 else s.RECORDS))
