# When identical answers have different consequences

The original learner kept its current answer as its only working bit. An
experimental circuit also learned which event would distinguish two histories
that currently agree. It could then carry one extra bit about that event.
**The extra bit changed both next answers in all 6,696 cases where the
answers had to diverge.** In 14,184 other cases the bit differed but the
correct next answers agreed. Exchanging it changed zero of those answers.

This is a local calibration with simulated switches. The original circuit,
public benchmarks, model and application are unchanged.

[Protocol](PLAN.md) · [Input lock](lock.json) · [Circuit](predict.py) ·
[Experiment](assay.py) · [Grader](grade.py) · [Results](results.json)

## RAW — an example with the actual signals

The input ports are numbered 0 through 3. In the historical example,
the two histories below differ at the second event. Four identical events
follow it. The two runs produce the same six visible answers. The
**seventh** event, port 3 in both runs, exposes the difference.

| Input history | Six visible answers | Hidden bit after six | Required next answer | Experimental | After exchanging hidden bits |
|---|---|---:|---:|---:|---:|
| `111111` | `111111` | 1 | 1 | 1 | 0 |
| `121111` | `111111` | 0 | 0 | 0 | 1 |

The original learner answered 1 in both cases. Cutting the new circuit's
hidden writes made it answer 0 in both. The live swap kept the learned
table, present answer and upcoming event fixed. The [connected replay](results.json)
stores the working states, including resets: the low bit is the answer and
the high bit carries the learned distinction.

## NODES — what was supplied and what was learned

Each fresh fit received final binary outcomes for all 340 words of lengths
one through four. Both learners got the same outcomes in the same order.
The original learner read the words sequentially with a reset and a label
at the end of each. The experimental learner received a fixed input port
for each word's answer. Those port addresses encode the curriculum.
Neither learner received a teacher state, a cue label or a marked event.

The designer supplied the alphabet, reset answer 0, deterministic
three-state bound, examples, representation, search rule and wiring.
The learning algorithm is a small form of finite automaton identification:

1. Collect histories of length at most two by current answer. Within each
   group, find the first event for which both next answers were observed.
2. Use the predicted answer to that event to distinguish histories within
   the group. Encode the initial state as `00`. If the outcomes never
   split, the hidden bit is zero.
3. Take the first representative of each resulting state and use the
   observed consequences of extending it to write its four transitions.
   Freeze the table. During testing only the current state and new input
   select the next state. The training examples are no longer consulted.

The proof that these lessons suffice under the bound is in the
[protocol](PLAN.md#reflect). The circuit learned different criteria:
each of the four events occurred as the selected event for each visible
answer somewhere in the primary panel. One behavior needed no split.
The original learner ended with the same table on every panel member;
the experimental learner wrote 585 different tables.

## REFLECT — where a high score could mislead

The primary panel comprises every behavior consistent with the same 20
short lessons from the earlier retention study. Through length three,
84 outcomes gave 121 distinct transcripts and uniquely identified only
nine of the 585 behaviors. Through length four all 585 were identifiable.

| Predictor | Correct unseen length-five answers / 599,040 | Exact for all finite words / 585 | Complete divergent pairs / 6,696 | Complete agreeing pairs / 6,639,480 |
|---|---:|---:|---:|---:|
| Experimental circuit | 599,040 | 585 | 6,696 | 6,639,480 |
| Original circuit | 533,655 | 1 | 0 | 5,507,440 |
| Experimental, hidden writes cut after fit | 526,474 | 1 | 0 | 5,374,325 |
| Experimental, same ordinary lessons in every task | 533,655 | 1 | 0 | 5,507,440 |
| Look up the last four inputs | 573,441 | 1 | 0 | 6,114,332 |

We enumerated all 3,594,240 six-event pairs differing only at position
two across the panel. In 1,661,544 pairs, the correct answers agreed
at **every** position. Trying all four next events gave 6,646,176
cases. Only 6,696 diverged, from 300 of the 585 behaviors. A classifier
that always predicts “same” gets 6,639,480/6,646,176 right on that
binary classification while missing every divergence. We instead require
**both present answers and both next answers** and score divergence
separately. These cases share histories and rules; they are an enumeration.

On the 6,696 divergent cases the learned hidden bits always differed.
Every exchange transferred both answers. Among agreeing cases, 14,184
also had different hidden bits. These are the informative negative controls.
All their next answers were preserved. The other agreeing cases would
have exchanged equal bits. With only two working bits, once the visible
bit is fixed, swapping the other bit exchanges the entire remaining
working state. The swap localizes the dependency within this design.

### Full class and its limit

The wider census considered 1,062,882 named teachers. Merging unreachable
or behaviorally identical states and canonicalizing state names gave
**676,607 distinct behaviors**: 1 with one state, 240 with two, and
676,366 with three. For each fit, a traversal starting from the reset
pair checked the answers and followed all four inputs from every reachable
teacher/learner state pair. No mismatch occurred. Repeated state pairs
have the same futures, so the finite check covers all finite input lengths.
This is a fresh fit per behavior. The 585-behavior panel is a subset.

The three- and four-state periodic teachers `001` and `0010` both advance
on input 0 and otherwise hold. They agree on all 340 lessons. On `00000`
they require 1 and 0 respectively. The circuit answered 1 for both.
The evidence alone cannot resolve that choice if the larger class is
allowed. The circuit has no uncertainty output.

## SYNTHESIZE — what this test can certify

The new circuit can learn *which* histories require distinct states inside
a designed family. This test can reject an answer-only memory, a short
window, and a learner given another task's outcomes. The new circuit has
a different learning rule, more resources and a structured presentation
of the evidence. Its improvement over the original cannot be attributed
to storage capacity alone. The ablation establishes dependence on the
hidden bit **after** learning.

For another candidate, freeze its learning mechanism, capacities, stimulus
encoding, allowed feedback, evaluation rules and executable first. Withhold
teacher internals. Require all four answers per divergent pair, preserved
agreement on the matched controls, and a causal intervention on the
candidate's proposed memory. Use independently authored tasks with
different structures to test whether the learning rule transfers. General
understanding and independent replication remain open.

### Computational boundary

The original learner uses 60 sites and 30 logical ticks per frame. The
experimental one-time fit uses 10,490 sites, 369 ticks and 10,148 scheduled
copies. Thirty-two additional copies load the reader's memory. The reader
uses 112 sites, 31 ticks and 178 copies per normal frame. A connected
program has 10,602 sites. These are simulation layout counts.

The census used batched Boolean evaluations of the archived two-switch
gates and the reduced action of the addressed pair of bits. Four connected
programs (example, cut, ordinary and periodic) ran on the original per-site
simulator from blank with direct fit-to-memory wires. The original learner's
26,624 frames and 2,720 reader checks are recorded in the results.
The host generated stimuli, simulated clocking, performed interventions
and scored answers. It never chose a predictive state for the learner.

After the frozen comparison, a [separate calculation](recount.py)
enumerated minimal machines directly in first-visit order, reconstructed
the expected circuit tables from teacher states and counted matched
histories by propagating pairs of teacher states. It reproduced the
[fit digest and counts](recount.json). A [wire replay](wires.py) clocked
the scheduled site pulses across 585 lanes, checking 23,400 training
outputs, 12,778,740 ordinary frames and 9,584,640 final frames with a
flipped memory bit. The [swap counts](wires.json) matched. These checks
share a designer with the experiment.

### Reproduce locally

From the repository root, the [replay tool](../replay_predictive.py)
recreates both frozen directory layouts in a temporary directory. It
checks each generated output against the recorded bytes. Use the locked
Python 3.12.15 or 3.9.6 executable.

```sh
python3.12 -IBS research/cog-to-cogs/replay_predictive.py
```

The [input lock](lock.json) records the exact interpreter binaries as
well as sources. A different binary requires a separately identified
trial. [Python 3.12](receipt-312.json) and [Python 3.9](receipt-39.json)
produced byte-identical results. No third-party package, device, model
or network is required.

| Object | SHA-256 |
|---|---|
| Pre-comparison lock | `fa7a44a3eefda634507da069bcc5be5a1398a3e5b671460343c59250755408f9` |
| Results | `9c2803d18bac7a3b57aece08cb5795f3dc5125724b1a074619d699cf6f8ce99c` |
| All canonical teachers, tables and selected events in key order | `7168a895e6b9dd69f15bc7e40a3c7af87cb9f7aa2e2d58f78c48006f5e29b47f` |
