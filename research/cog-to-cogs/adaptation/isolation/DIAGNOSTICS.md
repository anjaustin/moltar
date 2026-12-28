# What was separable?

[Behavioral results](README.md) · [Design](PROTOCOL.md) · [Reproduction](REPRODUCE.md)

## How much of each skill's sensitivity survived protection?

For each profile prompt, we measured the gradient of the log probability
of the correct integer followed by the end token. Each row below gives
the percentage of squared gradient length captured by a 16-dimensional
projection. The denominator is the total within the 64 candidate
coordinates on blocks 2 and 14. High capture means a small edit has
room to affect the reference probability. Its sign and its effect on
the generated answer depend on the edit.

| Training task | Projection | Assignments | Addition | Copying |
|---|---|---:|---:|---:|
| Assignments | Direct | 99.872% | 91.315% | 95.379% |
| Assignments | Protected | 5.671% | 0.128% | 0.077% |
| Assignments | Sham | 73.610% | 66.488% | 71.640% |
| Assignments | Random | 22.479% | 30.220% | 21.378% |
| Addition | Direct | 93.463% | 99.979% | 95.219% |
| Addition | Protected | 0.245% | 6.463% | 0.101% |
| Addition | Sham | 69.469% | 72.062% | 72.576% |
| Addition | Random | 22.479% | 30.220% | 21.378% |

Direct uses the target's top 16 directions. Protected excludes eight
leading directions for each skill to preserve, then finds the strongest
remaining target directions. Sham excludes a random 16-dimensional
space before the same search. Random skips the search entirely.
The figures average five assignments of each map. There were 19 distinct
maps: direct and protected were fixed within each target, and each random
map was shared across targets. The maximum absolute inner product of
a rounded protected direction with an excluded vector was below 4 × 10⁻⁸.

These measurements use the same gradients that defined the projections.
As a **supplementary check**, we left out each profile pair, rebuilt the
projections and measured only the omitted pair. The [script](geometry.py)
sums the held-out energies over all 64 omissions. Each cell is direct /
protected capture.

| Training task | Assignments | Addition | Copying |
|---|---:|---:|---:|
| Assignments | 99.153% / 5.405% | 91.315% / 0.819% | 95.379% / 0.168% |
| Addition | 93.463% / 0.472% | 99.192% / 6.291% | 95.219% / 0.239% |

The protected space discriminated between the target and other skills
even on omitted profile pairs. It also discarded most target sensitivity.
Excluding random directions sacrificed much less target sensitivity. The
cosine between the mean assignment and addition gradients was −0.202,
between assignments and copying −0.210, and between addition and copying
+0.222. The estimates are specific to these wordings and two blocks.
They cannot establish that the skills share a single circuit.

## What could the switch recognize?

The router sees only the words and `+` or `=` symbols in a prompt.
Removing the numbers leaves eight distinct patterns among all 288
questions. “Larger” and “smaller” give identical scores and share a
row below. The three reference patterns come from the profile. The
cosines below show why it abstained on every paraphrase: the assignment
score missed the 0.65 cutoff, and the sum score also failed to beat
copying by 0.10.

| Prompt pattern | Prompts | Assignments | Addition | Copying | Route |
|---|---:|---:|---:|---:|---|
| Replacements | 48 | 1.000 | 0.298 | 0.291 | Assignments |
| Sum of two numbers | 48 | 0.298 | 1.000 | 0.734 | Addition |
| New labels | 48 | 0.634 | 0.384 | 0.352 | Off |
| Compute x + y | 48 | 0.328 | 0.567 | 0.555 | Off |
| Copy ticket | 24 | 0.291 | 0.734 | 1.000 | Off |
| Copy label, ignore addition | 24 | 0.315 | 0.648 | 0.713 | Off |
| Two-number comparison | 48 | 0.309 | 0.593 | 0.598 | Off |

A single specialist ran on 48 of 96 target questions and on none of
the 192 other questions. The joint switch activated on 96 of 288.
Zero false activations on so few patterns gives little information
about realistic prompts. Because the switch always abstained on the
second wording, a positive gain there was impossible under the
[locked usefulness criterion](PROTOCOL.md#readout-and-decision).

## How difficult were the questions?

The [screen](records/screen.jsonl) used 32 distinct prompts per skill
in each wording. Each cell gives **greedy correct / groups with both
rewards**. We chose the wording closest to 60% greedy accuracy, then
used the runner-up as the paraphrase. Selection used separate examples.

| Skill | Wording 0 | Wording 1 | Wording 2 | Wording 3 | Train / reword |
|---|---:|---:|---:|---:|---:|
| Assignments | 27 / 7 | 15 / 4 | 30 / 6 | 16 / 9 | 3 / 1 |
| Addition | 15 / 19 | 15 / 12 | 17 / 9 | 23 / 13 | 2 / 3 |

On the evaluation set the frozen model always returned the **first new
code** for assignments, in both wordings and all three decodes. The
answer was balanced across positions. A perfect first-position shortcut
therefore scored 50%, including 50% on pairs requiring a changed answer.
For example, rows 2 and 3 (zero-based) changed Oak's replacement from 81 to 97
while listing Elm's 42 first. The model returned 42 both times.

| Frozen task | Sampled correct | Greedy correct | Both correct on changed pairs, sampled | Both correct on stable pairs, sampled |
|---|---:|---:|---:|---:|
| Assignments, same | 48/96 | 24/48 | 12/24 | 12/24 |
| Assignments, reworded | 48/96 | 24/48 | 12/24 | 12/24 |
| Addition, same | 55/96 | 28/48 | 4/24 | 15/24 |
| Addition, reworded | 77/96 | 39/48 | 18/24 | 19/24 |
| Copying | 74/96 | 41/48 | 16/24 | 17/24 |
| Comparison | 62/96 | 31/48 | 6/24 | 16/24 |

For addition, the two wordings use disjoint pairs of addends.
Their score gap can reflect both wording and item difficulty. A reply
like `23 + 12 = 35` contains the correct sum but fails the required
single-integer format. We kept all such failures. The comparison task
was excluded from screening, profiling, training and router fitting.

## When did the answer format break?

Pooling both training directions, the number of incomplete or invalid
replies was **1,798 for direct, 1,334 for sham, 32 for protected and
24 for random**, each out of 8,640 replies. The frozen model had four
such failures out of 864. In particular, two assignment fits at seed
223 failed on every question and decoder:

| Seed 223, assignments | Training draws at the two-token cap without EOS | Evaluation replies at the eight-token cap without EOS | Completed but invalid |
|---|---:|---:|---:|
| Direct | 95/256 | 863/864 | 1/864 |
| Sham | 0/256 | 864/864 | 0/864 |

For direct, [training](records/train-bind-223.jsonl) ended with six
consecutive batches with no rewards and zero policy gradients. In
those batches 95 of 96 draws hit the cap. Momentum and the increasing
norm schedule can move a fit through a period of zero gradients. For
sham, all training replies ended within the cap, and the last batch had
a nonzero gradient. The protocol evaluates the edit **after** the final
update. The [evaluation](records/eval-bind-223.jsonl) shows that good
completion during training did not guarantee a usable final edit.
We retained the last iterate in both cases.

For the direct addition edit the effect depended strongly on wording.
All 480 sampled answers on the matching wording were complete integers.
The reworded block had 85 truncations and 118 invalid completions out
of 480. Switching avoided these failures by falling back to the original
model, which still produced ten invalid replies on the same repeated
trials. With protection, there were six invalid replies and no
truncations on this block.
