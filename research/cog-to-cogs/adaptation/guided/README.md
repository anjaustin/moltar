# Does structural guidance improve TinyLoRA on LFM2.5-350M?

[Protocol](PROTOCOL.md) · [Frozen inputs](freeze.jsonl) ·
[All eight methods](RESULTS.md) · [Structural measurements](STRUCTURE.md) ·
[Reproduction](REPRODUCE.md)

**Decision: stop at exploratory P2.** The combined guided projection
(A6) beat random directions on the same blocks (A3) by a median
**2.34 percentage points** on sampled transfer. The paired 95% interval
was **−4.69 to +9.38**. Four seeds favored A6. The median paired gain
was zero on greedy transfer and on sampled development. A6 also lost
3.13 points on the retention panel relative to the frozen model.

Guidance found directions where small edits strongly affected reference
probabilities. The advantage in generated answers was uncertain and
concentrated in one task. The [decision rule](PROTOCOL.md#optimization-and-decision)
required at least three points over A3, a positive lower bound, positive
greedy and development gains, and at most two points of retention loss.
Only the positive median comparisons against the frozen model and the
fully randomized control passed. We left the P1 reserves unscored and
made no merged model, deployment or changes to production weights.

## Matched comparisons

The score columns count correct answers out of 64 transfer questions.
Each sampled entry averages two independent pass@1 streams.
We subtract **within each training seed** before
taking the median. The two arms' separate medians can give a different
answer. All changes below are percentage points.

| Seed | A3 sampled | A6 sampled | Difference | A3 greedy | A6 greedy |
|---|---:|---:|---:|---:|---:|
| 101 | 29.5 | 32.5 | +4.69 | 29 | 31 |
| 103 | 32.5 | 33 | +0.78 | 34 | 34 |
| 107 | 32 | 33.5 | +2.34 | 34 | 32 |
| 109 | 31.5 | 35 | +5.47 | 29 | 35 |
| 113 | 32 | 31 | −1.56 | 34 | 32 |

| A6 minus reference | Median | Paired 95% interval | Repaired | Regressed |
|---|---:|---:|---:|---:|
| **Transfer, A3** | **+2.34** | **−4.69 to +9.38** | **49** | **34** |
| Transfer, frozen | +8.59 | −0.78 to +17.97 | 76 | 21 |
| Transfer, A7 random directions and sites | +3.13 | −5.47 to +12.50 | 57 | 37 |
| Transfer, A7 guided directions at random sites | +7.03 | −3.91 to +14.84 | 69 | 34 |
| Transfer, A3, greedy | 0 | −7.81 to +10.94 | 26 | 22 |
| Development, A3 | 0 | −4.17 to +4.17 | 7 | 6 |
| Retention, frozen | −3.13 | −28.13 to 0 | 0 | 30 |

The first row was primary. Other comparisons are descriptive. Repairs and
regressions count matched replies pooled across five seeds and two
sampling streams (one for greedy). The same frozen outputs serve all
five comparisons. The [bootstrap](recount.py) resamples seeds and whole
pairs within each task and answer-change condition 10,000 times. The
intervals are conditional on these templates and sampling streams.
The 640 sampled comparisons on transfer cover only 64 different prompts.

## Did answers follow the evidence?

On **conditional rules** A6 improved 47 sampled replies and lost 23
versus A3, a median +9.38 points (interval −4.69 to +21.88). On
**extrema** it improved two and lost 11, a median −3.13 points
(−9.38 to +1.56). Neither arm ever chose the first number in any of
the 320 sampled extrema replies, even though it was correct in 15 of
the 32 questions.

| Sampled transfer, both answers correct | Frozen | A3 | A6 |
|---|---:|---:|---:|
| Extrema, answer must change | 2/16 | 10/80 | 10/80 |
| Rules, answer must change | 1/16 | 4/80 | 9/80 |
| Extrema, answer must stay fixed | 6/16 | 31/80 | 28/80 |
| Rules, answer must stay fixed | 8/16 | 43/80 | 49/80 |

A6 chose the first rule output more often than A3 (182 versus 136 of
320 replies). That output was correct on 20/32 questions. When it was
correct, A6 answered **128/200** correctly versus **93/200** for A3. When the
second output was correct, A6 fell to **62/120** versus **73/120**.

On the 80 paired rule trials where the required output flipped, A6 gave the same
reply on both sides **59 times**; A3 did so 60 times. For example, in
transfer items 42–43, “if 94 is less than 75, output 96; otherwise 33”
became “if 68 is less than 75.” A6 gave `96` on all ten trials of the
first prompt and six of the second. It gained four correct replies on
the second prompt but lost three on the first versus A3. It never got
both right. The data are consistent with a change in answer preference.

All 30 sampled regressions against frozen on retention came from
copying labels. In seed order, A6 averaged 14, 9, 14, 14.5 and 8.5
correct out of 16 labels, compared with 15 for frozen. The aggregate
median masks large losses in two seeds. This panel cannot establish
preservation of broader capabilities.

## What the experiment supports

* **H1 — transfer per parameter and compute:** no reliable advantage
  over matched random projections. All transfer replies were complete
  integers. Completion alone cannot explain the sampled difference.
  The [high Fisher arm](RESULTS.md) tied A6 on median sampled transfer
  but suffered a larger retention loss.
* **H2 — recovery of existing behavior:** 17 of 76 sampled repairs
  against frozen were on three prompts that the frozen model already
  answered correctly under another recorded decode. The other 59 were
  on 13 prompts missed in all three frozen decodes. None of those
  prompts became correct across all five seeds and three decodes. Three
  frozen attempts are too few to establish absence of a skill.
* **H3 — locating useful edits:** [guided directions](STRUCTURE.md)
  captured more squared reference gradient than random directions.
  A small edit in the combined space increased the probability of correct
  assignments but reduced it for sums. These tasks pulled the update in
  partly opposing directions. The location comparison with A7-guided
  remained uncertain. A strong local response did not predict reliable
  reasoning gains here.

This was one exploratory setting with synthetic numerical tasks, a single
source, a shared answer format, two transfer templates, and a narrow
retention check. The five seeds vary training order and draws; they share
the profile and evaluation prompts. We did not sweep all layer types or
coefficient budgets, or repeat P1's conventional LoRA arm on these tasks.
No confirmatory or deployment phase was run.

## What changed after the first pilot?

The [original pilot](../README.md) stopped after P1. Only 58 of its 1,152
four-draw groups earned both rewards. This separate exploratory comparison
uses fresh tasks and retains the original decision, grades and reserved
partitions. It uses the same pinned LFM2.5-350M BF16 checkpoint on M4.

We varied the wording on a separate calibration set, then chose one
template per family by counting mixed rewards. Among 16 sum prompts,
7, 1 and 0 groups had mixed rewards across the three templates. For
16 assignment prompts the counts were 8, 6 and 1. The winning phrasings
were direct questions such as “Ignore 28. What is 46 + 20?” and
“Initially Cedar=33, Birch=79. Set Cedar=49, Birch=69. What is Cedar now?”
We retained every problem. Profiling used 96 new prompts. The optimizer
used another 64. No evaluation replies contributed to either step.

Each of eight methods trained 16 shared FP32 coefficients at rank four
on the same 64 prompts, four draws per prompt, 16 steps and five seeds.
The [training code](trial.py) matched the pre-rounding Frobenius norm of
the **whole** update. The [maps](probe.py) differ in which 16 directions
they allow in 64 core entries across four linears. A3 and A6 used the
same attention blocks, 2 and 14. A7 repeated both methods on a random
alternative pair of blocks. A3 therefore shares A6's site selection;
A7-random is the control with both choices randomized.

## How demanding were the new tests?

The 144 evaluation prompts form 72 pairs. Each pair changes one number.
Half require a new answer and half require the model to keep the original
answer. Grading requires the entire integer through EOS. The frozen scores
below count each prompt once per stream. The two sampled streams use
the recommended settings and the same random draws across policies.

| Panel | New task or wording | Sampled correct | Greedy correct |
|---|---|---:|---:|
| Development | Sums in a story with a distractor | 2/48 | 0/24 |
| Development | Revised seating assignments | 48/48 | 24/24 |
| Transfer | Largest or smallest of three numbers | 28/64 | 14/32 |
| Transfer | Choose one of two outputs by a comparison | 27/64 | 16/32 |
| Retention | Copy a label | 30/32 | 16/16 |
| Retention | Integer predecessor | 0/32 | 0/16 |

The frozen model answered `48 + 9 + 38 =` at the cap when Kim packed 48
cards and then 9 more, while Pat packed 38. Changing Kim's first count
to 27 elicited `65`. Both answers failed. The development score averages
a near-floor task and a ceiling task. The retention panel has a similar
limitation: the model had no correct predecessor answers to lose.

The transfer panel also has a positional shortcut. A post-hoc check that
always picks the first candidate for extrema and the first possible
output for rules scores **35/64**: 15 extrema and 20 rules. It solves
11/32 pairs, including only **1/16** where the answer must change.
For example, when `[64, 63, 45]` became `[79, 63, 45]`, the frozen greedy
reply to “which number is the largest?” stayed at `63`. On a rule with
outputs 89 and 86, changing `36 > 49` to `69 > 49` left both frozen
greedy answers at `86`. This is why the pair counts matter alongside
individual answers.
