# Where did guidance put the update?

The combined projection captured **41.39%** of the squared reference
gradients on sums and **64.33%** on revised assignments. Random directions
on the same two blocks captured **11.75%** and **15.86%**. This measures
local sensitivity of the log probability of the gold integer followed by
EOS. The [answer comparison](README.md) tests what happens when the
adapters have to generate replies.

## Choosing two attention blocks

The profiling sample had 36 correct sums and 12 failures, plus 45
correct assignments and **only three** failures. All 96 greedy answers
were complete integers. Mean joint negative log likelihood in nats was
0.227 on correct sums and 2.057 on failed sums. For assignments it was
0.259 and 2.412. One of the 48 sum prompts happened to have a distractor
equal to the answer. We kept it. This collision never occurred in the
optimization or development sums.

For each attention block, the first two columns measure separation
between correct and failed examples after normalizing each feature vector
to unit length. The selection score adds these columns. The last columns
give the fraction of squared gradients in the block's two full 4×4 cores
before any 16-direction projection. Block numbering starts at zero.

| Block | Activation distance² | Gradient distance² | Score | Profile energy | Optimization energy |
|---|---:|---:|---:|---:|---:|
| **2** | <0.000001 | 0.39523 | **0.39523** | 56.12% | 63.55% |
| 5 | 0.000032 | 0.27535 | 0.27538 | 20.85% | 14.30% |
| 8 | 0.000685 | 0.30554 | 0.30623 | 16.10% | 15.77% |
| 10 | 0.002669 | 0.26282 | 0.26549 | 4.55% | 4.03% |
| 12 | 0.025970 | 0.16757 | 0.19354 | 2.35% | 2.33% |
| **14** | 0.241738 | 0.50520 | **0.74693** | 0.023% | 0.024% |

Removing any single profiling pair left the choice **2 and 14** unchanged
in all 48 recalculations. Together they ranked fifth of 15 possible
block pairs by gradient energy on both panels. Block 14 gave the
strongest separation despite accounting for very little of the total
squared gradient. Unit normalization lets a small gradient contribute
fully to the separation score. A feature that identifies a failure can
still be a poor place to change the answer.

The residual at the last prompt position was most separated at the final
block, 15, for both tasks (0.0940 and 0.0674 respectively). This
diagnostic did not participate in the choice of blocks.

## Choosing 16 directions

For each family the denominator below is the sum of squared gradients
across **all 12 candidate linears** on its 32 optimization prompts. The
numerator is the sum after projecting onto 16 orthonormal directions.
Every map was fixed before computing these diagnostic gradients. Entries
average over the five seed assignments; the main guided maps are shared
across seeds. Overlap is with A3 for the same seed, on a scale from zero
(orthogonal) to one (identical span).

| Map | Sums | Revised assignments | Mean overlap |
|---|---:|---:|---:|
| A3 random | 11.75% | 15.86% | 1.000 |
| A4 activation | 1.37% | 0.38% | 0.249 |
| A5 high Fisher | 47.01% | 65.09% | 0.243 |
| A5 low Fisher | 0.026% | 0.007% | 0.248 |
| A5 mixed | 44.93% | 64.65% | 0.240 |
| A6 combined | 41.39% | 64.33% | 0.249 |
| A7 random map, random sites | 10.12% | 10.20% | 0.121 |
| A7 combined map, random sites | 35.36% | 38.58% | 0.046 |

On blocks 2 and 14 the top 16 activation directions accounted for 99.86%
of the profile activation variance. The top 16 empirical Fisher directions
accounted for 99.89% of the profile squared gradient within these blocks.
All three trace-normalized components of A6 were nonzero for every site
pair used. The Fisher alone captured the most gradient energy on both
families. This quantity discards signs: two inputs can have large
projections and prefer opposite edits.

The random sites, in seed order, were (8, 12), (10, 12), (2, 12),
(5, 8) and (2, 5). The two A7 controls share sites within a seed.
The reference gradients use supervised labels and include the EOS term.
They describe only the chosen SVD frames, prompt distribution and local
objective. The [stored probes](records/probes.jsonl) and
[reconstruction script](diagnostics.py) allow independent inspection
without loading the model.

## What happened when we applied a small edit?

For this [secondary experiment](INTERVENTION.md) we projected the mean
profile gradient, scaled it to norm 0.05 and applied that same edit to all
64 optimization prompts. We also tested its negative. The score is the
change in log probability of the reference answer through EOS, in nats,
relative to the unedited model. “Predicted” is the first-order estimate
for the positive edit. The midpoint of the two observed changes would be
zero for a linear response. These values average the five map assignments;
there were 20 distinct maps, including only one A6 map.

| Map | Predicted | Positive edit | Negative edit | Midpoint | Positive: sums | Positive: assignments |
|---|---:|---:|---:|---:|---:|---:|
| A3 | +0.0461 | +0.0512 | −0.0424 | +0.0044 | −0.0047 | +0.1070 |
| A4 | +0.0023 | +0.0038 | +0.0062 | +0.0050 | −0.0141 | +0.0218 |
| A5 high | +0.0908 | +0.0731 | −0.0467 | +0.0132 | −0.0103 | +0.1566 |
| A5 low | <0.0001 | −0.0079 | −0.0074 | −0.0077 | +0.0078 | −0.0237 |
| A5 mixed | +0.0909 | +0.0932 | −0.0630 | +0.0151 | −0.0135 | +0.1999 |
| A6 | +0.0909 | +0.0709 | −0.0870 | −0.0080 | −0.0405 | +0.1824 |
| A7 random | +0.0371 | +0.0341 | −0.0282 | +0.0030 | −0.0074 | +0.0756 |
| A7 guided | +0.0686 | +0.0674 | −0.0634 | +0.0020 | +0.0022 | +0.1326 |

The positive A6 edit increased the reference probability for **28/32
assignments** and **10/32 sums**. Its aggregate gain came entirely from
assignments. On the two selected blocks, the cosine between the families'
mean gradient vectors was −0.60 on the profile and −0.42 on the optimization
set. The assignment gradient was also larger: mean-vector norms were
2.91 versus 1.25 on the profile and 4.16 versus 0.74 on the optimization
set. Within each family the two sets were more consistent (cosines 0.99
and 0.76 for assignments and sums).

The two tasks pull a shared update in partly opposing directions. Even an
edit that improves the average probability can harm arithmetic. This is
a possible explanation for the discrepancy between sensitivity and task
performance. The diagnostic uses a supervised one-step edit with a much
smaller norm than the final reward-trained policies. It cannot identify
the cause of their scores. The measured departures from linearity also
include the effects of BF16 rounding.
