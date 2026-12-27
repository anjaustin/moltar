# P2: Does guidance beat random directions at the same update size?

This is a new exploratory experiment after the [negative P1 pilot](../README.md).
Freeze this file and [generator](cases.py) before calibration. Keep the
original stop decision, all P1 inputs, and both P1 reserves intact. No
production weights or application inputs. No selection of arms, seeds or
tasks based on evaluation results. This is development evidence only.

## Inputs

Use the [same pinned BF16 LFM2.5-350M, tokenizer and stack](../PROTOCOL.md)
on the M4. One user message, no examples, eager attention, no cache.
All new pairs change one number; half change the required answer. Keep
problem keys disjoint across sets. All replies require the exact decimal
integer through EOS, allowing surrounding whitespace only. An incomplete
answer is always wrong. Use [the P1 checker](../tasks.py).

* Calibration: three phrasings of the same 16 pairs, four independent
  full-vocabulary draws at temperature 1 per prompt, two tokens including
  EOS. For each family pick the template with the most groups containing
  both reward values, breaking ties toward the lower index. Keep all
  problems in the selected template. Never screen individual examples.
* Profiling: 48 new pairs of two-addend sums or updated assignments.
  Optimization: another 32 pairs, same two selected templates. Do not
  fit any feature or select any direction using these optimization rows.
* Evaluation: 24 pairs with novel wording and settings (`dev`), 32 pairs
  in two unseen families (extrema and conditional selection, `transfer`),
  and 16 pairs for literal copying and integer predecessor (`retention`).
  No evaluation input to profiling, sampling calibration or optimization.
  The retention panel is a narrow capability check. It cannot establish
  safety. These small synthetic tests have a common author and format.

## Attribution and projections

Inventory all attention value and output linears. For each of the six
attention blocks use both projections. Use orthonormal frames for the
leading four left and right singular vectors of each weight. Coordinates
are **weight space**: `delta W = U C Vᵀ`. Equivalently absorb inverse
singular scaling into the fixed TinyLoRA maps. Fit no singular vectors.
All arms share one vector of 16 FP32 coefficients across four linears
(two blocks). Require orthonormal maps from 16 to 64 stacked core entries;
measure norms before rounding. No other weights train.

On the **profile only**, label greedy replies as complete-correct or
failed. Record for each example and module:

* `a`: vectorized outer product of the projected output and input at the
  last prompt position. Record the residual output of each of the 16
  blocks at that position for an additional layer diagnostic.
* `g`: derivative of the log probability of the correct integer **and EOS**
  with respect to a zero core. Use independent per-example cores. The
  empirical Fisher `mean(g gᵀ)` uses reference answers, not model draws.
  It measures local sensitivity and is neither a Hessian nor proof of a
  reasoning circuit. Account for this supervised profiling separately.

For each attention block concatenate its two modules. Separately for
`a` and `g`, unit-normalize each row and take the squared distance between
the correct and failed centroids within each family. Use zero for an
absent class. Rank blocks by the sum over features and families, breaking
ties by earlier block. Choose the first two. Report layer separation as a
diagnostic only. After deciding the projections, check how much squared
gradient energy they capture on the separate optimization prompts before
training. This is an oracle diagnostic, never an optimizer input.

Compute eigenspaces in FP64 on CPU. On each selected set of four linears:

| Arm | Fixed directions |
|---|---|
| A3 | Random Gaussian columns followed by QR on the selected blocks |
| A4 | Top 16 eigenvectors of centered activation covariance |
| A5-high / low / mix | Top 16, bottom 16, or top eight plus bottom eight of the empirical Fisher |
| A6 | Top 16 of the equal-weight sum of trace-normalized activation covariance, Fisher, and the sum of outer products of within-family failed-minus-correct mean unit gradients |
| A7-random / guided | A3 / A6 on the same random alternative pair of blocks per seed |

The contrasts separate direction choice on identical blocks (A6 vs A3)
from target choice (A6 vs A7-guided) and a fully random control (A7-random).
Both random projections in a seed use the same coordinate draw. Exclude
only the selected block pair from the random target lottery. Report any
zero components of the combined score.

## Optimization and decision

Run all eight arms for each of five seeds 101, 103, 107, 109, 113. Each
uses the same shuffled 64 prompts per seed, one pass, 16 batches of four,
four on-policy draws per prompt, temperature 1, no vocabulary restriction.
All gold integers are one token. Sample exactly two positions and stop
scoring at EOS. Use the P1 leave-one-out REINFORCE objective. Accumulate
unit ascent gradients with momentum 0.8, normalize the accumulated direction,
and set coefficient norm to `0.6 × step / 16` (zero until the first
nonzero signal). This controls the physical update norm across arms.
Use the final iterate. Share frozen model calls across arms in batches
with independent coefficients, gradients and optimizer state. Give each
arm the same random stream within a seed and the same forward and
backward budget including zero maps on unused blocks. Count profiling
and direction construction, which a standalone random baseline could skip.
Do not infer a speedup from batched timings.

Decode up to eight tokens including EOS with greedy and two independent
recommended sampling streams (0.1, top-k 50, penalty 1.05; seeds 1729,
3733). Record every reply. Use mean pass@1 across the two streams, never
best-of-two. Primary comparison: **A6 minus A3** on transfer, median of
five paired seed differences. Also compare with frozen, both A7 controls
and the component arms. Report both-correct pairs, repairs and regressions,
completion and conditional accuracy. Report per-family results. Resample
training seeds and whole pairs within family × answer-change stratum
10,000 times (seed 48133), using the same sampled pairs and evaluation
streams across arms. Report percentile 95% intervals, conditional on
these templates and sampling streams. All secondary comparisons descriptive.

Proceed toward a separate confirmation only if A6 gains at least 3 points
on transfer versus A3, with a positive lower bound, positive median gains
versus frozen and A7-random, a positive A6–A3 greedy median and a positive
A6–A3 development median, and at most 2 points median retention loss
against frozen. Otherwise stop and record the result. Never score the P1
reserves here. No export to production or claims of transferable learning
from this exploratory comparison.
