# Can a small edit improve evidence selection?

Exploratory follow-up to the [transit diagnosis](../diagnosis/README.md).
Freeze this design, [generator](boards.py), [collector](experiment.py),
input hashes, optimizer order and labels before any model call on these
questions. No search over prompts, seeds, budgets or stopping points.
Keep failures, earlier evidence, reserves and production models unchanged.
No merge, phone run or deployment.

## Questions

Seed 631749. Each board has three different bus IDs and three different
clock times. Exclude the 280 previous transit keys and the 240 numbers
reserved by the diagnosis. Use disjoint triples of IDs and disjoint
HH:MM values for all 32 training and 48 test boards. Earlier times may
recur. Each board supplies three questions, one per bus, in a random
order. Ask all three again after cycling only the IDs on the lines.
Times stay in exactly the same positions. Every answer must change.
Within each split, half the boards have distinct hours; half share one
hour, so the minute alone distinguishes the answers. In each stratum half
the boards contain exactly one `:00` or `:30` answer, equally often correct
and incorrect as any individual listed time across the three questions.

* Train on 192 simple bus questions, without refusal rules. Test on
  fresh numbers in that wording and a held-out, time-first departure board
  with different instructions (288 turns each). On the latter also move
  whole lines of the original board cyclically while keeping each fact
  true (144 turns). No printed answer choices or assistant prefixes.
* Separately ask one question per test board with the old fallback rules
  on clear, missing and conflicting evidence (48 turns each). Require
  HH:MM, UNKNOWN and CONFLICT respectively. Count unsupported clock times.
* Monitor the other skills with 48 turns each: requested vs ignored intent,
  gate number alone and larger vs smaller number. Use both members of
  each changed pair. These monitors supply no training data.

## Matched interventions

Pinned M4 LFM2.5-350M BF16, rank-four frames in value and output on
blocks 2 and 14. Reconstruct the earlier [fixed extraction projections](../fields/PROTOCOL.md)
before any fitting. Each edit has 16 shared FP32 coefficients. Simultaneous
arms use the same forward batch, reference text, three candidate times,
update count, board sequence and physical weight norm. Let `s` be the
three sums of raw log probabilities of writing each complete printed
time including EOS, under the same unmodified prompt. Each has four
tokens. Score the candidates independently, never append them as a menu.

1. **reference**: maximize the correct sum divided by four using the
   previous direct projection. A new fit on exactly the same boards.
2. **select** (primary): same projection, maximize `log_softmax(s)[gold]`.
   This pits the entire correct time against both other listed times.
3. **shuffled**: same as select but randomly permute the training answer
   indices within each display independently (seed 92300 + fit seed).
   Every position remains a target once per display. Accidental matches
   stay in. Use true answers for all evaluation.
4. **protected**: same objective and labels as select, in the earlier
   projection that excludes leading intent and JSON gradient directions.

For each seed 307, 311, 313, 317, 331, start from zero, shuffle 32 boards
once and take one step per board, accumulating the two three-query versions
equally. Momentum = 0.8 × previous momentum + unit mean objective gradient.
Set coefficients to unit momentum × 0.6 × fraction of steps completed. Use
only the final vector. Verify norm 0.6 within 1e−5 and replay every fit
from zero including step logs and coefficient hashes. No training on
monitors, no routing.

## Evaluation

Compare to simultaneous zero in five-policy batches. Independently run
five unedited copies with the hooks inactive. Require identical zero
controls across fit seeds and check against the unedited run. Investigate
discrepancies before reporting. Preserve parameter hashes. Capture scores
on training as an in-sample check, as well as every test board. Separately
generate greedy replies to all 1,008 test turns, requiring EOS within 24
tokens using the [original strict grades](../fields/panel.py). Report
malformed and unfinished replies as failures.

* **Independent selection**: choose the highest complete score among the
  three clock strings in the prompt. Ties fail. Primary endpoint: on the
  held-out wording, fraction of 144 same-bus pairs correct on **both**
  assignments. Changing the query, whole-board accuracy, per-turn accuracy,
  familiar wording, same-hour and distinct-hour strata, and correctness
  before and after whole-line reordering are additional checks. Report
  direct generation and rank-based answers separately throughout.
* **Joint assignment** (secondary): for each single display, score all
  six one-to-one assignments of the three times to the three queries by
  their sum of `s`. Use the unique best assignment or fail all three on a
  tie. This uses the known one-to-one constraint, three questions and
  nine scored continuations. It may use only the score matrix for that
  display. No answer keys, ID-to-time parser, partner board or other
  wording. Include the frozen version. It cannot detect missing reports.
* Controls: taking one fixed printed position, a query-independent
  assignment, and a literal parser for these formats. The first two
  cannot follow reassigned IDs. The last checks the constructed answers.

## Decision

All changes are medians of paired within-seed differences in percentage
points. **Selection improvement** requires the primary select arm to gain
at least 5 points over frozen on held-out changed pairs, with paired 95%
lower bound above zero, positive median gains over reference and shuffled
on those pairs, positive gains over frozen separately on both hour strata
and familiar pairs, and no median loss on the whole-line reorder pairs.
For **usable generation** also require ≥3 points of greedy gain on the
held-out wording, positive held-out greedy pair gain, ≤2 points each of
new errors on intent, gate and comparison, ≤2 points of extra unsupported
fills, and no more than 2 points lost on refusal accuracy. Apply the same
checks descriptively to protected. The reference, shuffled and joint
controls cannot rescue a failed primary endpoint.

For the primary contrast and descriptive comparisons on the same boards,
use 10,000 paired bootstrap samples (Python Random 85103): draw five seeds
with replacement, then 12 boards with replacement per stratum in the
order `(different, no round time)`, `(same, no round time)`, `(different,
round time)`, `(same, round time)`. Preserve the three questions, both
assignments, wordings and policies together. Use ordered draws 250 and
9,750 for the percentile interval. Synthetic data, five fits, no
multiplicity correction. Stop after this experiment regardless of outcome.
Archive observations, hashes and code; discard temporary tensors and weights.
