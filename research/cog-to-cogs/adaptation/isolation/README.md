# Can a tiny edit improve one skill while preserving others?

[Protocol](PROTOCOL.md) · [All methods and seeds](RESULTS.md) ·
[Projection and routing diagnostics](DIAGNOSTICS.md) · [Reproduction](REPRODUCE.md)

**We could improve addition for a familiar wording and leave other
tasks unchanged. The improvement did not carry over to a different
way of asking.** The switch raised sampled addition accuracy by a
median **10.94 percentage points** across both wordings, with a paired
95% interval of **+4.69 to +18.75**. It activated on half the sums
and skipped every paraphrase. Training on revised assignments produced
no median improvement.

**Decision: stop.** No method passed all the predeclared usefulness and
preservation checks. The addition result was a secondary finding. We
kept the original thresholds, including a two-point limit on new errors
for each unrelated task. No adapter was merged or deployed.

| Training task and method | Target gain | Same wording | Reworded | New errors on copying |
|---|---:|---:|---:|---:|
| Assignments, direct | 0.00 | 0.00 | 0.00 | 6.25 |
| Assignments, protected | 0.00 | 0.00 | 0.00 | 3.13 |
| Assignments, switched direct | 0.00 | 0.00 | 0.00 | 0.00 |
| Addition, direct | −9.90 | +21.88 | −41.67 | 3.13 |
| Addition, protected | +4.69 | +8.33 | +1.04 | 2.08 |
| Addition, random | +7.81 | +14.58 | +1.04 | 6.25 |
| Addition, switched direct | **+10.94** | **+21.88** | 0.00 | **0.00** |

Entries are median paired differences or new-error rates in percentage
points against the frozen model. The sampled target score averages two
streams over 96 questions, 48 per wording. Each column takes its own
median across five training seeds. See [all results](RESULTS.md) for
the greedy scores, both controls, switches, intervals and individual seeds.

## What we tested

This exploratory follow-up to [P2](../guided/README.md) used
LFM2.5-350M BF16. We trained the model to track revised assignments
while trying to preserve addition and copying. We then reversed
assignments and addition. A fourth task, comparing two numbers, stayed
outside every protection mechanism.

We tried two ways to limit interference:

1. **Restrict the edit.** Measure where the target and the other skills
   are sensitive, exclude the strongest directions of the other skills,
   and train in the space that remains. Compare against a direct target
   edit, removal of the same number of random directions (sham), and
   a random projection. Each fit trained 16 numbers in the same two
   attention blocks, with the same update norm and training budget.
2. **Switch the edit on by prompt.** A fixed word-based classifier chose
   whether to activate a trained specialist or leave the model alone.
   We tested direct and protected specialists separately, then both
   direct specialists together. The joint version stores 32 trainable
   numbers and uses at most 16 per question.

The primary outcome counts **new errors**: questions the frozen model
got right under the same decoding conditions that an edit got wrong.
We divided by all replies in each protected family, then averaged the
two rates equally. Fixing one answer cannot cancel breaking another
on this measure. The primary estimate subtracts the protected rate
from the direct rate within each seed, then takes the median. Positive
values mean protection prevented more errors than it introduced.

The [decision rule](PROTOCOL.md#readout-and-decision) also required a
useful target gain: at least three percentage points with a positive
lower bound, positive greedy and paraphrase gains, and improvement on
pairs where one number changes the required answer. Each other task
had a two-point limit for both new errors and net greedy loss.

## Primary result: revised assignments

Restricting the edit reduced new errors on addition and copying by
**2.34 points** relative to the direct edit. The paired 95% interval
was **0.00 to 71.61**. The five reductions were 1.56, 70.57, 2.08,
11.72 and 2.34 points. A single seed, 223, explains the wide upper
tail: the direct and sham edits each failed to generate a valid integer
on **all 864** evaluation replies. We kept both failures. Protection
reduced new errors by 8.07 points versus sham.

The protected edit reproduced every frozen assignment answer across all
five seeds and all three decodes. Both it and the random projection
kept choosing the first replacement every time. When Oak's value came
second, **601 of 640** four-draw training groups across the four methods
earned no reward. Only 39 supplied any learning signal for those hard
cases. The direct edit repaired 11 sampled assignment replies, all on
the training wording in one seed, and lost 96 in the failed seed.

The [profile measurements](DIAGNOSTICS.md) explain one constraint:
excluding directions that affected addition and copying left just
5.67% of the squared assignment gradient in the candidate space.
This restriction greatly reduced sensitivity to the other tasks, but
also left little scope for changing the target behavior.

## Reverse result: addition

**Switching on the direct specialist** raised median sampled accuracy
from 132/192 (68.75%) to 153/192 (79.69%). Across seeds it repaired
112 sampled answers on 18 prompts and lost none on 960 addition trials.
On greedy decoding it repaired 54 and lost one. All 2,880 answers to
other tasks matched frozen, as did all
720 reworded addition replies. The fixed router recognized only one of
the two addition wordings. It kept an unstable edit away from prompts
where that edit often broke the answer format.

For example, these two fresh questions changed one addend. The frozen
model was wrong in all three decodes. The switched specialist was right
in all five seeds and all three decodes:

| Prompt, omitting the common answer instruction | Frozen | Switched |
|---|---:|---:|
| What is the sum of 21 and 44? Ignore 5. | 85 | 65 |
| What is the sum of 21 and 49? Ignore 5. | 84 | 70 |

Nine prompts (eight distinct sums) were repaired on all 15 trials.
The median gain on changed-answer pairs, requiring both answers right,
was **22.92 points** across both wordings. In a descriptive check,
104 of the 112 sampled repairs corrected overestimates. Of 177 changed
answers, 157 moved downward. A change in preferred answers could explain
part of the gain. This is limited evidence for improved addition within
one template.

**Leaving the same direct edit on** lost 194 previously correct sampled
answers on the reworded sums. Of those, 161 became incomplete or invalid.
The edit also caused 198 new assignment errors across the five seeds.
The joint switch inherited the assignment specialist's failure at seed
223, losing 48 sampled assignment answers. Its median hides that cost.

**The always-on protected edit** improved sampled addition in every seed:
median **+4.69 points** (95% interval **+1.56 to +9.38**), greedy
**+3.13**. It repaired 47 sampled answers and lost none on addition.
All five paraphrase repairs came from one question, `26 + 44`, on one
sampling stream. The frozen model already answered it correctly on
the other stream and greedily.

The protected edit lost 3, 3, 2, 2 and 2 previously correct copying
answers out of 96 per seed. The median **2/96 = 2.08%** exceeded the
2% limit. All 12 losses came from three prompts. Ten repairs elsewhere
on the copying panel almost masked this regression in net accuracy.
The random projection gained more on addition but caused 6.25 points
of new copying errors. The paired reduction in new errors across
assignments and copying versus direct was **2.34 points** (95% interval
**−0.52 to +29.69**). The reverse comparison also failed the static
isolation criterion.

## Scope and cost

The 40 fits used 10,240 training draws and 640 optimizer batches. Of
2,560 groups, 660 had mixed rewards; 440 batches had nonzero gradients.
Every measured final weight update had norm within 0.000001 of 0.6.
The [24 records](records/records.sha256) cover 35,424 evaluation replies
including frozen: 21,299 correct, 10,933 wrong integers, 2,558 truncated
and 634 invalid completions. No reply triggered the repeated-span check.
Switched policies reuse complete replies and add no observations to
these totals.

On the M4 the wording screen took 19.36 s, profile gradients 5.53 s and
projection construction and saving 0.012 s. Four policies shared each
of ten training and evaluation runs. Median group times were 69.42 s
for training and 142.99 s for evaluation. The processes overlapped;
individual evaluation times ranged from 83 to 1,461 s. These timings
include contention and do not measure standalone inference speed.

## Reliability checks

* The frozen base matched the earlier checkpoint, parameter hashes and
  singular-vector fingerprints. Zero edits reproduced all 864 baseline
  replies at each of four batch positions. All live runs checked the
  frozen parameter hashes at exit.
* Fresh model loads reproduced the four assignment methods at seeds
  211 and 223, including both [format failures](DIAGNOSTICS.md#when-did-the-answer-format-break).
  All 2,048 training draws, logged gradient norms, eight coefficient
  vectors, physical update norms and 6,912 evaluation replies matched.
  The tokenizer and grader also reproduced all 1,280 screening records
  from their token IDs.
* At seed 211, applying the single-specialist switches live reproduced
  all 3,456 replies obtained by selecting complete responses offline.
  The [reconstruction](verify.py) uses the route determined from the
  prompt and the same per-position sampling stream. The joint switch
  combines those direct specialists offline.
* We reconstructed the 40 projection assignments from the saved
  gradients. A separate singular value decomposition reproduced the
  reported leave-one-pair-out estimates to the displayed precision.
* An independent regrade and 10,000 paired resamples from the token
  records reproduced the primary and reverse intervals and both
  highlighted addition estimates.

All prompts are synthetic, with a shared integer-answer format, two
wordings per target and the same 288 evaluation questions across seeds.
Sampling used two streams per question. The intervals resample seeds
and whole question pairs within each family, wording and change
condition. They do not account for choosing a different model, profile,
prompt generator or set of tasks. The earlier P1 reserves and production
model were outside this experiment.
