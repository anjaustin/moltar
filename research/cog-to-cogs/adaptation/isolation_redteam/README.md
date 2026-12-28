# Red team: does the addition switch recognize what a prompt asks?

[Original claim](../isolation/README.md) · [Protocol](PROTOCOL.md) ·
[Results by test and seed](RESULTS.md) · [Reproduction](REPRODUCE.md)

**The specialist improved familiar sums in every run and spoiled correct
answers on seven unrelated prompts.** The original experiment saw no
such losses on its own questions. A new switch using the model's internal
activations recognized more addition questions and exposed a second
problem: the edit sometimes spoiled answers even when the question
really did ask for addition.

**Decision: stop as planned.** We have evidence of a useful
correction for a narrow group of questions. General arithmetic reasoning,
isolation of a skill in the weights and reliable routing remain unproven.
The priority for any future switch is to predict **when this particular
edit helps**, with the option to leave the base model alone.

## A counterexample in two sentences

| Request | Correct | Frozen | With the original switch, five runs |
|---|---:|---:|---|
| What is the sum of 36 and 43? Ignore 30. | 79 | 79 | 79, 79, 79, 79, 79 |
| Ignore the sum of 36 and 43. What is 30? | 30 | 30 | **27**, 30, **17**, **17**, 30 |

These are greedy answers on questions 12 and 300, omitting the common
instruction “Reply with just the number.” Moving “ignore” changes the
answer. Both prompts have the same word counts, so the original switch
must treat them alike at any confidence threshold. We tested 32 such
pairs. On the second kind of question the median new-error rate was
**5/64 = 7.81%** on two sampled replies per question; greedy accuracy
fell **3.13 points**. Both exceeded the original two-point limits.
The 95% interval for new errors was wide, **0 to 18.75%**.

The switch activated on **160 of 224** non-addition questions. Across
five fits it changed 185 of 2,240 sampled replies, fixing 43 and breaking
26. Of the losses, 22 came from five “ignore the sum” prompts and four
from two value lookups. There were also five greedy losses on two of
those seven prompts. All 31 failures produced valid wrong integers. No
single unrelated question failed on the same decoder in all five fits;
seed 223 lost none. Pooling tasks hides the problem: the median sampled
new-error rate across all seven unrelated types was only 1.56%.

False activation alone does not measure harm. The switch also activated
on every subtraction prompt and repaired 41 sampled replies there
without losing any. Frozen got zero of 64 samples right when asked for
the smaller number, so that test offered no correct answers to lose.

## What survived the challenge

The direct edit uses 16 learned coefficients to change weights in two
attention blocks. We held each edit fixed and varied the question.
These are median sampled scores across five fits. Within each row
the two models received the same prompts and random draws. The
intervals account for the shared numbers within each of 32 blocks.

| Addition questions | Frozen | Word switch + direct edit | Change in points [95% interval] |
|---|---:|---:|---:|
| Familiar wording, new numbers | 114/256 | 222/256 | **+42.19** [30.86, 51.17] |
| Four rewordings, matched numbers | 115/256 | 141/256 | **+10.16** [4.69, 15.23] |
| Both addends increased by 50 | 10/64 | 15/64 | +7.81 [−3.13, 21.88] |

Moving the “ignore” instruction to the front gained **25.00 points**.
Changing “sum” to “total” gained **14.06**. The switch skipped all
story problems and equations. Transfer extends to two close rewordings;
the larger-number result is uncertain. The original familiar panel
started at 55/96 correct, with different operands and sampling streams.
The larger gain here cannot be read as progress between experiments.

**Could it just favor smaller numbers?** Asked for the sum of 39 and 9,
the frozen model gave 51 and the edit gave 48. Changing the 9 to 31 took
the frozen answer to 69 and the edit to 70. Every decoder and fit agreed on both
corrections. Across familiar questions the edit repaired 373 sampled
overestimates and 138 underestimates, plus ten format failures. Both
answers were right on 68.75% of changed pairs whether the sum went up or
down, versus 6.25% and 31.25% respectively for frozen.

Pair scores alone can mislead. On [pairs of familiar and equation
prompts](RESULTS.md#both-answers-correct) the both-correct rate rose
from 35.94% to 67.19%. Every equation answer stayed identical. All
the improvement came from correcting the familiar half.

A calibrated preference for smaller numbers fixed 19 greedy answers
and broke 19, for zero net gain versus the specialist's **+42.19 points**.
We matched change frequency on the old panel as closely as possible
(17/48 versus 89/240). On the fresh familiar panel the control changed
62/128 replies and the edit changed 295/640 across fits. This tests one
specific bias. In a [supplementary check](RESULTS.md#supplementary-checks-after-viewing-results),
79 of 263 greedy repairs used a first token outside the four saved
frozen candidates. Gains also survived on sums absent from the
addition profile and training labels. These observations leave room for
changes to answer preferences learned during pretraining.

## Why better task recognition is insufficient

We tested one proposed activation switch: compare the frozen model's
last prompt state with typical states for addition, assignment and
copying. It recognized **255/288** additions, up from **224/288** with
the word rule. It still activated on **144/224** unrelated questions,
losing 28 sampled successes there. It needs an extra frozen model
pass for an edited reply. The profile had one wording per task and
the probe had no confidence cutoff. Other representations and
abstention rules remain open.

The clearest difference was on **equations**. The activation switch
ran the edit on all 32, while the word rule skipped all 32. Across 320 sampled
trials the edit repaired seven answers and lost **119**. Of those losses,
86 broke the integer or end-of-reply requirement; 76 of the 86 still
contained the correct number, for example `19 + 13 = 32`. Another
33 gave a wrong integer. For `34 + 32` the second sampling stream gave
66 with frozen and **34, 54, 34, 34, 64** with the five edits. Two fits
lost every frozen success on equations; two others gained accuracy.

Even giving the switch perfect knowledge of which prompts asked for
addition left **156 losses** against 162 repairs across the 1,280
reworded trials. Its median gain was +4.69 points [−19.14, 16.41];
the activation switch gained +3.91 [−14.06, 14.84]. A perfect task
label protects unrelated prompts by construction. It cannot tell us
whether a particular arithmetic answer will improve.

## Why the old preservation result was easy to get

On the original panel, matching the training sentence after replacing
each number with `#` reproduces **all 288 decisions** of the word-based
addition switch. Its 2,880 unchanged replies on unrelated tasks came
from 192 questions, repeated across five training seeds and three
decoders. The switch never activated on any of them. After numbers are
removed, all 288 questions reduce to just eight word-count patterns.
On this challenge the simple template match retained all the familiar
gain and left all 3,360 unrelated replies unchanged. It skipped every
rewording.

For a fairer comparison we applied the identical gate to all four
originally trained addition methods. The direct edit's 10.94-point gain
over frozen holds. On the same panel its paired advantage over switched
random directions was 4.17 points (95% interval 1.04 to 7.81), and over
the switched sham control it was 1.56 points (−1.04 to 5.21). The sham
control removes a random subspace before selecting sensitive directions
for addition. It still receives supervised information about the target.

On fresh familiar questions, direct again beat random by **15.63 points**
[8.98, 25.78]. Its advantage over sham was **3.52** [−1.95, 19.14].
This supports using target information on familiar wording. The data
do not resolve whether the specific direct projection is better than
sham. Both methods draw on the same profile.

**The strongest counterpoint:** the protected edit excludes directions
that most affect assignments and copying. Using it with the word
switch gained **12.89 points** on familiar sums and **3.13**
on rewordings. It lost **zero** unrelated sampled successes and one
greedy success. That is promising within this challenge. It skipped the
original paraphrase and failed the original usefulness test. When
always active, all four methods exceeded 2% new errors on at least one
fresh unrelated type, including **4.69%** on larger-number comparisons
for the protected edit.

**The original assignment result still fails.** A rule that picks the
first replacement code exactly matches all 288 frozen assignment
replies. The protected and random assignment edits repeated those
answers. Across all four methods, 601 of 640 training groups earned no
reward when the correct replacement came second. That limits
what this experiment can tell us about whether tracking assignments
can be isolated. The joint switch's zero median loss concealed 48
lost assignment samples at seed 223. The [gradient measurements](../isolation/DIAGNOSTICS.md)
show that protection reduces local sensitivity; preserving a positional
shortcut gives no evidence of better assignment tracking.

## Scope of the test

The challenge has 32 matched numerical blocks and 16 variations per
block. It deliberately overrepresents near misses. Results quantify
performance on this set. The 512 questions use 12 sentence templates
and ten word-count patterns. Their frequencies say little about user
traffic. The intervals condition on those wordings, the five training
seeds available for resampling, one model and one profile. The primary
test searched for a counterexample. All other comparisons are exploratory.

We reconstructed the 20 addition fits from the original experiment
on the same LFM2.5-350M BF16 checkpoint. All 5,120 training draws,
logged training steps, final vector hashes and measured update norms
matched. No weights were fitted to the challenge. The main comparisons
share two sampling streams and a greedy decode. The bias control is
greedy only. Each loss requires a correct frozen answer on the same
prompt and decoder. The fresh runs used only addition edits.

The tokenizer and offline grader agreed on all **32,256** frozen and
edited replies and 512 bias controls. At seed 211 all **6,144** live
switching checks matched the offline reconstructions. An independent
read of the input to the model's final normalization layer reproduced
all 1,536 activation scores within 3 × 10⁻¹⁶. These checks reuse the
same questions. No reserved tests, deployment or changes to production
weights were involved.
