# What did direct answer feedback teach the fabric?

**The corrected reader matched 1,796 of 7,983 answers (22.50%) and
every turn in 0 of 500 conversations.** The same design trained on
answers alone matched 1,759 (22.03%). Giving it marked evidence added
37 exact matches on balance. The earlier generator matched 344 (4.31%).

The clearest change was in using evidence. On 1,562 content questions
both the earlier generator and the new reader selected the **same
sentence**, and it contained the normalized answer. The new reader
matched 543 answers; the earlier one matched four. They agreed on
three correct answers. This is a post-run comparison on common inputs
to the answer paths. The two systems use different training objectives,
representations and decision rules.

[Plan](PLAN.md) · [Corrected results](aligned-results.json) ·
[Verification and diagnostics](verification.json) ·
[Original run with timing error](results.json) · [Reproduce](#reproduce)

**How little feedback can change a choice?** The [minimum training
experiment](minimum/README.md) measures isolated one- and two-turn
lessons and the effect of training order on the same validation questions.

## RAW — the paired comparison

Use all 7,199 training conversations (108,647 turns) from
[Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa),
revision `0d9e9952f1ef6e5415492d3d84b5873259137e3c`. Train two
deterministic readers from blank, once each in dataset order. Use the
same 500 validation conversations and the same
[normalization and scoring](../metrics.py) as the [previous experiment](../README.md).
That experiment exposed validation. These are development results on a
single reference per question. We did not use the test split.

The full reader receives each supporting span **after** committing
its reply. The answer-only tape omits all three offset fields on every
turn. Its learner can still locate an answer by matching its tokens.
Both readers receive the same stories, questions and training answers.
For validation, the executable receives only stories and questions.
We froze the readers and scorer, ran all nine conditions, and hashed
the complete replies before scoring them. Later questions are the
recorded human questions, even after a wrong reply.

| Training observation or decision | Full | Answers only |
|---|---:|---:|
| Sentence targets | 107,286 | 69,633 |
| Teach pointing | 69,360 | 69,633 |
| Teach recall | 39,287 | 39,014 |
| Ordered transitions | 156,479 | 137,430 |
| Answers with a nonadjacent transition | 5,911 | 0 |
| Continue or END decisions | 225,839 | 207,063 |
| Exact replies before disclosure | 15,662 | 14,034 |
| Proved cycles before disclosure | 1,739 | 184 |
| Frozen model bytes | 19,238,148 | 18,026,088 |

The training circuit recovered **65,487** content answers occurring
exactly once as whole lowercased tokens within the annotated range.
This counts opportunities to learn. An annotation can touch multiple
sentences, while the reader selects just one.

## NODES — what was supplied and what was learned

The experiment supplies the actions, [features](features.h), alignment
rule and [vote update](votes.h). The fabric learns which alternatives
win and how much each feature contributes. It receives no predefined
lists of subjects, places, destinations or answer words.

1. **Attention.** MEM holds ordered sentences. Every sentence competes
   using question overlap, word rarity, adjacent pairs, position, the
   earlier lexical selector and history. Separate scores for questions
   and replies decay by a right shift. Keep the previous sentence choice
   and turn number. Reset at each new story.
2. **Answer source.** A learned binary decision chooses a stored reply
   or the sentence. Stored replies are complete external answers. The
   longest question prefix with a repeated winning reply supplies one
   candidate; the overall winner is the fallback. No validation reply
   changes the stored answers.
3. **Opening, order and END.** GEN scores every position for the opening.
   After each word it decides whether to stop. If continuing, it scores
   every position in that sentence again, including the current one.
   There is no length cap, retry or output cleanup. After the opening,
   revisiting the same pointer with the same opening and fixed inputs
   proves a cycle for the contextual stopping rule. It receives zero
   credit. Only completed replies contribute private word evidence.
4. **Teaching.** After the commitment, use the first sentence touched
   by the annotation. Prefer a contiguous answer within the marked range,
   then anywhere in that sentence, then an ordered sequence of individual
   positions if all words are available. Otherwise teach recall. The
   answer-only learner takes the first sentence containing a contiguous
   literal match. If none exists it skips attention feedback and teaches
   recall. During training the reply evidence comes from external answers.

For a wrong choice, add the target's active votes and subtract the
winner's. For a wrong binary decision, move its score one vote per
active feature toward the observed action. All local decisions see
the same pre-update weights. Downstream decisions train on the aligned
sentence and positions when available. An upstream error therefore
does not withhold teaching from the rest of the path. This is local
supervision; the reader does not infer its own learning rule.

If the update on turn `t` is `Δt`, its contribution to the sum of
`N` post-turn weight snapshots is `(N − t + 1) Δt` for one-based `t`.
Inference compares those integer sums. Earliest position wins a tie.
Binary ties choose pointing and END. The previous model's probabilistic
word generator is outside this experiment.

### Correction: preserve the decision state through feedback

In [the first implementation](direct.cpp), the code advanced the
previous sentence and turn number after committing a reply but before
recomputing the attention contest for teaching. The contest could have
a different winner. Both readers had this error.

| Original run | Updated a correct choice | Missed a wrong choice | Validation exact |
|---|---:|---:|---:|
| Full | 16,705 | 11,790 | 1,752 |
| Answers only | 10,432 | 7,965 | 1,724 |

[The correction](align.py) moves just those two assignments after
feedback in a separate build. The initial results were already known.
We preserved both original runs, trained from blank again with identical
input tapes, and kept the plan, features, controls and scorer fixed.
All **69,063** wrong labeled full-reader selections and **47,039** wrong
answer-only selections now received updates. All **38,223** and
**22,594** correct labeled selections respectively were left alone.
The tables below use this corrected run.

## REFLECT — where the differences came from

`Exact` covers all 7,983 turns, `Content` excludes yes, no, unknown
and empty references (6,297 turns), `Later` covers 7,483 follow-ups,
and `Evidence` counts matches to the annotated sentence on 7,918
valid turns. F1 is mean token F1 on a 0–1 scale. Every row scored
zero completely correct conversations.

| Validation condition | Exact | Content | Later | Evidence | F1 | Cycles |
|---|---:|---:|---:|---:|---:|---:|
| **Full** | **1,796** | **870** | **1,679** | **3,812** | **0.29851** | **1** |
| Answers only | 1,759 | 839 | 1,639 | 3,554 | 0.28952 | 0 |
| Earlier lexical attention | 1,382 | 459 | 1,271 | 2,078 | 0.22000 | 3 |
| Start at position one | 1,102 | 176 | 1,037 | 3,814 | 0.18999 | 9 |
| Move to adjacent position | 1,796 | 870 | 1,679 | 3,811 | 0.29853 | 0 |
| END from length alone | 940 | 13 | 919 | 3,710 | 0.15360 | 0 |
| Point only | 923 | 892 | 823 | 3,837 | 0.19220 | 2 |
| Disconnect earlier replies | 1,811 | 885 | 1,694 | 3,853 | 0.30167 | 1 |
| Reset all history | 1,661 | 732 | 1,544 | 3,009 | 0.26856 | 1 |
| Earlier generator, seed 1 | 344 | 19 | 336 | 2,781 | 0.05243 | 0 |
| Earlier generator, seed 2 | 344 | 16 | 338 | 2,728 | 0.05150 | 0 |
| Earlier generator, seed 3 | 340 | 24 | 335 | 2,784 | 0.05094 | 0 |
| Earlier generator, seed 4 | 328 | 25 | 323 | 2,753 | 0.04999 | 0 |
| Always “yes” | 874 | 0 | 856 | — | 0.10996 | 0 |

**What did the marked spans add?** Full gained 332 correct answers
and lost 295 against answers alone: **+37**, or 0.46 percentage points.
It got more answers right in 161 conversations, fewer in 124, and
the same number in 215. It gained 579 annotated sentences and lost
321, a net of **+258**. Marked spans also change the pointer targets
and which answers enter recall. This comparison measures the effect
of all those changes together.

**Which read-time interventions mattered?** With the full checkpoint,
replacing learned attention cost 414 exact answers. Always starting at
the first word cost 694. The length-only stopping rule cost 856: the
first pooled END tie occurred at word 59 (one vote each), so every
pointer reply in that condition ran to 59 words. Adjacent order with
wraparound matched the full reader's exact outcomes on every turn and
avoided its one cycle. These interventions change subsequent history;
their effects cannot be added together.

**Which answers came from the passage?** The full reader used stored
answers on 2,005 turns and matched 932. It matched 864 by pointing.
Of its **870** correct content answers, **863** came from pointers.
Removing recall raised correct content answers to 892 while reducing
overall matches to 923. The full reader matched 652/874 yes, 273/745
no and 1/67 unknown references.

**Did history help?** Full gained 225 and lost 90 against reset. With
earlier questions, prior selection and turn number retained, adding
private reply evidence gained 46 and lost 61. It helped select evidence
when the annotation stayed put (1,503 versus 1,466 of 2,888), and hurt
when the annotation moved (1,975 versus 2,053 of 4,479). The planned
full reader remains the primary condition.

In conversation 48, “Where were they headed?” still elicited “on the
water” twice. The full reader selected sentence 8 both times as the
reference moved from sentence 8 to 9. The answer-only reader selected
8 then 9 and missed both exact answers. Across validation, 43 groups
of identical tokenized questions within one conversation required
different normalized answers. The full reader varied the sentence in
32 groups and the words in 31. It matched **7/90** turns in those
groups and got every answer right in **0/43** groups.

## SYNTHESIZE — what this reader can express

The following checks were made after scoring. They do not supply
information to the reader. For a normalized content answer `y`, let
`W(y)` be its set of words, `S` the selected sentence and `R` the
single reply offered by recall. A necessary condition for an exact answer is

```text
normalize(R) = y   or   W(y) ⊆ W(normalize(S)).
```

This follows from the two available actions. Recall emits one complete
candidate; pointing can only emit words in one sentence. Scoring joins
units with spaces. The check verified word membership after normalization
on every sentence. It grants arbitrary order, repetition and stopping.
Passing it does not guarantee the actual policy can form the answer.

| Disjoint outcomes, full reader | Content turns |
|---|---:|
| No single sentence has all words and recall cannot supply the answer | 1,249 |
| Some sentence has all words; the selected one and recall fail the condition | 2,372 |
| The selected sentence or recall passes, but the reply misses | 1,806 |
| Exact reply | 870 |
| **Total** | **6,297** |

Even granting perfect attention, at most 5,048 of these references
pass this test with the frozen answer paths. Allowing access to words
across the entire story would raise the word-availability count to
5,318. That is a bound on availability, with no measured accuracy gain
for such a change.

On **2,562** turns the selected sentence actually contained the
contiguous normalized content answer. The reader matched **865**.
Among the misses, 1,333 pointer replies missed the opening word or had
no normalized first word, 213 continued past the answer, 66 stopped
early, eight diverged after the opening, one cycled and 76 used an
incorrect stored answer.

**Transfer.** Excluding the 35 conversations whose passages occurred
verbatim in training leaves 1,681/7,411 exact replies. Separately,
3,983 normalized content answers were absent from training answers
under both raw and tokenized normalization. Full matched 428 of
these by pointing, answers only matched 400, and the earlier seed-1
generator matched zero. Requiring both an unseen answer and a passage
absent verbatim from training gives 410, 376 and zero of 3,775.
The answer words can still occur in the supplied passage.

**Completion and continuity.** Full matched 1,584 replies literally
before scoring normalization. It emitted no role markers or empty
replies, and 49 replies contained adjacent repeated units. It completed
7,982 turns; conversation 335, turn 10 entered a four-position cycle.
The longest completed reply used 62 units. The longest exact run was
five turns. There were 65 maximal runs of at least three correct
answers including a content answer, versus zero for the earlier
seed-1 reader.

The measurements support learning to select and finish short answers.
The supplied pointer and recall paths constrain what can be expressed.
They do not establish general language generation, reliable tracking
of changing circumstances or coherent interactive conversation. No
production defaults or LFM2 weights changed.

## Reproduce

Use the [archived dialogue run](../README.md#reproduce), including its
exact `responses.json`, `sealed.h`, question tape and seed recordings,
and the [verified parent artifacts](../../../REPRODUCE.md). The scripts
check the parent hashes; a fresh compiler or different parent receipts
can change those hashes. Use the pinned Python 3.12 environment with
PyArrow and `clang++`. From the repository root, use new paths for both
runs. Keep passages, reply logs and models local.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/integration/dialogue/direct
V="$B/dialogue-02"
O="$B/direct-original-repeat"
R="$B/direct-aligned-repeat"
"$P" -IB "$D/learn_direct.py" train "$B" "$V" "$O"
"$P" -IB "$D/learn_direct.py" free "$B" "$V" "$O"
"$P" -IB "$D/score_direct.py" "$B" "$V" "$O" "$O/results.json"
"$P" -IB "$D/align.py" "$B" "$V" "$R"
"$P" -IB "$D/learn_direct.py" free "$B" "$V" "$R"
"$P" -IB "$D/score_direct.py" "$B" "$V" "$R" "$R/results.json"
"$P" -IB "$D/reproduce_direct.py" arithmetic "$B" "$V" "$R" "$R/arithmetic"
"$P" -IB "$D/reproduce_direct.py" cells "$B" "$V" "$R" "$R/cells"
"$P" -IB "$D/attention.py" "$B" "$V" "$R" "$R/attention.json"
"$P" -IB "$D/verify_direct.py" "$B" "$V" "$O" "$R" "$O/results.json" "$R/results.json" "$R/verification.json"
```

The measured runs are `direct-01` and `direct-02`. The [original scorer](score_direct.py)
reproduced the corrected result file byte for byte. [Python replay](attention.py)
reconstructed the 217,294 training selections, all 35,605 averaged
attention weights and the 71,847 validation selections. [The recount](verify_direct.py)
also reconstructed both recall tables and both pooled END distributions.

[Two arithmetic replays](reproduce_direct.py) replaced signed vote
addition and comparison, first with ordinary integer arithmetic, then
with the archived one-bit adder and selector cells. Each reproduced
both models, both training response and feedback logs and all nine
validation files byte for byte. A separate address and undefined
behavior sanitizer build matched all nine validation files. Across
the nine conditions, 71,830 replies ended and 17 cycled.

These are local checks by the same investigator. The switching
simulation still uses host storage, sparse indexing, alignment,
feature construction and scheduling. External replication and human
adjudication remain open.
