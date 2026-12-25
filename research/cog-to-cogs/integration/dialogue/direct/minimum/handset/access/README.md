# Do the eight first-turn votes help on follow-ups?

**The phone recovered both “ducklings” and “favorite” while keeping
history.** It matched 90 of 7,983 CoQA answers when one copy of each
learned preference read the current question and the other read the
conversation. The same 868-byte checkpoint matched 68 under the
original rule and 87 with history reset. The change recovered 27 of
34 answers that history had cost, and preserved nine of the 15 that
history had helped. No run answered a whole conversation correctly.

[First plan](PLAN.md) · [Results](results.json) · [Verification](verification.json) ·
[Margins](margins.json) · [Second plan](VIEWS.md) · [Results](views.json) ·
[History controls](RAILS.md) · [One-bit replay](rails.json) ·
[Previous measurements](../README.md#why-retaining-history-changed-the-answer) ·
[Reproduce](#reproduce)

## RAW — the paired experiment

The Moto G Power 5G (2023) trained the corrected reader from blank on
one real CoQA turn about a library. We used the same 500 development
conversations, 7,983 questions and single-reference scoring as the
[minimum training study](../../README.md). Only the training answers
were available to the handset. The primary comparison kept normal
history, including earlier questions and the reader's own replies.

The first experiment asked whether a preference learned at the start of
a story remains useful later. The second followed an observed failure:
what if the signal being read has also changed? Both used the same
development questions, already familiar from earlier experiments. A
separate set of training lessons tests sensitivity to the lesson. The
questions do not provide a fresh evaluation of these design choices.

## NODES — read the vote at the current feature value

The eight votes form four signed contrasts. Each contrasts two values
of one signal: sentence position, overlap with the question, accumulated
question evidence or agreement with the supplied lexical selector. In
each case the learner already has another vote of the same sign at an
address that does not require the start of a conversation.

On the first turn the two votes always fire together. On later turns
one falls silent. The [phone implementation](access.cpp) combines the
two weights at the address that remains accessible. Each input still
supplies the *current* feature value, including any change to question
evidence or the lexical selector. Earlier replies and questions continue
to accumulate separately. The opening, ordering and stopping rules stay
fixed. The 24 attention entries become 16, with four weights of each
value −2, −1, +1 and +2. The 26 opening weights stay intact.

The [independent implementation](crosscheck.py) keeps the original
weights and changes which addresses are queried. It checks the two
implementations against each other on entire reply files, including
sentence and word positions. The comparison is specific to training
from blank on one turn. When multiple turns have trained different
contexts, the weights at those addresses can differ.

### Two readings of the same question

For sentence `i`, let `C` be its evidence from the current question,
`Q` the accumulated external evidence and `A` the private reply
evidence. The [passage reader](../../../../paths.h) sums one rarity weight
per distinct shared word. After a new question arrives and before its
answer is issued:

```text
Q[i] = floor(previous Q[i] / 2) + C[i]
A[i] = floor(previous A[i] / 2)
live selector    = first maximum of Q + A
current selector = first maximum of C
```

With no positive evidence the selector nominates no sentence. After
the decision only the generated word contributes to `A`. The
[second phone reader](views.cpp) forms both readings inside the
reader. Neither uses previous reference answers. At a follow-up the
contribution of a paired contrast `w` is:

| Readout | Contribution |
|---|---|
| Original | `w[live]` |
| Both copies read accumulated evidence | `2 w[live]` |
| Split | `w[live] + w[current]` |

The argument of `w` is the **feature value** for that sentence. For
question evidence this is bit width; for selection it is a match bit.
Position and overlap are identical in both readings. When the two
selectors nominate different sentences, the signed lexical votes cancel
on the two nominees. Other sentences receive the non-match weight twice.
When the selectors agree, both votes reinforce the same preference.
All three rules have the same scores at the start of a story.

## REFLECT — what changed on the phone

The library lesson came from CoQA training turn 2 and supplied only the
answer. The evidence column counts matches to the annotated sentence
among 7,918 annotated questions. Gains and losses use the original
compact reader as the reference. “Recovered” and “kept” track the 34
and 15 follow-ups identified in the [earlier analysis](../followups.json).
Every row includes the same ten correct first turns.

| Readout | Exact | Evidence | Gained | Lost | Recovered / 34 | Kept / 15 |
|---|---:|---:|---:|---:|---:|---:|
| Original with history | 68 | 2,115 | 0 | 0 | 0 | 15 |
| Only the lexical pair restored, both live | 85 | 2,524 | 23 | 6 | 16 | 14 |
| All four pairs restored, both live | 77 | 2,255 | 12 | 3 | 11 | 14 |
| All four, split question evidence only | 80 | 2,377 | 15 | 3 | 13 | 14 |
| All four, split lexical selection only | 83 | 2,352 | 22 | 7 | 19 | 9 |
| All four, split both signals | **90** | 2,487 | 29 | 7 | 27 | 9 |
| Reset at every question | 87 | 2,318 | 34 | 15 | 34 | 0 |

Of the 90 correct answers, 80 were follow-ups, 88 were content answers
and 28 met the [strict unfamiliarity criterion](../../README.md).
Compared with reset, the split gained 11 and lost eight. It changed
2,401 words compared with ordinary history; 27 stories improved and
six worsened. The full 95-vote reader was a separate control: restoring
the four pairs with both copies live moved it from 73 to 79 (+8, −2).

### Why the two answers differed

| Conversation 450 | Ordinary history | Both copies live | Split | Reset |
|---|---|---|---|---|
| Turn 2 | water | ducklings | ducklings | ducklings |
| Turn 10 | the | told | favorite | favorite |

At turn 2 both selectors chose sentence 2. With the split, its
attention score won by one and the word by two. At turn 10 sentence 20
carried **seven** points from earlier questions and **zero** from the
current one. Sentence 23 had **zero** carried and **five** new. Neither
had private reply points. The live selector nominated 20 and the current
selector nominated 23. With both copies live, sentence 20 won 4 to 1.
With the split, sentence 23 won 3 to 1. The lexical votes canceled on
both. Sentence 23 earned two question evidence votes and one adjacent
word-pair vote; 20 earned one question evidence vote. “Favorite” won
the word choice 3 to 2. Splitting just the lexical selection was enough
for this example.

### Direct changes and subsequent replies

For a direct comparison, let the original reader advance history and
change only the current decision. [Reconstructing the scores](margins.py)
verified the merged and unmerged readings on 8,964 first-turn and
135,065 follow-up sentence candidates. For the 34 losses, compare the
correct reset sentence with the original winner, breaking ties in
passage order. The final three columns partition those 34 contests.

| Change at the original state | Better margin | Still behind original | Beat original only | Beat all |
|---|---:|---:|---:|---:|
| Restore lexical pair, both live | 14 | 20 | 0 | 14 |
| Restore all, both live | 12 | 24 | 1 | 9 |
| Restore all, split | 32 | 5 | 2 | 27 |

The live selector favored the correct reset sentence on 14 of the 34
losses. The current selector favored it on 32. Restoring all four pairs
from the live reading **worsened** the margin in 17 cases. That explains
why the earlier count of 32 favorable first-turn contributions did not
translate directly into 32 recovered answers. Even with the split, two
sentences beat the original winner and still lost to a third sentence.

On the phone, keeping both copies live at the original state scored 75
(+10, −3), recovering nine losses. Feeding its changed replies back
changed a further 162 answers and recovered two more, reaching 77.
The [offline fixed-state calculation](margins.json) for the split
scored 90 (+28, −6). Its sequential run also scored 90 (+29, −7).

### All combinations, including failures

The [first experiment](results.json) restored each of the 16 subsets
under normal history. Rows indicate position and overlap. Columns
indicate accumulated question evidence and lexical selection. Each
entry is the exact count out of 7,983 with both copies reading live
signals. The mask bits are [defined here](PLAN.md).

| Pairs restored | Neither | Evidence | Lexical | Both |
|---|---:|---:|---:|---:|
| Neither | 68 | 67 | 85 | 79 |
| Position | 65 | 57 | 78 | 74 |
| Overlap | 72 | 71 | 84 | 81 |
| Position and overlap | 68 | 60 | 79 | 77 |

For this lesson, adding the lexical pair raised the count in all eight
matched comparisons, by 10 to 17. Adding position or accumulated question
evidence lowered it in all eight comparisons for each. The lexical pair
can move its nominee up two points relative to any other sentence. At
the original states it changed 1,906 choices, all to the live nominee:
711 had tied, 914 had trailed by one and 281 by two.

The following controls switch off earlier evidence while always keeping
the current question. Field 24 measures distance from the turn number to
the candidate sentence. The “turn zero” rows change this field alone in
addition to the stated pair rule. None of these four rows uses the split.

| Pair rule and field 24 | Both histories | Earlier questions only | Earlier replies only | Neither |
|---|---:|---:|---:|---:|
| Original, actual turn | 68 | 75 | 80 | 81 |
| All live, actual turn | 77 | 84 | 85 | 88 |
| Original, turn zero | 68 | 71 | 73 | 76 |
| All live, turn zero | 74 | 82 | 83 | 87 |

The final cell reproduced every byte of reset, including the positions.
Changing the turn distance alone left the aggregate at 68 with both
histories, but gained ten correct answers and lost ten.

### Sensitivity to the lesson

We took the first one-unit pointer lesson of each of the first five
eligible training stories per CoQA source and restored all four pairs
with both copies live. Of these 25 starts, including the library example,
ten improved, 11 tied and four worsened. There were 108 gains and 68
losses, moving the total from 1,066 to 1,106. Nine starts had no
attention votes and reproduced identical files. The [individual
outcomes](results.json) include these starts.

The [second experiment](VIEWS.md) used the **next** five eligible
stories per source. We excluded the repeated library example from this
comparison. Every column below uses the same 25 × 7,983 lesson/question
combinations. Better, tied and worse count lessons compared with each
lesson's original compact reader.

| Reading | Exact | Gained | Lost | Better | Tied | Worse | Strict pairs¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 1,076 | 0 | 0 | 0 | 25 | 0 | 2 |
| Restore lexical pair only | 1,118 | 95 | 53 | 5 | 17 | 3 | 2 |
| Restore all, both live | 1,084 | 71 | 63 | 7 | 12 | 6 | 2 |
| Restore all, split | 1,118 | 116 | 74 | 12 | 11 | 2 | 6 |

¹ Counts of lesson/story combinations with two distinct questions and
two distinct correct content answers meeting the unfamiliarity criterion.
The same story can qualify under multiple lessons.

The two totals of 1,118 hide 127 gains and 127 losses when comparing the
split directly with restoring only the lexical pair. The split lost
against the original on training turns 394 (22 to 17) and 594 (36 to
30). Nine starts had no attention weights. The [full records](views.json)
include the model sizes, signed lexical contrasts, tie counts, gains
and losses for every lesson.

The direction of the learned lexical vote depends on which sentence
needed correction. Across all 24,681 isolated one-unit pointer lessons,
the supplied selector favored the target over the initial winner on
5,708 and the initial winner over the target on 1,523. It nominated
neither on 13,070 corrections. The other 4,380 required no sentence
correction. The second set contained eight positive contrasts, one
negative and 16 zero. A fixed preference for following the selector
would disagree with some of these lessons.

### What did keeping the history contribute?

In a [separate host replay](rails.py) we used the archived one-bit
adder and selector and computed current evidence in a temporary vector
on the same passage. All 26 split forecasts matched the phone byte for
byte. The [controls](rails.json) vary only the earlier evidence, except
for the reset and fixed-state rows. “Next 25” repeats the 7,983 questions
for each lesson. The last two columns compare the split with both
histories to each row, across those 25 lessons.

| Earlier evidence available | Library | Next 25 | Gained vs row | Lost vs row |
|---|---:|---:|---:|---:|
| Both | 90 | 1,118 | 0 | 0 |
| Questions only | 93 | 1,131 | 8 | 21 |
| Generated replies only | 88 | 1,138 | 38 | 58 |
| Neither, actual turn and prior | 88 | 1,144 | 47 | 73 |
| Reset, including turn and prior | 87 | 1,148 | 93 | 123 |
| Both, fed the original reader's choices | 90 | 1,121 | 5 | 8 |

For the library lesson, using the split reader's own earlier replies
instead of advancing the original state changed 247 words, gained two
correct answers and lost two. Disconnecting earlier replies entirely
raised its score by three. For the next 25 lessons, adding earlier
replies to question history changed 2,514 answers, gained eight and
lost 21. Keeping both histories beat reset in six lessons, tied in
ten and lost in nine.

**Why can any generated word matter after training on just one
turn?** The reply accumulator was empty when the lesson was taught.
Fields 12 and 17 therefore had identical values for the target and
initial choice. They learned no contrast. Generated replies can still
change the supplied live selector through `Q + A`. That is their only
remaining route into these compact decisions. The prior-sentence fields
were trained only with no prior, so switching between two real prior
sentences cannot change a learned score here. The turn number advances
in both cases. For all 16 lessons with a zero lexical contrast, removing
private evidence preserved the complete output bytes with earlier
questions enabled and with them disabled.

## SYNTHESIZE — access and evidence are separate decisions

Keeping the address available helped the library reader. The larger
recovery came from also preserving what the current question said
before mixing in the past. The comparison across other lessons limits
that conclusion: the split gained 42 exact answers over the original
reader but lost 30 against reset. It selected the annotated sentence
580 more times than reset (32,740 versus 32,160), so the evidence count
alone would have favored a rule that produced fewer correct answers.

The feature definitions, lexical selector, history decay, address
changes and tie rule are supplied. The signs and values of the votes
come from the lesson. Nothing here establishes a learned rule for when
to use context. A lesson with no prior cannot teach the reader to
distinguish a helpful previous reply from a misleading one. These
findings concern compact readers trained from blank on one pointer
answer. Production behavior and the earlier reader remain unchanged.

The two phone captures covered 85 and 106 passes, or 1,524,753 recorded
turns including repeats and controls. Every answer ended naturally
after one unit; no sequence cycled. The earlier constant “yes” comparison
matched 874 of 7,983 questions. These readers remain far below that
count and scored zero complete conversations. These are paired
development measurements, with one reference per question.

## Reproduce

Start from the [previous handset run](../README.md#reproduce) at
`build/cog-to-cogs/minimum-phone-01` with its archived binaries,
observations and receipt chain. The second capture also checks the
original `minimum-once-01` and `access-phone-01` archives. Set
`ANDROID_NDK` to the verified Darwin r27d directory. Use one
USB-connected `devonn` handset with ordinary shell UID 2000.
Use fresh local paths for the captures and replays.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/integration/dialogue/direct/minimum/handset/access
O="$B/access-phone-repeat"
"$P" -IB "$D/run_access.py" prepare "$B" "$O" "$ANDROID_NDK"
"$P" -IB "$D/run_access.py" collect "$B" "$O"
"$P" -IB "$D/score_access.py" "$B" "$O" "$O/results.json"
"$P" -IB "$D/crosscheck.py" "$B" "$O" "$O/replay" "$O/verification.json"
V="$B/access-views-repeat"
"$P" -IB "$D/run_views.py" prepare "$B" "$V" "$ANDROID_NDK"
"$P" -IB "$D/run_views.py" collect "$B" "$V"
"$P" -IB "$D/score_views.py" "$B" "$V" "$V/views.json"
```

Only `collect` uses ADB. If the connection fails during cleanup, run
the corresponding `run_access.py` or `run_views.py` command with
`cleanup` in place of `collect`, using the same phone and ownership
receipt. The two captures removed 258 and 240 files respectively,
plus their owner markers. The temporary directory listings, forwards,
services and checked settings matched the initial snapshots. Keep
tapes, checkpoints, raw forecasts and device records private.

For offline reproduction, set `O="$B/access-phone-01"` and
`V="$B/access-views-01"` and run the scorers and crosscheck above with
unused output paths. The margin study and one-bit history controls
require these measured archives: they verify the published capture
hashes, including timing and cleanup records. Fresh captures have
different receipts. With `B`, `P` and `D` as above:

```sh
O="$B/access-phone-01"
V="$B/access-views-01"
R="$B/access-rails-repeat"
"$P" -IB "$D/margins.py" "$B" "$O" "$O/margins-repeat.json"
"$P" -IB "$D/rails.py" record "$B" "$V" "$R"
"$P" -IB "$D/rails.py" score "$B" "$V" "$R" "$R/rails.json"
```

The [first replay](crosscheck.py) checked all 228 phone outputs,
including 85 reply streams. The two primary one-bit handset runs
agreed with the ordinary vote arithmetic. The [second
replay](score_views.py) checked 210 outputs and reconstructed the
sentence and opening decisions on 846,198 turns using Python integer
votes derived from the lessons. The host history experiment used
`build/cog-to-cogs/access-rails-01`: 156 passes, 1,245,348 turn
records, including the 26 phone comparisons.
