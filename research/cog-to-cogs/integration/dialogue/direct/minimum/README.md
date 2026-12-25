# How much training does a decision require?

**Zero lessons suffice to make a choice. One correction can change it.
Two lessons are necessary and sometimes sufficient for this reader to
point to several units and then stop.** These are minimums for specific
behaviors with the [direct reader](../README.md). They do not say how
much data is needed to answer reliably.

[Plan](PLAN.md) · [Stopping argument](STOP.md) · [Measurements](results.json) ·
[Reproduce](#reproduce)

**On the Moto:** [One lesson without a stored vocabulary](handset/README.md).
The phone reproduced the one-turn checkpoint from blank. Keeping 50
votes without word IDs preserved the two unfamiliar answers with
history reset. Both answers were lost with history retained.

## RAW — what counts as one lesson

One lesson presents a real Stanford CoQA story and one question, records
the reader's reply, then reveals the external answer. Only the `spans`
condition also supplies evidence offsets. A lesson can teach multiple
decisions. We used the same pinned data, format, deterministic reader,
normalization and 500 validation conversations as the
[preceding experiment](../README.md). Validation was already familiar.
There are 7,983 questions and 6,297 content answers, excluding yes, no,
unknown and empty references. No test split was used.

The architecture already provides alternatives, features, a scoring
rule, a tie rule and a way to apply corrections. With every weight zero,
it takes the first sentence, points to its first word and stops. This
matched 54 references. With history reset it gave the same response
to every question about a given story in all 500 conversations.

## NODES — a single correction

Let `x` count the active features of the initially selected action and
`y` those of the labeled alternative. From zero, one mistaken choice
produces `w = y − x`. At the same decision state, the score difference is

```text
score(target) − score(previous winner) = (y − x) · (y − x).
```

This is positive whenever the features differ. Identical features cannot
support a preference under any weights. A third action may outscore
both. The identity applies to a single isolated vote update; multiple
decisions can write to the same bank on one turn.

For exactly two known alternatives with one correct answer, a single
right/wrong bit identifies which should win. For three or more, “wrong”
alone leaves multiple possibilities. These experiments disclose the
actual answer, which can carry much more information than one bit.

We [started blank](once.cpp) separately on all 108,647 training turns,
each with its own story and question, without earlier dialogue or span
labels. After one lesson we asked again without changing history.
The scorer checked the formula against the signed votes on every
pointer lesson. Opening choices are evaluated on the teaching sentence
so attention errors cannot hide them.

| Decision | Initially wrong | Target beat old winner | Target won among all |
|---|---:|---:|---:|
| Sentence | 59,262 | 59,262 | 51,117 |
| Opening position | 63,877 | 63,877 | 63,875 |

Across both decisions, the target beat the original winner in all
123,139 initially wrong contests. It beat every competitor under the
reader's tie rule in 114,992. These counts refer to individual choices;
one lesson can supply both corrections.

Of 24,681 one-unit pointer lessons, 21,766 reproduced the answer exactly.
Separately, all 39,014 recall lessons returned the stored token sequence
on immediate replay. For 36,270 the joined tokens also matched the raw
answer after scoring normalization. Spacing around punctuation can
change the normalized result. Immediate recall is a weak test of learning:
the only stored answer is also the global fallback.

### Why one lesson cannot teach this reader to continue and stop

The initial tie chooses END. On a multi-unit pointer lesson the learner
adds votes for each missed continuation. The terminal END decision was
already correct. All updates wait until the end of the turn, so there
is no negative update. A positive bias feature is shared by every
stopping decision. Every future pointer therefore continues after every
word. The finite deterministic state eventually repeats.

This happened on **44,952 of 44,952** multi-unit pointer lessons. A
single-unit pointer lesson or a recall lesson leaves the stopping weights
zero. These exhaust the alternatives for the first answer-only lesson.
Stored replies can contain several units immediately.

In a [separate two-lesson check](two.cpp), we started blank for each of
the 7,080 training conversations with at least two turns. We taught its
first two turns in order and then replayed them with the reader's own
reply history. Of 14,160 turns, 8,939 had multi-unit targets. The reader
completed 1,548 multi-unit pointer replies and **548 matched literally**,
across 539 conversations. There were 5,298 cycles across all 14,160
turns. Two lessons suffice in some cases. No one-shot or two-shot
trial used a length cap or forced END.

## REFLECT — does the question change the answer?

The first training turn with a contiguous answer in one sentence was
turn 2. We taught only that turn, without marked evidence. It asked
what a library was for. The reader learned to point to “research.”
Its checkpoint had 33 nonzero attention weights and 62 nonzero
opening weights. The other three vote banks and stored answer table
were empty. The supplied feature representation and the passage itself
do substantial work here.

With history reset for every validation question, that single lesson
produced different answers within all 500 stories. In **six** stories,
two distinct questions elicited two distinct correct content answers.
One story also passed both novelty checks: the passage was absent
verbatim from training, and both answers were absent from all training
answers under both raw and tokenized normalization. In conversation 450
the reader pointed to “ducklings” on turn 2 and “favorite” on turn 10.
The [recount](recount_minimum.py) checks all possible question pairs.

That reader matched just **86 of 7,983** answers with reset history
and 73 with ordinary history. Teaching only the first turn in the
dataset instead caused it to recall the same stored response on every
validation turn, matching none. Starting with the first turn of the
last training story caused 7,983 cycles. One example can produce a
question-dependent choice. A successful pair can also occur by chance.

In reversed story order, teaching the first two turns yielded 1,997
completed multi-unit pointer replies across validation. Three matched
after normalization, two of them with multiple normalized words.
None of those three matched literally. The same reader entered 5,877
cycles.

## SYNTHESIZE — thresholds on complete validation passes

We kept the validation input fixed. For each training length `k` the
[driver](prefix.py) started the archived executable from blank, passed
it exactly `k` training turns, then generated without validation labels.
Only the training stories were reordered in the reverse condition;
turns stayed in order within stories. We scored every reply and counted
cycles as errors. All replies were sealed before their batch was scored.

We compared with **874/7,983**, the number matched by the best constant
answer, “yes.” We used all turns for that comparison, including cases
where the reader failed to finish. The pair criterion used a separate
pass with dialogue history cleared at every question. The stricter pair
criterion also requires the story and both answers to pass the novelty
checks above.

| Training order and labels | First pair | First pair with new story and answers | First above 874 | Exact one lesson earlier → at crossing | Cycles at crossing |
|---|---:|---:|---:|---:|---:|
| Dataset order, answers only | 18 | 21 | **491** | 874 → 876 | 280 |
| Dataset order, answers and spans | 10 | 10 | **366** | 872 → 878 | 96 |
| Reversed stories, answers only | 3 | 28 | **680** | 869 → 898 | 512 |

Every smaller prefix was measured for each first crossing. Marking the
evidence reduced the number of turns to beat the constant by 125 in
the original order. Reversing story order added 189 turns for the
answer-only reader. These are first crossings for the specific training
streams. The isolated turn-2 experiment instead asks what a single
eligible lesson can do.

A first success can disappear. In original order, the first answer-only
pair occurred at 18 turns and disappeared at 19. The span reader's
first pair at 10 disappeared at 11. After beating the constant, every
later **measured** score for each stream stayed above it. The ordinary
history checks cover every length through 512 in original order and
1,024 in reverse order, then powers of two and the full training set.
There are unmeasured lengths above those contiguous ranges.

| Training turns | Answers only | Answers and spans | Reversed stories, answers only |
|---:|---:|---:|---:|
| 0 | 54 | 54 | 54 |
| 1 | 0 | 0 | 0 |
| 128 | 743 | 758 | 605 |
| 512 | 879 | 909 | 845 |
| 1,024 | 983 | 1,008 | 953 |
| 8,192 | 1,338 | 1,401 | 1,334 |
| 108,647 | 1,759 | 1,796 | 1,762 |

The table counts exact answers out of 7,983 with ordinary history.
No measured condition matched every turn in any of the 500 conversations.
The 366-turn reader matched only 116 of 6,297 content answers. Passing
this low baseline is a poor criterion for readiness.

**A stronger check after scoring.** With all history reset, a deterministic
reader that ignores the question must repeat a single answer for that
story. Even choosing the most frequent validation reference separately
for each conversation gives at most 1,313 matches. The fully trained
answer-only reader matched 1,605 with reset history; the span reader
matched 1,661. On content questions alone the corresponding bound was
607, versus 683 and 732. These bounds use the reference answers and
are diagnostic only. The one-lesson reader fell well below both bounds.

## Reproduce

Start from the [verified parent artifacts](../README.md#reproduce) and
the corrected `direct-02` run, including its switch-cell replay. Use
fresh paths for the four new output directories. The two standalone
checks include the exact corrected learner up to its command-line entry
point. `prefix.py` invokes the existing executable directly. The commands
use the pinned Python environment with assertions enabled.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/integration/dialogue/direct/minimum
V="$B/dialogue-02"
R="$B/direct-02"
O="$B/minimum-once-repeat"
T="$B/minimum-two-repeat"
A="$B/minimum-first-repeat"
E="$B/minimum-extra-repeat"
"$P" -IB "$D/once.py" "$B" "$V" "$R" "$O"
"$P" -IB "$D/two.py" "$B" "$V" "$R" "$T"
"$P" -IB "$D/prefix.py" record "$B" "$V" "$R" "$A"
"$P" -IB "$D/prefix.py" score "$B" "$V" "$R" "$A"
"$P" -IB "$D/cover.py" "$B" "$V" "$R" "$A" "$E"
"$P" -IB "$D/recount_minimum.py" "$B" "$V" "$R" "$A" "$E" "$O" "$T" "$E/results.json"
```

The original local directories are `minimum-once-01`, `minimum-two-01`,
`minimum-01` and `minimum-02`. Keep the original data, generated replies
and training checkpoints local. This experiment uses a host simulation
and single-reference development scores. No production settings changed.

The first batch ran 509 validation passes. The second filled gaps with
1,717 more, including 30 duplicate ordinary-history controls that matched
byte for byte. The 2,196 distinct configurations covered 17,530,668 turn
records. Each prefix's training forecasts and feedback were checked
against the start of its complete run. The original scorer independently
recounted the six validation passes straddling the constant baseline.
Explicit switch cells reproduced all seven one- and two-lesson log files.
The Python attention replay reproduced all 7,983 sentence choices in
the isolated reset condition. These are local checks.

In [results.json](results.json), `trajectories` maps training condition,
history mode and number of training turns to a row in `fields` order.
`content` and `new` count exact answers. `pair` and `new_pair` count
conversations containing at least one qualifying pair. `varied` counts
conversations with multiple distinct completed normalized replies.
