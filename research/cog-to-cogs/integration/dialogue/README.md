# Can the connected reader follow a conversation?

**This version failed.** On the primary run, GEN matched 344 of 7,983
answers (4.31%) and got every turn right in **0 of 500 conversations**.
Always saying “yes” matched 874 answers. No seed produced three
consecutive matches that included a content answer with the primary
reader. Every response reached END naturally.

[Frozen plan](PLAN.md) · [Training](train.cpp) · [Reader](respond.cpp) ·
[Scoring](metrics.py) · [Results](results.json) · [Checks](verification.json) ·
[Reproduce](#reproduce)

**Follow-up:** a [separate reader trained on answer decisions](direct/README.md)
matched 1,796 answers with supporting spans and 1,759 with answers alone.
Neither reader matched every turn of a conversation.

## RAW — two questions, two kinds of evidence

1. Does a signal from timing improve word choice when **every route**
   competes to predict the next word? Reuse the original WikiText-2
   validation prefixes. These are familiar examples. Then measure the
   same mechanism on answers in a previously unopened dialogue split.
2. Can the reader stay with a conversation **after its own answers**?
   Use every question in all 500 validation conversations of
   [CoQA](https://huggingface.co/datasets/stanfordnlp/coqa). The story
   and questions are human inputs. GEN writes its own replies, including
   its mistakes. The next question is the one in the dataset, so the
   human speaker cannot respond to GEN's mistakes.

We trained a separate reader from blank on all 7,199 CoQA training
conversations, 108,647 turns and 4,535,659 events including END. The
51,289 literal types include two role markers. For each turn, one
training row holds the selected evidence, `@Q`, the question, `@A`, the
answer and END. **All parts of the row are training targets.** Only
the answer and END are scored in the dialogue forecast. No answer span
or character offset enters the reader. The WikiText-2 reader retains its
original corpus, gates, spelling, passage proposals and MEM handoffs.
Neither experiment invokes LFM2 or changes production defaults.

## NODES — what can influence a reply?

**Attention.** The [passage memory](paths.h) divides a story at `. ? !`.
Each distinct word of a question adds a vote to every sentence containing
it. A vote weighs the difference in bit lengths between the number of
sentences and the number containing the word. Each new question halves
previous scores, rounding down. Questions and replies accumulate on
separate paths. Read the earliest sentence with the highest positive
combined score. If none scores, supply no sentence. A reply enters the
private path only after END. Neither path crosses story boundaries.
The attention rule is supplied. It has no knowledge of the reference.

**Generation.** GEN starts with the selected sentence and marked
question. The [ordered reader](../../probability/ONE.md) offers corpus
suffixes, one private match and spelling. A [growing context](../../sets/README.md)
also selects a completed training row. Its proposal `S` consists of
positive-weight words in that row which are unused in this prefix and
have never followed its last word in training. The set path operates
only on the corpus draw at depth zero.

**Selection.** The [previous calculation](../README.md) used a succession
of training prefixes. Here the [broad-first reader](../../hierarchy/formation/README.md)
learns four levels from each complete training tape before validation.
The successive distinctions ask whether a proposed word will occur by
row end, sentence end, fragment end and immediately. Literal counts are
kept globally and per leaf. For `N` cases, `V` types and `D` distinct
targets in leaf `k`, the broad weight of `y` is

```text
w(y) = (N + V) count(k,y) + D (count(all,y) + 1)
b(y) = w(y) / sum of w over S
```

Write `t` for the conditional corpus distribution inside `S`, `u` for
its original ticket share among eligible words, and `g` for the share
assigned by the two timing gates. If the gates cannot intervene, `g=u`.
The connection gives `b` a fraction `a` of the choice **within** `S`:

```text
P(y | eligible, corpus depth zero) = g ((1−a) t(y) + a b(y)),  y in S
original: a = 0                 half:    a = 1/2
reverse:  a = (1+u−g)/2         forward: a = (1+g−u)/2
```

The original set draw supplies a corpus-weighted member. For reverse,
a fair switch selects either a draw with probability `u` or one with
probability `1−g`. If it succeeds, replace the member with a broad
draw. Forward complements each choice. Skip extra draws for singleton
sets. All probability outside the set stays fixed at that prefix. A
change to the random stream can affect later choices even when two
draws return the same word. Likelihood concerns the normalized model
under independent uniform draws; samples use the archived finite
xorshift32 stream, seed 1 primary and seeds 2–4 reported separately.

## REFLECT — how to read the controls

The protocol froze the sources, compiler, executable, training artifacts
and scorer before downloading CoQA validation. The first pass decodes
only the story, source and question columns. The generator receives only
the story and question tape. All free runs are sealed before decoding
the answers. The second pass measures **conditional** probabilities,
using the reference instead of the sample after each decision and
the prior reference replies for subsequent questions. That pass cannot
correct a free reply. There is no length cap, forced END, answer cleanup,
reranking or training on generated words.

`questions` disconnects private reply history. `reset` also removes
question history. `bare` removes the passage too. All three use reverse.
The modal control always emits the most common normalized training
answer. Exact match lowercases, deletes ASCII punctuation, removes
English articles and normalizes whitespace. Generated units are joined
with spaces. Token F1 uses multiset overlap after normalization. A
content answer here means any nonempty normalized answer other than
yes, no or unknown. The evidence diagnostic takes the first sentence
intersecting a nonblank token in a valid annotated span. The span can
cross sentences. It is an imperfect proxy for relevance.

### Where did the learning signal occur?

The [training replay](credit.py) reconstructed every proposal with
global bit sets and recounted the first hit at each horizon. At each
turn it separated the evidence and question (including both markers)
from the first answer unit and the rest of the answer.

| Training target | Eligible with proposal | Immediate member |
|---|---:|---:|
| Prefix | 309,777 | 30,732 |
| First unit of reply | 3,944 | 190 |
| Later reply unit | 25,858 | 1,096 |
| Total | 339,579 | 32,018 |

Of the 32,018 immediate hits, **95.98% occurred before the answer**.
The broad reader learns from all 339,579 cases, with 91.22% in the
prefix. The timing circuit saw a member by END on 179,039 cases.

There is also a structural limit. Every training answer begins after
`@A`. For each of the **15,951 distinct opening units** `y`, the pair
`(@A, y)` therefore exists in training. The eligible pool excludes
observed pairs, and `S` is a subset of that pool. Thus, for a fixed
question prefix, varying the connection in either direction leaves
the probability of **every previously observed answer opener**
unchanged. The ordered and private routes can still produce these
words. A different earlier reply can also change the next prefix.

## SYNTHESIZE — what the evidence supports

### A lost distinction

In validation conversation 48 the question **“Where were they headed?”**
occurs at turns 10 and 14. The references change from “for the ice” to
“open water.” The evidence annotation moves from sentence 8 to sentence
9. With earlier reference replies, attention follows that move. With
GEN's own earlier replies, all four seeds supply sentence 8 both times.
Each seed gives the same reply on both turns, and both answers are wrong.

The [post-run trace](diagnose.py) checked equality of the entire prompt,
source, depth and output sequence. Given the same prefix, frozen weights
and initial seed, GEN repeats the same computation. On the primary
trajectory, 20 distinct prefixes each required multiple different
normalized answers. Even granting the best single answer for each such
prefix would leave at least **23 errors**. This bound applies to those
recorded prefixes. Changing earlier replies can change later inputs.
With reference history, 14 prefixes still require conflicting answers.
Some references can be inconsistent; the bound concerns agreement with
this release.

### Free conversation

All seven versions ran on each seed. In this table `later` covers the
7,483 follow-ups; `content` covers 6,297 answers. `Evidence` counts
the selected sentence matching the annotation on 7,918 valid turns.
F1 is a mean on the 0–1 scale.

| Seed 1 | Exact | Later | Content | F1 | Evidence |
|---|---:|---:|---:|---:|---:|
| Original | 340 | 332 | 22 | 0.05206 | 2,764 |
| Half | 344 | 336 | 21 | 0.05255 | 2,759 |
| **Reverse** | **344** | **336** | **19** | **0.05243** | **2,781** |
| Forward | 343 | 335 | 19 | 0.05233 | 2,764 |
| Questions only in history | 361 | 353 | 26 | 0.05402 | 3,006 |
| Reset history | 355 | 347 | 25 | 0.05248 | 3,033 |
| No passage | 348 | 338 | 20 | 0.05033 | — |
| Modal training answer: yes | 874 | 856 | 0 | 0.10996 | — |

| Reverse, full history | Exact | Later | Content | Longest run | Replies with markers | Empty |
|---|---:|---:|---:|---:|---:|---:|
| Seed 1 | 344 | 336 | 19 | 3 | 2,656 | 14 |
| Seed 2 | 344 | 338 | 16 | 2 | 2,647 | 11 |
| Seed 3 | 340 | 335 | 24 | 3 | 2,689 | 13 |
| Seed 4 | 328 | 323 | 25 | 2 | 2,710 | 11 |

* The primary run matched 289 answers literally in the input encoding.
  Normalization raised that to 344. It gained eight matches and lost
  four against the original reader. Against half, it gained three and
  lost three. The broad draw changed a member on 161 turns. All 344
  matches began with a positive-depth corpus draw. The 311 replies
  starting from the corpus base, 102 from the private sequence and
  27 from spelling yielded zero complete matches.
* Keeping private replies changed 1,460 evidence selections relative to
  keeping questions alone. It recovered 185 annotated sentences and
  lost 410. It gained 27 exact answers and lost 44. The sign of the
  answer difference varied by seed. All 500 initial turns agreed across
  the three reverse versions with passage access on every seed.
* When consecutive annotations stayed in the same sentence, full
  history found 1,226/2,888, versus 944 with reset history. When the
  annotation moved, full history found 1,274/4,479, versus 1,805 with
  reset history. Retaining history helped continuity and hurt changes
  on these records.
* GEN emitted a role marker in 2,656 replies, including both markers in
  2,006. In 2,553 of the 2,656, a positive-depth corpus suffix emitted
  the first marker. The new connection only acts at depth zero. Seed 1
  produced 268 replies containing consecutive repeated units. On the
  first conversation it matched 1/12 answers. Asked where Cotton lived,
  it replied “a saudi woman”; the reference was “in a barn.”
* In a separate post-run check, the selected sentence contained the
  complete normalized content answer as a contiguous sequence on 1,943
  turns. GEN matched **4** of them. Seeds 2–4 matched 3/1,935, 5/1,948
  and 6/1,921. The selected sentence can contain the needed words while
  the generator still fails to select and express them.

The split has some overlap. Of 500 validation conversations, 35 reuse
a training passage verbatim (572 turns). Five turns repeat a passage
and question, two also repeat the exact answer, and none repeats the
entire passage and question sequence. The published scores include
every turn as planned.

### Conditional prediction through END

Lower loss means higher probability for the external continuation. This
experiment supplies previous reference words, including prior answers.

| Bits per unit | Original | Half | Reverse | Forward |
|---|---:|---:|---:|---:|
| CoQA, 30,865 answer decisions | 6.726461 | 6.726216 | 6.726212 | 6.726225 |
| WikiText-2, 199,154 continuation decisions | 8.961568 | 8.958594 | 8.958595 | 8.958649 |

On CoQA, reverse saved **7.69 bits** versus original and **0.144 bits**
versus half over the entire split. The latter comparison improved 40
conversations, worsened 34 and tied 426. The set contained the target
on only 88 decisions. Of 7,983 reference openings, 7,235 had occurred
after `@A` in training. Only 212 openings qualified for the eligible pool;
two entered the proposal. **Both became less likely** with reverse.
Together they cost 1.025 bits; later units saved 8.713 bits.

With reverse, loss was 6.712804 with question history alone, 6.744186
with reset history and 8.219995 with the passage removed. Passage access
helped prediction substantially. Adding the prior reference replies to
question history cost 413.83 bits.

On WikiText-2, reverse saved 592.07 bits versus original and **cost
0.221 bits** versus half. Half alone saved 592.29 bits. The dynamic
signal did not consistently outperform the fixed blend across datasets.
Against its own retrospective mean share on observed members, reverse
saved 39.16 bits on WikiText-2 and 0.198 bits on CoQA. These are
diagnostic controls that use outcomes.

All 60,576 free WikiText-2 responses ended naturally. No configuration
matched a complete body continuation on any seed. In the original
first-30-word measure, seed-1 reverse reused 1.21 distinct prompt words
on average without a handoff and 1.17 with it. The original reader
reused 1.22 and 1.17; the true continuation averaged 1.53. Immediate
repeat shares were 0.0032 and 0.0033 for reverse, versus 0.0009 for
the references. The original repetition criterion still fails.

**Decision:** keep the experimental connection out of the working
generator. The next mathematical question is which distinctions must
cross from passage memory into GEN to identify the requested answer
when the question repeats. The answer path also needs a way to give
credit for choosing an observed word in the correct role. Neither
change has been trained or evaluated here.

## Reproduce

Use the [verified parent runs](../../REPRODUCE.md) under their original
names, including `wikitext2-sets/logic/`. This uses the pinned WikiText
Python environment with PyArrow and `clang++`. Choose fresh output
paths. `build.py` and `experiment.py` verify the sources, hashes and
previous checkpoints. Recorded wall time, memory use, executable hashes
and their dependent receipts can vary across machines.

The original run is under `build/cog-to-cogs/dialogue-02/`. The first
build stopped at a name collision between two `Forecast` types, before
training. `dialogue-01/` retains its inputs and the subsequent checks
on the first two training conversations. An address and undefined
behavior sanitizer build reproduced the 17 output and trace files on
those 25 training turns. It also reproduced the conditional probability,
control and evidence files for all 500 CoQA conversations with full
reference history. The primary evaluation used the optimized binary.

`audit.py` recomputes sentence selections by direct word intersections
and splits with exact rational arithmetic. `credit.py` compares all
set commitments, counts and features. Rebuilding the ordered learner
from the training rows verified 7,878,634 word address counts and
15,400,203 routing votes. The spelling replay verified 374,606 counts
and 578,212 votes on 421,414 decisions.

`recheck.py` replayed 644,222 free decisions for seed-1 reverse and
verified all four probabilities at 253,437 observed decisions (every
WikiText validation position and every CoQA answer position with full
reference history). The largest relative difference was `2.67 × 10⁻¹⁵`
rounded up. The eight free WikiText controls and the conditional
control reproduced the previous recordings byte for byte. Running
the scorer twice gave identical result files.

`wire.py` uses the archived switch cells for 128-bit ripple addition,
shift-and-add multiplication, comparison and the timing message.
All 16 combinations of the message's four inputs ran in the literal
switch simulator (16 sites, 20 ticks).
Both case tapes and both learned broad checkpoints matched byte for byte.
The compiled switch replay also matched **all 30 seed-1 files** against
the hashes recorded before revealing the reference answers: 14 CoQA
reply and trace files, eight WikiText files without a handoff and eight
with one. The final recount covered 223,524 CoQA replies and 60,576
WikiText continuations across all configurations and seeds.

This remains a host simulation with sparse indexing, storage, scheduling
and supplied learning rules. Replays here are checks by the same
investigator. External replication and human assessment remain open.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/integration/dialogue
R="$B/dialogue-repeat"
"$P" -IB "$D/build.py" "$B" "$R"
"$P" -IB "$D/audit.py" "$B" "$R"
"$P" -IB "$D/experiment.py" freeze "$B" "$R"
"$P" -IB "$D/experiment.py" free "$B" "$R"
"$P" -IB "$D/experiment.py" observe "$B" "$R"
"$P" -IB "$D/metrics.py" "$B" "$R" "$R/results.json"
"$P" -IB "$D/credit.py" "$B" "$R" "$R/credit.json"
"$P" -IB "$D/verify_run.py" ordered "$B" "$R"
"$P" -IB "$D/recheck.py" coqa "$B" "$R" "$R/check-coqa.json"
"$P" -IB "$D/recheck.py" wiki "$B" "$R" "$R/check-wiki.json"
"$P" -IB "$D/wire.py" compile "$B" "$R" "$R/logic"
"$P" -IB "$D/wire.py" repeat "$B" "$R" "$R/logic"
"$P" -IB "$D/verify_run.py" "$B" "$R" "$R/results.json" "$R/verification.json"
```

CoQA: Reddy, Chen and Manning, [CoQA: A Conversational Question
Answering Challenge](https://stanfordnlp.github.io/coqa/), Hugging Face
revision `0d9e9952f1ef6e5415492d3d84b5873259137e3c`. Keep the source
passages, replies and checkpoints local. This release has one reference
per question. These scores are separate from the official multireference
leaderboard. [WikiText attribution and data](../../sets/README.md#reproduce).
