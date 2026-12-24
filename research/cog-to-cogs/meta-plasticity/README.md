# Can the fabric learn how it learns?

**One rule now decides both what an address remembers and which of four
sources it reads.** Trained from blank on WikiText-2, learning which
source to read raised nonblank validation prediction from 34,290 to
**37,367 of 213,886**. The gain came from scores shared by situation.
Scores kept per address fit the training stream and lost on validation.
The shared scores also transferred: carried into blank memory on the
second half of training rows, they gained 279. Both results are smaller
than the earlier nine-switch learner's 39,531, and free generation still
lost its subject. A [carried document state](document/README.md) raised
the best arm to 38,492 and almost all of that gain came from targets
already seen earlier in the document, but it reduced prompt-word re-use
and still produced no unseen pair.

[Frozen design](PLAN.md) · [Switch circuits](circuits.py) · [Fabric](fabric.cpp)
· [Measurements](results.json) · [Generative gap](gap.json) · [Reach](reach.json) · [Rebuild in Python](replay.py) · [Reproduce](#reproduce)

## RAW — what every earlier learner fixed

Each earlier language learner let experience change *what* an address
remembers. The designer fixed the rest. An address stored its most
frequent successor, was written on every outcome, offered that one value
and chose between routes through a supplied transaction.

A [replay of all 2,136,211 training events](proposals.json) of the latest
earlier learner found 1,628,522 nonblank misses. In 1,513,011 of them no
correct proposal reached the selector. In 816,777 the input and outcome
had already been observed together. The information existed. The
architecture decided which information could compete.

No earlier experiment asked whether the rule that changes the fabric
could itself be changed by experience.

## NODES — one transaction at two levels

Each address keeps three statistics of its own outcomes:

| Source | What it holds | When it is written |
|---|---|---|
| Most frequent | The most common outcome, earliest breaking ties | Every outcome |
| Most recent | The last outcome | Every outcome |
| Missed frequency | The most common outcome among those the entering value missed | Only when the entering value was wrong |

The last is a write gate. A deeper address also receives the answer
inherited from shorter histories. Four candidates compete:

1. At each address on the current path, each candidate has a score at
   that address and a score in its **situation class**. A class records
   whether the address is a root, the bit width of its visits and the bit
   width of its support for the inherited value. Classes contain no unit
   identities.
2. Select the address score if one available candidate leads every other
   by at least 2. Otherwise apply the same rule to the class score.
   Otherwise take the default: the inherited value, or the most frequent
   outcome at a root.
3. After the outcome arrives, every candidate that equals it receives one
   count at both levels. This requires the available candidates to hold at
   least two distinct values. A joint miss awards nothing.

| Supplied | Learned from blank |
|---|---|
| Switch pairs, the address tree and its split rule, sparse storage, the clock | What each address remembers |
| The three statistics and their write gates | Which source each address reads |
| The four candidates, the class definition, the margin of 2, the default | Which source each situation class reads |
| The credit rule and the precedence of address over class | |

**The fabric did not invent a learning rule.** It learned, wherever its
experience distinguished them, which of four ways of using its memory to
use. All comparisons are compiled switch circuits. The
[selection court](circuits.py) uses 12,234 sites, the
[credit rule](circuits.py) 2,174. Each was checked against a plain
reference on the netlist and on the archived tick simulator with every
site and tick.

## REFLECT

### Predictions recorded before training

| # | Prediction | Result |
|---|---|---|
| 1 | Learning which source to read beats the same fabric with every score at zero. | **Held.** +2,061 on validation. |
| 2 | Address scores contribute beyond class scores. | **Falsified.** −1,016 on validation. |
| 3 | Class scores transfer into blank memory. | **Held, small.** +279 on 1,068,674 training events. |
| 4 | The fabric selects the two new sources on validation. | **Held.** Most recent in 52,990 decisions, missed frequency in 2,202. |
| 5 | A run on the first half of rows ends in the state the full run holds there. | **Held.** State hashes equal. |

### Validation, all nonblank units

| Scores written | Correct / 213,886 | Correct first unit / 1,893 |
|---|---:|---:|
| None | 34,290 | 385 |
| Address only | 33,179 | 374 |
| **Class only** | **37,367** | **401** |
| Address and class | 36,351 | 382 |
| Earlier nine-switch learner, for context | 39,531 | 431 |

The earlier learner has a different transaction and is not one of this
fabric's arms. With every score at zero the fabric repeated the earlier
frequency reader on **all 222,572** validation units.

| Comparison | Changed | Gains | Losses | Net |
|---|---:|---:|---:|---:|
| Address and class versus none | 104,954 | 9,389 | 7,328 | +2,061 |
| Class only versus none | 94,990 | 9,759 | 6,682 | +3,077 |
| Address only versus none | 57,279 | 1,959 | 3,070 | −1,111 |
| Address and class versus class only | 24,938 | 1,132 | 2,148 | −1,016 |

Each arm learned its own memory, so these comparisons include the
effect of each policy on later writes.

### The same scores on the training stream

| Comparison over 2,136,211 events | Changed | Gains | Losses | Net | Net on validation |
|---|---:|---:|---:|---:|---:|
| Address only versus none | 471,235 | 52,079 | 21,735 | +30,344 | −1,111 |
| Address and class versus class only | 212,182 | 20,916 | 14,718 | +6,198 | −1,016 |
| Class only versus none | 914,925 | 125,139 | 68,628 | +56,511 | +3,077 |

Scores kept by address improved the text the fabric had already read
and harmed text it had not. Scores kept by situation improved both. This
is the result of one dataset and one pass. It does not establish that
address scores are harmful in general.

### What the shared scores say

The fabric wrote scores in 139 of 8,192 classes. Decoding them gives a
policy that contains no words:

| Situation | Classes | What leads |
|---|---:|---|
| Root with 2 to 7 visits | 2 | Most recent outcome |
| Root with 8 or more visits | 14 | Most frequent outcome |
| Deeper address where the inherited value has never been observed | 15 | Never the inherited value: 9 read the most recent outcome, 6 the most frequent |
| Deeper address where the inherited value has been observed | 108 | 33 have no leader, so the default to inherit stands; 23 inherit, 31 read the most recent outcome, 20 the most frequent and 1 the missed frequency |

### Transfer to new rows

Rows 18,360 to 36,718 contain 1,068,674 events. Both arms below began
with blank memory and learned both levels of score on these rows.

| Start | Online hits | Paired against a blank start |
|---|---:|---|
| Blank | 221,049 | |
| Class scores from the first half | 221,328 | 27,952 changed: 1,851 gains, 1,572 losses, **+279** |
| First-half memory and both levels of score | 236,706 | 353,423 changed: 42,678 gains, 27,021 losses, +15,657 |

The content-independent part of what the fabric learned was useful on
new text. It accounted for 279 of the 15,657 advantage that carrying
everything provided. Per-address scores could not be carried, because
they belong to the addresses that were cleared.

### Free generation

Each reader received the original eight-word prompts. No length cap,
forced stop or learning was used.

| Scores written | Natural END | Missing | Cycle | Exact body continuation / 1,730 | Longest response |
|---|---:|---:|---:|---:|---:|
| None | 281 | 77 | 1,535 | 0 | 99 |
| Address only | 217 | 77 | 1,599 | 0 | 116 |
| Class only | 1,816 | 77 | 0 | 1 | 453 |
| Address and class | 1,816 | 77 | 0 | 1 | 443 |

The most common cycle without scores repeated `, and the first time` in
1,412 responses. With class scores the lobster prompt produced a passage
of 77 units about the American lobster. Another prompt did not hold its
subject:

> **Prompt:** The closest relative of H. gammarus is the
> **Generated:** most common bird species in urban and agricultural areas .

Ending naturally does not establish coherence.

### The nature of the generative gap

The [gap measurement](gap.py) presents each prompt with its generated
units as an ordinary read. The frozen fabric makes the same decisions,
so each generated decision can be inspected. Results for the arm with
both scores:

| Generated unit | Right, given the true text | Responses still exactly on the true text |
|---:|---:|---:|
| 1 | 387 / 1,893 (20.4%) | 382 |
| 2 | 415 / 1,893 (21.9%) | 132 |
| 3 | 389 / 1,841 (21.1%) | 58 |
| 4 | 346 / 1,777 (19.5%) | 12 |
| 5 | 325 / 1,737 (18.7%) | 9 |
| 10 | 298 / 1,659 (18.0%) | 7 |
| 40 | 235 / 1,457 (16.1%) | 2 |

* **Accuracy does not fade with distance on true text.** It is near one
  unit in five at the first generated unit and at the fortieth.
* **Reading its own output, the fabric leaves the true text at once.**
  Of 1,893 responses, 382 get the first unit right and 9 are still exact
  through the fifth.
* **Each decision reads about two units of history.** On true text the
  mean is 1.99 to 2.10 units at every position. On its own output it is
  3.2. From the third generated unit onward, the prompt lies outside
  what any decision reads.
* **Every generated transition was observed in training.** This holds by
  construction, because every candidate is an outcome recorded after the
  current unit. True validation text contains an unobserved transition in
  51,954 of 202,464 pairs (25.7%).
* **A response does not rejoin the true text.** After the first wrong
  unit, 1,255 of 92,996 later units (1.4%) equal the true unit.

The gap is not a failure to remember across distance. Prediction on true
text supplies the topic at every step. A decision that reads two units
scores one in five without carrying it. Generation asks the fabric to
supply that context itself.

### What a bridge would have to cross

The [reach measurement](reach.py) sorts every nonblank validation target
by how much history its decision read. It separates words from
punctuation, digits and other symbols.

| History read by the decision | Words | Symbols |
|---:|---:|---:|
| 1 unit | 13.8% of 45,090 | 19.7% of 11,700 |
| 2 units | 16.4% of 69,205 | 31.9% of 13,304 |
| 3 units | 17.1% of 36,893 | 35.9% of 6,858 |
| 4 units | 15.8% of 10,769 | 38.9% of 2,085 |
| 5 or more | 18.3% of 3,295 | 45.2% of 815 |

* **Reading further back helps with symbols and hardly with words.**
  Symbol accuracy rises from one in five to nearly one in two. Word
  accuracy stays near one in six at every depth. Words carry the topic.
* **One in four real transitions is outside the fabric's reach.** Of
  200,014 nonblank targets with a known predecessor, 148,130 followed a
  transition observed in training. Every correct answer came from one of
  those. No candidate can produce an unobserved transition, so no reader
  of this kind can exceed 74.1% on these targets. This fabric reached
  36,351, or 18.2%.
* **Twice the experience moved reach very little.** Trained on half the
  rows, the fabric read 1.895 units on average and answered 33,900 of
  these targets. On all rows it read 2.065 and answered 36,351. Word
  accuracy at each depth changed by under two points.

An exact continuation is the wrong yardstick for a bridge. It cannot
credit a different word that stays on topic, and a quarter of real
transitions cannot be matched at all. No measure of topical coherence has
been fixed for this fabric. One is needed before any bridge is claimed.

## SYNTHESIZE

**Established.** One uniform comparison can govern memory content and
memory use at once. From blank, with only the next unit as feedback, the
fabric acquired a readable policy for choosing among four sources. That
policy helped on unseen text. Its content-independent part helped on new
text after all remembered content was cleared.

**Not established.**

* **The fabric does not invent its learning rule.** The candidates,
  write gates, class, credit rule, margin and default are supplied.
* **It did not match the earlier design.** Its best arm is 2,164 below
  the nine-switch learner. The margin of 2 was fixed before training and
  was not varied.
* **Address-level control did not generalize here.** Prediction 2 failed.
* **Transfer is small.** The carried scores changed 2.6% of second-half
  decisions and netted 279.
* **Understanding remains open.** One exact body continuation in 1,730,
  and a lost subject in generation.

This is a host simulation. The host supplies sparse addressing, storage,
scheduling and cycle detection. The official test split stays reserved.

### Changes after the design was frozen

No candidate, statistic, class, margin, credit rule or arm in the
[plan](PLAN.md) changed. Corrections, each rebuilt from blank:

* **Training clock.** The new input pair must be appended after the
  write, as in the original clock. A sanitizer build found this before
  the first complete run.
* **The arm named `blank`.** Its first build wrote address scores. A
  reconciliation against the earlier frequency reader exposed this after
  one validation pass. The arm was corrected to write no score, the
  unintended configuration was kept as `address-only`, and every arm was
  retrained and rescored. The other arms' scores did not change.
* **My own checks.** Three errors in the Python reference for the
  circuits, and four in the Python rebuild, are listed in the
  [reproduction record](#reproduce). None changed a circuit.

### Checks by the same investigator

A separate Python program rebuilt four full arms with different
arithmetic. It counted each event on every history suffix from that
suffix's first occurrence instead of splitting and redistributing. It
reproduced every committed answer, the most frequent record at all
2,373,060 addresses, all 4,337,197 outcome counts with their first
times, every visit total, every recent and missed record, and every
score at both levels. Five separate builds produced identical counts.
Independent external replication remains outstanding.

### Cost

The final build trained a full arm in 9.97 to 10.30 seconds with a peak
resident size near 0.98 GB. A saved state is 248,800,468 bytes, of which
the class scores are 131,080. Times exclude compilation and validation.

## Reproduce

Use the original [training tape](../plasticity/README.md#reproduce), the
pinned WikiText environment and the controlled-write run's validation
recording. Use fresh output directories.

```sh
B=build/cog-to-cogs
W=research/cog-to-cogs/meta-plasticity
P="$B/wikitext2/env/bin/python"
T="$B/wikitext2-consequences/tape"
R="$B/wikitext2-meta-reproduction"
"$P" -IBS "$W/circuits.py"
"$P" -IB "$W/build.py" "$T" "$R/run"
"$P" -IB "$W/evaluate.py" "$B/wikitext2/dataset" "$T" "$R/run" "$B/wikitext2-plastic/eval" "$R/eval"
"$P" -IB "$W/replay.py" "$T" "$R/run" "$R/replay.json"
"$P" -IB "$W/collect.py" "$T" "$R/run" "$R/eval" "$R/replay.json" "$R/results.json"
"$P" -IB "$W/gap.py" "$R/run" "$R/eval" "$R/gap.json"
"$P" -IB "$W/reach.py" "$T" "$R/run" "$R/eval" "$R/reach.json"
```

The first command verifies the three circuits. The second compiles them,
trains seven arms and seals them before any scoring. The third scores
validation once and requires the zero-score arm to repeat the earlier
frequency reader. The fourth must reproduce every stored record. The
fifth and sixth measure the generative gap on the recorded responses. To recount
the earlier learner's offered options, run
`python3.12 -IBS "$W/proposals.py" "$R/proposals.json"`. It needs the
local delayed-response, attention and row-end runs.

Errors found in my own checks during this work, all corrected before the
recorded run:

* Circuit reference: the availability bits were read at the outcome's
  offset; the class table was reported as used when neither table had a
  leader; outputs were compared as integers against bit tuples.
* Circuit emitter: each adder's final carry is a real tap that nothing
  reads. It is emitted and marked unused.
* Python rebuild: one block stride, two list-versus-buffer comparisons,
  and one visibility rule. The trainer creates an address while consuming
  the event that first needs it, so no prediction reads it on that event.

The local record is `build/cog-to-cogs/wikitext2-meta/`. Its sealed
training file has SHA-256
`143d271eff16285470a2f97323d6e073a96abc655cc46d962cab779e75d4ce3d` and its
validation file `077e346edb70617a40b9667694d1b14253729f167042f77affa877d75dcf5f0d`.

Data: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
`wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
WikiText by Merity, Xiong, Bradbury and Socher; Wikipedia contributors,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL.
