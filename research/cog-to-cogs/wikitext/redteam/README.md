# WikiText-2 checkpoint red team

**The checkpoint reproduced its reported 31,293 / 213,886 (14.63%) on
nonblank validation units. Its own most-frequent successor scored 34,290
(16.03%) on the same prefixes.** Activating the cue and order mechanisms
corrected 1,949 misses and lost 4,946 correct predictions. The net cost was
2,997 hits, or 1.40 percentage points.

The most consequential design failure occurs during training. The first
pass rules out every disagreement that the second pass would need to
learn when to trust an early or late cue. Even perfect selection between
the resulting two suggestions at every validation step would fall 26 hits
short of the frequency rule.

[Original score](../validation.json) · [Audit plan](PLAN.md) ·
[Measurements and hashes](results.json) · [Reproduction](#reproduction)

## RAW: what was measured

The [saved checkpoint](../README.md) was trained on all 36,718 raw rows
of the [Hugging Face WikiText-2 training split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
The audit used a read-only copy and the original 3,760 validation rows.
It kept the existing scoring, leading spaces, newline units, empty records
and missing predictions. No fitting, checkpoint selection, changes to
tests or use of the official test split occurred.

* **Next unit:** present the true prefix for each decision. The original
  “text” denominator includes punctuation, numbers and markup. Calling
  this “next-word accuracy” was imprecise. There were 160,631 wrong
  predictions, 14,795 conflicts and 7,167 missing input addresses, plus
  the 31,293 hits. Including formatting and END gives 37,830 / 222,572.
* **Free continuation:** apply the archived prompt rule to every row
  with more than eight whitespace-delimited words. Keep the first eight
  words and all original bytes through the eighth word, then let the
  checkpoint feed back its own emissions. This gave 1,893 cases and
  1,880 distinct prompts. No token cap. Only the learned END counts as
  a natural stop. A cycle requires the same current address and the
  same complete first and latest registers to recur.
* **Evidence:** the [archived decoder](capture.py) and a
  [separate readout](decisions.py) agreed on all 222,572 decisions.
  A [second generation implementation](generation.py) compared entire
  register banks and rescanned the ordered cues at every read. Its
  prompts, emitted bytes, lengths and stop reasons matched all archived
  responses. The [gate replay](replay.py) also checked all 1,112,860
  decisions across five readouts, including failures. The audit reused
  the original investigator and machine. External replication remains open.

## NODES: what each mechanism contributed

All five readouts use the same frozen vocabulary, training counts, tie
order and validation prefixes. Gains and losses compare individual text
decisions with the frequency row.

| Readout | Correct | Accuracy | Gains | Losses | Conflicts |
|---|---:|---:|---:|---:|---:|
| Saved frequency winner after the current unit | 34,290 | 16.03% | 0 | 0 | 0 |
| Direct votes; require unanimity | 33,124 | 15.49% | 1,497 | 2,663 | 5,061 |
| Speaker: direct votes take priority over transfer | 31,128 | 14.55% | 2,095 | 5,257 | 14,375 |
| Order with only direct inputs | 33,564 | 15.69% | 1,606 | 2,332 | 3,874 |
| Saved Order with direct and transferred inputs | 31,293 | 14.63% | 1,949 | 4,946 | 14,795 |

The full reader changed 39,574 frequency predictions. Of its 4,946
losses, 2,806 became wrong answers and 2,140 became conflicts. Among
2,461 nonempty records, frequency scored more hits on 1,116, the full
reader on 301, and 1,044 tied. Adding transferred inputs to direct Order
gained 924 and lost 3,195. The full reader did improve on the pre-order
Speaker by 165 hits. Its fixed endpoint rule can change a decision even
when its learned policy bits never change.

### Why the order pass could never update

1. A direct association from cue `x` at address `k` to output `y`
   requires repeated support and **no** training occurrence where `x`
   was already present at `k` and another output followed.
2. A transferred association at `k` excludes every cue observed there in
   training. None of the 333,558,583 transferred connections could vote
   when the same records were presented again at those addresses.
3. The order circuit can eliminate a choice only when exactly one of the
   first and last votes matches the target. On a repeated training prefix,
   every live direct vote matches the target. Without votes both registers
   are empty. The two correctness signals are therefore always equal.

The [training reconstruction](verify_training.py) verified the separator,
all 76,618 spellings in address order, 705,260 successor counts and their
tie choices, every direct and transfer mask, and all 20,570 unchanged
policies. Of 2,136,211 training events, 329,429 had direct votes, including
231,225 with multiple cue occurrences. Zero had disagreeing endpoints.
The other 1,806,782 had no votes. This follows from the
[eligibility rules](../../language/speaker.py#L91-L120) and the
[teaching rule](../../language/order/ordered.py#L101-L117) on the same
data. Additional passes over these frozen inputs cannot change the outcome.

On training text, the association rule recovered 148,508 extra hits with
zero losses by construction: 585,651 / 2,051,910 (28.54%) versus 437,143
(21.30%) for frequency. Validation reversed that advantage.

### Trace of the first wrong override

On validation row 4, the true prefix ends `or common lobster , is a
species`. The correct next unit is `of`. Training saw `species of` 106
times and `species was` 17 times. An earlier `gammarus` triggered `was`.
The [support trace](support.py) found exactly one route:

| Training row | Earlier cue | Later sequence | Occurrences |
|---:|---|---|---:|
| 34,694 | `gammarus` | `3 @.@` | 2 |
| 33,211 | `Vincent` in `Vincent Fusco` | `3 @.@` | 5 |
| 29,943 | `Vincent` in `St. Vincent` | `species was` | 2 |

The shared prediction of a decimal marker after `3` made `gammarus` and
`Vincent` eligible to share another prediction. Exact spelling also
collapsed the person's name and the place name. Every supporting
occurrence for each of these three links came from one row per link.
Across the model, 352,136 / 846,308 direct links (41.61%) had support in
only one row. Another 358 had support in multiple copies of identical
text. A repeated occurrence can satisfy the threshold within one record.

## REFLECT: limits of the available choices

Every number below uses the original validation targets. A ceiling counts
where the target was present among the choices, with hindsight. No
policy was fitted or saved from these labels.

| Choices available to an ideal selector | Hits possible |
|---|---:|
| One fixed first-or-last choice per current address | 33,785 |
| First or last at each step; frequency only when both empty | 34,264 |
| First, last or frequency at each step | 37,591 |
| Any triggered vote, including middle votes, or frequency | 38,148 |
| Any successor ever observed at the current address | 148,130 |

At 14,795 conflicts, the first endpoint alone was right 1,452 times and
the last alone 1,519 times. Resolving all recoverable conflicts thus
adds at most 2,971 to 31,293. Another 6,726 cases had matching endpoints
but dissenting middle votes. Reversing the earlier cue order while
holding the current address fixed swaps endpoints; the saved tied
policy treats them symmetrically. This property leaves the immediate
choice unchanged. Other changes of order can put different cues at the
ends.

The observed-successor restriction alone excludes 65,756 / 213,886
targets (30.74%): 7,183 unseen targets, 6,689 other cases with an unseen
previous unit and 51,884 missing edges between known units. The remaining
148,130 include 116,837 missed choices. Expanding vocabulary alone leaves
the latter problem intact.

### Formatting and repeated records

* 243 of the 2,461 nonempty validation rows occurred verbatim in training.
  They contributed 1,038 hits in 1,416 text predictions (73.31%).
  On the other rows the score was 30,255 / 212,470 (14.24%).
* `the`, `of`, `,` and `=` contributed 17,541 of 31,293 hits (56.05%).
  The reader got 5,854 / 27,299 punctuation-only targets and 22,680 /
  176,725 units containing letters. Excluding repeated rows and lines
  starting with `=` after whitespace, it got 22,580 / 175,349
  letter-containing units (12.88%); frequency got 24,360 (13.89%).
* All 2,461 correct END predictions followed an **already supplied**
  newline. The reader predicted the newline 8,023 times, correctly on
  1,614 of the 2,461 actual newline targets. Every one of the 1,299
  empty records missed END. Predicting END after a true final newline
  measures a different decision from generating that newline.

### What happens without the true prefix

| Terminal state | Saved reader | Frequency alone |
|---|---:|---:|
| Repeated complete state | 1,463 | 1,535 |
| Natural END | 340 | 281 |
| Missing address | 77 | 77 |
| Disagreeing endpoints | 13 | 0 |
| **Total** | **1,893** | **1,893** |

The saved reader ended naturally on 81 cases where frequency looped.
It also turned 21 frequency endings into loops and one into a conflict.
Of the 340 natural endings, 174 added no letters or digits, including
26 that added just the separator and newline. The first natural end,
row 29, illustrates the difference between termination and fidelity:

> Prompt: Adult H. gammarus live on the continental shelf
>
> Generated: life .
>
> Reference begins: at depths of 0

There were 41 distinct cycles after grouping rotations. The dominant
cycle occurred 1,258 times. Each step is the frequency winner:

| Current | Next | Training count / all successors |
|---|---|---:|
| `the` | `first` | 1,798 / 113,161 |
| `first` | `time` | 238 / 3,978 |
| `time` | `,` | 440 / 2,451 |
| `,` | `and` | 11,668 / 99,913 |
| `and` | `the` | 4,241 / 50,603 |

For 1,192 of those 1,258 loops, no cue fired anywhere on the repeated
lap. Each of the five addresses does have other cue targets. The loop
is inevitable after the full state recurs; reaching it depends on
history. Overall 14,843 of 15,734 generation reads used the frequency
fallback, including terminal reads.

Both readouts reproduced zero complete reference suffixes. Only 138
of 1,893 references have every required training edge. Only 105 survive
the further restriction to frequency winners and stored cue destinations,
even allowing arbitrarily favorable cue activation. On the other hand,
all 1,816 known starting addresses have *some* graph path to END under
that relaxation. The graph alone cannot establish whether the latches
can realize such a path. Exact reproduction is a strict fidelity
diagnostic; it does not grade the meaning of alternative continuations.

The saved reader emitted at least one unit in 1,809 cases. In 308 the
entire emitted sequence occurred inside a training row; each was at most
five units long. No prompt plus output duplicated a whole training row.
The longest contiguous match anywhere in an emission was seven units,
`60 @,@ 000 copies in the first` (validation 2,573; training 26,714).
None of the 1,344 emissions of at least eight units contained an
eight-unit training span. Matching a short span alone cannot establish
copying. These counts describe the observed emissions through the first
repeated state or stop.

## SYNTHESIZE: what the failure establishes

The first pass learns real corpus statistics. The feedback pass receives
no distinguishing evidence, while transfer can carry incidental formatting
relationships into unrelated choices. The fallback can then keep feeding
its own most frequent transitions back to itself. Changing only which
endpoint wins cannot close the measured gap. A learning procedure would
need opportunities to observe errors before filtering them away, and a
way to retain the frequency option when a cue fires.

These findings apply to this specific simulated learner. Python and SQLite
provide the vocabulary addresses, sparse storage, scheduling and cycle
detection. Packed switch circuits implement counting, comparison,
eligibility, latch updates and readout. The audit establishes the behavior
of that combination. It leaves the broader fabric's capacity and fully
internal memory management unresolved.

## Reproduction

Use the original `build/cog-to-cogs/wikitext2/wikitext2-checkpoint.zip`,
its extracted tree in the repository, and the pinned train and validation
Parquet files in `build/cog-to-cogs/wikitext2/dataset/`. The existing
Python 3.12 environment has PyArrow 20.0.0. Each command creates a fresh
output directory and checks its source and data hashes before and after.

```sh
R=research/cog-to-cogs/wikitext/redteam
P=build/cog-to-cogs/wikitext2/env/bin/python
D=build/cog-to-cogs/wikitext2-red-replay
"$P" -IB "$R/capture.py" "$D/capture"
"$P" -IB "$R/verify_training.py" "$D/training"
"$P" -IB "$R/decisions.py" "$D/decisions"
"$P" -IB "$R/generation.py" "$D/generation"
"$P" -IB "$R/replay.py" "$D/replay"
"$P" -IB "$R/support.py" "$D/support"
"$P" -IB "$R/collect.py" "$D"
```

The original evaluation and three examples were known when the audit
was planned. The five-readout gate replay and the detailed support trace
were follow-ups after the first comparison. The [collector](collect.py)
checks all recordings and exports `verified/results.json` and
`verified/wikitext2-redteam.zip`. The ZIP contains the locked scripts,
summaries, times, all validation decisions and every free response.
The checkpoint is separate. Recorded results include the Python executable
hash, so different interpreters can produce different receipts.

Rows use 1-based Parquet order. Unit positions are 0-based including
the leading empty unit. `forced.jsonl` records `[row, predictions]`.
`alternatives.jsonl` records each target, the five predictions in the
table's order, then first and last with fallback. `replay.jsonl` omits the
last two fields. In `routes.jsonl` each read records current address,
frequency winner, first, last, selection, and source. Address 0 means
START on input and END on output; −1 is unknown and −2 is a conflict.

Data: WikiText by Merity, Xiong, Bradbury and Socher; text by Wikipedia
contributors. See the [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
for attribution and licenses.
