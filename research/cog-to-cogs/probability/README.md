# What memory and probability can generate

**GEN learned when to reuse earlier text. It still loses the subject
when it needs to introduce something new.** With one opportunity per
step to read its private history, GEN gave the actual continuation more
probability than the corpus-only reader on 1,488 of 1,893 prompts. Loss
fell from 9.367 to 8.973 bits per unit. All of the net gain came from
units already seen in the passage.

The corrected generator finished **7,572 of 7,572** runs naturally with
a single initial forecast from MEM, and another 7,572 of 7,572 without
it. No token limit or forced ending was used. None of the sampled
responses reproduced a complete body continuation.

[Original plan](PLAN.md) · [Failure and correction](ONE.md) ·
[Measurements](results.json) · [Generate](generate.py) · [Reproduce](#reproduce)

## RAW — the same text and a separate reader

We trained from blank on all 36,718 training rows of
[WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext)
in order, once per checkpoint. The tape has 2,099,493 units plus one
END per row. The learned separator is a space. A unit may be a word,
punctuation, a newline or the empty string. We kept all 3,760 validation
rows and the original 1,893 prompts ending after eight nonblank words.
The first continuation unit through END accounts for 199,154 decisions.
The official test split stays reserved.

In the [earlier split](../meta-plasticity/document/rails/README.md),
77 prompts ended in a unit missing from the training vocabulary. MEM
had no forecast for them. The other 1,816 responses reached END but
emitted no adjacent pair absent from training. A distribution over the
76,618 training types alone would give zero probability to 1,383 true
continuations: they contain 6,417 occurrences of unknown spellings.

MEM still sees only external observations. The original class-only
document reader runs in a separate process. It can pass one forecast
to GEN, then exits. GEN gets the literal prompt and keeps its own
sequence. Only that sequence grows during generation. No generated
unit changes either checkpoint or enters a training stream.

## NODES — where does the next unit come from?

The [word tree](routing.h) indexes suffixes of the sequence. A suffix
gets a more specific address when its observed successors disagree.
After training, all 2,373,060 addresses, 4,337,197 outcome records,
totals and occurrence links matched the earlier document reader.

* `corpus` offers the empirical successor distribution at each matching
  address, longest first. At depth zero, each outcome gets one ticket
  per distinct training predecessor. There are 705,260 tickets including
  boundaries.
* `history` also offers the successors of earlier occurrences in GEN's
  sequence. At each length this offer precedes the corpus offer. At
  depth zero it offers all earlier units of the sequence.
* `handoff` takes the first answer from MEM when available and uses
  `history` for the rest. A missing answer leaves GEN in charge from
  the first step.
* `single` and `single-handoff` are the [follow-up](ONE.md). Only
  the longest matching private suffix gets an offer. If there is no
  positive match, the private offer is at depth zero. The corpus offers
  remain available.

### Learning a distribution

The [trainer](fabric.cpp) commits the addresses, totals and current
votes before reading the next external unit. An offer's class records
the source, bit widths of match length, visits and distinct successors,
and whether its peer offers a distribution at the same length.
On revelation, credit **pass** up to the first offer that contains the
observed outcome, credit **take** there and stop. Multiple offers
sharing a class read the same pre-event votes. Their writes accumulate.
Corpus content waits until the row ends.

At inference, an offer with `a` takes and `b` passes is accepted with
probability `(a+1)/(a+b+2)`. On acceptance, draw one of its observations
uniformly. For scoring, sum the probability of emitting the actual unit
through **every** route. The credit rule learns first support; a unit
can also have substantial mass at later addresses.

Passing every word offer invokes a second tree trained on the 76,618
distinct spellings in order of first appearance, including 639,390
scalar and stop events. Its final fallback is uniform over a spelling
stop and every Unicode scalar except the separator. Stopping immediately
spells the empty unit. Only the word tree can emit row END. An unknown
spelling retains its literal identity in the current sequence.

The supplied [switch circuits](draw.py) implement integer updates,
comparisons, xorshift32 and rejection draws. Sparse indexing, occurrence
redistribution, storage, scheduling, compilation and cycle detection
use host code. Probability logging uses floating point after the
choice. The model probabilities describe independent uniform draws;
the reproducible samples use a finite bit stream initialized from
the seed and observed prefix.

## REFLECT — two ways the design failed

### A longer repeat could make escape impossible

The first `history` run repeated 296 units on prompt 10. With MEM's
handoff, prompt 1 repeated 108 units. We interrupted both processes,
preserved the partial files and fixed the [follow-up design](ONE.md)
before reading the continuation scores. The corrected reader trained
from blank. Both trees, the corpus votes, the spelling votes and the
spelling training log matched the original.

Every extra matching suffix in `history` gave the repeated passage
another chance to select its own successor. Above depth 87 there is
no corpus offer and no learned private class. Each such gate takes
or passes with equal probability. An [exhaustive traversal](period.cpp)
of all 4,294,967,295 nonzero draw states found at most 32 consecutive
passes, ignoring rejected draws. When at least 33 such offers must
all lead to the same next phase, and appending that phase preserves the
condition, the future output is periodic. The [detector](certificate.h)
records failure at that point. A repeated suffix alone is insufficient.

The diagnosis also explains a problem with ideal independent draws.
After entering the condition with 33 agreeing offers, the chance of
passing them all is 2⁻³³. After another matching unit it is at most
2⁻³⁴, then 2⁻³⁵, and so on. Summing bounds the probability of ever
leaving this repetition by 2⁻³². Even an ideal draw stream leaves
positive probability on infinite output in this design.

With `single`, at most one private gate precedes or interrupts a finite
list of corpus offers. Every gate has a positive pass probability and
there is a positive route to END at depth zero. The finite set of gate
values and bounded number of offers give a uniform positive lower bound
on that route. The spelling tree has the same property for stop. Under
independent draws this implies eventual completion with probability one.
For the actual deterministic stream we report the observed endings.

| Seed | `corpus` cycles | `history` | `handoff` | `single` | `single-handoff` |
|---:|---:|---:|---:|---:|---:|
| **1** | 0 | 182 | 200 | 0 | 0 |
| 2 | 0 | 193 | 181 | 0 | 0 |
| 3 | 0 | 206 | 194 | 0 | 0 |
| 4 | 0 | 202 | 197 | 0 | 0 |

Each cell covers 1,893 prompts. Every remaining run reached END.
The original policies account for 1,555 certified failures. The two
interrupted files agree through the first certificate in each, then
contain another 29,834 and 23,674 complete units matching the predicted
periods. The second file ends with four bytes of an incomplete record.

### A better likelihood can hide worse prediction of new words

For each real continuation we summed `−log₂ P(actual unit | prefix)`
through END. Lower is better. The first three detail rows partition the
total. The remaining rows show overlapping subsets.

| Targets | Units | `corpus` bits/unit | `history` | `single` |
|---|---:|---:|---:|---:|
| **All continuations** | **199,154** | **9.367** | **8.806** | **8.973** |
| Already in this row | 76,752 | 6.567 | 4.753 | 5.254 |
| First occurrence in this row | 120,509 | 11.297 | 11.526 | 11.482 |
| END | 1,893 | 0.000195 | 0.000195 | 0.000195 |
| Known pair seen in training | 137,235 | 6.380 | 6.196 | 6.256 |
| Known pair absent from training | 47,530 | 14.745 | 13.853 | 14.044 |
| ↳ Target earlier in row | 12,340 | 12.379 | 7.599 | 8.617 |
| ↳ Target new to row | 35,190 | 15.575 | 16.047 | 15.947 |
| Unknown spelling, earlier in row | 1,494 | 36.454 | 8.809 | 19.740 |
| Unknown spelling, new to row | 4,923 | 36.024 | 36.214 | 36.031 |

`history` saved 111,642.065 bits against `corpus` (1,590 rows improved,
303 worsened). `single` saved 78,501.041 (1,488 improved, 405 worsened).
The latter saved 100,796.545 bits on earlier units and spent 22,295.504
more on first occurrences. The stronger likelihood of `history` came
with the free-generation failures above.

One draw on each of 213,886 nonblank observations gave 18,309,
18,985 and 18,873 hits under the original vocabulary protocol. Counting
literal matches also credits 0, 53 and 51 unknown spellings respectively.
On literal matches `single` gained 4,306 and lost 3,691 against `corpus`.
Frozen MEM's deterministic forecast had 38,492 hits. These are different
decisions: a sample can miss even when the correct word has the most mass.

Both handoffs preserved all 1,816 available first forecasts, including
1,410 wrong ones. Those wrong point choices give the corresponding true
continuations zero probability. Neither handoff inherits the finite loss
reported for its underlying generator.

## SYNTHESIZE — what makes a new transition?

| Primary seed | Natural ends | Ends with letters | First correct | Through 5 | Exact | Distinct | Reused | Immediate repeats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real text | | | | | | 23.36 | 1.53 | 0.09% |
| Original `split` | 1,816 | 1,646 | 406 | 7 | 61 | 22.01 | 1.02 | 0.03% |
| `corpus` | 1,893 | 1,809 | 181 | 2 | 19 | 24.03 | 0.81 | 0.07% |
| `history` | 1,711 | 1,631 | 202 | 2 | 21 | 23.17 | 1.20 | 0.44% |
| `handoff` | 1,693 | 1,601 | 406 | 3 | 35 | 22.97 | 1.17 | 0.56% |
| `single` | 1,893 | 1,819 | 198 | 2 | 21 | 23.30 | 1.19 | 0.34% |
| `single-handoff` | 1,893 | 1,805 | 406 | 3 | 29 | 23.01 | 1.15 | 0.39% |

Through five has 1,737 eligible continuations. The original split matched
one of 1,730 body continuations. All exact matches of the sampled readers
were headings. On the 77 prompts with no MEM answer, `single-handoff`
produced letters and reached END in all 77 on seed 1. It got zero of
their first units right.

The [original lexical measure](../meta-plasticity/document/topic.py)
uses the first 30 known letter-containing words for scoring only,
including recorded prefixes of failures. On 1,637 prompts scorable
by both `single-handoff` and `split`, the corrected handoff gained
1.054 distinct words and 0.140 distinct prompt words per response.
It reused more on 554 prompts, fewer on 437 and the same on 646.
**The repeat guard failed.** Of 174 immediate repeats, 114 came from
the private depth-zero distribution and 28 from a private suffix match.

| `single-handoff` seed | Emissions | Correct first | END with letters | Unseen / known pairs | Distinct | Reused | Repeats |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 230,237 | 406 | 1,805 | 52,281 / 224,117 | 23.01 | 1.15 | 0.39% |
| 2 | 225,666 | 409 | 1,805 | 51,221 / 219,496 | 23.07 | 1.15 | 0.31% |
| 3 | 233,372 | 406 | 1,801 | 53,193 / 227,263 | 23.11 | 1.16 | 0.37% |
| 4 | 236,840 | 408 | 1,795 | 53,653 / 230,314 | 23.17 | 1.23 | 0.37% |

### Tracing the source of novelty

On seed 1, 1,722 corrected handoff responses included at least one
known-unit transition absent from training. Of 52,281 occurrences,
50,937 were also the first occurrence of that pair in the private
sequence. [Tracing those choices](report.py) gave:

* **35,226** from corpus depth zero: draw by the number of distinct
  training predecessors.
* **13,461** from private depth zero: draw among earlier units without
  matching the current suffix.
* **2,250** from spelling a known unit.
* **Zero** from a positive-length match. A corpus match must have
  seen the pair in training. A private match must have seen it in
  the current sequence.

This puts a precise limit on how the passage can guide a new choice.
Consider a candidate `y` absent from this passage whose pair with the
current unit was absent from training. All positive-length offers and
all private offers give `y` zero mass. Its probability is

```text
P(y | prefix) = reach_base(prefix) × [g × corpus_base(y) + (1−g) × spelling(y)]
```

The first factor cancels in the odds between any two such candidates.
The remaining weight `g` can change only with the peer flag at depth
zero. In a [post-run calculation](novel.py), this formula reproduced
all 35,190 such targets across 1,717 prompts for every policy, with
maximum relative difference below 10⁻¹⁵. `single` used one mixture at
8,604 positions and the other at 26,586. `corpus` and `history` each
used one fixed mixture throughout.

The first validation prompt illustrates the limit. After
`Homarus gammarus , known as the European lobster` the reference starts
`or common lobster , is`. MEM supplied `)`. GEN drew `rises` from the
one-unit suffix `)`, then `harmolodics Tancredo 's` from corpus depth
zero. The complete 101-unit sample is in [the record](results.json)
under `free → 1 → single-handoff → first_prompt`.

The missing function is a learned way for earlier observations to
change **which** new successor is likely even when the adjacent pair
has never occurred. The present fabric can change how much mass reaches
that choice. Its two mixtures cannot express a different ranking for
each subject. Lexical overlap and natural endings do not establish
coherence or understanding.

## Reproduce

Use the [document run](../meta-plasticity/document/README.md#reproduce)
and [separated reader](../meta-plasticity/document/rails/README.md#reproduce),
the original tape, the pinned PyArrow environment and a fresh directory.
Run from the repository root. The training and recording scripts reject
existing output directories.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
T="$B/wikitext2-consequences/tape"
D="$B/wikitext2-document"
R="$B/wikitext2-rails"
V="$B/wikitext2/dataset"
W=research/cog-to-cogs/probability
G="$B/wikitext2-probability-reproduction"
"$P" -IB "$W/fit.py" "$T" "$G/run"
"$P" -IB "$W/one.py" "$T" "$G/run" "$G/one"
"$P" -IB "$W/observe.py" "$V" "$T" "$D" "$R" "$G" "$G/confirmed"
"$P" -IB "$W/replay.py" "$T" "$G" "$G/confirmed" "$V" "$G/confirmed/replay.json"
"$P" -IB "$W/report.py" "$V" "$T" "$D" "$R" "$G" "$G/confirmed" \
  "$G/confirmed/replay.json" "$G/results.json"
"$P" -IB "$W/generate.py" "$T" "$D" "$G" --arm single-handoff --seed 1 \
  --prompt ' Homarus gammarus , known as the European lobster'
"$P" -IB "$W/preserve.py" "$V" "$T" "$D" "$R" "$G" "$G/results.json" "$G/verified"
```

Training took 6.797 and 10.292 seconds on this host inside the measured
training loops. The checkpoints occupy 184,283,584 and 184,283,812 bytes
plus the shared 2,557,560 bytes of spellings. The [compiler](fit.py)
checks arithmetic and literal switch ticks. The [Python replay](replay.py)
uses the saved address index and counts each occurrence on every
indexed suffix from the start. It checks the committed offers, votes,
outcomes and probabilities by a forward sum. Its first implementation
overwrote a second write to the same class at event 223; correcting
the replay to accumulate both writes required no training changes.

The replay checked 667,716 observed decisions, 37,860 free runs and
4,620,711 free decisions, including all periodic failures. The largest
relative probability difference was 2.1553516601179437 × 10⁻¹⁵. After
retiring the original recorder entrypoint that lacked cycle diagnosis,
all 29 binary recordings matched byte for byte. The [standalone
generator](generate.py) reproduced all seed-1 responses in reverse
prompt order for `corpus`, `single` and `single-handoff`.

These checks are by the same investigator on previously examined
validation data. Independent replication and human assessment remain
open. The rule, clocks, priors, classes and correction were supplied.
No production path or frozen LFM2 weight changed.

Local run: `build/cog-to-cogs/wikitext2-probability/`. The paired
archives are `verified/wikitext2-probability.zip` under that run and
`verified/wikitext2-rails.zip` under the rails run. Each has a SHA-256
sidecar. The [results](results.json) include both training seals,
the source hashes and the replay measurements.

Data: `Salesforce/wikitext`, `wikitext-2-raw-v1`, revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. WikiText by Merity, Xiong,
Bradbury and Socher; Wikipedia contributors,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL.
