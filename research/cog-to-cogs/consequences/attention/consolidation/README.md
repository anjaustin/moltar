# An observation can matter before it becomes a prior

**The fabric used transitions absent from its training corpus.** On
WikiText-2 validation, working memory supplied 626 correct replacements
of this kind and displaced 83 correct answers. Another 2,350 replacements
changed one miss to another. Delaying the support writes also increased
cycles in free generation, from 502 to 642.

[Plan](PLAN.md) · [Training clock](clock.cpp) · [Original selection circuit](../attention.cpp) ·
[Measurements](results.json) · [Replay](audit.py) · [Reproduce](#reproduce)

## RAW — one useful distinction, one harmful continuation

In validation row 64 the fabric first observed `, operating Ansons .`.
It had predicted `in` after `operating`. The transition from `operating`
to `Ansons` had never appeared in training. Later the input again ended
in `, operating`. This time the learner had evidence from the current row.

| Position | Earlier evidence at | Immediate writes | Delayed writes | Actual |
|---|---:|---|---|---|
| 112 | 41 | `in` | **`Ansons`** | `Ansons` |
| 113 | 42 | **`and`** | `.` | `and` |

The earlier occurrence supplied the aircraft name. The period belonged
to the first sentence. Working memory carried both forward. Positions
count earlier units, including the leading empty unit. Each prediction
was committed before the corresponding real unit was supplied. This
example comes from the recorded validation stream, with true history at
each step. The separate free-generation results are below.

## NODES — change the write schedule

The [previous attention learner](../README.md) compared the incumbent
with a value retrieved from this row. During training, the same observation
had already entered the long-term counts. At validation those counts
were frozen. No training dispute could teach the learner what to do when
only working memory supported a transition.

We gave the binding comparison a separate view of the observation bank:

1. **During a row**, recall earlier external observations immediately.
   Measure long-term support using only completed training rows.
2. **After each outcome**, update preference counts for the disputes
   committed before that outcome. The comparison circuit is unchanged.
3. **After END**, deliver that row's observations to the support bank
   in their original order. Clear working memory.

The local, matching and gap stages retain their original clocks. They
cannot read binding credit. The first two attention stages kept all
9,798 of their credit records. We initialized binding credit from blank
and replayed the earlier stages' saved pre-outcome signals. The validation
reader was byte-identical across the two schedules. With binding disabled,
all decisions and generations matched byte for byte.

Of 621,982 training disagreements, 980 had no prior probe address and
could not compete. Of 621,002 contests, 173,134 proposed a transition
absent from prior rows. There were 7,572 learned binding addresses, 1,030
for proposals absent from the last input's long-term support. The previous
counts were 6,173 and zero. These addresses encode evidence relationships
and magnitudes. They contain no words, reference answers or subject labels.

The host supplies sparse addressing, storage, the two write schedules,
row management and exact cycle detection. The switch circuits implement
comparison, counting, selection and credit. The learner did not discover
the schedules or the available operations. This is a host simulation.

## REFLECT — previous observation versus previous training

The [original scorer](../../../plasticity/evaluate.py) measured all
213,886 nonblank validation units. The local control, immediate writes
and delayed writes made 39,531, 42,043 and **42,777** correct predictions,
respectively. The last fraction is just below one fifth.

| Delayed attention compared with | Decisions changed | Gains | Losses | Net |
|---|---:|---:|---:|---:|
| Immediate attention | 6,573 | 1,075 | 341 | +734 |
| All three pathways disconnected | 56,845 | 7,163 | 3,917 | +3,246 |
| Matching disconnected | 26,179 | 3,190 | 2,140 | +1,050 |
| Gap disconnected | 20,322 | 2,029 | 1,533 | +496 |
| Binding disconnected | 11,829 | 1,868 | 630 | +1,238 |
| Accept every proposal | 91,645 | 14,346 | 5,832 | +8,514 |

The earlier stages interact. Their effects when removed individually
need not sum to the total. In execution order the changes were +1,426
from matching, +582 from gap and +1,238 from binding. The gain over
all disconnected was 2,332 on the 175,349 targets with letters in body
rows absent from training.

| Transition proposed by working memory | Disputes | Accepted with immediate writes | Accepted with delayed writes | Delayed gains | Delayed losses |
|---|---:|---:|---:|---:|---:|
| Present in training | 50,729 | 6,462 | 8,770 | 1,242 | 547 |
| Absent from training | 12,930 | 0 | 3,059 | 626 | 83 |

Here a transition is the ordered pair of the latest input and proposed
successor. Both units have known identities. Every accepted new pair
was observed earlier in the same row. This demonstrates reuse of new
evidence. It does not establish transfer to unseen vocabulary, reasoning
about the subject, or discovery of a general language rule.

## SYNTHESIZE — free generation still fails

Each reader received the original eight-word prompts. No token cap,
forced stop or update from generated words was used. An exact repeat
of predictive state is recorded as a cycle. The key covers the local
history depth, prompt length, provenance and launch maturity. Prompt
memory stays fixed throughout free generation.

| Reader | Correct first / 1,893 | END | Cycles | Exact with END | Exact body / 1,730 |
|---|---:|---:|---:|---:|---:|
| All disconnected | 431 | 1,892 | 1 | 65 | 0 |
| Immediate attention | 441 | 1,391 | 502 | 64 | 1 |
| **Delayed attention** | **440** | **1,251** | **642** | **63** | **1** |
| Without matching | 433 | 1,139 | 754 | 59 | 0 |
| Without gap | 439 | 1,294 | 599 | 62 | 1 |
| Without binding | 440 | 1,494 | 399 | 69 | 1 |
| Accept every proposal | 325 | 825 | 1,068 | 1 | 1 |

Compared with immediate writes, 185 natural endings became cycles and
45 cycles became natural endings. Working memory changed 1,320 emitted
units to transitions missing from training across 159 responses. In 157
it did so after the first emission. Of the 159, 124 cycled and 35 ended.
This overlap alone does not establish which individual choices caused loops.

The only exact body continuation was ` secretary .` and newline. The
same completion occurred with binding disabled. A single successful
recall leaves open the next question: how does the learner decide which
other consequences of that earlier occurrence still apply here?

This is a follow-up on a previously examined validation split. The
official test remains reserved. All earlier checkpoints and failures
remain separate. No production setting or application code changed.

## Reproduce

Use the original local [delayed-response](../../README.md#reproduce)
and [attention](../README.md#reproduce) runs, including their receipts.
The scoring locks use the archived validation hashes. Use Python 3.12,
PyArrow 20 and the recorded Apple Clang toolchain.

```sh
B=build/cog-to-cogs
W=research/cog-to-cogs/consequences/attention/consolidation
P="$B/wikitext2/env/bin/python"
C="$B/wikitext2-consequences"
A="$B/wikitext2-attention"
R="$B/wikitext2-consolidation-reproduction"
"$P" -IB "$W/consolidate.py" "$C" "$A" "$R/run"
"$P" -IB "$W/compare.py" "$B/wikitext2/dataset" "$C" "$A" "$R" "$B/wikitext2-plastic" "$B/wikitext2-red"
"$P" -IB "$W/audit.py" "$C" "$A" "$R" "$R/replay.json"
"$P" -IB "$W/preserve.py" "$C" "$A" "$R" "$B/wikitext2-plastic" "$B/wikitext2-red" "$R/verified"
"$P" -IB "$W/generate.py" "$C" "$A" "$R" --prompt " Homarus gammarus , known as the European lobster"
```

The additional training pass took 9.157449209 seconds and reached
738,803,712 bytes peak resident size. The credit file is 277,928 bytes.
Python replay checked all 2,136,211 training decisions, every credit
address, 1,335,432 forced decisions and 11,358 free runs. Independent
external replication remains outstanding.

The local archive `build/cog-to-cogs/wikitext2-consolidation/verified/wikitext2-consolidation.zip`
has 52 entries, SHA-256 `0325dca96185d0b692a49c123c350fbcb0d3adf66fd5c64d1ee198cfd4abc08a`.
It depends on the two parent archives for shared sources and data.
[Dataset revision and attribution](../../README.md#reproduce).
