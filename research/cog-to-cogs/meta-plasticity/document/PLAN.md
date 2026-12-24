# Can a carried document state keep the fabric on its subject?

## RAW

The [fabric](../README.md) reads about two units of history per decision.
Real continuations re-use 1.53 distinct prompt words among their first 30
words; the fabric re-uses 1.00. On the training rows, 31.8% of word
targets already occurred earlier in the same document. The fabric cannot
reach most of them: keeping only the last 4 distinct document units
covers 2.1%, 16 covers 12.8%, 64 covers 29.5%.

A word almost never equals the unit just read, so the missing
information is not adjacent. It is the document.

## NODES

**Carried state.** The 16 most recent distinct units of the current
document, most recent first. A document begins after each END. In free
generation the generated units enter it. The length is fixed here, before
training, because the machine has 5.9 GB of memory available.

**Document-conditioned outcomes.** When the input is unit `x` and `u` is
among the kept units, record the outcome `y` under the pair `(u, x)`.
Each pair keeps its most frequent outcome, earliest breaking ties. This
is the statistic the root addresses already keep.

**One more use of the existing transaction.** After the path of addresses
has produced its answer `R`, the kept units challenge it in order, most
recent first.

1. A challenge exists only if the pair `(u, x)` has a recorded outcome
   different from `R`.
2. The existing selection circuit decides, using class scores only. The
   class records whether `u` is the most recent kept unit, the bit width
   of the pair's visits and the bit width of the pair's support for `R`.
   It contains no unit identities.
3. When the outcome equals `R` or the challenge, that side gains one
   count. Otherwise nothing.

| Supplied | Learned from blank |
|---|---|
| The carried state and its length of 16 | Every outcome recorded under a pair |
| Pair addressing, the class, the credit rule, the margin of 2 | When a challenge is accepted, per class |
| Challenges follow the path of addresses | Everything the earlier fabric learned |

## REFLECT

The [topic measure](../topic.py) is fixed before this build. For each
eight-unit prompt, count distinct prompt words that reappear among the
first 30 words of a continuation. Real continuations give the reference.
Repeating one word cannot raise the count. Two guards are reported with
it: distinct words and immediate repeats.

| Quantity | Real continuation | Fabric with both scores |
|---|---:|---:|
| Distinct prompt words re-used, mean | 1.53 | 1.00 |
| Continuations re-using at least one | 78.4% | 65.3% |
| Distinct words, mean | 23.4 | 21.9 |
| Immediate repeats | 0.1% | 0.0% |

Predictions, each falsifiable:

| # | Prediction | Falsified if |
|---|---|---|
| 6 | Each document arm beats its control on nonblank validation. | Paired net is zero or negative. |
| 7 | Part of the gain is on targets that occurred earlier in the document. | No gains in that group. |
| 8 | Each document arm re-uses more distinct prompt words than its control, with no fewer distinct words. | Either fails. |
| 9 | The earlier arms are unchanged by the new code. | Any saved state differs byte for byte. |

Arms, one pass from blank:

| Arm | Path scores | Document challenges |
|---|---|---|
| `document` | address and class | on |
| `document-class` | class only | on |
| `learned` | address and class | off, control for `document` |
| `pooled-only` | class only | off, control for `document-class` |
| `document-prefix` | address and class | on, first 2,000 rows, for the separate rebuild |

The other earlier arms are rebuilt with challenges off and must also
match prediction 9.

## SYNTHESIZE

Seal every arm before scoring. One validation pass per arm with the
original protocol. Report paired gains and losses, the topic measure with
its guards, free generation, and the generative gap at units one through
five. Freeze the length, class, order and margin after the first score.
Record any later code change with its reason. Keep the official test
split reserved.
