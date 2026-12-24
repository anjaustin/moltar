# What can a larger context tell a smaller one?

**The wider passage helped distinguish alternatives after identical
local wording. Splitting a timing forecast into four stages made it
worse.** These are separate questions: *which word fits here?* and
*is a member of this set due yet?*

[Plan](PLAN.md) · [Matched wording](exchange.py) · [Nested events](timing.py)
· [Recount](recount.py) · [Measurements](results.json)

## RAW — one local ambiguity

In WikiText-2 training rows 6 and 47 the sentence starts `It was`.
The following words are `also` and `developed`. Neither word has yet
appeared in either row. Given only that identical opening, a common
word distribution gives equal likelihood to the actual assignment
and to exchanging the two words. Each product contains one factor
for `also` and one for `developed`.

With the [existing set rule](../sets/PLAN.md), the two longer prefixes
select training rows 5 and 4 from the same first five rows. The first
contains only `also` of the two alternatives; the second only
`developed`. This is the first favorable pair in the recording. The
first unfavorable pair, rows 31 and 742, starts `People who`. The first
selection contains both alternatives. The second contains `also` and
misses its actual next word, `wanted`.

We used all 36,718 original training rows and their sealed proposal
records. No new generator was trained. No validation or test rows,
generated text, evaluation changes or neural model were involved.
A row is a proxy for a paragraph. Standalone `. ? !` close sentences;
`, ; :` additionally close fragments. These conventions include
headings and can split abbreviations or miss linguistic boundaries.

## NODES — two different mathematical tests

### 1. Does the wider prefix help after fixing the local words?

Match the entire prefix since the same boundary, with at least two
units after it. For each exact prefix, keep its first position per
row and pair successive rows. Use only the training bank available
**before the earlier row** for both sides. Require different known
letter-containing targets, neither present in either row prefix.
This prevents either word being supplied by copying the prefix.

Let `d` count memberships of the two actual words in their own
selected rows minus memberships after exchange. With local weights
`q(w)` common to both passages, consider multiplying the weight of
each member by `2^b` and normalizing separately in each passage.
Conditional on the unordered pair of words, the local weights and
the two normalization constants cancel:

```text
actual / exchanged likelihood = 2^(b d)
P(actual assignment | the two words) = 1 / (1 + 2^(−b d))
bits saved against the local tie = 1 − log₂(1 + 2^(−b d))
```

This requires positive weights for both alternatives. A tie at `b=0`
is an algebraic property of the local product. We specified `b=1`
before collection and never fitted it.

| Wider evidence given identical local text | Pairs | Favors actual | Favors exchange | Tied | Bits saved at b=1 |
|---|---:|---:|---:|---:|---:|
| Row given sentence prefix | 7,017 | 1,401 | 684 | 4,932 | 188.759 |
| ↳ Both also unseen successors | 1,343 | 205 | 95 | 1,043 | 30.457 |
| Sentence given fragment prefix | 11,061 | 1,968 | 915 | 8,178 | 288.954 |
| ↳ Both also unseen successors | 2,099 | 256 | 124 | 1,719 | 29.871 |

The subset requires a known last input and both transitions absent
at the common clock. The first and third rows started with 30,897 and
40,324 pairs before the symmetric exclusions. A second calculation
from literal text reproduced all five `d` counts for each line.
Matches can share rows and evidence. The two candidate words are
given retrospectively; the figures measure assignment conditional
on knowing those words. They exclude the cost of identifying them.

**The sign holds over an interval.** For total savings `G(b)`, differentiating
gives `G′(0) = Σd/2`. Because a binary variance is at most 1/4,
`−ln(2) Σd²/4 ≤ G″(b) ≤ 0`. Thus

```text
G(b) ≥ b Σd/2 − b² ln(2) Σd²/8.
```

For the main row comparison the sums are `Σd = 792` and `Σd² = 2,466`.
Even the lower bound is positive at one bit (182.34 bits, rounded),
hence positive throughout `0 < b ≤ 1`. The other three lines also
have positive lower bounds. This is a finite calculation on these
pairs; it supplies no population guarantee.

### 2. Does predicting broad events first improve timing?

Take the [original proposals](../sets/sets.cpp) where the actual
target belonged to the eligible pool of known unused units on unseen
pairs, and the selected set was nonempty. Freeze each proposed set
at that instant. For that same set, let `R`, `S`, `F`, `W` denote at
least one hit by row end, sentence end, fragment end or immediately.
Include the closing unit. Then `W ⊆ F ⊆ S ⊆ R`. Under the same
conditioning information and positive denominators:

```text
P(W) = P(R) P(S | R) P(F | S) P(W | F)

       353227   261763   203161    70008       70008
     = ────── × ────── × ────── × ──────  =  ──────
       407928   353227   261763   203161      407928
```

The first-hit counts are 70,008 now, 133,153 later in the fragment,
58,602 later in the sentence, 91,464 later in the row and 54,701
absent. The identity does not require independent events. It would
fail if the four questions silently substituted different sets.

For a class with cumulative counts `n₀…n₄` (total, row, sentence,
fragment, now), give the exclusive “now” outcome prior mass 1 and
each other outcome 1/4. Define `aᵢ = 4nᵢ + 8 − i`. Then

```text
(a₁/a₀)(a₂/a₁)(a₃/a₂)(a₄/a₃) = a₄/a₀ = (n₄+1)/(n₀+2).
```

The reverse tree asks “now?” first and then distinguishes later
outcomes. It recovers the same five leaf probabilities. We checked
both trees by integer cross-products for **2,039,640** class and
position combinations. Independent add-one smoothing at each binary
split would start the four-stage path at 1/16 and the direct question
at 1/2, confounding the comparison.

## REFLECT — what changes when levels share different evidence?

Each conditional can use a different class of earlier observations.
The row class uses the original widths of proposed ticket mass,
distinct prefix size and winning overlap score. For sentence and
fragment, compute the latter two within the current span, using the
same selected row. The word class uses the original widths of mass,
distinct row prefix size and number of known successors of the last
input. Thus even “direct word” has information about the set.

The [calculation](timing.py) hashes the class counts before consulting
each next unit with a proposal. All counts stay at the preceding END
throughout the current row. Score the actual binary event `W` using
`−log₂(q)` for a hit and `−log₂(1−q)` for a miss. The 407,928 trials
span 19,132 rows. Lower loss is better.

| Conditioning rule | Bits per decision | Total bits | Sum of immediate probabilities |
|---|---:|---:|---:|
| Direct, word class | 0.633648 | 258,482.80 | 79,319.33 |
| Row → now | **0.633194** | **258,297.70** | 79,892.45 |
| Row → sentence → now | 0.634486 | 258,824.69 | 82,238.06 |
| Row → sentence → fragment → now | 0.634933 | 259,007.04 | 83,646.00 |
| Same nested events, classes assigned in reverse | 0.648220 | 264,427.19 | 89,921.37 |
| Direct, all four keys together | 0.791110 | 322,715.82 | 136,331.42 |

Row → now saved 185.10 bits against direct. Adding sentence cost
526.99 bits; adding fragment cost another 182.35. The four-level path
beat the reassigned classes by 5,420.16 bits, yet cost **524.24 bits**
against direct. It improved 8,921 rows, worsened 10,082 and tied 129.
The complete tuple formed 96,842 classes; the word key alone formed
1,361. Changing the evidence shared between decisions matters.

In a post-run decomposition, the four levels saved 5,855.52 bits on
immediate hits and spent 6,379.76 more on the 337,920 misses. They
assigned too much probability to “now” overall. The [recount](recount.py)
used exclusive leaf counts, separate boundary indices and reversed
the update loops within each row. All nine total losses agreed within
`5.83 × 10⁻¹¹` bits. An initial diagnostic accidentally reversed the
events as well as the classes. A probability assertion stopped it
before a score was produced. The corrected calculation keeps event
order fixed, as specified in the plan.

## SYNTHESIZE — what follows for learning?

For an actual next word `Y`, local evidence `L` and additional broad
evidence `B`, the best possible reduction in expected log loss is
`I(Y; B | L)`. For imperfect forecasts the reduction is

```text
I(Y; B | L) + error(local) − error(local and broad),
```

where each error is expected KL divergence in bits from the true
conditional distribution to that forecast. This follows by writing
each cross-entropy as entropy plus divergence. We have not measured
the unknown population distribution.

The matched comparisons support using larger relationships to change
**relative odds between alternatives**. A normalized update can do
that within a fixed pool while leaving the pool's total probability
unchanged. The timing result gives no reason to require four serial
approvals. For fixed classes and additive counts, reversing the order
of writes cannot change their sum. A temporal curriculum could matter
if an earlier abstraction changes what a later stage distinguishes,
stores or receives feedback about. We did not test that adaptive
mechanism, semantic composition or free generation here.

The [formation follow-up](formation/README.md) lets the first learned
rule determine which observations share the second one. It compares
all 24 orders of the four objectives and checks what happens when
timing and word choice can use different rules.

## Reproduce

Use the pinned training data, environment and [archived set
commitments](../REPRODUCE.md). Supply fresh receipt paths.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
H=research/cog-to-cogs/hierarchy
D=$(mktemp -d "$B/hierarchy.XXXXXXXX")
"$P" -IB "$H/timing.py" "$B" "$D/timing.json"
"$P" -IB "$H/exchange.py" "$B" "$D/exchange.json"
"$P" -IB "$H/recount.py" "$B" "$D/timing.json" "$D/exchange.json" "$D/results.json"
cmp "$D/results.json" "$H/results.json"
```

Source: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
`wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
These are training-stream diagnostics by the same investigator.
