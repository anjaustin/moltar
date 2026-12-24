# Does learning the broad distinction first help?

**It helped predict which unit came next and hurt the timing forecast.**
Learning first about the whole row, then the sentence, fragment and
immediate step gave the lowest next-unit loss of all 24 orders. It gave
the highest loss on the primary question: when would the proposed set
first have a member in the text? Reversing that order gave the lowest
timing loss. The two questions can use [separate distributions](#timing-and-choice).

[Original plan](PLAN.md) · [Recorded features](frozen.py) · [Partitions](partition.py)
· [Replay](replay.py) · [Results and learned splits](results.json)

## RAW — what can change when the order changes?

In the [earlier study](../README.md), adding the same observations to
the same tables in a different order could never change the result.
Here the first rule decides which observations will share the second
rule. For example, in the final block the broad-first order learned
to separate proposed sets with at most 4,095 corpus tickets from larger
sets. In the smaller group its next question was about how many distinct
units had followed the last input. In the larger group it asked how many
distinct units were already in the row. The local-first order began by
separating inputs with at most 31 known successors from the rest.

Both orders saw the same eight quantities on every decision: the bit
lengths of the proposed ticket mass, the last input's successor count,
and the distinct prefix size and weighted overlap with the selected
training row at each of three scales. A row stands in for a paragraph;
standalone `. ? !` close sentences, and `, ; :` also close fragments.
The [set rule](../../sets/PLAN.md) and the boundaries were supplied.
The thresholds and the groups sharing each subsequent rule were learned.

Use only the original WikiText-2 training observations. There were
407,928 cases in 19,132 of 36,718 rows, with 96,842 different feature
tuples and 37,003 distinct target units. Each had a nonempty proposal,
a known target new to this row and a previously unseen adjacent pair.
Space-delimited units include punctuation. We used the recorded features
from before the observation and resolved the first hit of that exact
proposal through row end. Choosing which cases to score uses the outcome.
This calculation omits the cost of predicting eligibility.

## NODES — four learned binary decisions

At each split, choose a field and threshold that reduce the sum of
squared probability errors the most. For children with sizes `a,b` and
class count vectors `u,v`, the reduction is

```text
‖u‖²/a + ‖v‖²/b − ‖u+v‖²/(a+b) = ‖b u − a v‖² / [a b (a+b)].
```

The two sides give independent ways to select the cut by exact integer
comparisons. Freeze the cut, then fit a separate question in each child.
Every case reaches a final group, including cases where a proposed
member never appears. At most four answers identify one of at most
16 groups. The rules, training history and readout tables take additional
space. Equal depth limits do not guarantee equal numbers of nonempty
groups or equal table sizes.

* **Broad first:** learn to predict a hit by the end of the row, then
  the sentence, then the fragment, then right now.
* **Local first:** learn the same four objectives in reverse order.
* **Joint:** distinguish the five exclusive outcomes at each split:
  now, later this fragment, later this sentence, later this row, absent.
* **Pooled:** one group for every observation.

Each stage can use all eight fields. The order refers to the feedback
used to form each distinction. The chronological order of text never
changes. Refit from the entire completed prefix at 0, 1, 2, 4, 8, …
rows and score the next block with all rules and counts frozen. The
last block runs from row 32,769 through 36,718. The original proposals
and the known vocabulary still advance after each external row.

Each group forecasts all five outcomes, with prior mass 1 on now and
1/4 on each other outcome. Its immediate probability is the marginal
for now. Separately, use the same group to predict the next literal
unit. **No target identity chooses a split.** The word readout uses
earlier target counts. With `N` earlier cases, `V` known types, overall
count `n_y`, group count `c_y`, group total `C` and `D` distinct targets:

```text
base(y) = (n_y + 1)/(N + V)
q(y)    = (c_y + D base(y))/(C + D)
```

An empty group uses `base`. Each distribution sums to one over all
known types. There is no access to the current row's future words.

## REFLECT — timing and literal identity diverged

Loss in bits per case, lower is better. The primary comparison was
five-way timing for broad first versus local first.

| Formation order | First hit | Immediate marginal | Literal unit |
|---|---:|---:|---:|
| Broad first | 2.159422 | 0.635995 | **13.455111** |
| Local first | **2.132759** | **0.635654** | 13.521436 |
| Joint | 2.141402 | 0.639099 | 13.543298 |
| Pooled | 2.241379 | 0.663127 | 13.541165 |

| Broad first versus local first | Bits saved | Better rows | Worse | Tied |
|---|---:|---:|---:|---:|
| First hit | −10,876.35 | 7,638 | 11,490 | 4 |
| Immediate marginal | −138.76 | 9,665 | 9,463 | 4 |
| Literal unit | +27,055.56 | 10,838 | 8,255 | 39 |

Paired signs use exact products of the probabilities for the row. A
majority of better rows can still cost more bits. In the eight blocks
where both orders used all 16 groups (354,072 cases), broad first cost
9,814.46 bits on timing and saved 23,188.13 on literal units.

### Was starting with the whole row important?

We [specified two further checks](DIAGNOSTICS.md) after seeing these
results. In the [24 orders](orders.json), the six starting with the row
averaged 13.469898 bits per literal unit. The corresponding means for
sentence, fragment and immediate were 13.535272, 13.575647 and 13.507403.
Moving the row question from second to first helped literal prediction
in **all six** comparisons holding the remaining two positions fixed.

| Exchange neighboring objectives, broader one earlier | Lower first-hit loss | Lower immediate loss | Lower literal loss |
|---|---:|---:|---:|
| Positions 1 and 2 | 6/12 | 8/12 | 8/12 |
| Positions 2 and 3 | 4/12 | 6/12 | 7/12 |
| Positions 3 and 4 | 3/12 | 5/12 | 4/12 |

The comparisons reuse the same cases. They support testing the first
distinction separately from the rest of the sequence.

### Did the gain survive fixing the alternatives?

Let `E` be the eligible pool and `S` the proposed subset. Let `A` be
the side containing the observation, either `S` or `E \ S`. Within
that side let `F` contain all units with the observed unit's exact
earlier count `n_y`. At scoring time follow the observed branch of

```text
q(y) = q(E) × q(A | E) × q(F | A) × q(y | F).
```

These factors all come from the literal distribution. Its mass on `S`
can differ from the probability produced by the timing readout.

| Part of literal loss | Bits saved by broad first vs local first | vs pooled |
|---|---:|---:|
| Eligibility | +875.70 | +18,800.23 |
| Correct side given eligibility | −79.23 | +4,279.69 |
| Earlier count given side | −3,585.74 | +90,464.07 |
| Identity given side and count | +29,844.83 | −78,440.34 |
| Total | +27,055.56 | +35,103.64 |

With eligibility and side fixed, broad first saved **26,259.09 bits**
over local first: 1,720.39 on 70,008 proposed members and 24,538.70
on the 337,920 other units. But it spent **130,187.48 more bits** than
the original corpus weights, which count distinct earlier predecessors.
Those weights use all earlier rows, including observations ineligible
for this diagnostic, and update more frequently.

The [accounting](choice.json) also exposes a failure among equally
frequent units. When `n_y = 0` all four learned distributions are
uniform within `F`. With a positive count and more than one alternative
(257,820 cases), uniform choice cost 7.048457 bits per case, corpus
weights 7.013440, broad first 7.352702 and local first 7.468460.
Broad first lost less than local first here. Both lost to uniform.

## SYNTHESIZE

### Timing and choice

In the earlier [lobster response](../../sets/README.md#synthesize--what-happens-when-gen-supplies-the-next-key),
the same proposed set contained `carapace` and a quotation mark. Knowing
that a member is due now gives no preference between those two units.
If the next observation is `carapace`, timing should get credit for
predicting membership even if the word distribution favored the quote.

Let `g` be the probability that a member of `S` is due now, and `w`
be positive word weights. Write `W(A)` for their sum on a side. Both
sides were nonempty in all 407,928 cases. The two methods can share
the proposal and have separate feedback:

```text
P(y | E) = g       × w(y)/W(S)       for y in S
           (1 − g) × w(y)/W(E \ S)   for y in E \ S.
```

The total is `g + (1 − g) = 1`. At a fixed proposal the loss is the
sum of the binary timing loss and the word loss within the observed
side. Changing `g` cannot change the relative odds of two members.
Changing the normalized member weights cannot change the mass of `S`.
The timing rule can learn from hits and misses. The word rule can learn
from which unit occurred among the alternatives on the observed side.
These feedback signals need no assumption of statistical independence.
Shared parameters or a change in generated history could still couple
the two tasks.

We [crossed](separate.py) eight timing rules with five word distributions
on the same training cases. The table shows a subset in bits per case;
the [full results](separation.json) include all 40 combinations. These
scores condition on reaching the eligible corpus route. They exclude the
cost of getting there, including any competing spelling or suffix routes.
Lower is better.

| Timing method ↓ / word weights → | Broad first | Local first | Corpus tickets |
|---|---:|---:|---:|
| Broad first | 13.078630 | 13.143001 | 12.759486 |
| Local first | **13.078289** | 13.142661 | 12.759146 |
| Original set gates | 13.074167 | 13.138539 | **12.755023** |
| Corpus ticket share | 13.181436 | 13.245808 | 12.862293 |

Local timing plus broad choice saved **138.76 bits** over broad for
both roles (9,463 better rows, 9,665 worse, four tied) and **26,259.09**
over local for both (10,672 better, 8,441 worse, 19 tied). It cost
**131,869.27 more** than the original set gates plus corpus tickets
(3,734 better, 15,398 worse). Of that deficit, 1,681.79 bits came
from timing and 130,187.48 from word choice. The existing set reader
already separates these roles.

### Can broad evidence adjust the original word odds?

The [follow-up plan](SEPARATION.md) specified an equal mixture of
the two **normalized** word distributions on each side, with the
timing rule held fixed. The table gives bits saved over corpus tickets.
The mixture changes only word choice.

| Distribution given half the weight | Proposed members (70,008) | Other units (337,920) | Both |
|---|---:|---:|---:|
| Broad first | **+4,035.19** | −5,916.22 | −1,881.03 |
| Local first | +2,902.30 | −17,246.32 | −14,344.02 |
| Joint | +2,876.50 | −19,459.00 | −16,582.50 |
| Pooled | −2,607.50 | −10,487.96 | −13,095.46 |

This yields a stronger statement than a single mixture result. Let
`p` be the learned probability within the side, `t` the existing one
and `a` the share given to `p`. The gain
`G(a) = Σ log₂(1 + a (p/t − 1))` is concave, with `G(0) = 0`.
On proposed members `G(1/2) = 4,035.19` bits for broad first. Thus
`G(a) ≥ 2a G(1/2) > 0` **for every `0 < a ≤ 1/2`** on these records.
On the other side the initial slope was positive too, even though
the equal mixture lost. Integer bounds on `ln(2) G′(0)` give 22,794.88
inside and 57,804.12 outside, rounded. The [receipt](separation.json)
stores the bounds multiplied by `2⁶⁴`. All four distributions had
positive initial slopes on both sides, including the pooled control.

As a **post-run calculation**, keep the original set gates and all
outside odds intact. Assign half of the probability *inside* the set
using broad-first evidence. The conditional loss would change from
12.755023 to 12.745131 bits per case. This rule can be specified
before seeing the word: change the relative odds inside `S` at every
decision, leaving both its total mass and every outside probability
unchanged. The favorable choice of side came from these results.
Independent data would be needed to establish transfer.

These are mathematical partitions and scores computed on the host.
There is no new switching circuit or change to GEN, MEM, checkpoints,
tests or production. The distinctions learned here concern set timing
and count patterns. They do not demonstrate learned linguistic boundaries,
meaning, coherent responses or a need for physically separate fabrics.
No validation or official test text was used.

## Reproduce

Use the [earlier training inputs and environment](../README.md#reproduce)
and a fresh directory. These commands leave the archived runs unchanged.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
F=research/cog-to-cogs/hierarchy/formation
D=$(mktemp -d "$B/formation.XXXXXXXX")
"$P" -IB "$F/frozen.py" "$B" "$D/run"
"$P" -IB "$F/partition.py" "$D/run"
"$P" -IB "$F/replay.py" "$D/run" "$D/results.json"
cmp "$D/results.json" "$F/results.json"
"$P" -IB "$F/orders.py" "$D/run" "$D/orders.json"
cmp "$D/orders.json" "$F/orders.json"
"$P" -IB "$F/choice.py" "$B" "$D/run" "$D/choice.json"
cmp "$D/choice.json" "$F/choice.json"
"$P" -IB "$F/separate.py" "$B" "$D/run" "$D/separation.json"
cmp "$D/separation.json" "$F/separation.json"
"$P" -IB "$F/crosscheck.py" "$B" "$D/run" "$D/choice.json" "$D/separation.json"
```

The [replay](replay.py) checked 21,896 thresholds for 546 selected
splits, including 65 with zero gain. Reversing the bit positions of
the **already learned** paths preserved the grouping on 1,631,712
case and reader combinations. This checks the encoding, while learning
the rules in reverse changes the groups themselves. The largest block
difference was `7.28 × 10⁻¹²` bits. A [separate recount](crosscheck.py)
used ordinary sets and subtraction of excluded candidates in place of
[bit masks](choice.py). All 50 factor totals agreed within
`7.28 × 10⁻¹²` bits.

An initial check incorrectly equated two priors. The set circuit gives
each binary gate probability 1/2 at zero observations (product 1/4).
The hierarchy calculation assigns 1/2 to immediate membership across
the whole path. An assertion stopped the run before writing a receipt.
The corrected calculation keeps both: always applying the set gates
cost 257,664.29 bits, while the five-outcome prior reproduced the
earlier 258,297.70. The original set rule used the corpus share on
4,030 cases where at least one gate lacked experience; its loss was
257,619.44 bits.
All 40 direct product totals agreed with adding the separate losses
within `9.32 × 10⁻¹⁰` bits. The separate recount also reproduced the
three gate totals, eight mixture gains and all eight slope signs. A
fresh run reproduced the four JSON results byte for byte. Both
calculations were performed by the same investigator.
