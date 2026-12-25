# How the language paths work together

**Research direction:** develop one switching fabric in which memory,
attention, timing and word choice can influence each other. Each path
receives feedback about the decision it made. Measure their joint effect
on the probability of the actual continuation through END.

**First result:** moving the influence of broad context in the same
direction as the proposal's probability cost 1,106.79 bits against a
fixed blend. Moving it in the opposite direction saved 777.74 bits on
the same training observations.

**Follow-up:** the [complete generator and dialogue experiment](dialogue/README.md)
tested both directions with every forecast route active. Reverse saved
0.144 bits over the fixed blend on CoQA and cost 0.221 bits on WikiText-2.
No seed answered every turn of a validation conversation correctly.
The working generator remains unchanged.

**Direct feedback:** the [CoQA answer reader](dialogue/direct/README.md)
learned where to start and stop in a passage. On 1,562 questions where
both readers selected the same sentence containing the content answer,
it matched 543 answers and the earlier generator matched four.

[Decision and comparison](PLAN.md) · [Calculation](interaction.py) ·
[Recount](recount.py) · [Measurements](results.json)

## RAW — one proposal, several possible errors

After `Michigan Department`, the training text contained `Transportation`
later in five of ten rows and immediately in none. All five passed
through `of`. A broad relationship may remain useful while the next
word is still something else. Conversely, the right proposal at the
right time can contain several competing words.

Keep evidence of those events distinct. A later appearance credits the
original proposal's eventual membership forecast. Immediate membership
credits its timing forecast. The observed word distinguishes members.
New context can revise the next proposal without rewriting the one
whose forecast is being scored. MEM advances from external observations;
generated keys revise only GEN's private state.

## NODES — how to tell if one path helps another

In the [separation study](../hierarchy/formation/README.md#timing-and-choice)
the timing rule chose the total probability of a proposed set `S`.
The word rule allocated that mass. At fixed inputs and fixed sets, the
two log losses add. If timing and selection use independent settings,
improving both can beat either change alone even when the paths exchange
no extra information.

| Conditional loss in bits per decision | Original word weights | Half broad-first evidence inside S |
|---|---:|---:|
| Original corpus share for S | 12.862293 | 12.852401 |
| Learned set timing | 12.755023 | 12.745131 |

The same 4,035.19 bits are saved on each line. The interaction between
these two changes is exactly zero by the product rule. The second column
is a retrospective calculation using the previous results.

## REFLECT — send a timing change to word selection

Let `u` be the corpus share of `S` among eligible units and `g` the
learned timing forecast. Send the change `z = g − u` to selection. In
the linked calculation the share given to broad-first evidence inside
`S` is `(1 + z)/2`. The disconnected comparison keeps it at `1/2`;
the reverse uses `(1 − z)/2`. All three preserve `g` and every
probability outside `S`. Each share is available before seeing the
next word. The observed word determines which probability to score.

This is a calculation on the same WikiText-2 training cases, conditional
on reaching the eligible corpus route. The choice to work inside `S`
came from those records. There is no new generator, switch implementation,
validation run or use of official test data.

## SYNTHESIZE — what the connection changed

The four calculations keep the original timing probability at every
step. The first uses corpus weights alone to choose a member. The
others differ in how much of the normalized broad-first distribution
they use inside the set. Paired rows compare each change to the fixed
half using exact products. All 337,920 observations outside the proposal
keep the same probability.

| Word choice | Bits per eligible decision | Bits saved vs fixed half | Better rows | Worse | Tied |
|---|---:|---:|---:|---:|---:|
| Original corpus weights | 12.755023 | −4,035.19 | | | |
| Fixed half | 12.745131 | 0 | | | |
| Linked | 12.747845 | −1,106.79 | 6,382 | 9,005 | 3,745 |
| Reversed | 12.743225 | +777.74 | 8,701 | 6,686 | 3,745 |

| Timing's change to membership | Decisions | Observed members | Linked, bits saved | Reversed, bits saved |
|---|---:|---:|---:|---:|
| Raised | 378,818 | 67,170 | −1,090.87 | +764.05 |
| Lowered | 25,080 | 2,422 | −15.92 | +13.69 |
| Unchanged | 4,030 | 416 | 0 | 0 |

The average share of broad evidence on the 70,008 observed members was
57.6853% for the linked version and 42.3147% for the reverse. Giving
each member its own linked share cost 423.05 bits versus holding the
share at the linked mean. The reverse saved **409.45 bits** against its
own mean. Both means were measured after the outcomes. This comparison
isolates the effect of varying the share around that mean. It does not
establish an advantage over every constant blend.

**A smaller positive change cannot rescue this rule on these records.**
For the observed word let `b` and `t` denote its probabilities within
the proposal under broad and corpus weights. Put `d = (b−t)/(b+t)`.
Relative to the fixed half, giving broad context the share `(1+λz)/2`
changes the log score by

```text
G(λ) = Σ log₂(1 + λ z d)       over observed members
ln(2) G′(0) = Σ z d
```

Each term is concave on `−1 ≤ λ ≤ 1`. Summing integer lower and upper
bounds on the rational products at scale `2⁶⁴` gave a strictly negative
upper bound on `Σ z d` (−645.258504 rounded). Thus
`G(λ) ≤ λ G′(0) < 0` throughout `0 < λ ≤ 1`. On the other side
`G(−1) > 0`, so concavity gives a gain for every `−1 ≤ λ < 0`.

The result suggests a way for the paths to cooperate: when timing has
already raised the set's probability, give the original word weights
more influence within it. The calculation cannot tell us why this
worked. The proposed connection still needs a full prediction over all
routes and a check on fresh data before drawing a conclusion about
generation or language understanding.

## Reproduce

Use the [formation inputs](../hierarchy/formation/README.md#reproduce)
through `frozen.py`, with its new output directory as `F`. The original
formation results in the checkout supply the rules learned on previous
blocks. Supply a fresh output path.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
I=research/cog-to-cogs/integration
D=$(mktemp -d "$B/integration.XXXXXXXX")
F="$D/formation"
"$P" -IB research/cog-to-cogs/hierarchy/formation/frozen.py "$B" "$F"
"$P" -IB "$I/interaction.py" "$B" "$F" "$D/results.json"
cmp "$D/results.json" "$I/results.json"
"$P" -IB "$I/recount.py" "$B" "$F" "$D/results.json"
```

Two runs from separate extractions gave byte-identical results. The
recount enumerated and normalized all 70,008 observed sets directly
and reproduced loss differences within `2.33 × 10⁻¹⁰` bits. An initial
report used the linked mean for both controls. We retained that run
locally and corrected the reverse control to use its own mean. The
forecasts, paired row counts and gains against the fixed half were
unchanged. Both calculations are by the same investigator.
