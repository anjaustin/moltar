# What chooses the clock token?

**RAW.** Reuse all 64 ordinary same-hour or same-minute time questions
from study 24, including failures. Recover the exact 113 input tokens
and all ten natural samples. On these answers the first possible choice
between clocks is the hour after the space or the minute after the colon.
Do not force a prefix. Require uninterrupted greedy replay through EOG 7.
Freeze the inputs, executable, source and analysis before the first run.

**NODES.** Pair the 64 questions in three ways: exchange just the two
printed bus labels (positions 71 and 79); exchange just the two changing
clock components (75/82 or 77/84); change just the requested bus (95).
The last contrast also changes the bus already emitted in the natural
prefix. On either side compare the scores for the two clock components
at the choice position. Record every generated suffix including EOG.

At that position only, replace a layer's attention output before output
projection. For each clock component use the eight label pairs with K's
route first to select a block from 2, 5, 8, 10, 12, 14, then one of its
16 heads. Choose the largest mean signed change toward the donor's
**required** token, using both directions on all eight pairs. Break ties
by lower index. Report the other route order separately. These are
historical questions, including the second order; no claim of fresh
language transfer.

**REFLECT.** At this fixed head, for all three contrasts in both orders,
substitute the donor's rotated query, cached keys or cached values,
individually and together. Also substitute only the two numeral positions,
only the two label positions or the complement of the numeral positions
in the keys, and just the two numeral positions in the values. Leave
all other heads intact. Restore cache edits immediately after this read.
Compare unmodified logits to the resumed state, and all-input head
substitution to direct head-output substitution, over the full vocabulary.
Compare the observed KV inputs to the actual attention operands and
save the selected head's query, keys and values. No changes to llama.cpp,
chat, checkpoint, sampler or production inference.

**SYNTHESIZE.** Count shifts of the candidate margin, changes in the
greedy winner, and transfers of the complete suffix separately. For
transfer require both original answers correct and different in the
requested clock component. Also report all directions including those
with errors. A universal explanation by a head or operand requires all
eligible pairs in both directions and no failures on the changed route
order. These interventions test a read at one decision, not the formation
of the cache, the full prompt computation, or the uniqueness of a circuit.
