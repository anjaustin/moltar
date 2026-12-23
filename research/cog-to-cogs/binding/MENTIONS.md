# Which words does the early head read?

**RAW.** Across the [block 8 tests](RELAY.md), head 12 transferred 43
of 48 changed hour choices and 36 of 44 minute choices. Across heads the
letter step by itself transferred 43 and 34. Neither experiment isolated
what this head reads at that step.

**NODES.** Fix the question. When the decoder consumes the letter at
position 114, save block 8 head 12's rotated query, keys, values and
output for both feedback settings. Partition the 115 visible positions
into route labels, timetable labels, question letter, and everything
else (including the current token). Print every scaled dot product.
Check that no past key or value differs. For each of 16 subsets use
the other feedback run's scores and values for those positions. Recompute
the normalization and output in token order with the pinned host arithmetic.
Substitute only this head output on this one step. Never change the cache
or later steps. This is an intervention on the attention calculation;
the mixed scores need not correspond to any single realizable query.

**REFLECT.** Require both natural head outputs bitwise, unchanged empty
controls and exact replay of both feedback suffixes and logits from the
original study. Repeat two questions with sanitizers. Locate the highest
score, compare each label pair to the letter actually supplied, check
the score of the earlier question mention and distinguish clock changes
from complete suffix changes. One system token is also a single letter;
its position stays in the complement.

**SYNTHESIZE.** Report the four single groups, all complements and all
mixtures on every direction. A completely isolated explanation of this
head's effect would reproduce its full intervention with the selected
positions and leave the base intact with the complement. Separate this
criterion from transfer of the whole decoder feedback effect and from
the factual answer. Keep every order and every failure.
