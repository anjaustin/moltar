# What leaves the four timetable positions?

**RAW.** Fix an original prompt. At the exit of block 1, substitute the
other timetable's two labels and their immediate successors. In the
[original experiment](ORIGIN.md) these four changes reproduced the
entire other answer in all 64 directions. The two numeral keys were
still different. Use that four-row run as the second endpoint, including
when the answer is wrong.

**NODES.** Starting after block 1, only attention and short convolution
carry information from one position to another. Record the keys and
values written at positions 71, 72, 79, 80 in each attention block and
the gated convolution inputs at those positions in each remaining
convolution block. Keep the original block 1 exit. Force every outgoing
row from the four positions to one of the two endpoints. Recompute
every other position normally, including the numbers, the question
and all decoder steps. In particular no later change at one of the
four positions can leak through an unclamped outgoing row.

**REFLECT.** Cross all three families, each block and its complement,
and individual key and value writes per attention block. Compare both
intact answers and final numeral keys against the earlier recording.
For the all-original and all-substituted controls, require equality of
all vocabulary logits at **every** sample, including EOG. Require exact
sanitizer agreement on a pair. The all-substituted control could fail
if another communication path exists. Preserve any such failure.

**SYNTHESIZE.** For hours and minutes separately measure bidirectional
transfer, damage on invariant pairs, shifted choice margins at aligned
prefixes, exact later numeral keys and full logit agreement. At the
original queries, measure which interventions move the relative score
of the two numerals toward the other assignment. The latter is an
offline binary64 contrast. The source of each changed write is fixed
from a complete endpoint; this is a controlled test of transmission,
not a claim that a single layer normally acts alone.
