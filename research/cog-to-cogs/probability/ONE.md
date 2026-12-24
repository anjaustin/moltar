# When several addresses repeat the same evidence

## RAW

The original [plan](PLAN.md) gave every matching suffix in the private
sequence a separate opportunity. In the first recording `history` ran
into a 296-unit period on prompt 10 and `handoff` into a 108-unit period
on prompt 1. The interrupted files remain with the original sealed model.
The corpus-only arm completed seed 1. No score on the actual validation
continuations was read before this follow-up.

## NODES

Record the original failure with a proof of periodic output. The longest
trained corpus address has depth 87. The deepest private gate trained
has a depth bit width of five. For depths above 87 a matching private
address acts alone with zero prior votes and hence a two-way draw. In
one exhaustive period of the bit generator the longest streak of passes
before a take is 32, ignoring rejected draws. Recheck both premises.

Suppose a sequence of length `n` is periodic with period `p` after its
first `m` units. Every suffix of depth up to `n-m-p` matches at least
one earlier occurrence, one period back. For depths at least `m+p`,
every match ends with a whole period inside the periodic region, so its
earlier successor is the same next phase. When the inclusive interval
`[max(88,m+p), n-m-p]` contains at least 33 depths, every possible first
take in those or longer matching private addresses gives that unit.
Appending it preserves the condition and increases the upper bound.
This proves the emitted future up to any representable sequence length
even though the complete state grows. Record a cycle there, never END.
This detector makes no choice of output and introduces no token cap.

## REFLECT

Train one separate correction from blank: each step offers **one**
private distribution, the one at the longest matching suffix. If no
positive suffix matches, that is the earlier sequence at depth zero.
All its earlier occurrences have their original weight. The corpus
tree, literal and spelling counts, two-way credit, fallback, prompts,
seeds, and scoring remain fixed. Only a level with an actual offer
sets its peer flag. The original corpus-only policy must reproduce.

## SYNTHESIZE

Keep both policies and all original failures. Compare the two learned
distributions to the same corpus control. Compare both handoffs to
the same separated reader under the [original questions](PLAN.md).
Primary results use seed 1. No further selection by score. The finite
draw stream is a reproducible implementation; sequence likelihood is
the model's distribution under independent uniform draws.
