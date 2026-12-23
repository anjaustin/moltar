# What carries interference across the end of the routes?

**RAW.** Exchanging the first 66 positions of the route keys and
values while recomputing the rest changed 24/24 naturally changing
answers in the [route study](ROUTES.md). It damaged one invariant
answer. The two decision logits never matched the opposite endpoint
exactly. The strongest single layer in that experiment was block 5:
18/24 changed directions when both keys and values were exchanged.

**NODES.** Use the 64 original prompts and the 100 later [timetable
prompts](FRESH.md) as separate exposed sets. Exchange just the two
route letters; the timetable, question and required answer remain
fixed. Draw each of three sets of writes from either natural run:
keys and values at positions 0–65 at each of six attention layers,
and the two gated inputs at 64 and 65 at each of ten convolutions.
Clamp **every** such write, even when keeping its original value.
Recompute all rows from 66 onward. Test all eight combinations. Repeat
the earlier cache substitution with the convolution writes unconstrained.

**REFLECT.** At block 5 alone test all keys, all values, both and the
complement of both. For each of its eight shared key heads test that
head alone, its complement within block 5 keys, and just that head
with its paired value. All other writes are clamped to the original
unless the mask explicitly says otherwise. Save the block 5 rotated
queries at the two timetable letters and question letter in each
natural run and both route letter keys. Compare each query to the two
route keys using binary64 products on saved operands. Report whether
the larger product is for the same letter. This offline comparison
does not reproduce half-precision kernel rounding.

**SYNTHESIZE.** Require all natural samples through EOG, sanitizer
agreement on one pair per set, earlier unrestricted route-cache
results on all 64 originals, and every logit at every generated step
for both complete boundary controls. Count whole-answer transfers,
bidirectional pairs, damage to invariants, directions of margin change
toward the time occupying the new route position at unchanged prefixes,
and exact scores separately. A complete mechanism for the tested order
effect must pass all endpoint controls. A successful isolated change
must reproduce all changed answers and preserve all invariants on both
sets. Select no changes using the target time. All edits are host-only.
