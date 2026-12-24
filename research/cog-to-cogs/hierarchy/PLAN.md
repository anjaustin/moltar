# What would give a coarse-to-fine factorization an advantage?

## RAW

Use only the pinned WikiText-2 training rows, in order, and the sealed
[set commitments](../sets/PLAN.md). No validation or test input, generation,
new model, changes to earlier recordings or new benchmark. The earlier
analysis found that `Transportation` was sometimes due later but never
next after `Michigan` then `Department`. All five occurrences were in
the local phrase `Michigan Department of Transportation`. That example
alone cannot establish a paragraph effect.

## NODES

**Nested events.** At each of the 407,928 original training proposals
with a nonempty S and an actual target in N, hold that S fixed. Was its
first hit (1) now, (2) later in the fragment, (3) later in the sentence,
(4) later in the row or (5) absent? Boundaries include the terminating
unit. Standalone `. ? !` close sentences, `, ; :` also close fragments;
row END closes everything. These are observable proxies, with no parse
or semantic labels. All comparisons condition on the same eligibility.

The nested questions ask for a hit by row, sentence, fragment and now.
Use prior masses 1 for now and 1/4 for each other exclusive outcome.
They give a 1/2 initial immediate probability at every depth. Commit
all rates from *previously completed rows*. Resolve at END. Compare
the binary immediate log loss in bits, with better/worse/tied rows.

Use the archived paragraph and word keys for the outer and innermost
questions. The two middle keys use the same set mass width as the outer
key and replace its prefix size and winning row overlap score with the
widths computed over the current sentence or fragment prefix, excluding
the previous delimiter. Keep the same winning row. Compare these fixed
choices, without selecting a winner to deploy:

* Direct immediate frequency by word key. Also report direct frequencies
  by each other individual key and by their complete tuple.
* Row → now, row → sentence → now, row → sentence → fragment → now,
  each using the corresponding key for its conditional rate.
* Reverse the assignment of keys to the four questions, keeping the
  events nested. This changes the sharing rule, not the training order.
* Verify exact equality to the direct probability when every question
  uses the same class. Check the reverse factorization of the same
  count table. Distinguish this identity from the effect of changing
  which contexts share observations.

**Same local wording.** Independently, check if the wider prefix gives
a direction to a choice that the smaller prefix alone must tie under
exchange. Primary: start after a `. ? !` and match that separator and
the entire current sentence prefix (at least two units). Compare the
two full row prefixes. Secondary: start after a `, ; :`, match that
separator and the entire current fragment prefix (at least two units).
Compare the two current sentence prefixes. Use the first occurrence
of each matching key per row, pair consecutive different rows without
replacement within key, and include ties. Construct pairs without
consulting their outcomes.

For both sides use only rows completed before the **earlier** member
of the pair. Use the existing distinct-key potential and earliest tie
rule. Require different letter-containing targets, both known at that
clock and neither present in either full row prefix. This rules out
copying either answer. Record separately pairs where both alternatives
were also unseen successors of the shared last unit at that clock.
Compare membership of the two targets in the two positive winning rows.

## REFLECT

Let d be the number of own memberships minus swapped memberships. Under
a common positive local distribution, conditioning on the unordered
pair of answers gives both assignments identical mass. Multiplying
member odds by 2^b gives the actual assignment probability
1/(1+2^(-b d)). Record all five d counts, the exact derivative of bits
saved at zero, and the finite change at b=1, without fitting b. Pairs
can share rows and evidence and are selected retrospectively. This is
a conditional diagnostic, not a next-word score or an independence test.

## SYNTHESIZE

Report both successes and failures, the scope of each denominator and
the limits of the inference. Changing the order of summation, changing
the conditioning sets and learning new representations are different
claims. A membership result alone cannot demonstrate meaning, coherent
generation or a benefit of temporal curriculum order.
