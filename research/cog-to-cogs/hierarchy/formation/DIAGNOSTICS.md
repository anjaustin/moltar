# What produced the difference between the two orders?

These follow-ups were specified **after** seeing the [four original
results](results.json), SHA-256
`056c580ffb9114ff26b9b7aee0d73cc9aab7efaaf6a4426350a00db224b00cd7`.
Broad first lost on five-way timing and gained on literal identity.
Keep both results, the training stream, cut rules, block boundaries,
readouts and all denominators in the [plan](PLAN.md). No validation or
test text, tuning, deployment or new generation.

## Does each step benefit from starting with the larger horizon?

Enumerate all 24 orders of the four binary timing objectives. For
each of the three adjacent positions compare all 12 pairs of schedules
that differ only by exchanging those two stages. Count the direction
of the change and sum the changes for each of the three original losses.
Also report the mean loss over the six orders starting with each
horizon. Reproduce the two original orders. These are dependent
comparisons on the same observations.

## Is the literal gain still there after fixing the alternatives?

Reconstruct the original eligible pool `E` and proposed set `S` at
each decision. Let `A` be whichever of `S` and `E \ S` contains the
observed unit `y`. Let `F` contain the units of `A` with exactly the
same count as `y` among eligible observations in the completed blocks.
These are the counts used in the shared base distribution. For each
literal distribution from the original four arms, account for all its
probability on the observed unit:

```text
q(y) = q(E) × q(A | E) × q(F | A) × q(y | F).
```

Use the same sets for every arm. Report all four losses, separately
inside and outside the proposed set, and the number of cases with
multiple candidates in `F`. Include the original corpus ticket weights
(distinct earlier predecessors, including row start) as a reference
for relative odds within `A`. Every candidate in `F` has equal base
probability. If the common earlier count is zero every learned arm must
give exactly uniform odds there. Also check the conditional loss on
the cases with positive count and multiple candidates.

This is a decomposition of the score, with the observed unit selecting
the branch **after** the forecast. It neither gives a generator that
branch in advance nor measures the quality of free text. The timing
readout and the literal distribution assign separate probabilities;
the membership term here comes only from the literal distribution.
