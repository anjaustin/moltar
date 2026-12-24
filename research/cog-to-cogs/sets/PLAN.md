# Does a growing key/value history improve GEN's set forecasts?

## RAW

The [audit](../coherence/README.md) located 412,090 training decisions
where many known candidates give GEN identical immediate feedback.
In each, the reference is new to the row and its adjacent pair is new
to the corpus so far. In validation there are 35,190 such decisions
in the continuations. Use the original WikiText-2 raw tape in order.
Reserve the official test split. Keep the [ordered GEN](../probability/ONE.md)
and the external MEM checkpoint fixed.

## NODES

Train one additional switching circuit from blank. Use GEN's private
discrete history. There is no LFM2 inference. A key is a distinct unit
of the prefix. Its value is the list of completed training rows which
contained that key, with one contribution per row. For `M` nonempty
completed rows and `n` rows containing the key, add `width(M)-width(n)`
to each listed row's potential on the key's first occurrence. Width is
bit length. Missing keys add nothing. The full prefix remains available.
Read the row with greatest positive potential, breaking ties by earliest
row. A single row preserves joint experience. It can be a poor match.

Let `N` contain every known, unused unit whose pair with the last input
has never been observed. Require a known last input. END is outside `N`.
Let `S` be the positive-weight members of the winning row still in `N`.
This is a proposed set of possible future units, with no prescribed order.

Commit two forecasts **before** reading the next training unit. Learn
only on the decisions where the actual unit belongs to `N` and `S` is
nonempty. The probabilities are conditional on that first event:

* **Future:** does any member of this exact `S` occur from now through
  the end of the row? Share counts by widths of peak potential, distinct
  prefix size and `S` mass in corpus-base tickets.
* **Now, given future:** if so, is the very next unit in `S`? Share
  counts by the latter two widths and the width of the number of
  distinct known, non-END successors of the last input.

Use `(yes+1)/(yes+no+2)` at each gate. Commit the queries while the
corpus is frozen at the last END. At END, resolve the pending questions
against the actual suffixes, update the gate counts, then store this
row's distinct units and adjacent pairs. Generated units never train.

Only redistribute **corpus depth-zero** tickets inside `N`. Both gates
must have training experience and both parts of the partition must be
nonempty. The product of the two probabilities gives the fraction of
that mass for `S`. Preserve relative ticket weights within each part.
Leave the other routes, including spelling, copying and END, unchanged.
No forced termination, length budget, repeat penalty or ranking by host.

## REFLECT

Compare `growing` with `fixed` (freeze the row potentials at the exact
prompt boundary) and the original `single` (sets disconnected). Both
set readers keep removing used words, updating the last input and
advancing the ordered history. Only `growing` lets new keys change
which row supplies the set and its strength. Check first-decision
agreement, verify that disconnection reproduces the prior recordings,
and independently reconstruct commitments, counts and probabilities.

## SYNTHESIZE

Primary comparison: literal loss on the 35,190 positions above, growing
versus fixed and disconnected. Also report full continuation loss and
paired gains/losses; check positions outside the affected group.
Measure the conditional future event separately from the next unit.
Use all original prompts for free generation, seeds 1 through 4 separately
(1 primary), with and without the single frozen MEM handoff. Retain
original completion, lexical, repeat and exactness measures. A change in
likelihood or lexical overlap alone cannot establish coherence. No tuning
or architecture selection on these validation results.
