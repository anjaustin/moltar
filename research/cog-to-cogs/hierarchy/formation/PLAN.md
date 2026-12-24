# Does learning broad distinctions first change the finer ones?

## RAW

The [earlier calculation](../README.md) supplied the classes before it
factored the probabilities. Here the first learned distinction determines
which observations can share the next one. Use precisely the same
407,928 proposals, prior-row set forecasts, punctuation boundaries and
five first-hit outcomes. Training text only. No changes to the corpus,
learner, generator, checkpoints, evaluation or production.

## NODES

Restrict the representation of one observation to four binary decisions
(at most 16 groups). The decision rules and frequency tables take extra
storage. Within each current group choose one threshold on one field of
the four recorded keys. All stages can see the same eight distinct bit
widths: set mass, row prefix size and overlap, sentence prefix size and
overlap, fragment prefix size and overlap, last unit's successor count.

At a stage, learn to distinguish situations with and without a first hit
by its horizon. Compare:

* Broad first: by row end, by sentence end, by fragment end, immediately.
* Local first: exactly the reverse.
* Joint: use the same five exclusive timing outcomes at every stage.
* Pooled: no split, same final readout.

Use all the observations at a node, including failures of earlier events.
For a nonempty left and right child maximize the reduction in empirical
squared probability error for this stage. Compare rational scores by
integer products. Resolve ties by greater smaller-child count, then
field order above, then lower cut. Split whenever any field varies.
Keep a learned split fixed while learning both children separately.

## REFLECT

Freeze the entire partition and readout from the preceding rows at 0, 1,
2, 4, 8, ... completed rows; score the next block in order until the
next doubling or corpus end. Relearn from the complete prefix at each
doubling. The last block ends at 36,718. No outcomes from a block may
shape its partition or its counts. The previously recorded input keys
continue to follow the original external observation clock.

Read exactly one five-way distribution from each final group, with the
previous prior (1 for now, 1/4 for each other outcome). Primary: total
log loss on first-hit timing, broad first versus local first. Secondary:
score its immediate marginal and transfer to literal next-unit identity.
Literal identities never select the splits. For literal scoring let `V`
be the vocabulary known before the row, `n_y` the prefix count for target
`y` across all eligible cases, `N` their number, and `c_y, C, D` the
group's counts, total and distinct target count. Use

```text
base(y) = (n_y + 1)/(N + V)
q(y) = (c_y + D base(y))/(C + D)
```

An empty group uses base. Apply the same rule to the pooled arm. Score
all known types without removing ineligible alternatives from the
denominator. These are conditional diagnostics on the original eligible
cases; they omit the cost of forecasting eligibility.

## SYNTHESIZE

Report total and paired row results, every block, and the actual learned
splits. Verify that changing only the order of reading the four learned
bits cannot change the result. Check counts and independent arithmetic.
Do not tune on outcomes. This tests formation of a small predictive
partition. It cannot settle which semantic abstractions to learn, or
establish the quality of generated text.
