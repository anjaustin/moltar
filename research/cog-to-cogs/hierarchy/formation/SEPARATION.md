# Should timing and word choice use different methods?

This question followed the [formation results](results.json) and
[candidate accounting](choice.json). Adding the previously measured
losses suggests that a local timing distribution and broad word
distribution could beat using either order for both. The original
corpus weights also beat both word distributions inside the two parts.
Keep these observations distinct from the following checks.

## RAW

Use the same 407,928 decisions from the WikiText-2 training stream.
Check that both parts are nonempty; if either is empty, its probability
must be zero. Use the exact stored set and the same frozen rules. The
clock forecasts *immediate membership*, the only part of the five-way
timing distribution needed to score one next unit. The observed unit
selects which probability receives a score.

## NODES

Cross the immediate forecasts from broad, local, joint and pooled with
all four word distributions, normalized separately on `S` and `E \ S`.
Include corpus ticket weights for both roles and the original set
clock (product of the recorded row and immediate gates when both have
experience, ticket share otherwise). Also report the product with the
priors always active as a check against the earlier timing study.
The original gates and tickets advance each row; the partitions and
their readouts advance at the original doubling boundaries.

For each pairing sum the actual conditional word losses. Check against
the sum of the separate losses. Compare the local clock plus broad
choice with each same-order pairing and the original set rule, including
exact paired row wins, losses and ties. This is the corpus route
conditional on eligibility, excluding the costs of reaching that route.

## REFLECT

Could broad word evidence help at a smaller share even when replacement
loses? For each part compare its normalized word probability `p` with
the existing normalized ticket probability `t`. Include local, joint
and pooled as controls. For each observed unit let `d = p/t − 1`.
Check the gain for an equal mixture and the sign of the derivative at
zero for the whole family, without fitting or searching for a weight:

```text
G(a) = Σ log₂(1 + a d),  0 ≤ a ≤ 1
ln(2) G′(0) = Σ d
ln(2) G″(a) = −Σ d²/(1 + a d)² ≤ 0.
```

Bound each term of the initial slope by integer division. A nonpositive
upper bound rules out improvement at any constant share in that part.
A positive lower bound establishes improvement for a sufficiently small
positive share on these observations. Check the equal mixture by direct
probabilities. Keep both parts and the combined result.

## SYNTHESIZE

Report timing, conditional choice and their product separately. Treat
the mixed methods as a mathematical diagnostic on the original training
records. Do not select a production setting, change GEN or MEM, train
on generated observations, or read validation or test text.
