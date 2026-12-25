# What draft independence guarantees

## Evidence

Let `M` be the passage, `Q` the question and `G` any sequence of
generation states. For a passage of `n` words and punctuation tokens,
the candidate set is

```text
C(M) = {(a,b) : 0 ≤ a < b ≤ n},    |C| = n(n+1)/2.
```

Every interval has a signed score. Let `p[k]` count occurrences of
question words before position `k`, `s[k]` be the sentence index,
`t[k]` the character class and `w(x)` the integer bit length of `x`.
For each fixed passage/question pair, [the reader](mem.cpp) computes

```text
E[a,b] = L[a] + R[b−1] + D[b−a] + T[t[a], t[b−1]]
       + H[w(b−a), w(p[b]−p[a]), s[a] ≠ s[b−1]].
```

`L` includes evidence for the sentence containing the start. Both
endpoints use local words and shapes, relative position, question-word
matches and nearby distances. `D`, `T` and `H` score length, endpoint
shapes and interior evidence. Each term sums addressed signed votes.
The feature names and addresses are supplied. The votes are learned.
The first maximum in start-then-length order wins. The runner-up is a
different **position** and may spell the same reply.

With weights fixed, every argument to every table is determined by
`M,Q`. Token IDs come from the frozen vocabulary, with unseen words
bound locally in passage-then-question order. No prior example, other
reader or draft can allocate an ID that affects a later example.
Consequently, for all `G₁,G₂` the candidate indices, scores and both
winning positions agree pointwise. This includes every intermediate
draft and the empty draft. The implementation has no input for GEN.
The exchange test checks the implementation and wiring on actual inputs.

**Changing `M` is different.** If an addition starts a new sentence,
all original positions have the same sentence-local features, prefix
counts and relative indices. Every old score stays fixed. A new
interval can still beat the old winner. If the last sentence grows,
even an old interval can change score. There is no special instruction
to trust an earlier part of the passage.

## Feedback

For each of `N` training turns in order, predict using the current
weights. The teacher supplies a literal answer and rationale only after
that prediction. Use the earliest matching interval wholly inside the
rationale, falling back to the earliest match anywhere. A correct
literal prediction at *any* occurrence, or no matching interval, gives
zero update. On a mistake with a target `z` and prediction `h`, write

```text
Δᵢ = φ(z) − φ(h),       vᵢ = vᵢ₋₁ + Δᵢ,       v₀ = 0.
V  = Σᵢ vᵢ = Σᵢ (N−i+1) Δᵢ,       1 ≤ i ≤ N.
```

Each address occurs at most once per interval, so `|V[k]|` is bounded
by `N(N+1)/2`. The C++ bank writes the right-hand sum with the existing
[signed switches](../../integration/dialogue/direct/votes.h). The
[independent replay](replay_mem.py) instead integrates each cell's live
value over the number of examples between writes. Neither version
rounds snapshot averages. Dividing all scores by `N` would leave the
order unchanged.

## Arbitration

The incumbent `I` is the prior frozen combination. Let `P` be the MEM
proposal. Compute two gaps in the frozen evidence field: winner minus
runner, and winner minus the highest-scoring literal occurrence of `I`.
If `I` is absent, mark the second gap as absent. The arbiter observes
the incumbent route, membership of `P` in the completed draft and these
two gaps. It cannot edit `E`. In low-to-high bit order its address is:

1. `I` came from the phrase bank.
2. `P` occurs literally in GEN.
3. The first gap strictly exceeds the upper median among training
   disagreements.
4. The second gap is absent or strictly exceeds its upper median among
   disagreements with `I` present.

For each address, count the training examples where only `I` was
correct and those where only `P` was correct. Comparing the two counts
maximizes single-row training exact matches within that cell. A tie
retains `I`. This objective says nothing about preserving earlier paired
successes after transfer. The four bits discard information and the
joint success of two rows is a product of their correctness indicators.

## Can any table meet the preservation criterion?

With these four bits fixed, each deterministic table is a subset of
16 addresses. On a disagreement, an enabled address takes `P`; literal
agreements never change. [Capacity analysis](capacity.py) examines all
65,536 subsets *after* grading. The following shortcut checks the
minimum loss independently.

Consider a previously broken pair. Its original answer was correct,
its extended answer wrong. Recovering it requires a correct extended
MEM proposal and enabling that extended address. If enabling that
address alone also breaks the original, no table can recover the pair:
the two decisions share the same address. Otherwise the one-address
table already recovers it. Disabling every other address cannot harm
any previously correct pair, because both incumbents were correct.
The least possible cost of a recovery is therefore the smallest loss
among those successful one-address tables. If there are none, recovery
is impossible within this family. These are hindsight limits on the
measured rows, independent of which policy the training stream learned.
