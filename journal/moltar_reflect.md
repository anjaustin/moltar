# Moltar and determinism · REFLECT

**Core insight:** An identical request and fixed decision rules can reproduce an answer; checking a complete, versioned set of admissible claims also lets the system detect disagreements that a ranked sample can hide.

## What to hold constant

| Question | Required equality | A failure that can still occur |
|---|---|---|
| Can we replay the policy? | Same ordered candidates, integer margins, recognized scope, policy version | Candidate generation could omit a fact. |
| Can two machines independently reach the same decision? | Same admissible facts, resolved request, versions and decision rules, or identical results at every upstream boundary that affects the decision | They can agree on a false source. |
| Can two machines emit identical bytes? | Same decision plus a canonical renderer and serialization; alternatively, store and replay the original bytes | Wording can be exact while the meaning is wrong. |
| Can we justify the value? | A source record that actually states the requested relation, with compatible scope, units and time, and no unresolved admissible disagreement | The record may misdescribe reality. |

## Possibility space

| Approach | What it buys | Where it stops |
|---|---|---|
| Freeze the runtime, sample greedily | Good baseline for repeat runs on one system | Numeric variation can affect ranking or tokens. Repeating an error is possible. |
| Save and replay the answer or candidate trace | Exact historical presentation or policy replay | Cannot independently answer a new question or incorporate a correction. |
| Specify portable arithmetic throughout | In principle a bit-exact path, with defined tokenization, reductions, rounding, overflow, tie order, execution order and serialization | Would require control of both neural runtimes and every state input. Bit equality alone provides no guarantee about support. |
| Select a passage and copy a number | Removes generation errors for a single literal | A correctly copied number may describe another subject. Test this directly. |
| Resolve a typed request against approved facts | Bounded factual decisions can be independent of model scores and hardware. | Coverage depends on how facts and requests acquire their types. |
| Combine the last path with open-ended chat | Keep broad discovery while making a narrower guarantee for verified results | The caller needs to know which path answered. A silent fallback defeats the guarantee. |

## Where arithmetic enters

The existing system uses a sequence of reductions. ColBERT takes the best document match for each query token, then sums those matches. The discriminator takes a weighted sum of passage features. The policy takes the largest margin and compares it with two integers. Greedy decoding takes the largest logit for every next token. At each maximum, a small numerical change can matter if two candidates are close. In a sum, the order and precision of intermediate operations can matter. An integer at the end of a computation does not establish that every intermediate was identical.

There are two useful ways to remove this dependence. One is to specify every arithmetic operation that influences the output. The other is to ensure that all admissible orderings of the same evidence yield the same decision. The [typed procedure](moltar_resolve.go) uses the second approach: set membership, equality and explicit replacement determine the outcome. Sorting only controls representation and citation order.

## Two design decisions

**Coverage and certainty (nodes 3–8).** Partition requests by the result required. For a verified answer, require a canonical request from a controlled input or confirmation. Allow retrieval and inference to suggest an interpretation or source. A suggestion becomes authoritative only through a separate admission rule. For conversational help, retain the existing generative route and label its output accordingly. Neither path silently inherits the other's guarantees.

**Order and change (nodes 1, 4, 9).** A question reads one immutable revision. Explicit corrections supersede named earlier records in the same scope. Two independent reports with different values create a conflict. Reordering the records of a fixed revision must preserve the answer. Changing which correction is visible can legitimately change it. Keep user-confirmed facts, imported records, and dialogue in distinct roles. A model's answer alone cannot update an approved fact.

## Hypotheses to challenge

1. Greedy generation is sufficient for cross-device reproduction. Compare complete response bodies, ranking, routing and wording separately.
2. A high support margin plus one number is enough. Replay a literal extractor using the recorded selections and no target labels at decision time.
3. Complete top-five output implies a complete answer. Construct two snapshots with indistinguishable ranked prefixes and different correct decisions.
4. An explicit correction and a stable sort suffice. Test forks, missing records, colliding IDs, changed snapshot contents, signed and zero values, wrong scope, and history replay.

**Hidden premise:** Given the same natural-language request, two parsers will choose the same subject, relation and scope. A strict guarantee starts only at a declared interpretation. The interpretation itself needs its own tests. “How cold is the sample cabinet?” could refer to the contents or to the space next to it.

[Verification →](moltar_turbo.md)
