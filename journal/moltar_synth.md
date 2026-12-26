# Can Moltar run deterministically?

**Yes, for a defined factual decision.** Given the same explicit question, policy version and complete snapshot of approved facts, Moltar can produce the same decision, value and source IDs across devices. We demonstrated that property in a standalone resolver. The current chat path still admits variation in wording and in what enters the next turn.

Fully repeatable neural generation is also possible in principle. It would require fixing the history and index bytes, tokenization, prompts, model and runtime versions, arithmetic, tie handling, sampling and event order. That is a separate engineering target. Even a perfectly reproducible generator can repeat the wrong claim.

The architectural choice is **which component gets to assert a fact**. The discriminator uses 152 bytes of fused parameters to estimate whether a passage helps. Its score gives no guarantee about which subject owns a number, whether every relevant source was considered, or whether a prior answer was correct.

## One system, two kinds of memory

Consider “How cold is the sample cabinet?” A strong match says a thermometer **next to** the cabinet reads −7 °C. Both retrieval and copying can perform perfectly and still give the wrong answer about the interior. A useful system has to preserve that distinction from ingestion through recall.

```mermaid
flowchart TD
    Q[Question] --> D[Discovery and interpretation]
    S[Documents and user statements] --> D
    S --> A[Trusted import or explicit confirmation]
    D -. Suggested fact .-> A
    A --> R[Approved revision R]
    D --> K[Confirmed request K]
    K --> V[Resolve K against R]
    R --> V
    V --> O[Canonical result and citations]
    D -->|Ordinary chat| G[Generated reply]
    G --> H[Dialogue history]
    O --> H
    H -->|Next turn| D
```

- **Discover.** ColBERT ranks text. The discriminator prioritizes possible support. Conversation recall supplies context for phrases like “that cabinet.” The generator can propose an interpretation or ask for clarification.
- **Admit.** A trusted structured import or an explicit confirmation establishes the subject, relation, scope, value, unit and source. An approved correction names the record it replaces. Store the original evidence with the revision so a citation remains inspectable.
- **Decide.** For a verified request, read every approved record for the resolved key at one revision. Ranking may prioritize inspection. A missing candidate, low score, or token budget cannot suppress an applicable record. The reference procedure checks the whole snapshot.
- **Express.** Render a verified result directly, including its sign and citations. Keep free-form explanation separate. An unresolved verified request stays unresolved. A caller may explicitly choose ordinary chat.
- **Remember.** Save the exchange to dialogue history. Only a separate admission can change the facts. This stops a generated claim from becoming independent support for itself on the next turn.

This is a proposed integration. The current code routes selected passages back through generation and defers uncertain decisions to ordinary chat. No runtime default changed.

## Decision contract

For policy `v1`, the request key is `(subject, relation, scope, canonical unit)`. The snapshot revision fixes which assertions and corrections are visible. For “previously,” supply the earlier revision explicitly. The prototype has no clock or automatic interpretation of historical language.

1. Validate the request, version, snapshot digest, rows and references. An explicit replacement must point to a smaller positive record ID with the identical key. Each record may replace one predecessor. Smaller IDs alone imply no priority.
2. Remove every explicitly replaced record from the active set. Collect all active records whose key equals the request. Let `V` be their distinct integer values.
3. Use the first applicable outcome below. Return all active matching IDs in numerical order on answers and conflicts.

| Condition | Result | Example |
|---|---|---|
| Invalid data or snapshot mismatch | `ERROR` | A committed sixth record is absent. |
| Unresolved subject or scope | `CLARIFY` | Inside the cabinet or beside it? |
| `V` is empty | `UNKNOWN` | Only the outside thermometer is recorded. |
| `V` contains one value | `ANSWER` | A correction replaces −12 °C with −18 °C. |
| `V` contains multiple values | `CONFLICT` | Two independent readings disagree. |

**Why this composes.** Reordering the records preserves their sorted digest, replacement edges, surviving values and sorted citations. Changing discovery order, prompts or model arithmetic cannot influence this function because those inputs are absent. For a sequence of turns, start from identical approved state and apply the same ordered, versioned admissions. Each identical transition leaves the next approved state identical. This argument breaks immediately if generated text can write to that state, silently change the request key or determine which facts are checked.

The [reference code](moltar_resolve.go) uses canonical ASCII identifiers, a fixed unit per relation and signed 32-bit integer syntax. It rejects unsupported units and negative quantities outside temperature. It hashes `v1` and the byte-sorted source rows, each followed by a newline. The caller must obtain the expected digest from a trusted publication. A digest can identify contents; it cannot establish the truth of a measurement or the completeness of the original import.

## What the tests changed

| Observation | Consequence |
|---|---|
| M4 and Moto agreed on 100/100 filter routes. Parsed responses matched in 297/300 comparisons. | Track the decision separately from the prose. |
| Two different replies survived native save/reload and were recalled under the same turn ID. | Pin history contents when replaying ordinary chat. Isolate approved facts from dialogue. |
| Copying on selection and otherwise returning `UNKNOWN` got 59/60 controlled and 18/24 transfer answers exactly right. Two copied values described the wrong subject or location. | Require explicit binding before rendering. A high score plus one number is insufficient. |
| The independent resolver matched its expected bytes on both machines twice, including disagreement beyond the first five records. | Use a complete, versioned set to decide. Treat similar passages as suggestions. |

[Methods, counts, counterexamples and runnable commands](moltar_turbo.md). The 9,273 structured cases test the decision procedure. They do not measure English comprehension.

## Smallest production experiment

1. Start with one opt-in structured domain, such as temperature readings for named sensors and locations. Publish immutable records and source identity together. Preserve ordinary CLI and HTTP semantics.
2. Put one native resolver behind both frontends at the shared [chat entry point](../research/memory/chat.c#L227). Require an explicit verified request. Record the ordered event ID, request key, policy, revision, decision, value and citations. Distinguish in-memory storage from a durable save.
3. Compare native results byte-for-byte with the [reference cases](moltar_trials.py) on both devices. Test concurrent updates, failed publication, restart, history contamination, and retrieval on/off against the same pinned facts. Measure storage, latency and peak memory independently.
4. Freeze the admission and interpretation rules before collecting new English examples. Include negation, stale facts, confusing scopes, competing reports and incomplete sources. Score interpretation, verified-answer coverage, wrong assertions, clarification, conflict and missing answers separately. Reusing the current transfer set would test regressions.

**Open question:** How often can Moltar turn a real user's words and documents into the right key and approved facts without asking for help? Until that is measured, the defensible guarantee starts at the confirmed request and stops at what the approved sources establish.

### Lincoln Manifold Method journal

[RAW: scope](moltar_raw.md) · [NODES: nine interacting functions](moltar_nodes.md) · [REFLECT: alternatives](moltar_reflect.md) · [TURBOCHARGER: tests](moltar_turbo.md) · [Method](https://github.com/anjaustin/lmm)
