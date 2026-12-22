# Cog to Cogs: when a changed score means a better answer

**A score change can reveal a distinction that the model's answer hides. It can also point in the wrong direction.** We found both behaviors in the same frozen LFM2-350M checkpoint, with both pieces of evidence in the prompt. The experiment that separated them was to change one fact with a known consequence and check which alternative gained ground.

## Two examples

**The date.** The tour uses English on odd dates and Welsh on even dates. Ask about [06 July](july/july.jsonl#L15) and [07 July](july/july.jsonl#L16) separately. The model calls both odd and picks English for both tours. But on the direct parity question, its score for even relative to odd is higher on the 6th. Given the knowledge that adjacent days have opposite parity, a comparison can assign both correctly.

**The departure.** K leaves at 09:15. M moves from 09:05 to 09:25. The model starts both answers with K. With the routes listed before the schedule, K's relative score **falls** when K becomes the earlier bus. Asking “K or M?” and “M or K?” produces the same mistaken direction. Put the schedule first and both comparisons now work. All eight first words are still K. [Full example and scores](orientation/README.md#a-change-in-passage-order-reverses-the-result).

| Same comparison rule, different questions | Correct pairs | Reversed pairs | Withheld | What was known in advance |
|---|---:|---:|---:|---|
| [June: even or odd?](june/README.md) | 116 | 0 | 0 | Adjacent dates, counted after inspecting the full month |
| [June: odd or even?](orientation/README.md) | 115 | 1 | 0 | Same sources, opposite option order |
| [July: even or odd?](july/README.md) | 125 | 0 | 3 | Direction and scoring rule fixed before 288 new requests |
| [Buses: K or M first?](orientation/README.md) | 3 | 13 | 0 | Earlier answers and grades known; first-position scores newly measured |
| [Buses: M or K first?](orientation/README.md) | 10 | 6 | 0 | Same schedules, opposite option order |

These related comparisons reuse dates, schedules and prompts. They do not measure how often a real request will fail. The July test required every pair to succeed. Two model replies used different wording, which made the score unavailable for three pairs. The bus test required both question orders to succeed on every schedule pair. They agreed on five pairs, four of them inverted. **Neither test justified deploying the comparison.**

## Trace the failure

1. **Evidence and recall.** A retrieved value can concern the wrong object, time or role. A [proposed fee](MANIFOLD_RESULTS.md#the-counterexample) survived every tested approval check. On the [cabin control](NATURAL_RESULTS.md#when-unrelated-documents-compete-with-memory), recall returned the right source for every query. With unrelated retrieval, the natural-history condition fell from the earlier 15/16 correct names to 13/16. Without retrieval it scored 16/16.
2. **Transmission.** A single changed date or minute changed later activations and the final vocabulary scores. The [attention experiments](bedrock/README.md#how-the-changes-travel) traced how information reached that position. Every June date still produced the same answer in the original wording. Every non-tied departure minute also produced one invariant answer.
3. **Earlier output.** The model sometimes restated the entire correct rule and then contradicted it. In an [offline intervention](slots/README.md), exchanging the earlier names could change the conclusion. Adding a third language raised its score in every single-slot comparison and never made it win. One artificial history that worked for two dates got only 11 of the other 28 right.
4. **Arithmetic and selection.** Across the [recorded calculations](orientation/REPRODUCE.md), 969 distinct natural prompts and 1,189 distinct prompt-and-prefix inputs were checked separately. The scalar calculation reproduced all 77,922,304 vocabulary scores at those positions. Using the original final activation and the same stored weights in binary64 changed ten winning IDs. The exact two-option checks trace those changes to Q8_K encoding of the activation. The bus test also showed eight changes to pair direction with unchanged winning IDs on those pairs. [The earlier interventions](BEDROCK_RESULTS.md) distinguish an addition's direct contribution from the effect of removing it and recomputing downstream.
5. **Truth and commitment.** A good first word can be followed by an unsupported assertion. The natural July language answers selected the first listed name 144/144 times, yielding 72 correct replies. Applying an external rule to the paired parity scores gave 125 correct names, zero wrong and three withheld on 128 originals. A bounded reader of the literal dates and assignments got all 128 without a model. Those last two results belong to the external procedures.

## Cost and delivery

On the shared M4 the two July parity calls together cost a median 286.379 ms in native execution. The median paired increase over one language call was 121.5385 ms. These measurements exclude live retrieval, transport and session finalization.

The [Motorola replication](NATURAL_RESULTS.md#motorola-replication) measured delivery of ordinary chat on 12 evidence-backed first turns. Median first streamed text was 1,140.694 ms, complete stream 1,353.571 ms and complete JSON 1,363.487 ms. Median same-request time outside the native call was 2.402 ms for streaming and 2.951 ms for JSON, including forwarding, framing, scheduling and client parsing. Those are separate handset observations. The new comparison experiments ran on the host.

The [natural-completion change](NATURAL_RESULTS.md#what-changed-in-generation) removes the response-token setting. The model ends its reply. Exhausting the context or answer store fails the turn without committing a partial response. All comparison, tensor intervention, supplied history and experimental lookup work remains outside chat.

## What remains open

The [Lincoln Manifold investigation](MANIFOLD.md) separated a diagnostic signal from a rule safe enough to use on an unfamiliar question. We can now reject the claim that agreement on a relative score change establishes the right answer. The evidence does not yet identify an internal operation that compares arbitrary times or applies a rule to a date. All bus comparisons held one time fixed. Varying both independently would distinguish a preference for a numeral from sensitivity to its relation to the other time.

The earlier phone and M4 long science replies diverged after 54 identical tokens. The new arithmetic results are specific to other inputs; they do not explain that divergence or the cabin regression. The same AI authored and graded the fixtures. Separate readers check literal claims, numerical records and counts, and cannot provide independent human review.

[Studies 1–10](README.md) · [Studies 11–16](BEDROCK_RESULTS.md) · [Study 17](july/README.md) · [Study 18](orientation/README.md) · [Evidence and reproduction](orientation/REPRODUCE.md)
