# Cog to Cogs

**How reliably can Moltar answer unfamiliar questions with a frozen [LFM2-350M checkpoint](../../README.md#checkpoints), and what does that reliability cost on a Moto G Power 5G?**

We want the answer to stay stable when irrelevant details change, change when the relevant facts change, and acknowledge missing or conflicting evidence. We measure the model’s contribution separately from what an external procedure can establish from the same sources.

**Through study 18:** the model can restate a rule and violate it in the next sentence. Its internal scores sometimes distinguish cases that its words treat alike. Comparing those scores identified the even day on [125 of 128 July pairs](july/README.md), with three withheld. On [bus departures](orientation/README.md), 19 of 32 comparisons went in the wrong direction. Four of the five pairs where both question wordings agreed were wrong.

[What this means for users](../../COG_TO_COGS.md) · [Technical findings](FINDINGS.md) · [Accuracy and cost](../../PERFORMANCE.md#cog-to-cogs) · [Evaluation criteria](../../PRD.md#evaluating-answer-reliability) · [Reproduction](REPRODUCE.md)

## How to read the results

- **Model answer:** the complete reply to the actual question. Separately asking for the date or the departure time changes the task. A correct first token can precede an unsupported claim.
- **Diagnostic:** an observation about a controlled input. Supplying an answer prefix, exchanging internal vectors or comparing two related requests can reveal a dependency. Count only naturally generated replies as model answers.
- **Component answer:** a calculation or lookup made outside the model. Measure how many inputs the component handles, what it gets wrong and when it declines. The [100/100 count result](REMEDY_RESULTS.md) and the [12/100 coverage on a new mixture](NATURAL_RESULTS.md#transfer-whose-answer-was-right) describe the same original solver on different evidence.
- **Delivered answer:** what a user actually receives. On deferral, a draft passed through unchanged is still unverified. A correct explanation of missing evidence, an omitted fact and a withheld reply are three different outcomes.

Starting in [study 9](MANIFOLD.md), the Lincoln Manifold Method helped organize the investigation: record observations (**RAW**), separate sources of uncertainty (**NODES**), challenge the explanation with counterexamples (**REFLECT**), then specify the comparison and stopping rule (**SYNTHESIZE**). The same AI designed and reviewed the fixtures. Independent calculations check records and arithmetic; they reuse the original semantic judgments.

## The failure that started the project

In the [stress tests](../../PERFORMANCE.md#stress-tests-after-423240f), both chat routes returned the same answer to this question:

> **Passage 1:** The Arch combines 2 violet lamps with 10 orange lamps.
>
> **Passage 2:** There are 32 doors on the shelf.
>
> **Question:** How many lamps does the Arch have?
>
> **Moltar:** The Arch has 32 lamps in total. If 2 violet lamps and 10 orange lamps are combined, that's 12 lamps. Therefore, the Arch has 32 - 12 = 20 lamps.

The first sentence already assigns the door count to the lamps. The second gives the correct sum. The third contradicts it. A test that looks for “12 lamps” anywhere in the reply would pass this answer. We need to examine the first unsupported claim and grade the whole reply.

## Seven intervention points

These follow [one chat turn](../../ARCHITECTURE.md#a-turn) through the current code. The [research log](#research-log) records which experiments have run.

| # | Intervention point | What Moltar does today | Experiment |
|---|---|---|---|
| 1 | **Query interpretation** | Passes the [literal question](../memory/chat.c#L169) to retrieval. | Identify the subject, requested unit and scope. Change “lamps” to “violet lamps” and check that the target changes from 12 to 2. |
| 2 | **Retrieval and evidence evaluation** | Ranks passages and can [score their support](../colbert/experiment/README.md) for a quantity. | Associate each quantity with its subject, unit, conditions and source. Check whether the system keeps 32 attached to doors and reports conflicting lamp counts. |
| 3 | **Prompt construction and memory** | Packs passages and recalled turns, then adds a [two-group total](../../ARCHITECTURE.md#counts-in-retrieved-text) when supported and space permits. | Compare the same question with and without the total, a stale answer in history, and a tight prompt budget. Record exactly what reached the model. |
| 4 | **Neural network forward pass** | The [pinned LFM2 graph](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp#L18-L54) transforms the prompt and each generated token into scores for the next token. | Change only the door count. Compare layer activations at the same answer prefix to locate differences worth testing. |
| 5 | **Logits and token selection** | The [sampler](../memory/chat.c#L298) chooses the highest-scoring token by default and the model signals the end of a reply. | Record the scores of competing continuations before selection. Then test whether constraining a verified quantity fixes wrong answers or disrupts correct ones. |
| 6 | **Incremental answer evaluation** | The [progress callback](../memory/chat.h#L39) exposes the growing reply. Streaming clients receive complete UTF-8 characters. | Detect the first unsupported quantity before releasing it. Measure how long text must be buffered and how often a valid claim gets blocked. |
| 7 | **Final verification and commitment** | Moltar [validates the completed text](../memory/chat.c#L320) and adds the turn to working memory when enabled. | Check every claim against the evidence. Compare accepting, revising, qualifying or withholding the answer. Verify that the displayed answer and stored turn agree. |

Points 4–6 repeat as the model generates tokens. A verifier at point 7 can prevent a bad answer from entering memory, but it cannot silently rewrite text the user has already seen. The [streaming protocol](../../ARCHITECTURE.md#streaming-replies) requires the final answer to match the accumulated text.

## Questions for the evaluator

- Does the answer address the original question?
- Does each quantity belong to the requested subject?
- Are the units compatible with the operation?
- Does the conclusion follow from the evidence?
- Does the reply contradict an established fact or an earlier claim?
- Is there enough information to answer without a qualification?
- Is the answer complete, and would stopping here preserve it?

## Research log

### 2026-12-21 — Baseline at `d92f57f`

The [adversarial count tests](../../PERFORMANCE.md#stress-tests-after-423240f) scored two decisions separately:

| Measure | Development | Held out |
|---|---:|---:|
| Correctly included or withheld the arithmetic note | 28/28 | 16/16 |
| Correct complete answer | 8/28 | 8/16 |

The model answered all six supported held-out totals correctly and only two of the ten remaining questions correctly. The experimental `guarded` mode returned `UNKNOWN` on all 44 cases, including ten supported totals. Track both unsupported claims and unnecessary abstentions.

### 2026-12-21 — Observe, replay, intervene

1. [Initial study](PROTOCOL.md). The M4 reproduced the Arch failure byte for byte. Supplying the existing arithmetic note brought complete-answer passes from 16/36 to 27/36. The Motorola matched all 24 Arch answers across the two conditions.
2. [Neighbor study](NEIGHBORS.md). With the note, moving an unrelated count from one below to one above the answer lost one pass. The requested count remained correct. An unsupported assertion about a different unit escaped the detector. Without the note the same change lost five passes.
3. [Verb intervention](VERB.md). Without a supplied sum, replacing ` has` with ` contains` at the opening of a reply fixed two of 24 totals and broke six. Neither arm handled any of six missing or conflicting cases correctly. Keep this intervention out of production.
4. [Completion test](COMPLETION.md). Among 12 new direct questions, the verb change improved correct first sentences from 5 to 11 and correct full answers from 5 to 7. In a passive replay of the changed answers, the scope rule recovered the four lost answers. It deferred on every two-part question and challenge. Stopping at the first sentence would have lost a correct answer about a change over time.

### 2026-12-22 UTC — Which parts of the question remain unanswered?

5. [Requested facts](FACTS.md). We used the [Rack example](endings.jsonl#L2) to develop a rule that tracks individual claims. Checking those claims improved correct two-part replies from 4/16 to 6/16 under greedy decoding and from 5/16 to 8/16 under the conditional verb change. Removing the external arithmetic check left both scores unchanged. [Per-case review and live measurements](FACT_RESULTS.md) explain which errors a stopping decision can fix.

### 2026-12-22 UTC — Red team

6. [Adversarial test](RED_TEAM.md). The [Basket example](facts.jsonl#L43-L46) prompted a test of separate questions with identical ranked evidence and an equal combined output budget. The gain disappeared against the stronger joint wording. The checker treated disjoint and overlapping groups alike. It also missed corrections phrased without the unit. Both the [case-level results](RED_RESULTS.md) and [ledger](cross.jsonl) retain the failures.

### 2026-12-22 UTC — Complete-answer repair

7. [Complete-answer experiment](REMEDY.md). A bounded count solver recognized all 100 supported written answers and rejected their 100 unsupported counterparts. Selecting a prefix could recover at most 33 whole passes from the frozen model. Checking the full draft retained 20 replies and replaced 80, including seven correct ones. Buffering added a median 104.843 ms to first streamed text on the M4. The [measurements](REMEDY_RESULTS.md) separate the solver from generation and show what happens under paraphrase. The [supplemental reader](REPRODUCE.md#try-the-supplemental-reader) handles additional evidence wording in a separate offline test.

### 2026-12-22 UTC — Natural completion

8. [Natural generation and transfer](NATURAL.md). Remove the output-token setting and preserve the complete draft through the model's own end event. The three long controls reached 2,222, 792 and 875 text tokens on the M4. On [50 new contrasts](natural_pairs.jsonl) the model passed both members of 16 pairs. The original completed-answer policy passed both members of 20, and the wider offline reader with fallback passed 22. All failures after verification came from delivering an unverified draft. The [results](NATURAL_RESULTS.md) separate coverage, latency and answer quality.

### 2026-12-22 UTC — What does a repeated answer establish?

9. [Evidence dependence](MANIFOLD.md). Apply the Lincoln Manifold Method to the 88 previous solver deferrals. Of 120 new questions, the model passed 61. The primary check retained three correct answers and one wrong one. It accepted a proposed fee as current despite an explicit statement that it had never been approved. [Results and timing](MANIFOLD_RESULTS.md) include the separate source-selection diagnostic.
10. [Lost distinctions](DISTINCTION.md). A single changed prompt token altered the final normalized state and logits on every pair. The same answer won every time within each family. The comparator flagged all 18 entirely new pairs needing different decisions. It missed eight new pairs with two wrong answers. The [constructed contrasts](SWITCH.md) and [courier controls](COURIER.md) then tested whether one request could supply its own alternatives. [Results](DISTINCTION_RESULTS.md) separate consistency, correctness, coverage and the cost of three extra generations.

The [courier follow-up](DISTINCTION_RESULTS.md#4-how-many-wrong-decisions-are-unavoidable) found a lower bound of 15 wrong names in 16 sets. Review found 15 wrong names and 18 omissions. Four flagged sets began with a correct reply. A correct pattern and its complete reversal can satisfy the same relations. That left a question for the next studies: what carries enough information to choose between them?

### Studies 11–14 — Trace the computation

11. [Routing and selection](bedrock/README.md). Varying one token changed later activations and the final scores. Under the original wording, all 30 June dates produced one identical answer and all 59 non-tied departure minutes produced another. Exchanging earlier names in a supplied answer list changed the final winner 32/32 times; exchanging the parity words changed it 0/32 times.
12. [Individual contributions](bedrock/README.md#3-what-keeps-welsh-ahead). Forty of 576 single omissions changed the winning token. At the 15 June conclusion, removing the largest direct contribution to the Welsh–English margin still left Welsh ahead. Later computations responded to the change.
13. [Component questions](bedrock/README.md#4-what-can-the-model-answer-separately). We asked five separate questions for each of 48 setups. The date was correct on 16/16 tour setups. None passed both language lookups. Seven of 12 bus setups with both destinations correctly reported still failed the combined question.
14. [Later computations](bedrock/README.md#hold-the-later-outputs-fixed-then-release-them-independently). After removing the last attention contribution, only recomputing all three remaining branches together restored Welsh on both 14 and 15 June. This restored one correct decision and one incorrect decision.

### Studies 15–18 — Can the scores identify the right answer?

15. [Changing one language at a time](slots/README.md). Inserting a new name into one slot of the supplied answer prefix increased its score in 256/256 comparisons and never made it win. Changing only the second slot switched 53/128 winners. Neither always copying the first name nor always avoiding the second explains the result.
16. [All June dates](june/README.md). A supplied prefix that worked for two dates chose correctly on only 11 of the other 28. On the separate “even or odd?” question, every even date scored higher than every odd date within each rule on the even-minus-odd difference. The generated replies still got 34 of 120 wrong.
17. [Fresh July questions](july/README.md). We fixed the comparison direction before generating 288 replies. The score comparison got 125 adjacent pairs right and could not evaluate three. All 144 tour replies chose the first listed name, passing 72. A literal reader solved all 128 original questions without inference.
18. [Bus departures](orientation/README.md). We recovered first-token scores for 64 previously graded direct questions. The comparison put the buses in the correct order on 3/16 pairs with K listed first and 10/16 with M first. Requiring agreement kept one correct pair and four reversed pairs. Encoding the final activation changed eight comparisons and one winning token. Seventeen comparisons were inverted both with and without that encoding.

### Open questions

The [numerical checks](FINDINGS.md#trace-the-failure) establish which scores and tokens changed. They leave the meaning of the date signal open. All schedule pairs held K at 09:15, so a preference associated with particular numerals could be mistaken for comparing two times. An experiment varying both times independently could put the same numeral on either side of the correct decision.

The [study 18 stopping rule](orientation/PROTOCOL.md) ends this series at the specified comparisons. Further inference needs a separate protocol. The [natural-completion change](NATURAL_RESULTS.md#what-changed-in-generation) is part of shared chat. The solvers, automatic question splitting, early stopping, tensor interventions and score comparisons described here remain experimental.
