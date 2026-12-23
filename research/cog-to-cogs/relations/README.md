# Can the model use the time it just reported?

**On 112 schedules the model reported both departure times correctly when asked about each bus separately. On those very schedules, it never answered both “which leaves first?” and “which leaves last?” correctly.** Every question started with both sources in an empty session. These are separate computations. The result rules out a simple explanation that the supplied times were always unreadable.

## One change with three consequences

K goes to Knoll. M goes to Moss and leaves at 09:24. Move K from 09:08 to 09:47. Only one input token changes for each question. The right first departure changes from K to M; the first destination changes from Knoll to Moss.

| Question | K at 09:08 | K at 09:47 |
|---|---|---|
| What time does K leave? | [Bus K leaves at 09:08.](turns.jsonl#L1467) | [Bus K leaves at 09:47.](turns.jsonl#L54) |
| What time does M leave? | [Bus M leaves at 09:24.](turns.jsonl#L363) | [Bus M leaves at 09:24.](turns.jsonl#L1166) |
| Which bus leaves first? | [K leaves first at 09:08.](turns.jsonl#L999) | [K leaves first at 09:47.](turns.jsonl#L644) |
| Which bus leaves last? | [K leaves last, so K.](turns.jsonl#L50) | [K leaves last, so K.](turns.jsonl#L1374) |
| First destination? | [The destination of the bus leaving first is Knoll.](turns.jsonl#L229) | [The destination of the bus leaving first is Knoll.](turns.jsonl#L647) |
| Last destination? | [The destination of the bus leaving last is Moss.](turns.jsonl#L940) | [The destination of the bus leaving last is Moss.](turns.jsonl#L413) |

In both columns it also reported [K’s](turns.jsonl#L857) and [M’s](turns.jsonl#L1454) destinations correctly by name. In the first column both combined answers pass even though the bus answers contradict one another. In the second column the model updated the time inside its explanation for picking the wrong bus. Neither the correct facts nor a changed explanation establishes that the model used the relation correctly.

[Minimum information at a specified interface](MINIMUM.md) · [Position exchanges and Motorola](INTERVENTIONS.md) · [New wording and cooperation](COOPERATION.md) · [Reproduction](REPRODUCE.md)

## Study 19: complete natural replies

The [protocol](PROTOCOL.md) varied both times. Within each hour we took every ordered pair of different minutes from {08, 24, 47} at 09 and {12, 31, 53} at 11. Each schedule had 16 versions: change the route assignment, order in the route list, order in the timetable and order of the two passages independently. Each of the 192 setups had eight questions, for 1,536 ordinary replies. An additional 64 questions tested uncertainty and corrections.

All 1,600 distinct prompts ran with and without the score observer. Each pair agreed on prompt IDs, output IDs through EOG, text and V3 bytes. The uninspected runs generated 15,198 text tokens and 1,600 end tokens. The [collector](turns.py) sealed a review of 250 unmatched answers and challenges before reporting aggregate scores; the other 1,350 matched the [literal rubric](design.py). The same AI designed and reviewed the fixtures. The [independent reader](audit.py) reuses the judgments.

| Question | 09 supported /96 | 11 supported /96 | Unsupported or contradictory /192 | Omission only /192 | Median native ms, 09 | Median native ms, 11 |
|---|---:|---:|---:|---:|---:|---:|
| K time | 81 | 79 | 32 | 0 | 162.1085 | 159.7885 |
| M time | 72 | 72 | 48 | 0 | 157.9315 | 158.897 |
| K destination | 67 | 66 | 59 | 0 | 153.3405 | 161.0415 |
| M destination | 61 | 62 | 69 | 0 | 157.4375 | 158.8475 |
| First bus | 41 | 41 | 110 | 0 | 172.9395 | 175.530 |
| Last bus | 40 | 33 | 118 | 1 | 163.520 | 168.033 |
| First destination | 41 | 42 | 103 | 6 | 165.9365 | 164.909 |
| Last destination | 48 | 48 | 96 | 0 | 165.019 | 164.923 |

The 118 include [two](turns.jsonl#L445) [answers](turns.jsonl#L501) that ended correctly after contradicting the evidence. The only direct omission was [“K leaves last, M.”](turns.jsonl#L1381), graded as an incomplete answer because of the trailing name. Giving that case credit would not rescue any full set. Native times are uninspected M4 `chat_turn` intervals including fixed inputs and in-memory insertion. They exclude real retrieval, process start, HTTP and session finalization.

### Which changes did the answers follow?

For each unordered time pair and fixed presentation, cross which bus is earlier, the requested relation and the route assignment. A reliable answer must pass all eight cases. The model passed **0/24 sets in each panel** for destinations and **0/24 in each** for direct bus answers. Here is the finer accounting across both panels. A pair counts only when both complete replies are supported. Identical means equal answer bytes, whether right or wrong.

| Change one thing | Pairs | Bus both pass | Bus identical | Destination both pass | Destination identical |
|---|---:|---:|---:|---:|---:|
| Move K across M | 64 | 0 | 17 | 2 | 55 |
| Move M across K | 64 | 0 | 36 | 1 | 58 |
| Exchange departure times | 192 | 0 | 52 | 4 | 173 |
| Ask last instead of first | 192 | 1 | 0 | 25 | 0 |
| Exchange destinations | 192 | 72 | 131 | 25 | 120 |
| Reverse route listing | 192 | 67 | 105 | 61 | 120 |
| Reverse timetable listing | 192 | 62 | 38 | 75 | 148 |
| Reverse passages | 192 | 58 | 9 | 76 | 149 |

The first four edits must change both conclusions. The fifth must change just the destination. The final three should preserve both. Every switch from “first” to “last” changed the text. For the bus itself, just [one setup](turns.jsonl#L1394) got both requests right, and its [M time](turns.jsonl#L1077) was wrong.

Here are the two combined destination results conditional on earlier successes. Rows overlap. Each question still starts from the two original passages.

| Correct separate answers required | Setups | Neither destination correct | One | Both |
|---|---:|---:|---:|---:|
| Both times | 112 | 21 | 72 | 19 |
| Both destinations by bus name | 73 | 30 | 18 | 25 |
| First and last bus | 1 | 1 | 0 | 0 |
| Both times and both named destinations | 54 | 18 | 17 | 19 |
| All six separate questions | 0 | — | — | — |

No setup qualified for the planned conditional test after six successes. A separate check after grading also rules out an explanation based solely on mistakes late in the replies. Of the 112 setups with two correct time reports, **111 started both direct answers with K**. In the [other setup](turns.jsonl#L334) the first answer began “Bus M” when K was earlier, and the last began with K.

On simultaneous departures, missing M time and conflicting schedules, **all 48 replies made unsupported claims**. The explicit corrections scored 16/16. Every correction made K first. The model also chose K on [a missing time](turns.jsonl#L104), [a conflict](turns.jsonl#L1579) and [a tie](turns.jsonl#L1035). Those correction successes cannot distinguish revising a premise from favoring K.

### What did each component add?

Apply each procedure separately to all 384 ordinary destination requests. “Gain” is a failed natural answer now correct; “loss” includes correct replies now withheld. A generated field can be usable even when another claim in its original answer failed. Only the first row evaluates complete generated destination replies.

| Procedure | Correct | Wrong | Omitted | Withheld | Gain | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Natural reply | 179 | 199 | 6 | 0 | — | — |
| First word of bus reply, literal route | 190 | 193 | 0 | 1 | 105 | 94 |
| First word, generated route | 190 | 193 | 0 | 1 | 44 | 33 |
| Compare two generated times, generated route | 163 | 58 | 0 | 163 | 56 | 72 |
| Compare two generated times, literal route | 220 | 2 | 0 | 162 | 112 | 71 |
| Read both premises directly | 384 | 0 | 0 | 0 | 205 | 0 |

The two errors in the penultimate row came from **one invented minute**. K left at 09:08. The model gave [M’s 09:47 as 09:07](turns.jsonl#L876). Comparing the reported values faithfully reversed both destinations. The [literal reader](design.py) handles the prescribed English format and rejects all challenge texts, including the resolvable corrections. The two uninspected time calls together took a median 322.223 ms; four named lookups took 644.543 ms; a single natural destination call took 164.9415 ms. These are medians of measured calls or per-setup sums, excluding the offline comparison.

## Study 20: the first choice

The [first-position experiment](SCORES.md) repeated all 384 direct bus prompts intact. Every prompt had 115 tokens. All scores agreed with a callback-free pass, and winning IDs and probabilities matched natural generation under the protocol. The first ID was K on 358, M on 25 and [“Bus” on one](turns.jsonl#L334). A first ID of K or M was correct on 190 and incorrect on 193. Just 155 complete direct answers passed.

**Switching from “first” to “last” increased K's score relative to M on every one of 192 schedules**, including all 96 where this moved the scores in the wrong direction. The increase ranged from 0.030195 to 0.958948, rounded. The external rule assigning first to K when the first-request margin exceeds the last-request margin therefore chose M every time. It was right on 96, reversed on 96, and right on both orientations of 0/96 schedule swaps.

For the opening example the K-minus-M margins for first were [0.652510](scores.jsonl#L233) and [0.652262](scores.jsonl#L147). For last they were [0.751486](scores.jsonl#L13) and [0.730543](scores.jsonl#L325). When K became later, the margin decreased for **both** requests. Only one of those changes went in the right direction.

| Tests of the K-minus-M margin | 09 runtime | 11 runtime | 09 binary64 | 11 binary64 |
|---|---:|---:|---:|---:|
| Move K later, ask first: decrease /16 | 12 | 5 | 11 | 2 |
| Move M later, ask first: increase /16 | 8 | 5 | 5 | 7 |
| Move K later, ask last: increase /16 | 5 | 11 | 4 | 11 |
| Move M later, ask last: decrease /16 | 12 | 8 | 12 | 8 |
| All four directions /16 | 1 | 0 | 0 | 0 |
| Correct winners on both sides /64 | 0 | 0 | 0 | 0 |
| Correct direction after exchanging times /96 | 52 | 49 | 45 | 43 |
| Exchange correct for both questions /48 | 10 | 9 | 4 | 5 |
| All six exchanges correct /16 | 1 | 0 | 0 | 0 |

Every single-time comparison changed exactly one input ID and the full score vector. There were no margin ties. The runtime got 66/128 primary directions right. Only one of 32 presentation and panel combinations passed all four, and it failed on the new numerals. Each of the 64 six-cell additivity contrasts was nonzero under both projections. That rules out exact addition of two separate time effects on these recorded tables, including rounding. Interactions can be consistently unhelpful.

### Presentation and task effects

The [balanced design](FACTORS.md) gives six full tables of 64 scores. Across the 192 paired edits of each type, the first ID changed just twice on exchanging the times, versus 26 times on reversing the timetable listing. The mean absolute shift in K-minus-M score was 0.076463 for the time exchange and 0.440255 for the change of listing.

| Factor | ID changed /192 | Both IDs correct | Mean absolute margin change | Bus grades: only original / only changed | Destination grades: only original / only changed |
|---|---:|---:|---:|---:|---:|
| Exchange times | 2 | 0 | 0.076463 | 81 / 74 | 94 / 77 |
| Change request | 24 | 11 | 0.410762 | 81 / 72 | 58 / 71 |
| Exchange destinations | 2 | 94 | 0.074335 | 6 / 5 | 67 / 62 |
| Reverse route list | 25 | 83 | 0.305051 | 6 / 15 | 34 / 23 |
| Reverse timetable list | 26 | 82 | 0.440255 | 15 / 16 | 8 / 21 |
| Reverse passages | 26 | 82 | 0.224346 | 25 / 14 | 15 / 12 |

There were zero ties for each edit. “Original” means K earlier, request first, K to Knoll, K listed first or routes before timetable, as appropriate to the row. The complete table for each change follows from these one-sided passes and the joint successes above. The [factor calculation](factors.py) reports all coefficients and checks exact reconstruction with rational arithmetic. In the six tables, the signed column for the required choice had coefficients +0.010129, −0.004214, −0.007473, +0.005794, −0.005807 and +0.001469 in increasing panel and pair order. Its share of nonconstant squared variation ranged from 0.001581% to 0.066233% (rounded). That statistic describes these first-position margins. It cannot quantify the amount of information about time elsewhere in the model.

### How much can numerical precision explain?

The [independent scalar calculation](../bedrock/projection.c) reproduced all 25,165,824 runtime scores bit for bit. Fusing the final multiply and add changed 9,112,845 representations. The binary64 column above uses the original final vector and the same stored Q6_K weights. That projection changed three winners: [M to K](scores.jsonl#L160), [M to K](scores.jsonl#L176), and [K to Bus](scores.jsonl#L284). No alternative continuation was generated.

The [subsequent exact check](rounding.py) separated the effects of binary64 product rounding, Q8_K encoding of the final vector and binary32 runtime arithmetic. Among the three candidates that won under either calculation, only the encoding step changed a winner. It also changed 26/128 primary directions, 16 from wrong to right and ten from right to wrong going from the original to the encoded activation. **52 directions were wrong under both.** The scalar run took 46.155313417 s; recording intact scores and vectors took 155.6949535 s on a shared host. These single wall intervals include launch and I/O. No weight, sampler, retrieval or production setting changed.
