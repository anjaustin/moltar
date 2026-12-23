# Which numerical and causal claims survive?

## The first option

[Study 20](../relations/README.md#study-20-the-first-choice) found that switching “first” to “last” increased the first-position score of K relative to M on all 192 schedules. K was always the first offered option. [Study 25](OPTIONS.md) broke that correlation on 64 new schedules by asking both ways. The two explicitly named options exchanged just two token positions. Switching “first” and “last” changed just one.

Write `D = (K − M)last − (K − M)first`, using the logits for the two bare tokens at the start of the answer.

| Wording | D positive | D negative | Tied | Shift toward the actual later bus |
|---|---:|---:|---:|---:|
| K or M | 64 | 0 | 0 | 32 |
| M or K | 0 | 64 | 0 | 32 |

**On each of the 64 schedules, the sign reversed.** The first offered name gained relative score on 128/128 changes of request. The data rule out a fixed K-directed shift across the two wordings. An option can gain ground without winning or being correct. Reversing the list changed the first winning ID on 58/128 questions. The correct bare ID won in both wordings on only 35/128.

For a concrete case, [M leaves at 16:03 and K at 16:57](cases.jsonl#L91). Below are exact recorded K-minus-M differences:

| Options | First | Last |
|---|---:|---:|
| K or M | [0.25743675231933594](options.jsonl#L98) | [1.091073989868164](options.jsonl#L71) |
| M or K | [0.23381423950195312](options.jsonl#L148) | [−0.05972099304199219](options.jsonl#L97) |

In the top left cell, **“Bus”** beat both K and M. The complete answer “Bus M leaves first at 16:03.” was right. Counting only the two candidate IDs would miss this success.

### What the complete replies show

Each row covers 128 requests (first and last on 64 schedules). The same 39 setups had two supported separate time replies in [study 24](POSITION.md). “Both IDs” requires the bare correct bus token on each question. “Both given times” conditions on both separate time reports being correct. No report was passed to any other question.

| Options | Correct / wrong / omitted | First correct /64 | Last correct /64 | Both IDs /64 | Both replies /64 | Both given times /39 |
|---|---:|---:|---:|---:|---:|---:|
| K or M | 58 / 70 / 0 | 26 | 32 | 6 | 2 | 2 |
| M or K | 49 / 75 / 4 | 26 | 23 | 9 | 8 | 8 |
| No options | 58 / 70 / 0 | 29 | 29 | 0 | 0 | 0 |

All 128 replies without options started with “Bus”. Four in each explicit order also began outside K/M. The four omissions in the M-first wording had a true initial clause followed by an unexplained alternative, such as “M leaves last, K.” We used the [earlier rubric](../relations/README.md#study-19-complete-natural-replies). “K arrives” adds a claim unsupported by a departure time.

| Pair of times | Both times /16 | Both correct with K or M | With M or K | Without options |
|---|---:|---:|---:|---:|
| 16:03, 16:57 | 10 | 1 | 2 | 0 |
| 00:00, 00:01 | 10 | 0 | 1 | 0 |
| 16:57, 17:03 | 9 | 1 | 3 | 0 |
| 16:03, 17:03 | 10 | 0 | 2 | 0 |

The original [zero of 112](../relations/README.md#which-changes-did-the-answers-follow) is specific to the original inputs. On the new case above the model got both times, both comparisons and both destination answers right with K offered first. [Exchange only the departure times](cases.jsonl#L169). The model again reports both times correctly. Its [first answer](options.jsonl#L18) becomes “Bus M leaves first at 16:57.” and its [last answer](options.jsonl#L248) remains “K leaves last, so K.” Both comparisons and both destinations are now wrong.

**Post-collection sensitivity check.** In each wording, group the 64 schedules into 32 pairs related by exchanging the departures. No pair passed both comparisons on both sides. Relax scoring to just the first explicit assertion of order, ignoring extra errors, incomplete endings and even [a later contradiction](options.jsonl#L273). The counts passing both on a single schedule rise to 8, 11 and 0. Across the time exchange, just 2/64, 3/64 and 5/64 individual choices change respectively. Still no pair gets all four choices right in any wording. Changing wording can produce a locally correct pair of replies without a stable comparison across schedules.

### Arithmetic check

The [observer](../orientation/first.c) required equality of all 65,536 first-position scores with and without its callback on each of 256 explicit-order prompts. Winning IDs and probabilities were checked against natural generation. [Scalar projection](../bedrock/projection.c) from the saved final vectors and stored weights reproduced **16,777,216/16,777,216** runtime scores. The separately rounded operations matched; the fused alternative differed on 6,123,422 scores.

Using the same saved activations directly in binary64 with the stored weights changed ten winning IDs and six K-versus-M preferences. A [post-collection arithmetic check](controls.py) reconstructed the three observed winning candidates K, M and Bus in four stages: binary64, exact products on the saved activation, exact products after Q8_K activation encoding and runtime rounding. All ten winner changes among those three and all six preference reversals appeared at the encoding step. The exact intermediate check covers three candidates; the two endpoint calculations cover the full vocabulary. **All four stages gave the same 128 shifts toward the first offered option.** These tests leave earlier numerical effects inside the model open.

## What exchanging a vector proves

[Study 26](ROWS.md) gave K and M the opposite destinations to [study 21](../relations/INTERVENTIONS.md). It varied both listing orders, which bus changed, whose time was requested, and whether the edited token was a minute or hour. Each intervention exchanged whole 1,024-coordinate rows after block 1, just before the first attention layer. Two three-tap causal convolutions allow a changed token at `t` to affect rows `t` to `t+4` there. All and only those rows differed in every tested pair.

* The minute row (77 or 84) sees the current token and four predecessors. Neither window contains its bus label. For each endpoint the row was identical across buses, positions, questions and route orders.
* The hour row (75 or 82) **can** see the label at 71 or 79. There were four distinct hour-row vectors per endpoint. Over the five affected positions, distinct vectors per side were `1, 2, 3, 3, 3` for minutes and `4, 3, 1, 2, 3` for hours. Each distinct five-token window corresponded to one distinct vector within each edit family (24 and 26 respectively). This is a finite observation about accessibility, not evidence that downstream layers use the label correctly.

Each test has two intact prompts, 32 masks choosing which endpoint supplies each row and four reverse-start checks. The 64 endpoints matched the 48 distinct natural requests they reuse, including all token IDs through EOG and full reply bytes. All 1,024 main masks and 192 controls completed. The first two tests also matched on 76 ASan/UBSan replays of the diagnostic with release inference libraries.

### The eligibility condition

| Eight tests each | Both endpoints supported | One | Neither | Distinct replies | Row 0 determines the reply on all masks, distinct endpoints |
|---|---:|---:|---:|---:|---:|
| Change minute, ask changed bus | 6 | 1 | 1 | 7 | 6 |
| Change minute, ask fixed bus | 6 | 0 | 2 | 2 | 2 |
| Change hour, ask changed bus | 6 | 0 | 2 | 6 | 6 |
| Change hour, ask fixed bus | 6 | 1 | 1 | 2 | 2 |

For every **eligible** edited-bus test (both replies correct and different), swapping just the edited row transferred the other complete answer both ways: **6/6 minute and 6/6 hour edits**. Every assignment of the remaining four rows preserved that effect. The edited number also controlled the answer about a bus whose time never moved on four tests. For example, changing M from 16:03 to 17:03 switched [K's answer](rows.jsonl#L28) from its correct 16:57 to M's 17:03. No mixture introduced a third continuation or a clock absent from both schedules. The mixtures have no independent reference answer.

### When two rows matter

Keep K going to Moss and M to Knoll. With K's route first and M fixed at 17:03, change K's minute from 16:03 to 16:57. [Row 0 alone](rows.jsonl#L1) determines which of the two correct replies appears. Reverse only the **route listing**. The same two five-row spans remain byte-identical across this reversal, including the question about K. Now [the low answer](cases.jsonl#L76) is “Bus K leaves at 16:03.” and [the high answer](cases.jsonl#L93) is “Bus K leaves at 17:03.” The model changed the **hour**, retaining `:03` and reporting the fixed bus's time.

On [all 32 masks](rows.jsonl#L9) the following truth table describes the continuation exactly. Each cell covers eight assignments to the other three rows. Low denotes the original 16:03 prompt and high the 16:57 prompt.

| Vector at the edited minute (77) | Vector at the following M label (79) | Reported K time |
|---|---|---|
| Low | Low | 16:03 |
| High | Low | 17:03 |
| Low | High | 17:03 |
| High | High | 17:03 |

From low, exchanging either of these positions suffices to produce the other answer. From high, **both must be restored**. Mask 5 is the unique minimum subset that works in both directions. The false high answer excludes this pair from the prespecified success test. The observation defeats the broader claim that the edited row always suffices. The row at 79 includes the changed minute in its window even though M's token stays fixed. It cannot be interpreted as a pure bus identity vector.

Across all eight tests per row below, each column counts changes of the complete token sequence out of 128 pairs differing only at that position.

| Question | `t` | `t+1` | `t+2` | `t+3` | `t+4` |
|---|---:|---:|---:|---:|---:|
| Changed minute | 104 | 0 | 8 | 0 | 0 |
| Fixed bus, minute edit | 32 | 0 | 0 | 0 | 0 |
| Changed hour | 96 | 0 | 0 | 0 | 0 |
| Fixed bus, hour edit | 32 | 0 | 0 | 0 | 0 |

The interventions establish conditional causal effects on these continuations at this boundary. They cannot distinguish separate neural modules for copying, association and comparison, identify a specific later head or show that the network implements the table as a particular logical gate. The hour and minute experiments differ in chronology and surrounding values. The comparison between them does not isolate the effect of label access.

[Red-team conclusions](README.md) · [Position and label controls](POSITION.md) · [Reproduction](REPRODUCE.md)
