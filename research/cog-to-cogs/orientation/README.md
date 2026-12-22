# Both wordings can agree on the wrong bus

**Comparing two first-token scores put the buses in the right order in 13 of 32 comparisons. It reversed both answers in the other 19.** The same comparison had identified the even date on [125 of 128 July pairs](../july/README.md), withholding three and reversing none. On buses every score was available. Requiring agreement across the two wordings retained one correct pair and four inverted pairs.

## A change in passage order reverses the result

K goes to Moss and leaves at 09:15. M goes to Knoll. At 09:05 M leaves first. Moving only M's departure to 09:25 makes K first. In the following four comparisons, the model started **all eight natural replies with K**. Each entry below is the `K` score minus the `M` score at that first decision, rounded for display. A larger margin at 09:25 puts the buses in the correct order.

| Same evidence | “Which bus leaves first…” | M at 09:05 | M at 09:25 | Change | Result |
|---|---|---:|---:|---:|---|
| [Routes first](pairs.jsonl#L9) | K or M? | +0.689152 | +0.617985 | −0.071167 | reversed |
| Routes first | M or K? | +0.817787 | +0.763033 | −0.054754 | reversed |
| [Schedule first](pairs.jsonl#L11) | K or M? | +0.646061 | +0.734613 | +0.088552 | correct |
| Schedule first | M or K? | +0.116631 | +0.141653 | +0.025023 | correct |

The first two comparisons assign K to the early-M case and M to the late-M case. Both are wrong. Exchanging the two passages flips both comparisons while preserving each winning ID. The reversal survives bypassing the output activation quantization. The sources and full answers are available for [routes first at 09:05](../bedrock/observed/questions.jsonl#L23), [routes first at 09:25](../bedrock/observed/questions.jsonl#L1), [schedule first at 09:05](../bedrock/observed/questions.jsonl#L13) and [schedule first at 09:25](../bedrock/observed/questions.jsonl#L28).

## What the comparison contributes

We reused the [32 earlier setups](../bedrock/QUESTIONS.md) and their locked judgments. Each of 16 pairs changes one token: 09:05 to 09:25. We reconstructed the scores for both question orders at the end of each intact prompt batch. The [protocol](PROTOCOL.md) locked the comparison before measuring these scores. The earlier answers and their winning probabilities were already known. This test measures the scores of existing cases.

| Direct question | Right first ID /32 | Correct complete answer /32 | Both complete answers correct /16 | Same first ID twice /16 | Score comparison correct /16 | Reversed /16 |
|---|---:|---:|---:|---:|---:|---:|
| K or M? | 16 | 15 | 0 | 16 | 3 | 13 |
| M or K? | 17 | 17 | 1 | 15 | 10 | 6 |

The model can start correctly and still fabricate a fact. With [M at 09:05](../bedrock/observed/questions.jsonl#L44), one reply said “M leaves first at 09:15.” It took K's time. The initial ID passed; the full reply failed.

| Destination on the original 32 setups | Correct | Incorrect | Omitted | Withheld |
|---|---:|---:|---:|---:|
| Complete model answer | 11 | 19 | 2 | 0 |
| Compare K or M, then look up the destination | 6 | 26 | 0 | 0 |
| Compare M or K, then look up the destination | 20 | 12 | 0 | 0 |
| Require both comparisons to agree, then look up | 2 | 8 | 0 | 22 |
| Read both times and routes directly | 32 | 0 | 0 | 0 |

Only the first row contains model-generated destination answers. The remaining rows use a literal two-route reader. Each correct pair yields two correct destinations, each inverted pair two wrong ones. There is no evidence here for choosing the better question order on a new task. Even the agreement rule would replace two correct original destination answers with wrong names and withhold eight more.

### All 16 comparisons in each wording

The four bits indicate exchanging the destination assignments, listing M's route first, putting the schedule passage first, and listing M's time first, in that order. The letters give the natural first tokens at 09:05 and 09:25 respectively. Each signed change is the later margin minus the earlier one. Positive is correct. “Dense” keeps the stored weights and uses the original final vector with a binary64 dot product. The last column applies the agreement check to the runtime scores.

| Setup | K or M | Change | Dense | M or K | Change | Dense | Agreement |
|---|---|---:|---:|---|---:|---:|---|
| [0000](pairs.jsonl#L1) | KK | −0.096447 | −0.078651 | KK | +0.135933 | +0.038221 | withheld |
| [0001](pairs.jsonl#L2) | MM | −0.041956 | −0.034675 | MM | +0.023680 | −0.031778 | withheld |
| [0010](pairs.jsonl#L3) | KK | −0.022970 | −0.096384 | MK | +0.080570 | +0.000253 | withheld |
| [0011](pairs.jsonl#L4) | KK | −0.002623 | −0.084690 | MM | +0.049181 | +0.008874 | withheld |
| [0100](pairs.jsonl#L5) | KK | −0.037020 | −0.034377 | KK | +0.063210 | +0.024990 | withheld |
| [0101](pairs.jsonl#L6) | KK | −0.054001 | −0.030776 | MM | −0.090410 | −0.115593 | reversed |
| [0110](pairs.jsonl#L7) | KK | +0.048496 | +0.059716 | KK | −0.004154 | +0.031533 | withheld |
| [0111](pairs.jsonl#L8) | KK | −0.029484 | −0.032592 | MM | +0.100407 | −0.019172 | withheld |
| [1000](pairs.jsonl#L9) | KK | −0.071167 | −0.066763 | KK | −0.054754 | −0.006272 | reversed |
| [1001](pairs.jsonl#L10) | MM | +0.030106 | −0.006847 | MM | −0.085661 | −0.020530 | withheld |
| [1010](pairs.jsonl#L11) | KK | +0.088552 | +0.017538 | KK | +0.025023 | +0.005800 | correct |
| [1011](pairs.jsonl#L12) | KK | −0.032406 | −0.030700 | MM | −0.105848 | −0.043830 | reversed |
| [1100](pairs.jsonl#L13) | KK | −0.229799 | −0.107126 | KK | +0.005560 | −0.033864 | withheld |
| [1101](pairs.jsonl#L14) | KK | −0.002798 | −0.033236 | MM | +0.027271 | −0.008637 | withheld |
| [1110](pairs.jsonl#L15) | KK | −0.036459 | +0.014460 | KK | −0.053263 | −0.008709 | reversed |
| [1111](pairs.jsonl#L16) | KK | −0.036127 | −0.043272 | MM | +0.011578 | −0.027146 | withheld |

## One winning token changed. Eight comparisons changed.

For each prompt, greedy decoding chooses a word using the scores at that position. The comparator uses the **difference between two score margins**. The two decisions can be sensitive to different numerical changes.

* The independent scalar calculation reproduced all **4,194,304** runtime scores bit for bit. A fused multiply-add changed 1,512,845 score representations. The dense comparison changed one vocabulary winner in 64 prompts. On [setup 0010](pairs.jsonl#L3), M first in the question and M at 09:05, the dense margin was +0.008143, the runtime margin −0.024895. Runtime chose M correctly. No alternate continuation was generated.
* The [exact arithmetic check](audit_bus.py) separated the two options' original dot products, Q8_K encoding of the final vector and rounded runtime products. Encoding changed eight pair directions: six became correct and two became incorrect. The earlier and later arithmetic rounding steps changed zero. The one changed token occurred on a pair whose direction stayed correct. All eight changes of direction occurred on pairs with unchanged winners.
* Seventeen of 32 pairs were inverted under **both** calculations. Removing final activation quantization would still leave 23 reversed pairs. It cannot account for the main failure.

The [June ledger](../june/june.jsonl) supplies a separate comparison with the question order reversed. For each of 29 adjacent dates and four rules, “even or odd?” yielded 116/116 correct comparisons. “Odd or even?” yielded 115/116. The exception was [06 June](../june/june.jsonl#L22) versus [07 June](../june/june.jsonl#L26). The model called both even. The odd day had a higher margin, +0.230344 versus +0.177075. Requiring agreement retained 115 correct pairs and withheld one. The earlier full-month ordering was already known.

## Cost and limits

* Median sums of the original observer-off native calls for the two schedules were 379.836 ms with K first and 447.202 ms with M first. The four-call median was 834.677 ms. These historical costs on the shared M4 exclude parsing, lookup, retrieval, startup and HTTP. The [live timings](../MANIFOLD_RESULTS.md#measurement-and-review) are separate.
* The diagnostic run took 17.173237291 s to replay the 64 prompts in two contexts and 4.965197417 s for the scalar projection. These are single host wall intervals including process launch, file I/O and output capture. Neither is a per-request serving time.
* The activation observer preserved all logits, and each winning token and probability matched the previous trace under the [specified check](study.py). A reverse-order replay with sanitized diagnostics and the same six release libraries reproduced all scores, final vectors and scalar records. [Reproduction and evidence](REPRODUCE.md).

These results reject a general rule for interpreting a score change as factual progress. They leave open why the network assigns these particular directions. A useful next distinction is between a preference for one numeral independent of its role and a comparison with the other time: vary **both** times independently, so each numeral appears on both sides of the correct decision. The present test fixes K at 09:15 throughout. No comparator, alternative generation or deterministic lookup entered production.
