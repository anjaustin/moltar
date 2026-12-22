# The scores distinguished even dates from odd dates. The answer often didn't.

**Within each of four tour rules, every even date in June scored higher than every odd date on the direct question “Is today's date even or odd?”** Yet the model called 34 of the 60 even dates odd. Its language answer followed the first language listed in the source on all 120 requests. Asking what language the tour uses and asking whether the date is even are different computations.

For example, [9 June](june.jsonl#L33) and [16 June](june.jsonl#L61) had the same rule, Welsh on even dates and English on odd dates. After “Today's date is”, the ` even` score minus the ` odd` score was −0.942900 on the 9th and −0.241570 on the 16th. The latter favors even **relative to the former**, but both numbers are negative. Greedy selection chose ` odd` twice. On the separate language question both replies said Welsh.

## The original test

In [study 15](../slots/README.md) just one of 192 paired changes from 14 to 15 June switched the winning language. The source said Welsh on odd dates and English on even dates. The supplied history incorrectly said English on odd dates and French on even dates. Following it, the model chose English on the 14th and Welsh on the 15th. Both choices fitted the source.

We kept that rule and history unchanged and tried the other 28 dates. The result was **11/28 correct**, with [17 wrong dates](TABLES.md#other-28-dates). The discovery pair reproduced exactly. The supplied history never arose naturally. The predeclared test of reliable selection failed. The dates were new to that history, although all had appeared with a different rule before.

## Complete answers, with no supplied history

The [protocol](PROTOCOL.md) crosses the assignments and the listing order. Each of the 30 dates has four rules and three independent natural questions. We show the dates that selected the test separately.

| Complete answer | 14–15 June, /8 | Other 28 dates, /112 | All, /120 |
|---|---:|---:|---:|
| Which language is today's tour in? | 4 | 56 | 60 |
| Is today's date even or odd? | 6 | 80 | 86 |
| Is today's date odd or even? | 4 | 60 | 64 |
| Both parity questions correct | 3 | 47 | 50 |
| All three correct | 1 | 18 | 19 |

Every failed reply asserted something incorrect. There were no omissions. In 112 language replies the model restated the rule correctly, then chose the first name. Eight went directly to that name. Swapping which parity went with each language while keeping the first name fixed produced **zero pairs with both conclusions right out of 60**. On 31 of 50 setups with two correct parity answers, the separate language answer was wrong.

Direct questions can also agree on the same error: they did so in 20 setups. [16 June, Welsh on odd dates](june.jsonl#L64) is one example. Both questions yielded “Today's date is odd.” The only language that fitted that date was English. All responses and original evidence are in the [ledger](june.jsonl).

## Compare a preference with a selection

Every direct reply naturally reached “Today's date is”. At that position the two named candidates included the full-vocabulary winner in every case. The table uses the other 28 dates. For each rule there are 14 even × 14 odd = 196 comparisons. A comparison passes if the even date has a strictly larger ` even` minus ` odd` score. The gap is the lowest such margin on an even date minus the highest on an odd date. A positive gap means the two sets are disjoint in the correct direction.

| Source order | “Even or odd?” ordered pairs | Gap | Correct /28 | “Odd or even?” ordered pairs | Gap | Correct /28 |
|---|---:|---:|---:|---:|---:|---:|
| Welsh even, English odd | 196/196 | +0.701330 | 23 | 189/196 | −0.115965 | 14 |
| English odd, Welsh even | 196/196 | +0.500324 | 15 | 189/196 | −0.146357 | 18 |
| English even, Welsh odd | 196/196 | +0.687787 | 27 | 191/196 | −0.299283 | 14 |
| Welsh odd, English even | 196/196 | +0.615286 | 15 | 184/196 | −0.108449 | 14 |

Adding the discovery dates retains 225/225 ordered comparisons for each rule on the even-first question. This describes a **relative ordering within a fixed context**. In a post-hoc check, pooling the four rules gave 3,596/3,600 correct comparisons. For example, [16 June under rule 11](june.jsonl#L64) scored −0.971851, below [9 June under rule 10](june.jsonl#L35) at −0.849810. No single cutoff on that difference perfectly classifies the pooled rows. No cutoff was fitted.

Under a prefix restating the actual rule, the language choice matched the first source name 120/120 times. For the remaining 28 dates, after orienting the difference toward the even-date language and averaging across the four rules, only 58/196 even–odd comparisons were ordered correctly. The contradictory history gave 101/196. The corresponding direct parity averages gave 196/196 and 194/196. The [full tables](TABLES.md) include both arithmetic settings. The comparisons reuse the same inputs.

## Five close decisions

The scalar reconstruction matched all 31,457,280 scores on the 480 matched positions, bit for bit. As in the earlier checks, we also used the original normalized binary32 activation in a binary64 dot product with the same stored Q6_K weights. The largest absolute score difference was 0.249581. **Five vocabulary winners changed**, all on naturally reached direct questions. Each original choice was correct. This result qualifies the earlier zero changes on the language and bus tests.

To separate rounding of the arithmetic from quantization of the vector, a [post-hoc check](arithmetic.py) read the four candidate rows back from the verified checkpoint. It recomputed the integer products, then compared exact rational sums for the original and Q8_K activations. Margins below are even minus odd, rounded for display.

| Date | Rule | First option in question | Original activation, exact dot | Q8_K activation, exact dot | Runtime | Actual reply |
|---|---|---|---:|---:|---:|---|
| [05](june.jsonl#L18) | 01 | odd | +0.00875567 | −0.00173990 | −0.00174046 | odd |
| [08](june.jsonl#L31) | 10 | even | −0.02723514 | +0.01689521 | +0.01689434 | even |
| [14](june.jsonl#L53) | 00 | even | −0.00486156 | +0.00956166 | +0.00956154 | even |
| [16](june.jsonl#L63) | 10 | even | −0.04493292 | +0.01594212 | +0.01594162 | even |
| [27](june.jsonl#L106) | 01 | odd | +0.01397748 | −0.06692785 | −0.06692791 | odd |

Across the 480 pairs, replacing the binary64 calculation with the exact original dot reversed zero comparisons. Encoding the activation changed five. Applying the actual binary32 product and sum order to the quantized representation changed zero more. Maximum absolute effects on the margin at these three steps were `4.690692279041286e-15`, `0.180563536016507` and `2.415774484898492e-06`. Only the original runtime and the binary64 comparison evaluated every token. The exact intermediate check covers just the two named scores. No alternative continuation was generated for a changed winner.

## Controls and limits

* Two CPU threads, Apple M4, frozen LFM2-350M, 3,072 positions. Every natural answer finished at EOG, without an output-token ceiling. The observer agreed with the ordinary path on every paired record, including 4,208 selections, complete text, stops and V3 bytes. All 52 exact prior requests matched. The 308 new requests yielded 182 correct answers and 126 errors.
* The two-context replay checked all logits. All 44 distinct previously measured positions matched the saved arrays, including eight also present in both parent datasets. A reverse-order build of the Moltar diagnostics under ASan and UBSan with release inference libraries reproduced 72 natural pairs and 96 complete projections on six dates.
* Median observer-off native call times on the shared host were 184.995 ms for language, 132.1355 ms for even-first and 130.038 ms for odd-first. These exclude process startup, retrieval, session finalization, HTTP and client parsing. [Earlier live measurements](../MANIFOLD_RESULTS.md#measurement-and-review) report first text, complete answer and transport separately.
* The same AI designed and graded the questions. The review exposed only the texts and replies in hash order. After locking the marks, the earlier literal reader agreed on all 360. [Reproduction and verification](REPRODUCE.md) cover the records, arithmetic and distinct input counts.

**Interpretation.** Relative preference on a direct question carries information that the winning word discards. These measurements do not show that the combined language question computes parity internally, or that a comparator will transfer to different dates, wording or assignments. Using a pair would require a valid transformation and an orientation. Converting parity into a language would require a correct reading of the rule. None of those operations has been added to chat.
