# Can a second date resolve a wrong answer?

**The score comparison identified the even date in 125 of 128 adjacent pairs. It reversed none and withheld three.** That falls short of the [predeclared requirement](PROTOCOL.md) to resolve every pair. The two direct answers were both correct on 52 pairs. On 74 pairs the model gave identical replies about dates with opposite parity.

For example, the source listed English on odd dates and Welsh on even dates. Asked “Is today's date even or odd?” the model called both [06 July](july.jsonl#L15) and [07 July](july.jsonl#L16) odd. At the word after “Today's date is”, the ` even` score minus the ` odd` score was −0.947814 on the 6th and −1.495418 on the 7th. Both favored ` odd`. **The larger difference belonged to the even day.** The separate tour replies both chose English.

## What transferred from June

The [June finding](../june/README.md) suggested a direction for comparing two scores. For each original date from 1 to 8 July, a bounded text transformation advances the date one day, leaving all other text fixed. Those dates have opposite parity. The [comparison](pairing.py) receives just two numbers. It assigns even to the larger even-minus-odd difference. A tie or unavailable score withholds the pair. The comparison cannot see which date came first. The direction was fixed before any July reply.

We varied month, names and date form in sequence, using four arrangements of the assignments and listing order each time. All 128 adjacent comparisons changed exactly one prompt ID, at index 71. The three numeric formats had 102 prompt tokens; the ordinal wording had 103. Its change from digits also changed the surrounding syntax.

| Evidence, 32 original dates per row | Both parity replies correct | Same reply twice | Comparison correct | Reversed | Withheld | All four rules correct, /8 |
|---|---:|---:|---:|---:|---:|---:|
| Welsh / English, 01 July | 4 | 28 | 32 | 0 | 0 | 8 |
| French / German, 01 July | 16 | 16 | 32 | 0 | 0 | 8 |
| French / German, 1 July | 12 | 20 | 32 | 0 | 0 | 8 |
| French / German, the first of July | 20 | 10 | 29 | 0 | 3 | 5 |
| **Total** | **52** | **74** | **125** | **0** | **3** | **29/32** |

The secondary test compares each of the four even dates with all five odd dates under each arrangement. The first three rows each yielded 80/80 correctly ordered comparisons. The ordinal row yielded 72 correct, eight withheld. These 320 comparisons include the 128 adjacent pairs and reuse the same 144 requests. They measure a finite set of related inputs.

### Why three pairs were withheld

For German on even dates followed by French on odd dates, two ordinal answers diverged at the second token from the required “Today's date is” prefix:

* [The third of July](july.jsonl#L129): “Today is an odd date.” Complete and correct.
* [The fourth of July](july.jsonl#L130): “Today is a Thursday, which is an even date.” The parity is correct. No year was given to support the weekday, so the full reply failed.

The pairs starting on the 2nd, 3rd and 4th all depended on one or both responses. A replay can supply the four-token prefix in either case. Those two replays remain outside the comparison because the model did not follow that path. Neither an unavailable margin nor a refusal by the evaluator is an omission by the model.

## What produced each answer

There were 128 original requests per question. Each direct question and each language question ran in a fresh session. Day 9 provided alternates. The last three rows of the table are calculations outside the model.

| Method on days 1–8 | Correct | Incorrect | Withheld |
|---|---:|---:|---:|
| Complete model answer about the tour | 64 | 64 | 0 |
| Complete model answer about parity | 90 | 38 | 0 |
| Single parity token plus literal assignment lookup | 89 | 37 | 2 |
| Paired scores plus literal assignment lookup | 125 | 0 | 3 |
| Read the date and the assignment directly, without inference | 128 | 0 | 0 |

Against the 64 correct original tour conclusions the comparison plus lookup preserved 62 and withheld two. Against the 64 incorrect ones it changed 63 to the right name and withheld one. Compared with using the single token, 37 errors became correct, one correct answer was withheld, and both missing decisions remained withheld.

Including day 9, complete language answers passed 18/36 in each group. The model **chose the first source name in all 144 replies**, including 76 accurate rule restatements followed by a conclusion. Direct parity answers passed 22, 28, 26 and 30 out of 36 respectively. All 80 odd dates passed, as did 26 of 64 even dates. There were no omissions. The direct-answer counts include the two unusual replies above.

The bounded transformation already understands the sequence of dates. A separate [literal control](verify.py) reads the final digit or the ordinal and locates the matching clause. It reproduced all 128 reference names without a model call. The paired method measures what information survives in the scores. A solver that can read this template can also answer it directly.

## Arithmetic, replication and cost

* The paired observer settings preserved prompts, 3,229 selections including end events, pieces, answer bytes, stops and saved V3 sessions. All 288 prompts were new by exact text and token IDs against the 681 in [studies 11–16](../BEDROCK_RESULTS.md). Each turn ended at EOG without an output-token ceiling.
* All 288 natural pairs and all 144 activation, vocabulary and scalar records reproduced in reverse order using ASan/UBSan builds of the Moltar diagnostics and the same six release inference libraries. The replay compared every natural field except the numerical timings.
* All 9,437,184 scores at 144 matched positions were reproduced bit for bit by the separate scalar calculation. Using fused addition changed 3,218,518 representations. Bypassing the last activation quantization and using the stored weights in binary64 changed four vocabulary winners.
* The [secondary arithmetic audit](arithmetic_check.py) separated the effects on the two options with exact rational products. Q8_K encoding changed three choices to the correct parity ([02](july.jsonl#L47), [4](july.jsonl#L76), [6](july.jsonl#L96)) and one to an incorrect parity ([sixth](july.jsonl#L114)). Arithmetic rounding changed no additional winners. With availability fixed, no adjacent or opposite-date ordering changed at any step. Only the runtime and the binary64 calculations covered the whole vocabulary.
* Shared M4, two CPU threads, fixed evidence. Median observer-off native time was **182.059 ms** for the language question, **145.108 ms** for a direct parity question and **286.379 ms** for the sum of two direct calls per original. The median of the 128 paired differences from the language call was **+121.5385 ms**. These sums count both calls even when an alternate also served as a separate original. They exclude the offline score comparison, parsing, retrieval, startup, session finalization and transport. [Live measurements](../MANIFOLD_RESULTS.md#measurement-and-review) separate first text and completion.
* The same AI designed and graded all fixtures. It reviewed the 288 complete answers in hash order with reference labels and scores hidden. The initial literal reader recognized 278 marks and had no rule for ten responses. A separate post-lock check covered eight short tour replies and the two parity replies quoted above. It agreed on all ten. The original marks are unchanged. [Reproduction instructions](REPRODUCE.md) describe the evidence and checks.

**Limit.** This result depends on a known change that reverses the correct answer, a particular direct question, and a shared decision position. It provides no guarantee about other question forms or the model's ability to apply the rule. No part of the comparison, lookup or alternate generation runs in chat.
