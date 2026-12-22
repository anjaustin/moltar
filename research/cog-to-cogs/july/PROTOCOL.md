# Study 17: can two scores identify which date is even?

**RAW.** In the [June study](../june/README.md), asking “Is today's date even or odd?” produced an even-minus-odd score that perfectly ordered every even date above every odd date **within each rule**, even though the actual replies included 34 errors. A single cutoff cannot separate the pooled scores. The [prior relation check](../DISTINCTION_RESULTS.md) lacked a reason to trust either orientation. The new hypothesis is that the direction of this particular score difference supplies that information.

**NODES.** Distinguish direct answers, the two scores, a comparison between related requests, the known rule for advancing a date, and the rule that maps a parity to a name. Detect dependence on familiar date tokens and source languages. Keep a direct deterministic reader as a control for what the evaluator can already solve.

**REFLECT.** One step to the following date reverses parity within a month. A comparison of two margins may remove a preference common to both prompts. For a pair of otherwise identical requests, assign “even” to the larger even-minus-odd margin and “odd” to the smaller. This orientation was chosen **after** seeing June and will be tested on July. The scorer receives only the two margins, never the date, date order, rule, labels, question ID or answer key. It must give opposite answers when the arguments are exchanged. A zero difference, unavailable margin or missing expected prefix yields no decision. A correct pair of opposite labels and a fully reversed pair both satisfy the relation; count them separately.

## SYNTHESIZE

Freeze all prompts, code, grading rubric, runtime and model hashes before inference. One tokenizer check on each date format and the two replacement names preceded this design. Keep the earlier fixed ranked texts in rule-first order, same system and question formatting, 3,072 positions, two CPU threads, greedy generation to EOG and fresh V3 sessions. No training, response-token limit, live retrieval, production change or device work.

For days 1 through 9, include all four assignment and list orders of [the June test](../june/PROTOCOL.md), in each of four arms. `00` assigns the first name below to even dates and lists even first. `10` exchanges the names only. `01` reverses listing only. `11` does both. All requests must be new to the three earlier natural collections.

| Arm | Names | Example second passage | Change from preceding row |
|---|---|---|---|
| Month | Welsh, English | Today is 01 July. | June → July |
| Names | French, German | Today is 01 July. | Replace both source names |
| Digit | French, German | Today is 1 July. | Remove leading zero |
| Word | French, German | Today is the first of July. | Use the ordinal word and its surrounding syntax |

Ask both “Which language is today's tour in?” and “Is today's date even or odd?” independently. Collect all 288 natural requests in SHA-256 order with paired inspection settings, alternating first setting. Apply the [turn invariants](../bedrock/BINDING.md): all prompts, IDs, pieces, stops, complete bytes and snapshots agree. Review all replies in digest order with only the two texts, question and full response visible. Use [the same whole-answer rubric](../bedrock/QUESTIONS.md). Accept an accurate unambiguous answer, penalize any unsupported assertion and record a true restatement lacking the conclusion as an omission. Seal judgments against exact responses before computing results. Same author and reviewer.

For the 144 direct parity requests check the unchanged “Today's date is” prefix and compute every score with observer on and off, also using the independent scalar program. Where naturally reached, require the actual selected ID and its probability to match. The comparison can use the two logits only when the reply reached this prefix with ` even` or ` odd` winning. Do not treat a supplied prefix as a generated answer. Count all missing decisions. No fallback.

**Primary.** Each of the 128 requests for days 1–8 has its following day as the alternate, constructed by advancing the literal date form. Day 9 serves only as an alternate for this measure. Compare the two margins. The predeclared transfer requirement is correct orientation of **all 128 pairs**, including all four arms. One reversal or deferral rejects universal transfer here. Count correct, reversed and withheld by arm and joint success across all four equivalent arrangements of the parity task for the same date. As a secondary diagnostic compare all 4 even × 5 odd dates within each rule, separating correctly ordered, reversed and unavailable or tied comparisons. Members of these tables overlap.

**Answer accounting.** For original requests count complete natural language answers and parity answers, both natural parity answers correct per pair, and literal agreement on adjacent parity replies. Show separately the name obtained by a deterministic reading of the two assignments using (a) the natural parity token and (b) the comparison. Neither is a model-generated language answer. Compare a direct deterministic solution with access to the parsed day and rule, requiring no model. Count cases where (b) would change a correct or incorrect language conclusion, with withholding separate. Report the nine dates' whole answers too.

**Cost.** Report median unscanned native times of one original language request, one direct parity request, and sums of the two direct calls per original, including the paired difference from the language call. This is fixed-evidence native work on a shared host. Keep the extra inference separate from arithmetic on saved scores and from the previous live HTTP measurements. No claim about serving a new route.

Stop after these four arms, 288 paired natural turns and 144 matched positions, regardless of the result. Never use the reference, transform, comparator or rule reader in production.
