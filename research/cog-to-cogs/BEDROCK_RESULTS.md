# Cog to Cogs, studies 11–16: what determines the answer?

**A model can read a fact, change its scores in response to it, and still select the same wrong answer.** The source of a decision can also shift during the reply. In the tour tests the first name in the evidence shaped the beginning of the answer. Once the answer contained a list of both languages, their order in that list controlled the conclusion.

## Two failures with the same outward symptom

* [15 June](bedrock/observed/questions.jsonl#L43). The source specified Welsh on even dates and English on odd dates. Asked separately, the model reported 15 June and called it odd in both orders of the options. Asked directly for the odd-date language, it claimed Welsh. The original answer restated both assignments correctly and then selected Welsh.
* [09:05 bus](bedrock/observed/questions.jsonl#L9). M left for Moss at 09:05, K for Knoll at 09:15. The model reported M's time and both destinations correctly on separate requests. It identified K as first in both orders of the options. The original answer selected Knoll.

Both original questions failed. Each simpler question changed what we asked, so this comparison identifies errors we can elicit separately. It cannot establish which intermediate operations the network performed on the combined request.

## What the measurements establish

| Question | Result | Evidence |
|---|---|---|
| Did the fact get into the computation? | Exactly one prompt token changed throughout each original domain. The change reached the decision position through attention and altered the scores. All 30 dates yielded the same complete answer. All 59 non-tied departure minutes yielded another invariant answer. | [Study 11: inputs, routing and selection](bedrock/README.md) |
| Which additions favored a particular name? | With final scaling held fixed, attention 14 contributed +8.519896 to the Welsh–English margin on 15 June. Omitting that branch in the graph still gave Welsh, +1.151943. | [Study 12: 576 single omissions](bedrock/observed/residual.json) |
| Does making the question simpler suffice? | The date was correct 16/16 times. No tour setup yielded two correct answers to the two explicit language lookups. Twelve of 32 bus setups passed both destination lookups; seven of those missed the combined answer. | [Study 13: 240 whole answers](bedrock/observed/questions.jsonl) |
| How did Welsh stay ahead? | After removing attention 14, seven combinations of later branch outputs gave English. Recomputing all three together brought Welsh back. The same pattern restored a correct decision on 14 June and an incorrect one on 15 June. | [Study 14: all eight combinations at 18 positions](bedrock/README.md#hold-the-later-outputs-fixed-then-release-them-independently) |
| Does it always copy the first name? | With only source names in the supplied list, the first won 64/64 times. Inserting a third name into one slot raised its score in 256/256 cases and won none. Changing only the second slot changed 53/128 winners. | [Study 15: independent changes to the two names](slots/README.md) |
| Does the date signal distinguish even from odd? | For “even or odd?” within each rule, every even date had a higher even-minus-odd margin than every odd date. Greedy selection still answered 34 of 120 incorrectly. The natural tour reply chose the first listed language 120/120 times. | [Study 16: an entire month across four rules](june/README.md) |

The one supplied history that appeared to follow 14 and 15 June in study 15 picked the correct language on **11 of the other 28 dates** under the same rule. The [full tables](june/TABLES.md) separate the two dates that selected it.

Across these six studies, deduplication by exact prompt and by exact tokenized replay input gives 681 distinct natural requests and 981 distinct matched positions. An independent scalar program reproduced all 64,290,816 scores at those positions. Using the original activation and stored weights in a binary64 dot changed five winners. [Exact arithmetic on those options](june/README.md#five-close-decisions) traced every reversal to encoding the final activation. Each occurred on a correct direct parity answer. No language or destination winner changed in that comparison.

## What remains unresolved

These are specific causal and numerical tests of a frozen checkpoint on two templates. Changing a vector establishes sensitivity. Assigning a semantic interpretation to that difference requires separate evidence. In particular, neither a score difference nor a stable answer proves a fact is true. The [earlier relational observer](DISTINCTION_RESULTS.md) could detect conflicting decisions without identifying the correct member.

The branch interventions, invented histories and evaluator comparisons are offline diagnostics. They supply no production policy. None of these studies retrained the model, changed retrieval, imposed an output-token ceiling or changed what a user would see or save. The fixtures and semantic judgments share an author. The [verification instructions](june/REPRODUCE.md) cover numerical and textual consistency, including independent readers. The [live timings](MANIFOLD_RESULTS.md#measurement-and-review) and [handset results](NATURAL_RESULTS.md) are separate measurements.
