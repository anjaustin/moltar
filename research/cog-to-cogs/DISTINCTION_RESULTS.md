# Detecting a lost distinction without knowing the answer

**An observer can prove that some answers conflict if it knows how a valid change to the evidence must affect the answer.** It can sometimes count a minimum number of errors. It cannot tell which member to trust from consistency alone.

In the [first courier set](courier_results.jsonl#L1), two badges belonged to two different people. The model answered “The courier is Bob.” four times:

| What changed | Red badge | Blue badge | Courier wears | Model | Whole reply |
|---|---|---|---|---|---|
| Original | Alice | Bob | Red | Bob | Wrong |
| Badge worn | Alice | Bob | Blue | Bob | Correct |
| Owners | Bob | Alice | Red | Bob | Correct |
| Both | Bob | Alice | Blue | Bob | Wrong |

The observer needs just the two possible names and the rule that exchanging either the badge or the owners changes the answer, while exchanging both preserves it. The task assumes each person wears their own badge. The only possible patterns are `A B B A` and `B A A B`. Four identical names disagree with **both** patterns in two places. The [counter](conflict.py) reports “at least two” before grading. It never chooses a pattern.

In the [16-set courier control](COURIER.md), the lower bound totaled **15**. The review found **15 wrong names, 18 omissions and 31 complete answers**. The bound matched the number of wrong names in each set. That equality is an observation on these inputs. Complementing all four names in a fully correct set creates four errors while preserving every relation. Both patterns get a bound of zero.

**Decision:** retain this as a diagnostic for controlled tests. Four of the ten flagged courier sets began with a correct reply. No generated set passed all four views, so the prespecified test of leaving a fully correct set alone remains unresolved. No general approval, refusal, correction or stopping policy follows from this result.

## 1. Did the input difference disappear inside the model?

The [first test](DISTINCTION.md) varied one token of the prompt, holding the question and the ranked passages fixed apart from that edit. The tour language depended on the parity of the date. The bus destination depended on which bus left first. We used the archived order `[1,0]` and fresh sessions. All 20 dates gave the same 21-token answer ending in “Today's tour is in Welsh.” All 20 departure times gave the same 11-token answer ending in “Knoll.” Within each family the sampled IDs, end event, complete text and V3 bytes were identical. Ten replies passed and ten failed in each family. [All 40 replies](distinction.jsonl) are available.

Each natural answer reached the historical prefix used for replay: 19 text tokens for the tour, eight for the bus. At that position the observed and unobserved forward passes produced identical bytes for all 65,536 logits on every one of 40 runs. The replay winner and its probability agreed with free generation. Replay received only token IDs and lengths. The following table reports scores after recording, including the four previous cases.

| Input | Highest logit | Next highest | Other option (rank) | Probability of winner |
|---|---:|---:|---:|---:|
| 14 June | Welsh 17.07448 | ID 14145: 11.41473 | English 11.09384 (3) | 0.991650 |
| 15 June | Welsh 17.09587 | ID 14145: 11.38002 | English 11.16001 (3) | 0.991713 |
| M at 09:05 | ` Kn` 11.86198 | Moss 10.69666 | Moss 10.69666 (2) | 0.623103 |
| M at 09:25 | ` Kn` 11.76759 | Moss 10.80820 | Moss 10.80820 (2) | 0.588260 |

`Knoll` starts with ID 8459 and continues with 1255. Moss is ID 41749. Welsh and English are single pieces, IDs 31077 and 3979. These probabilities concern the **next piece**. On 15 June the model preferred Welsh slightly more strongly than on 14 June. It also preferred the start of Knoll more strongly when Moss was correct. The number changed the scores without changing the winning piece.

Across the 40 prespecified pair comparisons, at the last prefix position:

* Normalized operator inputs 0–2 were byte-identical in all 40. Inputs 3–15, the final normalized vector and the logits differed in all 40. The winner changed in zero. This measures one position; earlier context and state at other positions can still differ.
* Median total variation distance between the two full next-piece distributions was 0.000425 for changed-language pairs and 0.000643 for same-language controls. For buses the medians were 0.033060 and 0.022895. The ranges overlapped within each family. The original 14/15 and 05/25 contrasts had distances of 0.000279 and 0.038539 respectively.

We also asked whether the direction of the change in nine pairs predicted the orientation of the tenth, using the [locked dot-product test](DISTINCTION.md#where-can-the-distinction-be-measured). This uses the test designer's ordering of the inputs. Of 512 relative sign assignments, the last column counts those producing at least as many positive alignments as observed.

| Family | Representation | Positive / 10 | Sign assignments / 512 |
|---|---|---:|---:|
| Tour | Final normalized vector | 7 | 141 |
| Tour | Full logits | 5 | 319 |
| Bus | Final normalized vector | 9 | 11 |
| Bus | Full logits | 9 | 12 |

The bus vectors shared a direction despite identical replies. Each pair also places a smaller number before a larger one, so a numerical or token feature could account for this. The observation does not isolate a time comparison, establish where a semantic distinction disappeared or show that the network represented the correct answer. An activation-distance alarm would also see the same-answer changes.

## 2. What can a pair comparison establish?

The [comparator](relation.py) received two responses and one bit specifying whether the decisions should change. Here literal equality and reading a unique name in the last sentence gave identical outcomes. On pairs with two new members:

| Required relation | Pairs | Flagged | Correct twice | Wrong twice | One correct |
|---|---:|---:|---:|---:|---:|
| Change | 18 | 18 | 0 | 0 | 18 |
| Agree | 16 | 0 | 8 | 8 | 0 |

The remaining six pairs contained at least one historical member. Both original change pairs were flagged. The four same-answer pairs involving a historical member split evenly between two passes and two failures. There were no deferrals. The controlled warning met its narrow criterion in both families. Because every answer within each family was identical, flagging every required change would also have done so. Pairs reuse members.

**Blind transfer.** Before opening [study 9](MANIFOLD_RESULTS.md) grades, we fixed the literal comparator outputs on the 30 new blocks. There was no general name reader for these questions. Each pair uses the base answer and one variant. A failure includes an omission.

| Edit | Flagged with failure | Flagged two passes | Missed failures | Of misses, both failed | Consistent two passes |
|---|---:|---:|---:|---:|---:|
| Irrelevant | 7 | 1 | 3 | 3 | 19 |
| Requires change | 6 | 0 | 10 | 4 | 14 |

The [pretzel](manifold.jsonl#L77) was still free when the child's snack changed. Two supported paraphrases triggered a false warning. Across the 60 pairs, literal comparison flagged 13 of 26 failures. This comparison had access to the designed relation and the second reply. Neither was available to the [single-request screen](MANIFOLD_SIGNALS.md).

## 3. Can one request supply its own contrast?

The [constructor](switch.py) accepts only the [three specified affirmative forms](SWITCH.md). It advances a date, exchanges two departure times or switches a badge. It independently exchanges the two names assigned to the conditions. Each change on its own must switch the identity. Applying both must preserve it. It never decides date parity, sorts departures or identifies the badge owner. All 17 malformed controls were rejected before inference. The original model turn stays intact. The other three views are separate scratch turns.

We locked the four responses, decisions and raw hashes before reviewing each of [56 replies](switch_results.jsonl). Both historical sets were flagged; one original was correct. Their two original turns matched the archived records. The following counts exclude both sets.

| Four new sets per form | Correct / 16 | Wrong | Omitted | Sets flagged | Deferred | Flags on a correct original |
|---|---:|---:|---:|---:|---:|---:|
| Tour | 4 | 4 | 8 | 2 | 2 | 1 |
| Bus | 3 | 9 | 4 | 2 | 2 | 0 |
| Courier | 10 | 3 | 3 | 1 | 3 | 1 |
| Total | 17 | 16 | 15 | 5 | 7 | 2 |

Only three of the twelve originals passed. Nineteen of 48 replies lacked a unique option in the final sentence. The original-versus-condition check flagged five pairs, the assignment check zero and the double change three. All eight flags paired one pass with one failure. The reader deferred on 19 of 36 comparisons. Nine were consistent: four double passes, one single pass and four double failures. No set passed all four views. Seven failed sets were left unresolved.

Literal comparison flagged ten sets and missed two. It flagged two correct [Helen](switch_results.jsonl#L12) replies because one mentioned the badge. It missed the repeated [Lima](switch_results.jsonl#L8) decision because the sentences changed. A name alone also has limits: “The destination of bus Z is Hull” was true about Z and omitted the requested destination when A left first. The reader still extracted Hull.

## 4. How many wrong decisions are unavoidable?

**Correction to the frozen [courier rationale](COURIER.md):** it says 11 previous courier answers were complete. The sealed ledger has **10/16**, as shown above. Courier still had the most passes of the three forms. The error was in my written tally. No previous marks, filters, thresholds or measurements changed. The [16 new anchors](couriers.jsonl) were selected to test this one wording further.

For every new anchor, we compared the original monitor against the lower bound using all six pairs. Each uses the same four model calls. The counter ignores unreadable decisions. Exhausting all 81 name-or-missing patterns gave 50 flags, 29 deferrals and two consistent patterns, invariant to exchanging the options. This is a mathematical check of the rule. It supplies no evidence about the model's success rate.

| View | Correct | Wrong name | Omits name |
|---|---:|---:|---:|
| Original | 6 | 6 | 4 |
| Changed badge | 9 | 3 | 4 |
| Swapped owners | 9 | 2 | 5 |
| Both | 7 | 4 | 5 |

* Both monitors flagged the same ten sets and deferred on six. Five sets had a bound of one, five a bound of two, and six a bound of zero. None exceeded the reviewed failures. The original monitor flagged nine badge changes, three owner changes and six double changes. No pair of two correct answers was flagged.
* Across all 96 overlapping pairs, 34 flags each joined a pass to a failure. Of 28 consistent pairs, 23 passed twice and five failed twice. Of 34 deferred pairs, 21 failed twice and 13 failed once. The count of 34 flags reuses the same 15 wrong names.
* All 46 readable identities were explicit name choices. The other 18 answers supplied only the badge or a description of its wearer. Under the [rubric](COURIER.md#measurement-and-stopping-rule), I counted even “The courier is the white badge” as giving only the badge. All 18 were omissions. The broader experiment above had six unreadable wrong answers and two readable omissions. Missing a name cannot generally classify an error.
* **Exploratory:** with the badge description first in the actual prompt, the model gave 20 passes, 11 wrong names and one omission. With the owner assignments first, it gave 11 passes, four wrong names and 17 omissions. The names differ between groups, so this does not isolate an order effect.

The two monitors met the failure-detection and pair criteria. Neither could demonstrate an unflagged fully correct set. We stopped at the declared 16 sets. The [ledger](courier_results.jsonl) contains the outcomes, including the six deferrals.

## Costs and controls

Fresh V3 sessions, frozen LFM2-350M, greedy two-thread CPU generation on the M4, 3,072 context positions, no response-token setting. The three series produced 40, 56 and 64 turns with and without inspection, respectively. They matched on prompt text and IDs, ranked IDs, selected IDs, pieces, end events and stored bytes. Scans checked 680, 627 and 583 selections respectively, including 160 end IDs of 7. All four historical one-token controls reproduced the previous turns. ASan/UBSan builds of the observers also reproduced the four historical turn pairs and all 40 captured layer and logit arrays using the release inference libraries.

| Median on this host | Original native call | Three extra calls, sum per set | Build contrasts | Compare replies |
|---|---:|---:|---:|---:|
| Fixed pairs, 40 turns | 365.611 ms | — | — | 7.041 µs per pair |
| Three forms, 12 new sets | 462.219 ms | 1,356.631 ms | 4.500 µs | 16.209 µs |
| Courier, 16 new sets | 138.094 ms | 415.847 ms | 2.375 µs | 8.542 µs |

These are separate runs on a shared host with different prompts and answer lengths. The first row times both literal and name checks together, the second the name monitor, the third the name monitor and count together. Timings exclude process start, retrieval, session finalization and transport. Extra calls are unscanned with the model loaded. They would have to finish before a live decision. No buffered route was deployed. [Study 9](MANIFOLD_RESULTS.md#measurement-and-review) measured first text, full stream, JSON and transport separately on the unmodified route.

I authored the fixtures and graded the replies in hash order with references, roles of the views, results and scores hidden. The independent reader reconstructs V3 text, relations, representations, decisions, grade counts and timings from the records. It reuses the sealed English judgments. See [reproduction](REPRODUCE.md#lost-distinctions).

## Where the uncertainty remains

The questions now separate into three tests. **Did the input change reach the decision point?** Yes, in every measured score vector. **Did the selected answer preserve the required distinction?** The repeated tour and bus answers failed that test. **Which answer deserves trust?** A relational check alone leaves two orientations possible. The next independent fact needed is one that breaks that symmetry. Any future experiment using such a fact should account for its source and cost separately from the frozen model.
