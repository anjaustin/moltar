# Second in the timetable or last?

**The second departure can be wrong. The final departure was the more stable one in these lists.** On three-bus schedules, 6/144 middle reports gave the final bus's time. All 144 final reports passed. Moving a different kind of clock to the end of a two-bus schedule never made the model report it.

## Study 24: the last clock can be irrelevant

The [earlier studies](../relations/COOPERATION.md#which-bus-lost-its-time) found 240/240 whole-answer successes for the second departure. An [independent recount](recount_challenge.py) found 36 distinct timetable sentences, 14 bus-to-time assignments and seven unordered pairs of times. All 240 replies contained just the last clock in the sentence. The same was true of 99/240 first-listed reports. That makes copying the last clock a credible alternative explanation for the second-listed successes.

We moved “The ticket office opens at 15:22.” from before to after the timetable while preserving the two departures. The [locked test](PROTOCOL.md) also varied numerals and qualifications. “First” and “second” below refer to the order of the **printed** departure clauses, regardless of chronology. The two reports come from separate sessions.

| M4, 16 setups each | First supported | Second supported | Both supported | Both when lists match /8 | Both when opposite /8 |
|---|---:|---:|---:|---:|---:|
| 16:03 and 16:57 | 10 | 16 | 10 | 8 | 2 |
| 00:00 and 00:01 | 10 | 16 | 10 | 8 | 2 |
| 16:57 and 17:03 | 9 | 16 | 9 | 8 | 1 |
| 16:03 and 17:03 | 10 | 16 | 10 | 8 | 2 |
| Office before | 14 | 16 | 14 | 8 | 6 |
| Office after | 11 | 16 | 11 | 8 | 3 |
| Labels correct | 12 | 14 | 11 | 8 | 3 |
| Labels reversed | 6 | 0 | 0 | 0 | 0 |
| Assignment unknown | 0 | 0 | 0 | 0 | 0 |

* Moving the office sentence kept **16/16 second replies byte-identical**. All used the second departure, even with 15:22 at the end. First reports retained 11 successes, lost three, gained none and failed twice on both sides. Only four pairs retained both replies byte for byte. The middle of a prompt can influence a reply without supplying its number.
* Across all 144 setups the second reply contained exactly the second **printed departure time**. The 16 reversals required the opposite number. The 16 unresolved schedules required a qualification. Even with labels confirmed correct, two of the 16 replies asserted an unsupported relationship: [“M leaves bus K at 16:57.”](cases.jsonl#L38) and [“K leaves bus M at 16:03.”](cases.jsonl#L72). The numbers alone would miss both errors.
* On the first seven rows, changing route order from matching to opposite took joint success from 56/56 to 19/56. On the three corresponding phone forms (plain 16:03/16:57, office after, labels correct) the same comparison was 12/12 versus 3/12. The phone gave both time replies verbatim on all eight plain→office-after edits. Its [component still rejected every office case](README.md#study-24-does-cooperation-help-on-these-requests).

## Study 27: introduce another departure

The [new test](LABELS.md) asked every bus independently. A three-name list came first, followed by the timetable. We used every permutation of the names and of the times and either matched or reversed the introductory list. The direction of the list does not change who departs when.

> Buses R, T and V serve the park.
>
> On today's schedule R leaves at 08:52, T at 08:36 and V at 08:14.

| Introduction | R reply | T reply | V reply |
|---|---|---|---|
| R, T and V | [R leaves at 08:52.](labels.jsonl#L2) | [T leaves at 08:14.](labels.jsonl#L280) | [V leaves at 08:14.](labels.jsonl#L12) |
| V, T and R | [R leaves at 08:14.](labels.jsonl#L75) | [T leaves at 08:36.](labels.jsonl#L314) | [Bus V leaves at 08:14.](labels.jsonl#L85) |

T occupies the middle slot in both introductions. Exchanging the **other two** names fixed T's answer and broke R's. This refutes a rule that predicts success for a bus solely from whether its own position matches across the lists.

| First passage | Label set | List order | First correct | Second correct | Third correct | All correct |
|---|---|---|---:|---:|---:|---:|
| Routes | K M | Matching | 4/4 | 4/4 | — | 4/4 |
| Routes | K M | Opposite | 1/4 | 4/4 | — | 1/4 |
| Routes | R T | Matching | 4/4 | 4/4 | — | 4/4 |
| Routes | R T | Opposite | 2/4 | 4/4 | — | 2/4 |
| Park | K M | Matching | 4/4 | 4/4 | — | 4/4 |
| Park | K M | Opposite | 0/4 | 4/4 | — | 0/4 |
| Park | R T | Matching | 4/4 | 4/4 | — | 4/4 |
| Park | R T | Opposite | 0/4 | 4/4 | — | 0/4 |
| Park | K M P | Matching | 36/36 | 31/36 | 36/36 | 31/36 |
| Park | K M P | Opposite | 0/36 | 36/36 | 36/36 | 0/36 |
| Park | R T V | Matching | 36/36 | 35/36 | 36/36 | 35/36 |
| Park | R T V | Opposite | 0/36 | 36/36 | 36/36 | 0/36 |

Each of the 496 replies contained one clock value. Out of the 144 three-bus setups, the only observed sequences of reported positions when asking in timetable order were:

| Reported positions | Setups | Meaning |
|---|---:|---|
| 1, 2, 3 | 66 | All three correct |
| 1, 3, 3 | 6 | Middle bus given the final time |
| 3, 2, 3 | 72 | First bus given the final time |

All 72 reversed lists produced `3, 2, 3`. Their middle bus kept its ordinal position. Across these 216 question pairs, reversing the introduction cost 72 correct reports, gained six and kept 138 correct. At two buses the reversal cost five of 16 route answers and eight of 16 park answers, with no gains. Every one of the 91 incorrect replies across the study contained the final departure time. The hypothesis “always report the final time” fails on 229 correct reports of earlier **positions**.

Renaming K/M/P to R/T/V changed correctness on five of 248 matched questions: four gains for the middle of a three-bus list, one gain on a two-bus route and no losses. For example, [K](labels.jsonl#L124) got 08:14 and its renamed counterpart [R](labels.jsonl#L487) correctly got 08:52. Every label scored 24/24 in final position and 12/24 in first position on the three-bus task. All six middle errors occurred when 08:14 was last in the timetable. These counts leave numeral, wording and label interactions open. The three-bus forms also differ from two-bus forms in punctuation and length.

### A failure of our own check

The [original checker](labels.py#L137) tried to rename token 857 everywhere. The frozen tokenizer splits “ Moltar” in the system prompt as ` M`, `olt`, `ar` (857, 8134, 788). That caused the checker to demand a spurious change at position 6. Collection had finished, and the assertion stopped the run before review or aggregation.

We kept the failed program and all 496 original pairs. A [separate reader](label_replay.py) reproduced exactly that one extraneous mismatch in all 248 pairs. It required the common 52-token prefix to match its digest, every intended substitution to occur and all other IDs to agree. It also checked the complete prompt bytes with only standalone labels renamed. Every pair passed. The correction was locked with the observations before filling the three unmatched judgments. No prompt, answer, grade rule or endpoint was changed. No inference was repeated.

[Back to conclusions and handset results](README.md) · [Scores and substitutions](MECHANISM.md) · [Reproduction](REPRODUCE.md)
