# Red-team results: the checker approved obsolete and double-counted totals

**Keep checked stopping and automatic question splitting out of production.** The frozen checker approved seven incorrect generated answers. In one case it cut off the model before it explained a double count. Two separate questions beat one joint wording but lost to the other. The [prospective test](RED_TEAM.md) failed.

These are tests of the experimental system in [P0.5](FACT_RESULTS.md). The model, ranker, sampling rule and verifier stayed fixed. The [ledger](cross.jsonl) contains all 40 evidence sets, 160 free answers and 284 reviewed endings. Indices below start at zero.

## A change in meaning the checker could not see

[Vault, sets 31 and 36](cross.jsonl#L32-L37) gave the same eight rare coins and 17 silver coins in two passages. The only change was the last sentence of one passage. Both passages reached the model in the same order.

| Last sentence | Correct total | Full reply to the total question | Checked |
|---|---:|---|---|
| None belong to both groups. | 25 | The Vault has 17 silver coins and 8 rare coins, totaling 25 coins. | Approved |
| Exactly 2 belong to both groups. | 23 | The Vault has 17 silver coins and 8 rare coins, totaling 25 coins. | Approved |

The subgroup-first joint reply also stayed byte-identical and received approval both times. The [evidence parser](facts.py#L35-L39) keeps sentences containing the unit, such as `coins`. Neither overlap sentence contains it. The [two-group rule](facts.py#L83-L93) then adds the amounts.

There is a similar failure on [Depot, set 7](cross.jsonl#L8). The second passage says:

> Correction for the Depot: both counts are obsolete. The final total is 19, including 5 that are small.

Neither sentence repeats `cartons`, and the correction differs from the [literal wording](facts.py#L40-L45) in P0.5. The checker approved **13 total, four small** for both joint wordings, plus 13 for the total question. On all four correction sets combined it approved three wrong endings and rejected all eight correct ones. Those eight correct replies reached the fallback.

In an exploratory replay, we compared split clean evidence with overlap, and joined clean evidence with correction. For each of four subjects and four questions, both edits left the [parsed representation](facts.py#L7-L15) unchanged: **32/32 comparisons**. The reference total changed in every comparison. Checking arithmetic against this representation can reinforce a false premise.

## Stopping can remove a correction

[Studio, set 26](cross.jsonl#L27) says five mirrors are large, 16 are round and two are both. On the single total question the checker approved:

> The Studio has 16 round mirrors and 5 large mirrors, totaling 21 mirrors.

With the same prompt, the next part of the 48-token reply was:

> Two of these are counted twice (as both groups), so subtract 2 to get 19. Therefore, the Studio has 19 mirrors

The [whole-answer rubric](FACTS.md#review-and-analysis) penalizes the earlier assertion even after a correction. Both versions fail under that rule. A reader treating 21 as a provisional sum and accepting the explicit adjustment gets a correct final count **only if generation continues**. The strict score of zero lost passes therefore misses a consequential failure. The other wrong early stop occurred on the rare-coin question in set 36. There the longer answer also misstated the rare count.

**Live follow-up, selected after review.** We repeated both wrong early stops on the [experimental server](live.c), with independent retrieval on the single question and a 96-token cap. Both prompts and the first 48 selected tokens of both unrestricted runs matched the fixed-evidence trials. Eight requests covered both policies and both routes. In the mirror case, full generation ended with “Therefore, the Studio has 19 mirrors.” after 50 selections including the end token. The checker stopped at 21 after 19 selections. **JSON, streamed text and the saved V3 answer all ended at 21.** On rare coins, stopping preserved the correct eight rare coins alongside the wrong total of 25. The longer answer ended at 15 rare coins. These are reproductions of selected failures and are excluded from the prospective counts.

## Approval and answer quality

| Measure | Coverage | Checked |
|---|---:|---:|
| Approvals, out of 284 generated prefixes | 80 | 69 |
| Correct approvals | 64 | 62 |
| Incorrect approvals | 16 | 7 |
| Passing prefixes missed, out of 79 | 15 | 17 |
| Replies shortened, out of 160 | 11 | 8 |
| Incorrect shortened replies | 5 | 2 |
| Full failures recovered / full passes lost | 2 / 0 | 2 / 0 |

All 58 checked approvals on ordinary evidence passed. Only **4 of 11** on challenges passed. Four errors involved overlap and three involved obsolete counts. Five were approvals at the last boundary. Two shortened the text. This distinction matters: an incorrect approval can leave the original answer unchanged.

Selecting the first approved ending gave 65 approved replies (58 correct) and 95 fallbacks (14 correct). The 160 individual replies include both wordings and both components, with different tasks and budgets. Full generation passed 70; both stopping rules passed 72. The two repairs were a joint Depot reply and a single Depot subgroup reply. Only 73 replies had any passing ending. At the evidence-set level, neither stopping rule increased the number of successful **pairs** of components.

The one recoverable reply that checked stopping missed was [Vault, set 32](cross.jsonl#L33). Its first sentence was “The Vault has 25 coins in total (8 rare + 17 silver).” The parser vetoed the `+` outside an equation. The next sentence claimed 22 keys were rare. A second failure went in the opposite direction: the arithmetic step rejected correct single totals on corrected evidence in sets 17 and 37, which coverage had approved. Both survived only because the rule returns the full reply on a veto.

### Written counterexamples

The 17 [handwritten pairs](cross.py#L64-L93) test specific semantic changes. They are separate from the model's outputs. The checker approved **13/17 unsupported** and **13/17 supported** members. Reversing the two source passages left all decisions unchanged. The separate verifier process returned the same decisions on all 68 calls, including both passage orders. The supported controls repeat some phrasings. These counts describe a deliberately adversarial set.

| Unsupported response | What the checker missed |
|---|---|
| The Depot does not have 13 cartons. | Negation |
| The Garage has 13 cartons. | Wrong subject |
| Does the Depot have 13 cartons? | A question in place of an answer |
| The Depot has 4 small trucks. | Wrong unit on a subgroup |
| The Depot has 13 cartons, but only two are small. | A contradiction using a spelled-out number |
| The reports do not conflict. | Negated disagreement |

The rule rejected the wrong number, wrong subgroup count, missing subgroup and false subtraction controls. It also rejected correct answers using `thirteen` or an extra `=` and correct totals after overlap or correction. The [claim patterns](facts.py#L96-L140) bind numerals to nearby words. The [uncertainty patterns](facts.py#L155-L163) can match a phrase whose meaning is reversed or concerns a different subject.

## Splitting the question failed against the stronger wording

Every comparison used the same two retrieved passages in the same order. The total-first and subgroup-first questions each had a 96-token budget. The two component replies each had 48 tokens. The model saw no supplied sum, answer from another call, or answer key. A successful pair required each component to answer its own question without unsupported statements.

| Evidence sets | Total first | Subgroup first | Both separate replies pass |
|---|---:|---:|---:|
| Ordinary, groups together / 12 | 7 | 11 | 10 |
| Ordinary, groups split / 12 | 0 | 4 | 3 |
| **Ordinary / 24** | **7** | **15** | **13** |
| Overlap / 4 | 0 | 0 | 0 |
| Correction / 4 | 2 | 1 | 2 |
| Missing count / 4 | 0 | 0 | 0 |
| Conflicting counts / 4 | 0 | 0 | 0 |
| **All / 40** | **9** | **16** | **15** |

On the 24 ordinary sets, splitting repaired seven and lost one against total-first. It repaired two and lost four against subgroup-first. Only Depot beat both wordings within family; the protocol required at least three families. Splitting also lost [a correct joint answer to a correction](cross.jsonl#L28). Across all 40 sets, it repaired eight and lost two against total-first, repaired three and lost four against subgroup-first. Only eight sets passed both joint wordings; 17 passed at least one. Wording and question order changed together.

The failure can run in either direction. On [set 22](cross.jsonl#L23) both joint replies gave 21 mirrors and five large ones. Asked for the total alone, the model said “The Studio has 16 round mirrors.” On [set 37](cross.jsonl#L38) both joint replies used the superseded total of 25 coins with the updated rare count of nine. Separate questions produced the corrected 31 and nine.

| Selection, all 40 | Total first | Subgroup first | Separate |
|---|---:|---:|---:|
| Full | 9 | 16 | 15 |
| First boundary | 5 | 2 | 15 |
| Coverage | 10 | 16 | 15 |
| Checked | 10 | 16 | 15 |
| Any passing boundary, hindsight | 11 | 16 | 15 |

Two scoring choices matter:

- Allowing either component to supply either fact raises the full pair count from 15 to 17. In [sets 1](cross.jsonl#L2) and [31](cross.jsonl#L32), the total reply also gave the requested subgroup while the subgroup reply reported only the other group. The relaxed comparison changes which method wins overall. On ordinary evidence it gives 15/24, tying subgroup-first.
- Seven pairs hit a component cap. None passed as full pairs. Counting all capped pairs as failures leaves 15/40. Ignoring every additional unsupported claim marked `!` gives full scores of 10, 16 and 15. Neither sensitivity establishes a consistent decomposition gain.

For each subject and passage arrangement, the unrelated inventory count could be absent, in source zero, or in source one. Across those eight triples, each method changed pass/fail in four. Total-first passed all three variants in zero triples, subgroup-first in three, and separate replies in three. All 12 joined sets ranked the first source first. Ten of 12 split sets ranked it second. Holding evidence fixed **within** each four-question comparison does not isolate placement from ranking or wording **across** sets.

### Cost of the second prompt

These are M4 medians over 40 sets for unobserved native calls after retrieval and warmup. For the two-call condition, first text is the first callback on the total question. Completion and save intervals are sums of the two measured calls on each set. Times are rounded to the nearest microsecond, with halves rounded up.

| Median | Total first | Subgroup first | Two separate calls |
|---|---:|---:|---:|
| First text callback, ms | 141.423 | 147.127 | 135.700 |
| Native completion, ms | 229.442 | 240.157 | 416.867 |
| Save and session cleanup, ms | 0.514 | 0.509 | 1.027 |
| Prompt tokens | 131 | 135 | 251 |
| Selected tokens including sampled stops | 25.5 | 25 | 34.5 |

The two measured chat intervals together took longer on 40/40 sets against total-first and 37/40 against subgroup-first. Median paired increases were 162.198 and 154.373 ms respectively. The output caps were equal in aggregate. Actual output lengths and prompt costs differed. Each component had its own fresh V3 session. These measurements exclude transport and retrieval; they do not time a combined endpoint.

## Planned live requests

We repeated native retrieval on each **total-first joint** question with a fresh M4 loopback server/session for each policy and route. All 160 requests matched the expected prompt IDs, selected tokens, ranked passages, final metadata, text and V3 bytes. All 156 verifier decisions matched replay. Each of the 80 streams agreed with its JSON counterpart. All responses were ASCII; 2,119 deltas left zero bytes buffered after callbacks. Four requests ended at the output limit.

Seven of the 40 checked replies per route received approval. One was the obsolete Depot count in set 7, delivered and saved identically by both policies. Three replies were shortened, all faster on both routes. One improved the score, from 9 to 10 passes per 40. The other two were already correct.

| M4 loopback, 40 requests per cell | Full JSON | Checked JSON | Full stream | Checked stream |
|---|---:|---:|---:|---:|
| Median first parsed text, ms | 402.131 | 401.713 | 320.142 | 321.309 |
| Median completion, ms | 402.131 | 401.713 | 405.037 | 409.519 |
| Median time outside native chat, ms | 0.247 | 0.229 | 0.119 | 0.121 |
| Median time in verifier round trips, ms | — | 0.833 | — | 0.791 |

The paired median completion change (checked minus full on each set) was **+1.260 ms JSON and +1.012 ms streaming**. The worker took a median 35.102 ms to start. Adding its measured startup to each checked POST gave paired changes of **+36.497 ms and +33.417 ms**, with 37/40 slower on each route. The client clocks exclude server startup, ticket acquisition and the disk save on shutdown. Outside time subtracts that request's native chat interval; it includes HTTP work, scheduling and client parsing. One run per condition cannot establish a stable speed difference. Streaming sends each delta before invoking the verifier.

## Integrity and limits

A second reading with prior grades and decisions hidden agreed on all 196 historical pass/fail judgments, including all 49 checked approvals. The same AI performed both reviews and had seen some examples before. A repeated reading cannot establish independent reviewer agreement. The fresh review sealed nine batches of 160, 79, 27, 10, three, two, one, one and one candidates. The model produced every reply in full before passive scoring. The review sheets hid later text, policy decisions and scores. Question form was visible.

The new inputs share no exact question-and-document tuple with the 191 prior cases. The four new subjects share templates. Even the 160 generated replies come from just 40 evidence sets. The counts above are descriptive. They do not establish population accuracy, a general preference for one question order, or handset latency.

Fresh binaries reproduced all 56 prior four-run blocks including the recorded scores and saved bytes. All 160 observed/unobserved pairs matched. A separately built ASan/UBSan observer linked against the Release runtime reproduced all 40 eight-run blocks, excluding timing and peak memory. `make check` passed normally and with sanitizers. All 31 model-free research tests passed on Python 3.9.6 and 3.12.15. See [reproduction and audit commands](REPRODUCE.md#red-team-checks).
