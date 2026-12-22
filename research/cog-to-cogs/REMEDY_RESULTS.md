# Complete-answer repair: where the 100 correct answers came from

**The frozen model passed 27/100. The system with a count solver passed 100/100. The solver alone also passed 100/100.** All three used the same retrieved evidence. The gain came from external calculation and qualification. Generation added no correct answers on this test.

The [protocol](REMEDY.md) fixed the candidate checks, whole-answer scoring and delivery requirements. The [100-case ledger](remedy.jsonl) preserves each complete draft, all candidate boundaries, derived facts, judgments and final text. These are 50 pairs drawn from a controlled English grammar, with ten subjects and five types of change. Each pair changes one source and keeps the question fixed. The 100 combinations used 26 distinct question texts: 68 cases requested two quantities, 16 just the total and 16 just a subgroup.

The system met all three requirements on this set. **Keep it experimental.** In the live test, checking the complete reply delayed first streamed text by a median 104.843 ms. Outside the grammar, the server can store an incomplete answer. Both limits matter for deployment.

## Why hold the draft?

In [case 71](remedy.jsonl#L72) the Clinic has 11 padded chairs, 25 green chairs and five in both groups. The previous checker would have approved:

> The Clinic has 11 padded chairs and 25 green chairs. Together, they total 36 chairs.

The model continued:

> With 5 chairs being counted twice (as both padded and green), the total is 36 - 5 = 31 chairs.

The initial assertion fails the strict rubric. The later adjustment is right. The new system allowed the draft to finish and returned:

> The Clinic has 31 chairs in total. The Clinic has 11 padded chairs.

There were two such corrections at the end of a draft, here and in [case 1](remedy.jsonl#L2). The old stopping policy would have lost the corrected count in one. The final check retained the right quantities in both. It replaced the explanation with a short answer. The score measures factual support and completeness; it gives no extra credit for an explanation.

If both explicit corrections count as successes, full generation rises from 27 to 29, old stopping from 27 to 28 and new stopping from 30 to 32. Final repair stays at 100. We kept the strict scores below.

## Frozen comparison

Each row includes both sides of the change. “Old stop” and “New stop” replay a first-approval policy with the full answer as fallback. “Any ending” is a hindsight upper bound on selecting a passing prefix from the recorded boundaries. Only the last two columns can supply facts absent from the draft.

| Contrast | Full draft | Old stop | New stop | Any ending | Final check + repair | Solver alone |
|---|---:|---:|---:|---:|---:|---:|
| Disjoint / overlap | 3 | 3 | 4 | 4 | 20 | 20 |
| Current / superseded | 7 | 7 | 8 | 8 | 20 | 20 |
| Known / missing | 5 | 5 | 6 | 6 | 20 | 20 |
| Agreeing / conflicting | 5 | 5 | 5 | 7 | 20 | 20 |
| Label / negated label | 7 | 7 | 7 | 8 | 20 | 20 |
| **Total / 100** | **27** | **27** | **30** | **33** | **100** | **100** |

The model changed its reply on 48/50 pairs. It passed 26/50 original cases and 1/50 changed cases, with **zero pairs correct on both sides**. Its one success on changed evidence was [the negated Hotel count](remedy.jsonl#L60). The system changed its reply and passed both sides on all 50 pairs. The solver recovered all 168 requested facts: 148 numbers, ten unknown totals and ten conflicting totals. Retrieval order changed on two pairs. All original and changed cases had both passages in the prompt. No draft hit the cap.

The [new rule](grounding.py) retained 20 drafts verbatim, corrected 73 failures, rewrote seven already correct replies and deferred on zero of these inputs. For example, [a correct answer using “with 9 framed”](remedy.jsonl#L69) fell outside its answer grammar. No strict pass became a failure. Of the 20 kept drafts, seven matched the solver's text exactly. The other 13 contributed different wording. In 67 drafts, no recorded stopping point gave a passing reply.

The full model passed 17/68 joint cases, 4/16 total-only cases and 6/16 subgroup-only cases. Some failures contained the correct number. In [case 16](remedy.jsonl#L17), for example, the model got 35 boats but reversed the wooden and small counts. In [case 39](remedy.jsonl#L40) it correctly computed 29 tall trees but attributed the 38 trees to the inventory, which listed 38 pots. We scored that attribution as unsupported.

### What the checker recognized

The checker reads both passages, including sentences without the unit. For a union it requires coverage of all items, an explicit overlap count or disjointness, and valid bounds. It applies a scoped replacement before considering obsolete values, compares complete reports separately, and can keep an agreed subgroup even when totals conflict. It handles an explicitly negated subgroup by subtraction from a stated total. Unknown and conflicting quantities require different answers. Every clause of a candidate must match a supported statement. A different subject, unbound number or unsupported extra invalidates the entire candidate.

| Test | [Old checker](facts.py) | [New checker](grounding.py) |
|---|---:|---:|
| Supported written answers accepted / 100 | 9 | 100 |
| Unsupported counterparts accepted / 100 | 5 | 0 |
| Generated endings approved / 211 | 5 | 27 |
| Incorrect approvals | 3 | 0 |
| Correct endings missed / 38 | 36 | 11 |
| Replies shortened by passive replay / 100 | 4 | 7 |
| Incorrect shortened replies | 3 | 0 |

For each of the 100 written answers, we tested the same words against both members of its pair. Reversing the passages changed zero decisions. These written tests and the free responses have separate denominators. Both the evidence and written answers follow templates. The old checker rejected many unfamiliar forms. “Incorrect” includes omission of a requested fact: in [case 65](remedy.jsonl#L66) “unknown modern paintings” did not explicitly answer whether the total was known.

### Earlier failures and lost coverage

On the [17 original written pairs](RED_RESULTS.md#written-counterexamples) the new checker accepted all 17 supported members and rejected all 17 unsupported members. On the 284 red-team endings it approved 75 of the 79 passing endings, with zero deferrals and zero incorrect approvals. The old checker approved 62 correct and seven incorrect endings. These were development examples.

The stricter evidence requirements have a cost. On the 196 distinct [P0.5 endings](FACT_RESULTS.md), the new rule deferred on 145, including 40 passing candidates. It recognized only 12 of 62 passing candidates; the old rule recognized 49. Neither approved an incorrect candidate there. The new rule declines to infer a total from two bare group counts. It also lacks the earlier time and mixed-unit rules. A deferral can leave a wrong draft unchanged. This prevents treating the study result as a general deployment guarantee.

We also replayed the complete-answer policy on the older ledgers after the new review. We retained prior grades on unchanged text, reviewed the 14 distinct new P0.5 replacements against their passages, and checked red-team replacements against the original labels.

| Prior replies | Full draft | Old stop | Final check + repair | Gains / losses vs old stop |
|---|---:|---:|---:|---:|
| P0.5 greedy / 56 | 16 | 25 | 25 | 6 / 6 |
| P0.5 verb / 56 | 13 | 26 | 25 | 6 / 7 |
| Red team / 160 | 70 | 72 | 160 | 88 / 0 |

None lost a pass relative to the full draft. All 13 losses against old stopping occurred on “combines X with Y”. The prior protocol treated those counts as additive. The new rule requires explicit coverage and overlap information. In [Tray, case 0](facts.jsonl#L1), for example, it declined to verify the sum and kept a draft that later contradicted the correct first sentence. These historical scores measure development behavior, separately from the fresh 100.

## Sensitivity to wording

In a separate written stress test, increasing the unrelated inventory count by one preserved all 100 correct approvals. Rephrasing the evidence broke recognition on **100/100**. For instance, “the groups account for everything of this kind” became “the groups together cover all [units]”. The mathematical information survived, but the frozen parser deferred. It also deferred on all 100 hypothetical and 100 expired variants.

A [supplemental reader](wording.py) now normalizes these specific constructions while preserving negation, subject and unit. On replay it accepted the 100 supported reformulations and rejected all 100 wrong counterparts. It retained both sets of 100 deferrals and left the original 100 decisions and outputs unchanged. A separate small-set enumeration recovered all 506 feasible unions and 242 subset or complement counts and deferred on 121 impossible overlaps. These are **post hoc software tests**. They do not measure generalization to new language. The [JSON-lines example](REPRODUCE.md#try-the-supplemental-reader) returns no answer on deferral. The locked HTTP experiment used the original parser throughout.

## Delivery and session persistence

All 416 [scheduled requests](remedy_live.py) matched the offline trace for ranked passage IDs, prompt IDs, selected tokens, sampled stop and raw draft bytes. Both policies ran through JSON and streaming on fresh first turns. Every completed response matched the saved V3 answer. For each policy, the two routes gave identical result objects and byte-identical snapshots. The original generation produced 3,110 text deltas across the 100 scored streams. The [reviewed server](remedy.c) sent one complete text delta per stream, then `done`. No partial draft reached a reviewed client.

The four regression controls ran on both routes with and without review. They are excluded from the quality and latency scores:

| Control | Full draft | Reviewed, shown and stored |
|---|---|---|
| Studio | Claims 21 mirrors before correcting to 19 | 19 mirrors |
| Vault | Ends at 15 rare coins | 8 rare coins |
| Depot, revised counts | 13 cartons, 4 small | 19 cartons, 5 small |
| Depot, provisional counts | “The Depot has 9 blue cartons.” | Same draft, unverified |

The first two reproduced the [original unrestricted traces](RED_RESULTS.md#stopping-can-remove-a-correction), including top-five observations, prompts and V3 bytes. In the last control the question asks for **all** cartons. The worker deferred because the source warned of possible exclusions. As specified, the server returned and stored the incomplete draft. The decision is in the experimental log; the ordinary JSON result does not identify a deferral.

A separate ASan/UBSan server run passed 16 control requests. Eight worker failures tested on both routes (closed socket, invalid action, partial header, oversized, empty or truncated reply, invalid UTF-8 and embedded NUL) produced 16 HTTP 500 responses, zero deltas and zero stored turns. The linked model libraries used the Release build.

## What waiting for the draft cost

The Apple M4 loopback run used 100 matched comparisons per route. Times are milliseconds. “Full” and “Reviewed” are separate medians. “Paired change” is the median of the 100 within-case differences, computed before rounding. For example, the streamed completion median fell slightly, while 60 of the 100 paired times increased.

| Interval | Full | Reviewed | Paired change | Increased / 100 |
|---|---:|---:|---:|---:|
| First parsed stream text | 304.931 | 414.837 | +104.843 | 100 |
| Complete stream | 414.976 | 414.857 | +0.697 | 60 |
| Complete JSON | 413.508 | 416.370 | +0.800 | 55 |
| Stream outside native call | 0.115 | 0.242 | +0.131 | 100 |
| JSON outside native call | 0.240 | 0.234 | −0.010 | 37 |
| Stream writes inside native call | 0.388 | 0.026 | −0.360 | 0 |

The [client](../memory/bench_http.py) timed the POST through parsing on a reused connection. For JSON, first text and completion coincide. The transport measurement subtracts each request's own native interval from its completion time. It includes HTTP handling and client parsing; the separately timed stream writes occur inside the native interval. The POST excludes server and worker startup, tickets and the shutdown save.

The native call spent a median 0.821 ms on the worker round trip for streaming and 0.833 ms for JSON. The longer wait for first text comes mainly from buffering generation. Starting each Python worker separately took a median 38.614 ms for streaming and 38.664 ms for JSON. Adding each measured startup to its POST increased paired completion time by a median 39.305 ms and 38.283 ms, respectively. These sums still exclude server startup.

We separately timed the solver in one warm Python process with ranked passages in memory. After one warmup pass, ten alternating passes over the 100 inputs produced all 1,000 expected renderings. The median for parsing, deriving, rendering and checking the result was **20.604 µs**. This post hoc measurement excludes retrieval, generation, worker startup, transport and storage. It gives no end-to-end timing for a solver-only server. We did not measure a handset or energy use in this study.

## Reproduction and limits

The first seed was `dab6a1150d873adf4679ef880e308fff` and the freeze SHA-256 was `ec8c1c9c5e28dc00546505cc1bec5aa209f1a4cdf562371f4d3f3e1ff708c1e6`. No exact question and passage pair occurred among the earlier 351 inputs. The 211 model endings were reviewed in batches of 100, 70, 32, eight and one. A sixth sheet included the 93 distinct additional renderings. The same AI reviewed the candidates with later text, policy decisions, targets and scores hidden. Recurring wording and the separate final sheet could reveal the method. A second program checked the numerical references, locked text, selected IDs and saved bytes independently of the study code.

The generation and retrieval checkpoints and llama.cpp revision stayed fixed. All 104 four-run blocks passed observer checks. The two auxiliary verb runs per block are excluded from all scores. The opt-in build leaves the production agent and server unchanged. In separate acceptance tests the native CPU encoder passed the full-graph comparison, all 64 prior CPU rankings and scores matched exactly, and the production chat checks passed, including 16/16 cabin answers and 8/8 fresh memory answers.

The [reproduction instructions](REPRODUCE.md#complete-answer-repair) include offline verification commands for `build/cog-to-cogs/remedy-evidence.zip`. The ledger SHA-256 is `910b20c4967f5fc52f2fd952ae8240e260811e7a1ca7e5aded125030e596d998`.
