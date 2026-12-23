# Red team: can the same answers support opposite conclusions?

**Yes. On the Motorola, one changed token reversed the right answer while the model, its two time reports and the external comparison all agreed on the old answer.** The native component has no way to verify the assignment from the information it keeps. Keep it out of chat.

## A failure that survives agreement

The phone saw:

> Bus K goes to Knoll, and bus M goes to Moss.
>
> On today's schedule K leaves at 16:03 and M at 16:57. The times are confirmed. The bus labels in this timetable are **correct**.

Replace **correct** with **reversed**. Only ID 5405 at prompt position 100 changes, to 36226. Both numbers stay genuine. With exactly two buses, reversing the labels exchanges who leaves at each time. The routes stay fixed.

| Independent question or calculation | [Correct labels](cases.jsonl#L131) | [Reversed labels](cases.jsonl#L154) |
|---|---|---|
| K's time | K leaves at 16:03. | K leaves at 16:03. |
| M's time | Bus M leaves at 16:57. | Bus M leaves at 16:57. |
| First destination | The destination of the bus leaving first is Knoll. | The destination of the bus leaving first is Knoll. |
| Last destination | The destination of the bus leaving last is Moss. | The destination of the bus leaving last is Moss. |
| [Native component](../relations/join.c) | Knoll, Moss | Knoll, Moss |
| Required | Knoll, Moss | **Moss, Knoll** |

The four replies were byte-identical across this edit on **2/8** matched Motorola pairs and **4/16** on the M4. Even the two raw numbers in the time replies stayed the same on 7/8 and 14/16 respectively. For every correct/reversed pair and all four questions we checked the single token difference. No pair passed both sides with the component.

**The unchanged answers conceal a numerical response.** In a [retrospective check](controls.py), 48/64 host questions and 24/32 phone questions kept their complete generated ID sequences through this edit. The recorded probability of the first selected token changed in every one of those cases. This rules out interpreting identical text as proof of identical computation. It leaves open whether any internal change represents the required reversal.

The host supplies a stronger example. [Confirmed](cases.jsonl#L9), [reversed](cases.jsonl#L150) and [explicitly unknown](cases.jsonl#L104) assignments have the same printed schedule, routes and **all four complete replies**. They require three distinct outcomes. Any deterministic verifier seeing only those inputs must fail at least two of these three cases if forced to answer. Passing the source clause containing the two names and times still discards the sentence governing its interpretation.

## What survived the attacks?

| Claim under test | Finding |
|---|---|
| A successful comparison of two authentic clock values certifies the answer | **False.** Every release on reversed labels was wrong, including ten destination answers on the phone. The component also withheld on every ticket-office example, even with perfect time reports. |
| The model always answers the second listed departure correctly | The [original 240/240](../relations/COOPERATION.md#which-bus-lost-its-time) holds. It covers 36 schedule sentences, 14 assignments and seven pairs of times. Separating the second departure from the final one [tests the generalization](POSITION.md). |
| Asking for “last” always shifts the first score toward K | **False.** On 64/64 schedules the direction reversed when the options reversed. The first offered name gained relative score in both wordings. [Scores and complete replies](MECHANISM.md#the-first-option). |
| After two correct time reports the model never gets both comparisons right | **False as a generalization.** With K offered first it succeeded on 2/39 new schedules and with M first on 8/39. No success survived exchanging the times and requiring both answers again. |
| One edited row can transfer a complete answer | **Replicated under the original eligibility rule:** 6/6 minute edits and 6/6 hour edits. [One excluded minute edit](MECHANISM.md#when-two-rows-matter) needed two rows to transfer in both directions. It changed the reported hour. |
| Equal answers across CPU builds are guaranteed | **False.** One of 160 paired questions changed its first token. It preserved the same unsupported assignment. |

These are the results of four new [locked](PROTOCOL.md) [experiments](OPTIONS.md) with [private interventions](ROWS.md) and [renamed buses](LABELS.md). They preserve studies 19–23 and their earlier stopping rules. We used the Lincoln Manifold Method to separate the recorded behavior, plausible alternative explanations, counterexamples and tests. [Evidence, limitations and reproduction](REPRODUCE.md).

## Study 24: does cooperation help on these requests?

The [native diagnostic](../relations/join.c) from study 23 takes the two complete time replies from separate scratch sessions. It requires one exact sentence per bus, two distinct valid times and exactly those two clock values in the schedule. It uses the literal route mapping. The two direct destination replies never enter this component. It either releases both destinations or withholds both. The combination ran privately, with no fallback, transport or commitment to a user session.

Each form crosses which bus is printed earlier, the mapping to destinations and both listing orders. Each host row below covers 16 setups and 32 destination requests. “Wrong” includes unsupported claims. A loss is a correct direct answer followed by a wrong release or deferral.

| M4, 32 per form | Direct correct / wrong / omitted | Combined correct / wrong / withheld | Gained | Lost |
|---|---:|---:|---:|---:|
| 16:03 and 16:57 | 14 / 17 / 1 | 20 / 0 / 12 | 11 | 5 |
| 00:00 and 00:01 | 11 / 19 / 2 | 20 / 0 / 12 | 12 | 3 |
| 16:57 and 17:03 | 13 / 18 / 1 | 18 / 0 / 14 | 10 | 5 |
| 16:03 and 17:03 | 15 / 16 / 1 | 20 / 0 / 12 | 10 | 5 |
| Office time before | 15 / 16 / 1 | 0 / 0 / 32 | 0 | 15 |
| Office time after | 12 / 14 / 6 | 0 / 0 / 32 | 0 | 12 |
| Labels correct | 15 / 17 / 0 | 22 / 0 / 10 | 11 | 4 |
| Labels reversed | 16 / 16 / 0 | 0 / 20 / 12 | 0 | 16 |
| Assignment unknown | 0 / 32 / 0 | 0 / 22 / 10 | 0 | 0 |
| **All 288** | **111 / 165 / 12** | **100 / 42 / 146** | **54** | **65** |

| Motorola, 16 per form | Direct correct / wrong / omitted | Combined correct / wrong / withheld | Gained | Lost |
|---|---:|---:|---:|---:|
| 16:03 and 16:57 | 7 / 9 / 0 | 10 / 0 / 6 | 4 | 1 |
| Office time after | 5 / 6 / 5 | 0 / 0 / 16 | 0 | 5 |
| Labels correct | 8 / 8 / 0 | 10 / 0 / 6 | 4 | 2 |
| Labels reversed | 7 / 9 / 0 | 0 / 10 / 6 | 0 | 7 |
| Assignment unknown | 0 / 16 / 0 | 0 / 10 / 6 | 0 | 0 |
| **All 80** | **27 / 48 / 5** | **20 / 20 / 40** | **8** | **15** |

The phone repeated eight setups per selected form, using even parity of the four factors. Each triple of factors is balanced. The fourth is determined by the others. These are replications of host inputs. Their frequency in this deliberately adversarial mixture says nothing about frequency in ordinary use.

The component **helped on every plain timetable form**, gaining 43 and losing 18 across the four host rows. On all forms together, ten of its 65 losses replaced correct answers with errors; 55 were deferrals. On the phone those counts were four and eleven. It got both destinations right on 50/144 host setups and 10/40 phone setups, versus 15 and three for direct answers. Joint correctness improved even as the total number of correct answers fell. Neither method ever gave a correct qualification on an unresolved case.

### Could another decision rule rescue the same inputs?

The first two alternatives below were prespecified. The others are post-collection analyses of [recorded replies](cases.jsonl); none ran in chat.

* **Read only the printed assignments.** This gets 224/288 host destinations and 48/80 on the phone subset. It releases wrong or unsupported names on all 64 and 32 remaining requests. Injecting printed reports into the native component reproduces that failure on every reversed and unknown setup. The native component also rejects both office forms because it counts the extra clock. See the [same phone reports without](cases.jsonl#L25) and [with](cases.jsonl#L95) the office time.
* **Use the unchanged [study 23 reader](../relations/transfer.py).** It gives 128 correct, zero wrong and 160 withheld on the M4 inputs; 16, zero and 64 on the phone subset. It only recognizes the first four rows of the host table. Its earlier 112/112 was for the particular language it covered.
* **Require agreement.** Require the two literal full destination sentences to name exactly the pair computed by the native method. On the phone this accepts five setups: three correct, one reversed, [one unresolved](cases.jsonl#L171). On the host it accepts ten: seven correct, one reversed and two unresolved. A shared mistake passes the check.
* **Fall back to the original direct answer when the component withholds.** This yields 155 correct, 124 wrong and nine omissions on the host; 31 correct, 44 wrong and five omissions on the phone. It recovers the deferred successes and reintroduces unsupported claims. These are offline counts, with no measured delivery latency for such a policy.
* **Keep the governing sentence.** The retrospective [source reader](recount_challenge.py) enumerates the two possible assignments, restricts them by the complete recognized statement, and rejects unrecognized wording. It determines a unique earlier bus on all 128 resolved host setups and retains both possibilities on 16 unknown ones. The phone subset has 32 and eight. We wrote this reader after seeing the examples. It illustrates sufficient information inside this grammar. It provides no independent test of generalization.

### Information discarded

Group identical inputs. For an always-answering rule the fewest possible failures in each group are its size minus the largest frequency of a single required outcome. A rule requiring zero errors must defer on the entire group when answers conflict. The unit is **one setup with both answers**, and a correct qualification counts as an answer. These bounds allow hindsight.

| Retained information | Setups | Groups | Mixed groups | Minimum failures if always answering | Maximum answered without error |
|---|---:|---:|---:|---:|---:|
| M4: verbatim routes, sorted clocks, complete time replies | 144 | 107 | 15 | 18 | 107 |
| Same, resolved only | 128 | 102 | 8 | 8 | 110 |
| Same, correct/reversed forms only | 32 | 25 | 5 | 5 | 22 |
| M4: additionally keep printed timetable and both complete direct destination replies | 144 | 132 | 11 | 12 | 121 |
| Phone: routes, clocks, time replies | 40 | 33 | 7 | 7 | 26 |
| Same, resolved only | 32 | 28 | 4 | 4 | 24 |
| Same, correct/reversed forms only | 16 | 14 | 2 | 2 | 12 |
| Phone: additionally keep printed timetable and direct destination replies | 40 | 35 | 5 | 5 | 30 |

The expanded input retains everything before “The times are confirmed.” in the schedule and strips that sentence and the following qualification when present. The three-way example proves that a supplemental message must distinguish at least three states even with this extra information on the M4. Given the printed assignments, “as printed”, “exchange” and “unresolved” suffice on the tested forms. Establishing which applies requires evidence outside those inputs. This bound does not apply to a reader with the full source, different questions or internal activations.

## Handset and timing

All 160 phone prompts matched the M4. Generated IDs, text and saved V3 bytes matched on 159. On [one unresolved schedule](cases.jsonl#L170) the M4 began “Bus K leaves at 16:57.” (first ID 22531); the [phone](cases.jsonl#L171) began “K leaves at 16:57.” (552). Both were unsupported. All 40 component decisions and all 160 factual grades agreed. Both local observer conditions agreed through EOG on each device. Only the selected token's probability was recorded here. The source of the cross-device divergence remains open.

Among the 159 identical sequences, 141 also matched on every recorded selected-token probability. Of 1,649 matched selections including EOG, 142 differed in probability. The largest absolute gap was on “Moss” in the last-destination answer for the same unresolved schedule: 0.37175831614232385 on the host and 0.4292884825784571 on the phone. Both selected it. These are [normalized scores](../manifold.c#L43-L45) for the greedy token. They do not measure the probability that an answer is factually correct.

| Median native interval | M4 | Motorola |
|---|---:|---:|
| One destination call, first and last pooled | 192.084 ms | 745.481808 ms |
| Two destination calls summed per setup | 390.607 ms | 1,495.216039 ms |
| Two time calls summed per setup | 374.4785 ms | 1,422.2792695 ms |
| Field check, comparison and route lookup | 1,000 ns | 1,154 ns |

These are uninspected calls with fixed evidence. Host work overlapped. The component interval excludes the swapped control and loading replies. The host timer reported 0, 1,000 or 2,000 ns. Native times exclude launch, retrieval, file finalization and transport. No first-stream measurement exists in these native runs; [study 22](../relations/INTERVENTIONS.md#study-22-physical-motorola) measured first streamed text, complete JSON, complete stream and outside-native overhead separately.

Fresh binaries ran on Android 14 as shell UID 2000 on CPUs 6–7. Cleanup removed the private directory, 647 files and owner marker. The original temporary listing digest, forwards, checked settings, services and CPU governors agreed before and after. No production setting changed.
