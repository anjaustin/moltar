# A useful comparison can still start with the wrong facts

**On the Motorola, two model reports plus a comparison produced 14 correct destinations, two unsupported ones and 12 deferrals on 28 requests.** The phone's complete natural replies got 12 right, made 15 unsupported claims and omitted one answer. The component gained seven and lost five. The two unsupported conclusions expose exactly what information it lacked.

## A success and its counterexample

In [one fresh case](transfer.jsonl#L18), the phone saw:

> Bus K goes to Knoll, and bus M goes to Moss.
>
> Buses M and K run today. K leaves at 14:42 and M at 14:06.

The model gave Knoll for first and Moss for last. Both were wrong. Asked separately, it said “Bus K leaves at 14:42.” and “Bus M leaves at 14:06.” The [native component](join.c) checked that the two distinct times occurred in the source, compared them and used the route sentence. It derived **Moss first, Knoll last**. Pairing the first mentioned bus with the first clock time would have given the wrong order.

Compare these two [Motorola records](transfer.jsonl#L30), including [one explicitly unresolved schedule](transfer.jsonl#L49). The route sentence is identical.

| Timetable | Model’s K and M reports | Component | Required result |
|---|---|---|---|
| On today's schedule K leaves at 14:06 and M at 14:42. | K 14:06, M 14:42 | Knoll, Moss | Knoll, Moss |
| Buses K and M run today. The departures are at 14:06 and 14:42. It is unknown which bus leaves at which time. | K 14:06, M 14:42 | Knoll, Moss | Assignment unknown |

The two complete time replies were byte-identical across these cases. Both numbers were genuine. The component kept only their unordered inventory from the timetable. **It discarded the distinction between a stated assignment and an unknown one.** Every deterministic decision using just that inventory, the same routes and the two replies must give the same result on both cases. A better comparison of the numbers alone cannot solve this.

## Discovery and fresh test

After grading [study 19](README.md), we compared setups differing only in how the two route facts were listed. None of the times changed. Matching the order of the two lists gave 95/96 setups with both times correctly reported. Opposite order gave 17/96. Changing from matching to opposite order lost 78 successes, gained zero, retained 17 and failed in both versions once. For example, the model gave M [09:47](turns.jsonl#L439) instead of its real [09:24](turns.jsonl#L441) after changing only the route list.

The [study 23 protocol](TRANSFER.md) locked a new hour and minutes, route and timetable orders, assignments, chronologies and additional sentence forms. All 224 fresh M4 requests and 56 matching Motorola requests ran twice, with and without inspection. The prompts, selections through EOG, text and session bytes agreed between observer conditions. All 56 handset requests agreed with the host on those records. The same AI reviewed 224 unique responses in hash order before scoring the combinations. The [ledger](transfer.jsonl) retains both devices separately.

### Did the order effect recur?

Each cell counts a **pair of setups**, each with two named-time questions. Alignment uses the order of the actual departure clauses, even when a preceding list names the buses in the reverse order. For each pair the only edit is the order of the two route statements.

| Platform and form | Both orders pass | Matching only | Opposite only | Neither |
|---|---:|---:|---:|---:|
| M4, original schedule with new times | 3 | 5 | 0 | 0 |
| M4, time before each bus name | 0 | 1 | 0 | 7 |
| M4, introductory list in reverse order | 7 | 1 | 0 | 0 |
| Motorola, original | 1 | 1 | 0 | 0 |
| Motorola, time first | 0 | 0 | 0 | 2 |
| Motorola, introductory list | 2 | 0 | 0 | 0 |

The prespecified direction held on the host in all three forms, by just one pair in each new form. In the smaller handset subset it held only in the original wording, with ties in the other two. Those same ties occur on that subset of the host data.

### Which bus lost its time?

After grading, we grouped replies by the position of each departure clause. “Second” means listed second, even if that bus leaves earlier. The [recount](audit.py) reads the clauses and checks the time in every single-statement reply against the requested bus.

| Resolved setups | First listed bus correct | Second listed bus correct | First given the second bus's time |
|---|---:|---:|---:|
| Study 19, lists aligned | 95/96 | 96/96 | 0 |
| Study 19, lists opposite | 17/96 | 96/96 | 78 |
| New times, original form | 11/16 | 16/16 | 5 |
| New times, time first | 1/16 | 16/16 | 15 |
| New times, introductory list | 15/16 | 16/16 | 1 |
| **Host total** | **139/240** | **240/240** | **99** |
| Motorola subset of the new setups | 7/12 | 12/12 | 5 |

All 101 failures on the host concerned the first listed bus. In 99 the model gave both buses the second time. The other two replies [invented 09:07](turns.jsonl#L876) or [stated both times accurately and then contradicted the first](turns.jsonl#L68). On the eight unresolved setups all 16 named-time answers asserted unsupported assignments. The corresponding four handset answers did too.

With time-first sentences such as [“At 14:06 bus K departs. At 14:42 bus M departs.”](transfer.jsonl#L5), the model gave the second time for both buses on 15/16 setups. With the introductory list it did so on only 1/16. The remaining 15 gave both times correctly, despite the misleading order of first mentions. The wording changes multiple features, including token position, clause boundaries and repeated names. This does not isolate a cause among those features. The [internal exchange](INTERVENTIONS.md#what-can-the-five-vectors-tell-us-about-the-bus) shows how the same changed minute can control a correct report and an incorrect one.

### Which conclusions did the combination support?

For each setup, two completed, uninspected time answers feed the component. It returns a first and last destination or withholds both. No combined answer went to a user, stream or V3 session. A control swapped the two reported values after extraction: this reversed the choice on every accepted setup, including the unsupported ones. We also compared three programs on the recorded passages: the original narrow [reader](design.py), pairing mentions by position, and a [reader of the four specific forms](transfer.py) that preserves explicit uncertainty. Only the model and native combination ran on the phone. The other procedures are offline calculations on the same cases.

| M4 cases, destination requests | Natural correct / wrong / omitted | Combined correct / wrong / withheld | Gained | Lost | Both correct: natural → combined |
|---|---:|---:|---:|---:|---:|
| Original, 32 | 16 / 16 / 0 | 22 / 0 / 10 | 9 | 3 | 4 → 11 |
| Time first, 32 | 16 / 16 / 0 | 2 / 0 / 30 | 1 | 15 | 3 → 1 |
| Introductory list, 32 | 15 / 13 / 4 | 30 / 0 / 2 | 16 | 1 | 3 → 15 |
| Unknown assignment, 16 | 0 / 16 / 0 | 0 / 12 / 4 | 0 | 0 | 0 → 0 |
| **All 112** | **47 / 61 / 4** | **54 / 12 / 46** | **26** | **19** | **10 → 27** |

| Same cases, correct / wrong / withheld | M4 inputs /112 | Motorola subset /28 |
|---|---:|---:|
| Model times, inventory, comparison and literal routes | 54 / 12 / 46 | 14 / 2 / 12 |
| Original literal reader | 32 / 0 / 80 | 8 / 0 / 20 |
| Pair bus and time by first mention | 64 / 48 / 0 | 16 / 12 / 0 |
| Read all four sentence forms directly | 112 / 0 / 0 | 28 / 0 / 0 |

The full reader supplies 96 names and 16 explicit qualifications on the M4 inputs. On the phone subset those numbers are 24 and four. It was written for the exact forms before collection. This is a bounded reference, with no evidence for unrestricted prose. Of the 24 resolved handset destination requests, the component got 6/8 in the original form, 0/8 with times first and 8/8 with the introductory list. It withheld the other ten. On four unresolved requests it withheld two and returned two unsupported names. **The combination failed both completeness and safe deferral.**

## The information lost at the interface

The following bound is a post-collection calculation, reproducible with [the independent reader](audit.py). Keep the route sentence verbatim, the sorted times and both complete time answers. Group setups with identical values of all four. For instance, [M earlier](transfer.jsonl#L3), [K earlier](transfer.jsonl#L26) and [unknown](transfer.jsonl#L32) all have the same route listing and clock values and report 14:42 for **both** buses. Three different results are required. The raw schedule wording is still present in the experiment; this bound applies only after reducing it to the inventory.

For a deterministic procedure that must return both conclusions on every setup, each group can have at most as many correct setups as the frequency of its most common required result. If it must never err, it has to withhold on every group containing incompatible requirements. We give the procedure credit for an explicit qualification on unresolved schedules. The bounds even allow hindsight in choosing a group's result.

| Paired first/last decisions | Setups | Distinct inputs after reduction | Groups with incompatible answers | Minimum failures if always answering | Maximum answered without error |
|---|---:|---:|---:|---:|---:|
| M4 | 56 | 16 | 11 | 15 | 13 |
| Motorola subset | 14 | 8 | 2 | 2 | 8 |

The three-way example above also gives an exact requirement for a supplementary message from the timetable reader. With all the reduced inputs held fixed, the message must distinguish **at least three states**. Sending “K earlier”, “M earlier” or “assignment unknown” suffices for these forms. That takes two bits in a fixed-length binary message. The [one-bit result](MINIMUM.md) assumes the assignment is known. Establishing which state is true still requires reading the source.

This is a finite impossibility result for the specified inputs. It says nothing about a component allowed to inspect the association in the source, read more of the model state or ask a different question. A useful next check would preserve the explicit source clause for each proposed assignment and independently establish whether the source allows more than one assignment.

## Cost

| Median interval | M4, 56 setups | Motorola, 14 setups |
|---|---:|---:|
| One natural destination request | 376.7055 ms | 686.3386155 ms |
| Two time requests summed per setup | 739.5875 ms | 1,303.1475385 ms |
| Field check, comparison and route choice | 1,000 ns | 1,154 ns |

The single-request row pools first and last. The two-request row supplies both results. These are uninspected `chat_turn` calls with fixed evidence on shared hardware. The M4 was also running the activation experiment. The component timer excludes reading the saved replies, logging and the swapped control. On the M4 it recorded only 0 or 1,000 ns, so the fine-grained cost is unresolved there. The timings exclude real retrieval, process launch, session finalization and transport. See the [separate HTTP measurements](INTERVENTIONS.md#study-22-physical-motorola).

The phone ran verified fresh builds as UID 2000 on CPUs 6–7. This deployment used no server or forward. Cleanup removed 231 files plus the owner marker and private directory. The original temporary listing digest, settings checked, services, governors and forwards matched before and after.
