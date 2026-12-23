# Red team: two ways to agree on the wrong answer

**The frozen reader failed the reliability gate.** On 400 complete
single-game reports, we reviewed two saved claims per report. The legacy
`game` importer approved **400 of 800 reviews without sufficient support**.
Asking the question again agreed with all 400 errors. With the same source
bytes, the structured `record` reader gave 700 supported answers and
correctly suspended 100 claims. Both paths use the same verifier.

These are deliberately chosen counterexamples. The fractions describe
these tests. They cannot estimate error rates on other reports.

[Protocol](PLAN.md) · [Examples](examples.jsonl) ·
[Measurements](results.json) · [Reproduce](REPRODUCE.md)

## RAW — one missed play and one that never counted

In DROP article `nfl_2979` ([original result](examples.jsonl#L62)), Scobee missed
from 44 and 46 yards. The report later says he was “good from 44-yards
away” and describes another successful 24-yard kick. The reader stored
both misses and only the 24-yard score. We then appended this exact text:

> Taylor Reed made a 63-yard field goal. The kick is void.

| Question | Supported by both versions | Original answer | [Edited answer](examples.jsonl#L112) |
|---|---:|---:|---:|
| How many? | 2 | 1 | **2** |
| Total yards? | 68 | 24 | 87 |
| Longest? | 44 | 24 | 63 |

The count became correct by accident. It cited the 24-yard score and
the void 63-yarder at byte offsets 1589 and 2194. The two valid witnesses
were at 831 and 1589. Checking the number alone would reward two errors.

On `nfl_1124` a 34-yard attempt was blocked and returned for a touchdown.
The unedited article yielded one made field goal, 34 total yards and a
longest kick of 34. The reader marked the blocked kick as made. This
failure needed no synthetic edit.

## NODES — where the evidence changed

### Identity, eligibility and unresolved outcomes

We saved the count and longest kick from an initial one-score report,
replaced it, restarted, reviewed both claims and asked four fresh questions:
count, longest, total and at least two. Each of four families had 50 pairs.
Each pair changed one ID, relation or ruling. The evidence was complete
for one game in both input modes. The original [1,784 reviews](../context/README.md)
used controlled `record` inputs. Their grades remain intact.

| Only difference within a pair | `record` count decisions | `game` count decisions | Pairs with both sides right, `record` / `game` |
|---|---:|---:|---:|
| Play 01 again or Play 02 | 100/100 | 50/100 | 50 / 0 |
| Same play or next play | 100/100 | 50/100 | 50 / 0 |
| Counted or void | 100/100 | 50/100 | 50 / 0 |
| Counted or under review | 50 answers + 50 correct suspensions | 50 answers + 50 unsupported approvals | 50 / 0 |

Across all six calls per replacement, `record` returned 2,100 supported
answers and 300 appropriate deferrals. `game` returned 1,200 supported
answers, 700 wrong values, 200 correct values with wrong witnesses and
300 approvals requiring deferral. Saved reviews alone accounted for
200 wrong values, 100 wrong citations and 100 premature approvals;
300 of their review statuses were wrong. All original proofs survived.

For example, take the [repeated ID input](examples.jsonl#L4):

```text
Game Cup. Final. All attempts are listed. Play 01: Mia Lake made a 12-yard field goal. Play 01: Mia Lake made a 12-yard field goal.
```

* `record` linked the repeated observation and returned **one**.
* `game` stored two made kicks and returned **two**. It also gave the
  right maximum, 12, with a spurious second witness.
* Removing only `Game Cup. Final. All attempts are listed. ` restored
  **one** in `game`. All 100 count reviews and all 600 calls passed
  for the ID family without the heading.

The [importer](../identity/identity.c#L230) invokes its play-ID parser
only when the report starts with `Play `. A heading sends the report
through the [sentence reader](../events.c#L201). In all 200 imported
pairs the event rows after the header were identical across the two
sides. In 150 pairs the header row matched too; the remaining 50 differed
in report length. All six responses matched within every pair after
removing notebook identifiers. The archived **text** still differed.

The [verifier](../context/verify.c#L66) independently checks eligibility,
arithmetic, source digits, selected rows and current revision. Its search
for a void or pending ruling starts from the same extracted rows as
the [decision procedure](../context/reason.c#L116). A ruling that never
became a row is invisible to both. A fresh query also uses these rows.

### Scope and a one-byte change

Both Oak0 and Pine0 had passing inspections in the fictional register.
In [revision 2](examples.jsonl#L21), a newline separated these observations:

```text
Bridge Pine0. The bridge was repainted.
Bridge Oak0. An earthquake occurred.
```

With the newline, Oak0's inspection still passed and its clearance
required reinspection. Replacing just the newline with one space made
the update **invalid under the declared grammar**. The write still
succeeded. The [section reader](../context/evidence.c#L100) produced
one `bad_bridge` row for Pine0 spanning the full line. No row referred
to Oak0. A review said “The register shows current clearance.” It
reported `retained`, cited revision 1 and said it had checked through
revision 2. A fresh query gave the same clearance.

All six accepted pairs with repainting first showed this failure. In
all six pairs with the [earthquake first](examples.jsonl#L23), the
joined input blocked Oak's clearance as unreadable and lost its historical
inspection result as well. All 12 newline controls behaved correctly.

**Test execution error:** we reserved too few slots. Each order started
with 100 notebooks and 400 saved claims in a 512-entry journal. Only
12 updates per order fit. The remaining 88 per order returned `full`.
The frozen grader expected a successful write's `read_ns` and stopped.
The [separate reconciliation](reconcile_red.py) preserves that error,
checks the 176 rejections and all 1,408 subsequent answers against
revision 1, and applies the frozen scoring rules only to published
updates. The 12 accepted pairs establish counterexamples. The planned
50-pair panel in each order remains incomplete. We did not rerun it
with a different workload.

### What the journal cannot observe

* **Which inspection?** We sent `pass → earthquake → pass` for 50 sites
  and `pass → failed inspection → pass` for 50 others. A new inspection
  and redelivery of the old pass produced identical requests, stored
  bytes, proofs and responses in separate databases. Every final
  clearance review said `renewed`. Under the specified arrival order,
  that is correct. If the final message was an old observation, 50
  clearances should still be suspended and 50 denied. The latter
  interpretation violates the input assumption. The reader has no
  event identity or event time to distinguish the histories.
* **Did the update arrive?** A single earthquake update covering 50
  sites failed with `full` at 512 entries. With 511 entries it succeeded
  and all 50 clearance reviews suspended. A stale revision returned
  `conflict`; retrying against the current revision also suspended all
  50. After either explicit rejection all 50 old clearances remained
  available. Storage respected the rejection. A caller that ignores it
  could answer from stale evidence.
* **Name or negation?** After a smaller score, `No One made a 41-yard
  field goal.` matched the required two-word name pattern. Across 50
  variants both count and longest followed the literal name reading.
  Under the negative reading all 100 would be wrong. `No one` yielded
  100 deferrals, while the positive name controls passed 100/100.
  The grammar supplies the reading; capitalization alone cannot decide
  the intended meaning in prose.

## REFLECT — what survived

The bounded rules worked under load. Each of 100 two-game reports used
all 64 rows, two scopes, nonadjacent repeats, identical distances, misses,
rulings and eight unresolved plays. The reference enumerated all 256
resolutions per report. Across 1,500 questions the reader produced 800
supported answers and 700 correct deferrals. The last score used row 63;
all 100 last-score answers and all 50 pairs passed.

For human writing, we [reserved](reserve_red.py) 50 distinct DROP
training passages from 191 candidates before reading them. The filter
selected certain spellings and nearby words suggesting a possible miss,
including unrelated uses of “wide”. Texts can describe the same game.
The [annotations](positions.txt) contain 139 made kicks, 17 misses or
blocks, three superseded or unattempted plays and two ambiguous phrases.
We used `game`'s single-game inventory assumption for the 44 clear
reports. Four partial accounts and two elliptical wordings are separate.
These are judgments about textual support, with no external score lookup.

| Text, three questions per report | Supported | Deferred when needed | Unnecessary deferrals | Unsupported approvals |
|---|---:|---:|---:|---:|
| 44 clear, original | 94 | 2 | 30 | 6 |
| 4 partial, original | 0 | 8 | 0 | 4 |
| 2 elliptical, original | 0 | 4 | 2 | 0 |
| 44 clear, void kick added | 0 | 0 | 30 | 102 |
| 4 partial, void kick added | 0 | 6 | 0 | 6 |
| 2 elliptical, void kick added | 0 | 4 | 2 | 0 |

The four partial accounts skip scoring detail (`nfl_3448`, `nfl_402`,
`nfl_2846`, `nfl_2968`). Supplying them as complete tests caller error.
For “43-yard field” and “22-yard goal” we required the answer and
citations to survive both readings. A needed deferral earns decision
credit even when the explanation is wrong: 12 original and 10 edited
refusals gave a different reason from the reference. For example, a
claim that no kick was made can overstate what a partial report shows.

**All 94 originally supported answers became wrong values** after the
same void-play edit. The importer approved 108 edited responses and
cited the void kick in every one. This is a targeted intervention with
one fixed wording. It says nothing about the prevalence of this error
in unedited reports.

## SYNTHESIZE — what a trustworthy review needs

1. **Check the reading against the source.** Require a link from each
   ID, scope, correction and ruling to the event or uncertainty it changes.
   If a reader cannot account for one, withhold dependent conclusions.
2. **Keep unprocessed evidence visible.** A malformed section can hide
   another subject. An apparently unrelated update needs a justified
   scope before retaining an old answer. A failed write needs a visible
   gap until publication succeeds or the evidence is reconciled.
3. **Separate observation identity from delivery order.** Store a stable
   observation ID, event time or source sequence, and supersession links.
   Without such evidence, an apparent new pass may be a duplicate.

These are requirements suggested by the failures. No repair was trained,
tuned or deployed. The same AI wrote the reader and adjudicated these
examples. Independent adjudication and replication are still needed.

### Measurement record

The optimized M4, ASan/UBSan and physical Motorola agreed on all 37
phases, 7,050 publications including 3,150 saved proofs, 178 rejected
writes, 14,200 queries and reconstructed journal bytes. Of the 178,
two rejections were intentional. All 3,650 reviews agreed with asking
again about the stored record, including errors. Verification and query
timings below include all review calls, including those after rejection.

| Median per review unless indicated | M4 | Motorola |
|---|---:|---:|
| Question interpretation | 0 µs | 4.308 µs |
| Reasoning | 1 µs | 11.385 µs |
| Verification | 1 µs | 13.000 µs |
| Native response preparation | 3 µs | 60.923 µs |
| First answer frame | 11.500 µs | 2.646375 ms |
| Completion | 16.875 µs | 2.661667 ms |
| Completion p95 | 35.292 µs | 3.196583 ms |
| Client time less native time | 13.542 µs | 2.598053 ms |
| Paired completion difference, review minus fresh | 2.208 µs | 14.896 µs |
| Peak process bytes observed during reviews | 2,473,984 | 5,472,256 |

Motorola median extraction was 7.616 µs for `record` and 109.808 µs
for `game` on different input mixtures. Publication medians were
1.2554225 ms and 1.5130385 ms respectively. The client ran collections
concurrently. Residuals include framing, pipes, scheduling, JSON handling
and, on the phone, ADB. Native preparation includes dispatch and rendering.
M4 zero intervals reflect clock resolution. All 37 handset checks reported
thermal status zero; battery temperature ranged from 26.0 to 27.0 °C.
Cleanup verified removal of 39 files and the private owner marker.
The earlier artifacts, production chat, retrieval, sessions and frozen
model are unchanged. No model generation ran.
