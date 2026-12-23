# Cog to Cogs: Semantic Memory

**A saved reading survived every measured restart. An incorrect reading
survived just as well.** On the Motorola and M4 the latest reader passed
all 400 earlier questions and changes on replay. On 200 fresh requests it
gave 172 correct numbers, but only **170 answers with correct citations**.
It deferred 28 times. Two answers cited the same play twice. Both fresh
panels missed the acceptance target. This is a standalone experiment;
chat, retrieval, saved conversations, the checkpoint and decoding are
unchanged.

[Run it](USAGE.md) · [Reproduce the measurements](REPRODUCE.md) ·
[600 primary requests](ledger.jsonl) · [Counts and timings](summary.json)

## RAW — Read once, ask again

In DROP report `nfl_461`, the prose describes four successful kicks:
23, 40, 36 and 23 yards. An appended scoring table lists those same
plays. The third reader recorded **eight** scores. Both the ordinary
calculation and an independently implemented check of those records
gave the same results:

| Question | Source events | Saved reading |
|---|---:|---:|
| Longest | 40 | 40, cited twice |
| How many? | 4 | 8 |
| Total yards | 122 | 244 |
| Longest after changing the final kick from 23 to 41 in both descriptions | 41 | 41, cited twice |
| Total after the change | 140 | 280 |

Those two 23-yard scores really are distinct. Deduplicating by value
would also produce a wrong count. A source location identifies a
mention. The system still needs to decide which mentions refer to
the same event. This failure is visible in [requests 112 and
113 of run 3](ledger.jsonl#L513).

The design follows the [Lincoln Manifold Method](https://github.com/anjaustin/lmm/tree/55719c0a2308d1a3f29ca656ed7b6287be33bca2).
Three reservations used human-written NFL reports and questions from
[DROP](https://aclanthology.org/N19-1246/). A pair contains an original
and an edited version with the same question. The primary operation is
the shortest or longest successful field goal in a game. Each run
used two panels of 50 pairs. No selection used labels or predictions.

* [Run 1](PLAN.md) selected 50 training and 50 development questions
  on 47 and 39 texts. The two splits share six of nine exact question
  wordings. Reports 11/30 and 17/71 describe the same games from
  different perspectives. In addition to the primary panels, all 780
  development NFL questions mentioning “field goal” were retained.
* [Run 2](REPLICATION.md) and [run 3](BOUNDARY.md) each used 100
  additional training-split reports held back locally. Each excluded
  earlier reports, the first 300 training records reserved for development and
  the entire development split. Each new paragraph had word-set
  Jaccard similarity below 0.4 to the exclusions and other selected
  paragraphs. There were seven and nine question wordings respectively.
  The final 100 questions include 62 copies of “How many yards was
  the longest field goal?” There are 286 distinct primary texts across
  the three runs. Primary selection requires at least two distinct
  two-digit distances and a literal yardage for every mention of “field
  goal”. The selected questions already fit the parser’s grammar.
  This tests new evidence much more than new language.
* The first intervention added one to every matching literal distance.
  **Seven changes left the source answer unchanged**: a coordinated or
  abbreviated winning distance escaped the edit. The second and third
  interventions moved one nonwinning made kick beyond the requested
  extreme. All 200 later edits changed which play won. In three reports
  with duplicate descriptions the edit updated both mentions.

## NODES — Where can the answer go wrong?

1. The caller supplies the domain and source ID. At ingestion the
   [reader](events.c) extracts status, amount, order and byte spans
   without a question. It resolves some shared units and scans for
   candidate distances omitted from the inventory. A recognized gap
   marks the whole source incomplete. The [store](store.c) saves
   immutable text and typed records, including superseded revisions.
2. The writer exits. A new process loads the snapshot. The
   [question parser](reader.c) maps a question to its subject and
   operation. Calculations use active records only. A second
   [verifier](verify.h) checks source quantities, current revisions,
   eligibility, positions and results before the first output byte.
   It ranks eligible distances separately and checks fee conflicts
   across sources. It shares the interpretation and facts. It cannot
   establish the truth of those inputs.
3. `ask` emits the numeric answer, qualification or deferral, then
   metadata. `explain` renders a complete sentence from the checked
   proposal. The 200 sentence requests matched their numeric decisions
   and citation sets on every build. The [LFM2-350M comparison](model.c)
   runs separately with the entire report and a digits-only instruction,
   two CPU threads, greedy sampling and fresh state. Neither side receives
   a solution from the other. There is no generation limit on output
   tokens. All 1,200 ordinary replies and 24 sanitizer controls reached
   natural end within the 3,072-position context.
4. Offline, Python reconstructs the snapshots from the source bytes,
   positions and facts. It decodes every prompt and reply from the
   recorded checkpoint vocabulary, recalculates every operation and
   compares the citations to a separate signed transcription. The
   reviewer and implementer were the same AI. No independent human
   adjudication or external replication took place.

### Separate measurements

The following rows use the reader’s *first exposure* to each set.
The inventory columns count original and edited documents once per
distinct text. A correct signed position requires the byte location,
distance and eligibility. Partial inventories remain observable.

| Run | Signed positions recovered | Spurious | Complete, correct inventories | Primary operation correct | Seven additional questions, correct with citations |
|---|---:|---:|---:|---:|---:|
| 1 | 546/618 | 2 | 136/172 | 200/200 | 977/1,204 |
| 2 | 616/690 | 0 | 168/200 | 200/200 | 1,203/1,400 |
| 3 | 644/714 | 8 | 170/200 | 200/200 | 1,192/1,400 |

Run 1 used original and shifted reports for primary questions and
original and **rotated** distances for the additional questions. Runs
2–3 used original and winner-changing reports for both. For each
report the additional questions requested minimum, maximum, first,
last, count, sum and range. The third reader passed 1,204/1,204 and
1,400/1,400 on the earlier regressions. On the new 1,400 it deferred
196 times and failed 12 citation checks, all on the duplicate table.
Four of those 12 also had the wrong number.

The primary tests by themselves missed several extraction errors.
In run 1, four correct answers with correct citations came from
incomplete event lists that the reader treated as complete. In run 2
there were five. In run 3 every passing primary answer had a complete
inventory under the [declared reading](THIRD.md).

**Calculation with supplied facts:** every build passed 138,516 checks
in run 1 (19,530 exhaustive signed lists and 258 literal lists, seven
operations each), then 1,400/1,400 in each subsequent run. This isolates
the arithmetic from extraction. Within each run the M4, Motorola and
sanitizer builds produced identical database bytes, answers and citations.
The three runs had 8, 10 and 17 publication/reload phases. They processed
371, 571 and 815 revisions across separate databases, with 2,214, 3,814
and 5,902 queries per build. Queries left each snapshot unchanged.

**Corrections and missing evidence:** each build passed all 30 fee
queries after five restarts in each run. An expired $19 fee and a $26
proposal that was never approved leave the current fee unknown. A
current receipt establishes $23. A contradictory active record produces
conflict. An unreadable replacement then prevents use of the old value.
A later valid correction restores the answer. These are controlled
templates. In the final run 29 ambiguous or invalid game continuations
deferred on all seven questions; 11 event controls passed all seven.
Changing a winning 56-yard score to a miss, a proposed kick and back
to a score produced `56 → 44 → defer → 56`, including after reload.

## REFLECT — Complete answers and correct drafts

The acceptance rule is 100/100 correct answers with exact evidence,
50/50 complete pairs, zero unsupported approvals and zero lost correct
model replies **on each panel**. A deferral is a miss. A duplicated
winning citation fails even with a correct number. Both devices got
the same reader results.

| First exposure | Correct / 100 | Pairs / 50 | Deferred | Failed support | Model digits M4 / phone | Model including allowed prose M4 / phone | Correct prose-inclusive replies lost M4 / phone |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1A | 84 | 42 | 16 | 0 | 8 / 7 | 26 / 25 | 1 / 1 |
| 1B | 72 | 36 | 24 | 4 | 2 / 2 | 24 / 23 | 8 / 7 |
| 2A | 88 | 44 | 12 | 0 | 2 / 2 | 18 / 18 | 3 / 3 |
| 2B | 85 | 42 | 14 | 1 | 4 / 4 | 27 / 27 | 3 / 3 |
| 3A | 86 | 43 | 14 | 0 | 8 / 8 | 29 / 28 | 0 / 1 |
| 3B | 84 | 42 | 14 | 2 | 4 / 4 | 24 / 24 | 4 / 4 |

“Lost” asks what would be withheld if this reader replaced the model.
The exact digits rule lost 0, 1 and 2 replies per device across runs
1, 2 and 3. The secondary rule accepts the whole number with optional
“yards” and specific complete sentences naming the right extreme.
It was set before the third collection and applied retrospectively to
the earlier replies. A number followed by `UNKNOWN` never passes.
In run 3 the digits rule passed 1/100 model pairs on each device, the
secondary rule 10/100. The devices differed on 5, 4 and 8 generated
token sequences across runs. All prompts matched.

The sentence rule still excludes legitimate language. On both devices
run 3 request 79 said “The shortest field goal was 32 yards long.”
That is correct. Requests 112 and 113 gave the right maximum and a
partial breakdown listing only the first two quarters. Keep those
three visible separately; the frozen comparisons give them no credit.
Of the 28 run 3 deferrals, returning drafts unconditionally would
restore 4 allowed correct replies on M4 and 5 on the phone. It would
also return four wrong distances and two longer replies containing
`UNKNOWN` on each device. The other 18 and 17 replies were `UNKNOWN`.

### How the readings changed

* Reader 1 counted a 52-yard setup stopped by timeout in `nfl_749`.
  The next try was no good. The longest made kick was 38. It also
  missed the 45-yard “goal” in `nfl_1492`. Each affected both sides.
  Fourteen distinct reports caused all 40 deferrals. The first
  rejection came from a qualification anywhere in the sentence (4,
  12, 18, 51, 53, 56), a possible miss, block or attempt (8, 14, 26,
  55, 61, 68), or a “yarder” anywhere in the report (31, 57). For
  example, in 12 it was the lead that “didn’t last”, and in 26 the
  blocked kick was an extra point. Numbers here index the signed
  report files from zero.
* Reader 2 checked the timeout and more forms of coordination. In
  `nfl_370` it overlooked a winning “50-yard FG,” because its test for
  ` fg ` required a trailing space. It approved 44. The edit made
  another kick win and the answer became correct despite the omission.
  The reader also missed a “36 yarder” and an unsuccessful
  50-yard attempt. A primary answer could survive either omission.
  Its 13 deferred reports lacked a recognized scoring phrase (1, 3,
  29, 84, 87), used unresolved “yarder” language (28, 46), contained
  negation (47, 90) or a reversed play (62, 89), or described an
  attempt the parser could not classify (71, 88).
* Reader 3 passed all four earlier 100-question panels and their
  200 pairs after development. On the two fresh panels the [diagnostic
  replay](diagnose.py) reproduced all 200 inventories. Fourteen reports
  deferred both ways. The first rejection was a nullified score (17),
  a hyphenated “field-goal” (20), missing positive evidence in the
  accepted grammar (25, 59, 78, 82, 88), a blocked try (30), unresolved
  attempts (33, 42), `yd FG` table rows (36, 90), the `if ` substring
  in “Khalif Barnes” (69), and an unresolved “yarder” (96).
  Report 56 produced the duplicated plays. These cases remain failures
  in the frozen implementation.

**One disputed play:** report 50 of run 3 describes a quarterback
finding a wide receiver on a 35-yard “field goal”. The predeclared
textual reading kept the explicit label. Excluding that play would
change the original maximum from 35 to 32; the edited maximum remains
36. The reader would then have 169/200 and 84/100 pairs. On the seven
other operations the total would drop to 1,185/1,400. Even the
edited range of 13 would cite an ineligible play. The benchmark alone
cannot establish what actually happened.

### Annotations, edits and review errors

Keep the [initial audit](EVENTS.md), [second](SECOND.md) and
[third](THIRD.md) readings separate from the supplied labels. I
missed two shortened descriptions in the first transcription. Searching
all yard units uncovered a 24-yard “field by Jeff Reed” and a 45-yard
“goal” by Succop. Both corrections followed exposure to predictions.
Against the original transcription reader 1 scored 84 and 74; reader 2
scored 100 and 100 on those panels. With the two additions the results
are 84 and 72, then 100 and 98. The first two readers’ additional
operation totals changed from 995 and 1,204 to 977 and 1,186.
[reconcile.py](reconcile.py) adds only these two positions. Original
transcriptions, predictions and scoring programs are preserved.

The fixed external grade accepts any supplied numeric label or one
numeric span with optional yards. Run 1 graded the shifted reports
against the labels plus one. Later edits have no external
label. The source and label results answer different questions:

| First exposure | Reader, first / any numeric annotation | Reviewed answer matches any | Inputs graded |
|---|---:|---:|---:|
| 1A / 1B combined | 140 / 144 | 181 | 200 including edits |
| 2A / 2B combined | 76 / 76 | 89 | 100 originals |
| 3A / 3B combined | 81 / 81 | 93 | 100 originals |

On unchanged texts, six first-run numeric annotations disagreed with
the review (`nfl_3273`, `954`, `1727`, `515`, `749`, `503`). Run 2 had
two disagreements (`1857`, `2546`) and nine longer nonnumeric spans
that the grade could not use. Run 3 had five disagreements (`2550`,
`2029`, `548`, `979`, `1420`) and two longer spans. The eleven longer
spans express the reviewed distance with extra words. See
[the ledger](ledger.jsonl) for each position, answer and target set.

**Wider test:** 780 questions from 145 development paragraphs, 745
distinct paragraph/question combinations and 587 distinct wordings.
This includes 326 questions on primary texts. The query parser mapped
only 114 to a supported operation. Reader 1 answered 65 (60 passed
source review), reader 2 answered 82 (80 passed), and reader 3 answered
84 (all 84 passed, 82 matched a numeric label). Of those 84, 62 repeated
an exact paragraph/question pair from panel 1B, 11 asked a different
question on the same texts and 11 involved other texts. The additional
approved paragraphs were reviewed after seeing approvals. Of the **696
deferrals**, 666 questions fell outside the grammar and the other 30
had an incomplete source. These figures do not establish a general reader.

## SYNTHESIZE — What the phone spent

Run 3, 200 ready-process requests per row, median milliseconds unless
specified. `ask` and `explain` cover the same inputs in separate passes,
including deferrals. Model generation rereads the entire report. Store
queries use an already indexed source ID. Timings include the client
receiving and parsing the frames. There is no HTTP server in this test.

| Device / path | First text | Complete | Complete p95 | Native | Client residual | Peak resident bytes |
|---|---:|---:|---:|---:|---:|---:|
| Motorola `ask` | 2.348875 | 2.3515835 | 2.760667 | 0.042808 | 2.3142855 | 10,641,408 |
| Motorola `explain` | 2.609500 | 2.612167 | 2.938958 | 0.047769 | 2.5656055 | 10,641,408 |
| Motorola LFM2 | 1,580.8266875 | 1,645.248333 | 4,184.251125 | 1,642.2278845 | 3.3345865 | 540,798,976 |
| M4 `ask` | 0.006000 | 0.007875 | 0.011667 | 0.001000 | 0.006792 | 2,228,224 |
| M4 `explain` | 0.006166 | 0.007979 | 0.011083 | 0.001000 | 0.006875 | 2,228,224 |
| M4 LFM2 | 392.265438 | 410.8445625 | 1,151.023542 | 410.770500 | 0.096875 | 590,118,912 |

First text for the store contains the full answer. Completion also
requires metadata. Model first text is the first decodable nonempty
piece. Peak is the process high-water mark observed on these queries.
Residual is elapsed time minus native time plus model token-write time.
It includes scheduling, framing, parsing and the pipe or ADB boundary;
it cannot isolate USB time. The p95 is the 190th ordered measurement.
The medians are independent. On the Motorola the `ask` medians for
interpretation and reasoning including verification were 5,847 and
23,923 ns. On M4 they were 0 and 1,000 ns: 175 parser samples and
69 reasoning samples had zero measured duration. Zero is a clock
resolution limit. The archived measurements preserve those samples.

| Run 3 preparation, nanoseconds | Motorola | M4 |
|---|---:|---:|
| Launch through ready, median of 34 store processes including reload | 159,318,062 | 2,615,375 |
| Launch through ready, one model process | 615,629,458 | 6,382,509,042 |
| Extract a report, median of 200 | 453,384.5 | 51,000 |
| Publish the complete snapshot, median of 200 | 1,992,461.5 | 388,000 |
| Reload 100 revisions, 142,188 bytes | 804,308 | 143,000 |
| Reload 200 revisions, 284,364 bytes | 1,212,615 | 293,000 |

The launches include process setup and any transport setup; the model
launch is a single observation. The first two trials did not record
launch time. Collection ran concurrently on phone, host and sanitizer.
Workloads and runtime conditions varied. For example, M4 model completion
medians were 1,077.8796255, 404.1610415 and 410.8445625 ms across the
three runs. These trials do not isolate the cause of this difference.

The Moto G Power 5G used Android 14, UID 2000 and CPUs 6–7. All 635
recorded phone health samples showed thermal status 0; reported battery
temperatures ranged from 24.0 to 27.0 °C. The three cleanup receipts
account for 11, 12 and 14 files plus each owner marker. The directory
listing digest, checked settings and services matched before and after.
No ADB forwards remained.

**Decision:** keep the reader experimental. The next evidence needed
is a separate evaluation of how mentions map to events, including
repeated descriptions, distinct equal-distance plays and contradictions.
An arithmetic verifier cannot recover a missing event or distinguish
two mentions of one play from two plays. Independent review and
broader language coverage remain open.

### Attribution

The selected examples and derived event and answer records adapt
[DROP](https://aclanthology.org/N19-1246/), Dua, Wang, Dasigi, Stanovsky,
Singh and Gardner, NAACL 2019, under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The edits, signed event annotations, evidence links and derived ledgers
are distributed under the same license. No changes were made to the
external ZIP.
