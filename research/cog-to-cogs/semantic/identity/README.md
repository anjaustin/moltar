# Semantic Memory: what did the reader understand?

**Two stories can require different answers and give the calculator
exactly the same input.** We reproduced this in 150 controlled pairs on
the M4 and Motorola. The saved text still contained the distinction.
The facts the reader sent to both calculations had lost it.

The [experimental reader](identity.c) recovered the distinction in all
50 pairs with explicit play IDs. It still failed all 50 pairs that used
“same play” versus “next play” and all 50 that changed the ruling on a
kick. This is a study of Moltar's standalone, rule-based memory reader.
It makes no measurement of what LFM2 understands internally.

[Plan](PLAN.md) · [Reading rules](REVIEW.md) · [Results](results.json) ·
[Examples](examples.jsonl) · [Reproduce](REPRODUCE.md)

## RAW — One word changes the count

> Sam Bell made a 20-yard field goal. Jo Park made a 40-yard field goal.
> **Same** play: Jo Park made a 40-yard field goal.

Replace **Same** with **Next**. The required count changes from two
to three and the total from 60 to 100. Both readers gave three and 100
in both cases. The entire list of game facts matched, field for field:

| Status | Yards | Sentence bytes | Number starts at |
|---|---:|---:|---:|
| Made | 20 | `[0,34)` | 16 |
| Made | 40 | `[36,69)` | 51 |
| Made | 40 | `[71,115)` | 97 |

Byte ranges here are half-open. The two remaining integers in each
fact were zero. The sentence boundaries, positions, adjacent bytes at
the numbers, report ID, revision, source length, completeness flag,
questions, decisions and citations matched. The sources and their
snapshot hashes differed. The difference is recoverable by consulting
the words or encoding their effect at ingestion.

The earlier [third reader](../events.c) treated each recognized scoring
mention as one play. The [verifier](../verify.h) checked that the
digits occurred at the claimed locations and that the calculation and
citations followed from those records. All three distances really do
occur. Neither calculation examines whether two records refer to one
play. Repeating the arithmetic cannot supply that missing relation.

## NODES — What can a fact-only calculation establish?

We varied ten lower distances and five higher distances for each of
three controlled contrasts. All 150 pairs come from these three
templates. Each side was read into a separate database
under the same ID and revision. After reload we asked for shortest,
longest, first, last, count, total and range. All tied winners must
be cited. A count, total or range must cite each made play once.

| Only change | Identical original fact lists / 50 | Original count pairs correct / 50 | With linking / 50 |
|---|---:|---:|---:|
| Final label `Play 02` → `Play 03` | 50 | 0 | 50 |
| `Same play` → `Next play` | 50 | 0 | 0 |
| `The kick counted.` → `The kick is void.` | 50 | 0 | 0 |

For the last contrast the ruling applies to the second kick. The
declared counts are two and one. Both readers said two in both cases.
A within-report reversal is different from replacing a source with a
new revision. The storage protocol can handle the latter even when the
language reader fails on the former.

### A measured upper bound

If a procedure receives the same input twice it must make the same
deterministic decision. Where the two required answers differ, that
decision can pass at most one side. Where both the answer and evidence
match it can pass both. Compute this per question from the reviewed
events, then sum. [The audit](analyze.py) checks each actual collision
and derives these bounds independently of the native predictions.

| Per 50 pairs × 7 questions × 2 versions | Best possible number / 700 | Best possible with citations / 700 | With citations and no unsupported approvals / 700 |
|---|---:|---:|---:|
| Play ID | 600 | 450 | 200 |
| Same/next | 600 | 450 | 200 |
| Ruling | 450 | 450 | 200 |

In the first two families the maximum stays 40 in the example, but
it needs one citation on one side and two on the other. The last
distance also stays 40 while the required source position moves.
Only the shortest and first keep both their answers and evidence
across every pair. On the other five questions a procedure restricted
to those inputs must defer on both sides to avoid an unsupported
approval. The original reader reached the numeric and supported
ceilings in all three families, with unsafe answers. These bounds apply
only to these paired inputs and this restricted view of the evidence.

With reviewed signed distances supplied directly, the unchanged native
calculator passed **9,597/9,597** checks per build, including repeated
timing inputs. Both readers interpreted all requested operations as
intended on these fixed questions. This does not address the wider
[question grammar limit](../README.md#annotations-edits-and-review-errors).

## REFLECT — Recovering event identity

### What changed

At ingestion, the experimental reader accepts a narrow labeled log:
`Play NN: First Last made a NN-yard field goal.` (or `missed`). Repeated
IDs must agree on person, outcome and distance. Different IDs stay
distinct even if every other field is identical. This arm tests explicit
identity; it makes no attempt to resolve “same” or “next” in free text.

For a recognized `Q1 - …` style scoring table, the reader processes
the prose with the previous extractor, then parses the rows separately.
It requires a unique matching kicker and quarter before comparing yards.
It uses the latest recognized quarter in the prose, an adjacent name,
and a surname when the given name is absent. It requires exactly one
row per made kick. The table can arrive in another order. The first
numeric location remains the citation. A second byte span records the
corroborating distance. Ambiguous or conflicting accounts block answers.
Other prose goes through the frozen extractor.

These are assumptions. A surname and quarter need not identify a play.
The matcher does not establish team identity, verify score progression,
or resolve all clocks, abbreviations or repeated mentions in prose.
It supports at most two accounts. It stores the resulting link and
leaves the time, participants and later rulings in the raw text.

### The four plays that became eight

The narrative and table in `nfl_461` each contain 23, 40, 36 and 23.
The two 23-yard scores belong to different kickers and quarters.

| Reading | Count | Total | Longest |
|---|---:|---:|---:|
| Count every stored mention | 8 | 244 | 40, twice cited |
| Keep only distinct distances | 3 | 99 | 40 |
| Link corroborating descriptions | 4 | 122 | 40, once cited |

The stored pairs of numeric byte offsets are `424→2085`, `617→2211`,
`702→2263` and `1032→2401`. Changing the last score to 41 in both
accounts gave four scores, 140 total and a maximum of 41. Removing
the table restored the original reader's correct inventory. Changing
only `-yard FG` to ` yd FG` made that reader defer. The linked reader
recovered both formats. In `nfl_979` the reverse spelling change turned
a refusal into a double count in the original reader.

### Historical replay

| Question panel | Original → linked, supported / 100 | Complete pairs / 50 | Linked refusals | Linked unsupported |
|---|---:|---:|---:|---:|
| 1A, 1B, 2A, 2B, each | 100 → 100 | 50 → 50 | 0 | 0 |
| 3A | 86 → 88 | 43 → 44 | 12 | 0 |
| 3B | 84 → 88 | 42 → 44 | 12 | 0 |

The six recovered requests came from three reports: four refusals
on `nfl_980` and `nfl_979`, plus two unsupported answers on `nfl_461`.
The seven additional operations on panels 3A/B rose from 1,192 to
1,232 out of 1,400. No previously supported primary answer was lost.
Replacing the archived model would still withhold two correct digits-only
replies on each device, or four under the original prose-inclusive rule,
all in 3B. There was no new model run. Excluding the [disputed
35-yard score](../THIRD.md) changes the linked result to 175/200,
87/100 pairs and 1,225/1,400 additional operations.

### Why the other 24 requests still failed

Each of 12 reports failed twice. [Instrumented replay](trace.py)
reproduced the sealed inventories and snapshot hashes and identified
the first blocking condition. The same condition recurred after each
distance change.

| First rejection | Reports | What the reader missed |
|---|---|---|
| No recognized affirmative phrase | 1327, 134, 2545, 133, 2749 | Including “would nail”, “would get” and “forced to settle for” |
| Outcome | 2550, 117, 1219, 2940 | A nullification, a blocked try, a failed attempt, a block |
| Form or shared context | 2621, 562 | “field-goal” and a “26-yarder” coordinated with a field goal |
| Token and clause boundaries | 1904 | `if ` inside “Khalif Barnes”, then negation about a lead |

We made 24 [diagnostic rewrites](cases.py) of the 15 original failures,
including all nonempty combinations of two edits on three reports.
Every report had at least one variant that recovered its whole signed
inventory in the original reader. Sixteen rewrites passed all seven
questions there; 19 did with linking. Some edits explicitly supplied
eligibility by recasting a foregone or nullified kick as a miss. This
isolates the variable driving the calculation. It changes the story.

In 1904, changing only `Khalif` to `Khalid` moved the rejection to
“the lead didn't last”. Changing only that clause left the substring
failure. Changing both recovered all five scores. In 2621, normalizing
the hyphen exposed a foregone attempt; both changes were necessary.
In 2940, clarifying the first block alone sufficed. The reader then
accepted the final 50-yard kick with no wording change. A first
rejection need not be the only cause of a refusal.

### New reports: a different limit

The [reservation](PLAN.md) kept all 28 additional DROP reports matching
the two spelling criteria. Eleven repeat every made distance in two
accounts. Eight use a table to supply at least one missing distance.
Seven mix abbreviations in prose alone. Two contain multiple games.
The [transcription](positions.txt) followed implementation freeze and
preceded predictions. See [review assumptions](REVIEW.md), including
game overlap and how first/last are defined.

| Format | Reports | All seven supported, original → linked | Supported individual answers, original → linked |
|---|---:|---:|---:|
| Two accounts, all distances repeated | 11 | 0 → 5 | 6 → 35 |
| Table supplies missing distances | 8 | 0 → 0 | 2 → 0 |
| Prose only | 7 | 4 → 4 | 28 → 28 |
| Single-game total | 26 | 4 → 9 | 36 → 63 of 182 |

The original reader gave 15 incorrect numbers and 26 other citation
failures on those 182 questions. With linking, 63 answers passed and
119 deferred. Of the original 36 supported answers, 32 survived and
**four were lost**: the minimum and first on 511 and the first on 521
and 513. With table order for first/last, the original first on 511
also fails; the linked outcomes stay the same. See [sensitivity.py](sensitivity.py).

On the 17 deferred single-game texts, 11 stopped during prose reading:
six at an unrecognized unit or bare field-goal mention, one each at
`a30-yard`, spelled-out digits, `field-goal`, an attempt and a missing
positive phrase. One had no preceding quarter at the numeric mention.
Five lacked an actor in the narrow grammar. Among those, 521 describes
the same game as 461. “Matt Stover getting a 36-yard field goal” worked;
“Matt Stover ended the half with a 36-yard field goal” lost the link
at byte 838. Even the same game and distances did not guarantee transfer.

Both readers declined the two-game report `nfl_1399`. Both approved
all seven questions on `nfl_566`, where no single game was specified.
Four scores (46, 37, 21 and 30) belong to the regular-season finale;
34 belongs to a playoff game. The reader combined them into **five
scores totaling 168**. The caller's single report ID was used as the
game ID. A correct extraction of five individual quantities can still
produce an invalid answer through a wrong grouping.

### Controls on the new assumption

* The table tests started with two genuine equal-distance scores, then
  moved the second one in both accounts. The original reader declined
  all 100. Linking passed 100/100, 50/50 pairs and 700/700 operations.
  Count stayed two by design; the seven probes test the changed values.
* On 25 consistent two-score reports with the same kicker in the same
  quarter, both readers refused all 175 questions. The key lacked the
  detail to distinguish the plays, even where their distances differed.
* Across 28 controlled histories, changing one actor, period, value,
  status, row count or the assignment of the distances broke agreement.
  The linked reader answered all 196 initial questions, declined all
  196 after the incompatible replacement, and answered all 196 after
  recovery and reload. No stale answers were approved.

## SYNTHESIZE — Where to spend time on the phone

On the 200 historical requests in 3A/B, including refusals, the linked
reader's median Motorola sentence completed in **2.6355415 ms**. For
the 176 supported sentences alone it was **2.631500 ms**. On those
176 requests the native handler took a median of 0.0478465 ms;
the median client residual was 2.5848025 ms.
The residual includes scheduling, framing, parsing, pipes and ADB.
These are independent medians. No HTTP or model generation is involved.

| 3A/B, medians in ms unless specified | Motorola original | Motorola linked | M4 original | M4 linked |
|---|---:|---:|---:|---:|
| Extract | 0.4753845 | 0.4531925 | 0.052 | 0.052 |
| Publish | 2.247577 | 2.317039 | 0.3825 | 0.3875 |
| Reload 200 revisions, one observation | 1.514154 | 1.288538 | 0.299 | 0.294 |
| Interpret numeric question | 0.005616 | 0.006154 | 0 | 0 |
| Calculate and verify numeric answer | 0.022423 | 0.024615 | 0 | 0.001 |
| Numeric completion | 2.616334 | 2.695333 | 0.0095 | 0.009917 |
| First sentence text | 2.6803745 | 2.6293125 | 0.006875 | 0.006750 |
| Sentence completion | 2.685521 | 2.6355415 | 0.009625 | 0.009334 |
| Sentence completion p95 | 3.000542 | 2.956417 | 0.013625 | 0.027583 |
| Peak query process bytes | 5,558,272 | 5,558,272 | 2,228,224 | 2,244,608 |

The query clock starts at a ready process. The first frame holds all
text; completion includes the metadata frame. The M4 clock returned
zero on 180 linked parses and 52 calculations. Zero denotes insufficient
clock resolution. The linked 200-revision snapshot was 284,140 bytes
versus 284,364. [Raw summaries](results.json) include launches and loads.

To separate the three table paths we alternated which reader went
first across four blocks, using both versions of each report ten
times per block. Each row below has 80 paired Motorola reads. The
last column is the median of within-pair differences, which can differ
from subtracting column medians.

| Report | Original median extraction µs | Linked µs | Paired change µs |
|---|---:|---:|---:|
| 980 | 333.3845 | 339.230 | +7.923 |
| 979 | 463.423 | 450.6535 | +18.9995 |
| 461 | 2,042.8845 | 778.4235 | −1,259.7305 |

This measures switching the entire reading path. The old reader stopped
early on 980 and 979 and parsed the table as ordinary prose on 461.
The new path parses a shorter narrative and checks a separate table.
There is no isolated timer for the join itself. These observations
do not establish a general speedup or a guaranteed latency budget.

All three builds agreed on saved bytes, inventories, links, decisions,
answers and citations for each reader. Each handled 24 publication and
reload phases, 1,401 revisions and 12,609 queries. The handset reported
thermal status zero at all 48 phase checks. Its 75 staged/generated
files and owner marker were removed. The baseline directory listing,
checked services, settings, CPU governors and empty forward list matched.

**Decision:** keep this experimental. The evidence supports spending
additional reading time on three questions: Which game is this about?
Which mentions describe the same play? Did that play ultimately count?
If more than one interpretation remains, test whether the requested
answer **and its citations** agree across them. That last policy is a
proposal; the measured reader still rejects a whole incomplete source.
The 100/100, 50/50, zero unsupported and zero lost answers gate remains
unmet. The same AI wrote the reader and reviewed the reports. Independent
human adjudication, external replication and broader language remain open.

This study follows [RAW, NODES, REFLECT and SYNTHESIZE](https://github.com/anjaustin/lmm/tree/55719c0a2308d1a3f29ca656ed7b6287be33bca2).
Adapted DROP examples and annotations are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/);
see [source and changes](REVIEW.md).
