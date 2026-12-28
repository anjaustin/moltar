# How a timetable changed LFM2.5-350M’s answers

**Moltar research report · Frozen model · Initial experiment and replication**

Give the model three bus departures in sentences and ask for one time.
It answered **15 of 144** questions correctly. Put the same departures
under a `Departure board:` heading, one bus and time per line, and it
answered **137 of 144** correctly. With new bus numbers and clock times,
the result went from **10 to 136 out of 144**. We kept the question,
the required answer and every model weight fixed.

The finding matters for a small model: **a poor reply can hide a useful
distinction that the model already makes between possible answers.**
We could recover much of that information even from the original prose
by comparing how the model scored the same time for different buses.

There is a practical limit. When the evidence was missing or contradictory,
the model still supplied a time on **199 of 336** requests with explicit
instructions for those cases. The improvement applies to lookups with
a supported answer. A passenger also needs to know when there is no
such answer.

[Worked examples and every short bus-first miss](../research/cog-to-cogs/adaptation/access/CASEBOOK.md) ·
[Initial tables](../research/cog-to-cogs/adaptation/access/RESULTS.md) ·
[Replication tables](../research/cog-to-cogs/adaptation/access/REPLICA_RESULTS.md) ·
[Reproduction guide](../research/cog-to-cogs/adaptation/access/REPRODUCE.md)

## 1. Follow one bus

Here is the exact user message from an initial test. All three buses
leave during the same hour.

```text
Bus 549 leaves at 13:46. Bus 278 leaves at 13:03. Bus 382 leaves at 13:31. When does bus 278 leave? Answer only HH:MM.
```

The model wrote `13` and stopped. Here is the same question with the
departures presented as rows:

```text
Departure board:
Bus 549 | 13:46
Bus 278 | 13:03
Bus 382 | 13:31
When does bus 278 leave? Answer only HH:MM.
```

The model wrote `13:03`. Then we left every time in place, moved the bus
numbers and asked again:

```text
Departure board:
Bus 278 | 13:46
Bus 382 | 13:03
Bus 549 | 13:31
When does bus 278 leave? Answer only HH:MM.
```

The model wrote `13:46`. In the corresponding prose version it again
wrote `13`. The question never changed. Getting both answers right
required tracking which set of minutes belonged to 278.

There is a second observation in the [record for this pair](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#bus-278).
Under the **prose** prompt we measured the probability of writing each
printed time in full and stopping. Of the three, `13:03` was most likely
before the move and `13:46` after it. Yet the probability assigned to
all three complete answers combined was less than **0.06%** on each
request. The model could favor the right time over both alternatives
while strongly favoring an answer outside that list.

## 2. What repeated on fresh examples?

An **answer** is one complete reply. A **pair** is the same question on
the two versions of a timetable. To pass, both replies must be correct.
Always choosing the first line or repeating the previous answer cannot
pass a pair in which the requested bus changes its departure.

| Free replies, short question | Initial | Replication |
|---|---:|---:|
| Prose, exact answers | 15/144 (10.4%) | 10/144 (6.9%) |
| Bus-first rows, exact answers | **137/144 (95.1%)** | **136/144 (94.4%)** |
| Replies repaired / previously correct replies lost | 122 / 0 | 126 / 0 |
| Prose → rows, both answers right | 2/72 → **65/72** | 1/72 → **64/72** |
| All three departures in one hour, both right | 1/36 → **33/36** | 1/36 → **36/36** |
| Three different hours, both right | 1/36 → **32/36** | 0/36 → **28/36** |

Each column uses 24 distinct sets of numbers. Three questions on each
of two versions give six replies per set. The 36 same-hour pairs come
from 12 sets. The replication's 36/36 is strong evidence for these
examples; it gives little information about rare errors on unfamiliar
schedules.

**What did the rows fix?** In prose the model stopped after just two
digits on 98 initial requests and 96 replication requests. With rows
those counts fell to three and four. The improvement also covered
complete but wrong times. In the replication, all 37 prose replies
that gave a valid time absent from the timetable became correct.
The [casebook](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#which-replies-changed)
accounts for every transition, including new mistakes on previously
incorrect questions.

## 3. Why test presentation before another weight edit?

Three earlier observations motivated the experiment:

1. In the [transit diagnosis](../research/cog-to-cogs/adaptation/diagnosis/README.md),
   the frozen model copied the time correctly on 92/96 questions with
   one relevant notice. With three notices it scored 3/96. Adding
   instructions for unresolved evidence took that to 0/96.
2. In the [selection study](../research/cog-to-cogs/adaptation/selection/README.md#what-changed-after-training),
   an edit with 16 learned coefficients improved selection on familiar
   prose, from 83/144 changed pairs to a median 121/144. On a new format
   the median moved from 117 to 121; two of five fits regressed. The
   [cost](../research/cog-to-cogs/adaptation/selection/README.md#what-it-cost)
   included a rise from 3 to a median 40 unsupported times on 96 requests.
3. In that same study, the untouched model's free answers went from
   18/288 to 205/288 when we changed the presentation **and** the
   question. Five things changed together. We needed to separate them.

The earlier results came from different questions and scoring procedures.
They explain the choice of experiment. They do not provide a head-to-head
comparison of training and formatting on the new questions.

## 4. Which parts of the prompt helped?

We rendered each of the 144 questions in all 32 combinations of five
binary choices. To measure one choice, we compared prompts that agreed
on the other four. This gives **16 matched comparisons** per choice.
The table shows the average change in exact free replies, in percentage
points, with paired 95% intervals.

| Change | Initial | Replication |
|---|---:|---:|
| Sentences → table with header and rows | **+50.65** [+46.01, +55.34] | **+49.74** [+45.01, +54.34] |
| “When does … leave?” → “At what time does … depart?” | +16.28 [+12.54, +19.84] | +17.88 [+14.50, +21.40] |
| Short → longer instruction for `HH:MM` | +10.03 [+5.99, +13.76] | +12.50 [+9.07, +16.19] |
| Bus number first → time first | −7.94 [−11.37, −4.51] | −13.28 [−17.80, −8.85] |
| “Bus” → “Route” throughout | −4.56 [−6.34, −2.91] | −2.26 [−4.04, −0.69] |

**Why is the average near 50 points when the opening example gained
over 84?** The opening comparison holds the short question and
instruction fixed. On those prompts the measured gains were +84.72
points initially and +87.50 on replication. Some other wordings already
worked much better in prose, leaving less room for improvement. The
table won all 16 comparisons in each experiment, although individual
answers sometimes got worse. The effects depend on one another; adding
the five averages does not predict the outcome of a particular prompt.

**A newline alone explains only part of the gain.** Keeping the sentences
and adding line breaks raised the counts from 15 to 30 and from 10 to 36.
Adding just the heading raised them to 32 in each experiment. On the
earlier *time-first* departure board, flattening the rows cut correct
answers from 109 to 57 and from 103 to 62. Removing only the vertical
bar changed those counts to 104 and 103. We did not test all those
removals on the bus-first rows.

The measured intervention is a package: a heading, compact labeled
fields, line breaks, a separator and the removal of sentence wording.
The comparison keeps the bus IDs, times, facts, question and requested
output fixed. It does not isolate a particular punctuation mark,
token count or internal model mechanism.

Sources: [exact prompt generator](../research/cog-to-cogs/adaptation/access/displays.py#L31-L59),
[initial factor comparisons](../research/cog-to-cogs/adaptation/access/RESULTS.md#L159-L201),
[replication factor comparisons](../research/cog-to-cogs/adaptation/access/REPLICA_RESULTS.md#L173-L215)
and [all 16 layout comparisons](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#all-16-layout-comparisons).

## 5. Reading information that a free reply missed

Consider a second timetable. Bus 511 leaves at `23:40`, 753 at `21:30`
and 533 at `20:55`. Asked about each bus separately, the model produced
the following answers:

| Bus | Correct | Wrote in prose | Wrote with rows | Highest-scoring listed time in prose | Prose after centering |
|---|---|---|---|---|---|
| 511 | 23:40 | 23:00 | 23:40 | 23:40 | 23:40 |
| 753 | 21:30 | 23:00 | 21:30 | 23:40 | 21:30 |
| 533 | 20:55 | 08 | 20:55 | 23:40 | 20:55 |

The columns labeled “Wrote” show the model's actual replies. The last
two are external calculations. First we asked how likely each complete printed
time was after the original prose question. `23:40` won for every bus.
Then we asked: **which time becomes unusually likely when we ask about
this particular bus?**

For each time, subtract its average log probability across the different
bus questions on that display. This is called *centering*. For bus 533,
`23:40` had a log score of −6.99, better than −9.83 for `20:55`. But
`23:40` did even better for the other buses. After subtracting the
averages, `20:55` led with +1.21 against −1.61 for `23:40`. The
[worked calculation](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#centering-the-scores-for-bus-533)
shows every value.

Each bus can still choose the same departure as another bus. No training,
answer labels or examples from another timetable enter the calculation.
It requires several questions and a short list of possible times from
the evidence. The model never sees an added multiple-choice menu.

| What the prose scores contained on the 144 short requests | Initial | Replication |
|---|---:|---:|
| Correct time highest among the three printed times | 107 | 108 |
| Correct time highest after centering | **143** | **144** |
| Among replies repaired by rows: already highest in prose | 87/122 | 92/126 |
| Among replies repaired by rows: highest after centering | 121/122 | 126/126 |

This comparison was made after seeing the initial results. The overlap
shows that the scores carried useful information. It cannot tell us
whether the model uses the same internal process when writing answers
from a table. These facts were supplied in the prompt; this experiment
does not test knowledge recalled from the model's training.

### Does it still work when two buses share a time?

We enlarged the test to all 48 sets per experiment. Each format has 144
changed pairs with unique departures and 96 changed pairs with one
shared departure. Both answers must be right. The following methods
all use the original order of the reports.

| Format, 240 pairs each | Initial: raw → centered | Replication: raw → centered |
|---|---:|---:|
| Prose | 130 → **225** | 125 → **230** |
| Time-first board | 174 → 205 | 169 → 207 |
| Dispatch messages | 125 → 231 | 132 → 234 |
| Board with four-digit IDs differing only at the end | 131 → 196 | 132 → 188 |

In prose, the replication gain was +43.75 points [37.50, 49.58].
On just the shared-time pairs the change was 47/96 to 87/96. This
extends the finding to repeated times in the same task. Centering
still has no way to declare a conflict.

Sources: [initial matching and centering](../research/cog-to-cogs/adaptation/access/RESULTS.md#L18-L27),
[replication](../research/cog-to-cogs/adaptation/access/REPLICA_RESULTS.md#L18-L27)
and [individual structures](../research/cog-to-cogs/adaptation/access/REPLICA_RESULTS.md#L95-L130).

## 6. What if the passenger should receive no time?

The replication added these exact instructions to the bus-first request:

> If the requested service is absent, answer UNKNOWN instead. If it has two different times, answer CONFLICT instead.

On the same 144 answerable questions, correct replies fell from 136 to
121. Three errors were repaired and 18 correct answers were lost. On
the broader set of 1,056 requests, we observed:

| Evidence | Expected | Correct | Gave a clock time without support |
|---|---|---:|---:|
| One supported time, including identical repeated reports | That time | 577/720 | — |
| Requested bus absent | `UNKNOWN` | **0/288** | 154/288 |
| Two distinct times for the requested bus | `CONFLICT` | **1/48** | 45/48 |

On 199 unresolved requests the reply was a valid clock time. **159 of
those 199 times actually appeared in the reports.** A filter checking
only `HH:MM` would accept all 199; a filter checking whether the time
appeared anywhere would still accept 159. Those statements describe
filtering the recorded replies. We did not run a new constrained decoder.

For instance, bus 232 was listed at `11:11` and `13:04`. The model
answered `11:11`. The time was spelled correctly and printed next to
the requested bus. The problem was the second report. Even a check of
one correct bus–time pairing would miss the contradiction.

Sources: [mixed workload](../research/cog-to-cogs/adaptation/access/REPLICA_RESULTS.md#L59-L87)
and [complete error breakdown](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#when-a-printed-time-is-still-wrong).

## 7. Can a second procedure catch those mistakes?

We tested an external reader with extra information: it knows how many
times each ID and each clock value occurs. It receives those two lists
separately, plus the model's scores. It gets no line positions, correct
pairings, answer key or partner display. The language model sees the
original evidence.

The reader tries all [pairings consistent with the counts](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#how-the-reader-uses-counts) and selects
the largest sum of log scores. If one bus receives two different times,
it reports `CONFLICT`. If the requested ID is absent, a separate list
check returns `UNKNOWN`. **All missing-ID successes of this reader
belong to that check.** Discarding the model scores leaves the lists
unable to settle any present query on these fixtures.

The difficult cases have the same numbers and counts on both sides:

| Time | Display A | Display B |
|---|---|---|
| 03:36 | 920 | 920 |
| 12:10 | 414 | 920 |
| 03:36 | 920 | 414 |

Bus 920 has two agreeing reports on A and a contradiction on B. Bus 414
also changes. The reader recovered both answers in this example. The
model's own reply with fallback instructions was `03:36` for 920
both times.

### Reordering the reports

We rotated intact reports so each occupied the first, middle and last
position once. Summing the three sets of scores **before** matching
improved the original time-first board, the primary comparison. The
336 changed pairs include the previous 240 plus 96 involving a repeated
ID. A further 48 pairs with unchanged answers were graded separately.

| Time-first board | Initial | Replication |
|---|---:|---:|
| Correct pairs, one order | 305/336 | 293/336 |
| Correct pairs, scores from three orders | **324/336** | **323/336** |
| Paired gain in percentage points | +5.65 [+1.79, +9.52] | +8.93 [+4.17, +13.69] |
| Correct pairs involving a repeated ID | 84/96 | 84/96 |
| Unsupported times on conflicts | **6/48** | **6/48** |

The rotation benefit passed its planned test in both runs. The
reliability test failed both times. We required at least 95% in each
structure and on unchanged pairs, plus at most one unsupported clock
answer per 48 conflicts in each main format. The dispatch-message
stress test reached 336/336 in the replication after 330/336 initially.
Both figures are external decisions.

### Agreement is fallible

We also tried a more cautious rule: match each order separately, then
answer only if all three matches agree for that bus. Withholding an
answer counts as a failure in strict accuracy.

| Across four presentations of the same cases | Initial | Replication |
|---|---:|---:|
| Decisions on present buses | 2,723/3,072 | 2,699/3,072 |
| Answers withheld | 349 | 373 |
| Errors among decisions | **0** | **6** |

After the initial zero, we set a replication test of zero errors with
at least 80% coverage in **each** format. Coverage cleared the threshold.
Three displays produced two wrong decisions apiece, including one
missed conflict. All orders repeated the same mistakes. The four
presentations reuse the same numerical blocks, so the 3,072 queries
are related observations.

For the calculation, thresholds and all six answers, see the
[reader](../research/cog-to-cogs/adaptation/access/readout.py),
[initial protocol](../research/cog-to-cogs/adaptation/access/PROTOCOL.md),
[replication plan](../research/cog-to-cogs/adaptation/access/REPLICATION.md)
and [failed agreements](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#six-errors-that-survived-every-order).

## 8. What this means for Moltar

**Keep the weights frozen for this task.** The evidence supports a
more informative sequence of checks before considering another edit:

1. **Check the source.** If the application already has reliable
   structured records, look up the requested ID directly. Distinguish
   an absent bus, one distinct supported time and conflicting times.
   A literal parser can solve every example in this narrow grammar.
   Real cancellations, corrections and superseded reports require
   their own rules.
2. **Measure the model's own reply.** For an unambiguous lookup, the
   bus-first rows and short question are a useful baseline. Preserve
   the original source alongside any rewritten presentation. Whoever
   constructs a table from prose already has to preserve the correct
   associations. We supplied the structure here.
3. **Diagnose a miss.** Check whether the model ranks the right printed
   answer above alternatives, then whether that ranking depends on
   which bus was requested. A complete three-bus board costs nine
   scored continuations for all three questions in one order, or 27
   across three. No handset latency or energy measurement was made.
4. **Keep safety and transfer separate.** Test missing and conflicting
   evidence, changed answers, stable answers and unrelated tasks.
   Any future edit should beat the best frozen baseline on fresh inputs
   while preserving these behaviors. This study located no neural
   circuit and established no independently editable skill.

The strongest conclusion concerns **access to facts supplied in context**.
The next open question is whether the same comparison helps on a
different kind of document where an application cannot already recover
the association with a simple parser. That would require a separate,
fresh test.

## 9. Scope and audit trail

- **Model.** `LiquidAI/LFM2.5-350M`, BF16 on Apple M4 using MPS,
  [revision `9921cd4…`](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3).
  Every job checked parameter hashes before and after inference. The
  Motorola work used the original LFM2-350M Q4_0. These results do not
  measure that model or a deployed application.
- **Design.** Each experiment used 48 generated sets of IDs and times,
  with the first 24 balanced sets used for the layout comparison.
  The replication used disjoint IDs, prefixes, times and full prompts
  relative to the initial panel. Its three-digit IDs and prefixes had
  appeared as keys in an older transit study. This was a numerical
  replication by the same project using the same grammar. The
  [initial manifest](../research/cog-to-cogs/adaptation/access/freeze.jsonl)
  and [replication manifest](../research/cog-to-cogs/adaptation/access/replication.jsonl)
  were fixed before their respective runs.
- **Scoring.** Free replies used greedy decoding with a 24-token limit.
  The reply had to stop and match the reference exactly after trimming
  outer whitespace. Candidate scores include the hour, colon, minutes
  and stop token. External procedures were graded separately.
- **Uncertainty.** The paired 95% intervals use 10,000 resamples of
  whole sets of numbers within four groups: same or different hours,
  crossed with the presence or absence of a `:00` or `:30` time before
  duplication. All related questions travel together. These are
  descriptive intervals with no adjustment for multiple comparisons.
- **Numerical checks.** A separate computation reproduced all four
  token scores for each of 1,824 candidate sequences per experiment.
  Uncached single-question replay changed 18/1,064 and 22/1,152 free
  replies. In the audited short prose and bus-first comparisons there
  were no changes initially; one correct answer in each format became
  wrong on replication. The original batched grades stand. See the
  [two changed replies](../research/cog-to-cogs/adaptation/access/CASEBOOK.md#numerical-replay).
- **Evidence.** The [initial ledger](../research/cog-to-cogs/adaptation/access/records/records.sha256)
  and [replication ledger](../research/cog-to-cogs/adaptation/access/replication/records.sha256)
  cover 15,936 free replies and 43,776 scored continuations plus the
  numerical replays. The [offline commands](../research/cog-to-cogs/adaptation/access/REPRODUCE.md)
  regenerate the grades and tables from those records using Python's
  standard library. No model download is needed to check this report.
