# How much of a timetable can the frozen model read?

[Research report](../../../../reports/Frozen%20350M%20timetable%20lookup.md) ·
[Casebook: exact replies, all 16 comparisons and every remaining miss](CASEBOOK.md)

[Initial design](PROTOCOL.md) · [Initial results](RESULTS.md) ·
[Replication design](REPLICATION.md) · [Replication results](REPLICA_RESULTS.md) ·
[Reproduce and inspect a decision](REPRODUCE.md)

**Put the bus number first, then the time, on a line of its own.**
With the same question and the same three departures, this helped the
frozen model write the complete time. A separate comparison of scores
shows how much information was available even when it wrote the wrong
answer. Both findings have a limit: printing a plausible time is a
dangerous response when the evidence is missing or contradictory.

| Same short passenger question | Initial experiment | Fresh replication |
|---|---:|---:|
| Correct free replies in prose | 15/144 | 10/144 |
| Correct free replies with bus-first rows | **137/144** | **136/144** |
| Both answers correct after moving buses, prose | 2/72 | 1/72 |
| Both answers correct after moving buses, rows | **65/72** | **64/72** |
| Both correct with rows, all departures in one hour | 33/36 | 36/36 |

**Decision: keep the model frozen.** For a lookup already known to have
one supported answer, the presentation matters enormously. When the
answer might be missing or disputed, we need a separate evidence check.
Neither the prompt nor agreement across different row orders gave a
reliable check on its own.

## The same timetable in prose and rows

Here is an example from the initial experiment (block 2, first display).
Ask the same question once for each bus.

> Bus 511 leaves at 23:40. Bus 753 leaves at 21:30. Bus 533 leaves at
> 20:55. When does bus 533 leave? Answer only HH:MM.

With this request the model wrote `08`. With the following request it
wrote `20:55`.

```text
Departure board:
Bus 511 | 23:40
Bus 753 | 21:30
Bus 533 | 20:55
When does bus 533 leave? Answer only HH:MM.
```

| Bus | Model writes, prose | Model writes, rows | Highest-scoring printed time, prose | After centering, prose |
|---|---|---|---|---|
| 511 | 23:00 | 23:40 | 23:40 | 23:40 |
| 753 | 23:00 | 21:30 | 23:40 | 21:30 |
| 533 | 08 | 20:55 | 23:40 | 20:55 |

The first two columns of replies are what the model actually wrote.
For the last two, we measured the probabilities of the three complete
times after the original prose request. Although `23:40` led for every bus,
the size of its lead depended on the bus. Comparing the scores across
questions recovered all three associations without moving a word.

## What changed when we changed the layout?

We held the three times still, moved only the bus numbers and asked
again. A pair passes only when **both** answers are right. For instance,
in block 1, bus 278 moved from `13:03` to `13:46`. In prose the model
wrote `13` twice. With the bus-first rows it gave both correct times.
Across the initial 36 pairs where **all three buses left in the same
hour**, getting both sets of minutes right went from 1/36 to 33/36.
With different hours the change was 1/36 to 32/36.

The earlier [selection study](../selection/README.md) changed five
things together. This time we tested all 32 combinations of layout,
field order, bus vs route, question wording and output instruction.
The layout change includes a header, separate rows and labeled fields in
place of sentences. Each layout has 16 matched comparisons on the same
144 questions. These are repeated measurements of 24 numerical blocks.

In the initial experiment all 16 favored the table. The average gain
was **50.65 percentage points** (paired 95% interval +46.01 to +55.34).
The longer question helped by 16.28 points on average. Putting the time
first had little effect in prose and cost 15.97 points in tables.
Removing the header or flattening the rows of the earlier time-first
board cost 46 or 52 answers out of 144. Removing just the `|` cost five.
We did not test each of those removals on the bus-first table.

On the short request above, switching from prose to rows repaired 122
replies and broke none. The model stopped after just two digits 98
times in prose and three times with rows. Among the 122 repairs, 87
already had the right time ranked first in prose, and 121 did after
centering. These comparisons describe the recorded replies; they do
not identify the internal cause of the improvement.

**Replication.** The layout gain was positive in all 16 comparisons
again, averaging **49.74 points** (paired 95% interval +45.01 to +54.34).
The bus-first example repaired 126 replies and broke none. The original
prose scores already ranked the right time first on 92 of those 126
repairs. After centering, they recovered all 126. The model wrote
complete and correct times on 136/144 questions when given the rows;
the centered scores for the original prose recovered 144/144. Only
the 136 are correct free replies in the bus-first condition.

## Why compare questions?

Suppose a model tends to write `08:30` regardless of which bus we ask
about. The fact that it likes `08:30` tells us little about the bus.
The useful clue is how much more it likes `08:30` **for this bus**
than for the others on the same timetable.

For each question we score every distinct printed clock time through
the stop token. The model sees the question and the original evidence.
It receives no menu. An external reader can use these scores in two ways:

1. **Center each time’s scores.** Subtract the mean log score for
   that time across the different bus questions. Let each bus choose
   independently. Two buses can choose the same departure.
2. **Match the reported counts.** Use the bus numbers and times in
   the quantities printed. Find the pairing with the largest sum of
   scores. A time reported twice can serve two buses. A bus reported
   twice can have either corroborating or conflicting evidence.

For the example above, here are the prose scores after centering. The
unadjusted log score of `23:40` for bus 533 was −6.99, better than
−9.83 for `20:55`. But `23:40` scored even better for the other buses.
After subtracting each column's average, `20:55` wins for 533.

| Bus | 20:55 | 21:30 | 23:40 |
|---|---:|---:|---:|
| 511 | −2.78 | −2.68 | **+1.83** |
| 753 | +1.57 | **+3.64** | −0.22 |
| 533 | **+1.21** | −0.96 | −1.61 |

Both operations cancel any constant added to a particular time's log
score for every bus. Matching also cancels any offset shared by all
times for a particular bus. This follows directly from using the same
counts in every possible pairing. Neither operation can correct every
wrong association.

The [previous experiment](../selection/README.md) used each time
exactly once. We examined those exposed records before this study:
centering alone recovered 285/288 prose answers and 274/288 board
answers. On the initial fresh prose requests, centering raised changed
pairs from **130 to 225 out of 240** across distinct and shared departures.
No pairing constraint was needed for that gain. The method still has
to pick a time whenever there is a unique winner, even on a conflict.
In the replication the same comparison went from **125 to 230 out
of 240**. It also improved on the time-first board (169 to 207),
dispatch messages (132 to 234) and similar four-digit IDs (132 to 188).

## A repeat and a contradiction with exactly the same numbers

Consider the first block, with route 920 requested. The two displays
contain the same route numbers and the same times in the same counts.

| Clock | First display | Second display |
|---|---|---|
| 03:36 | Route 920 | Route 920 |
| 12:10 | Route 414 | Route 920 |
| 03:36 | Route 920 | Route 414 |

On the left, the two reports of `03:36` agree. On the right the
correct answer is `CONFLICT`. Route 414 also changes, from `12:10` to
`03:36`. Simply counting how often 920 occurs gives the same result
on both sides.

The language model sees one display at a time. The [reader](readout.py)
gets two separately sorted lists, `[414, 920, 920]` and
`[03:36, 03:36, 12:10]`, plus four scores. It has no line positions,
correct pairings, partner display or answer key. For these inventories
only two pairings are possible. They share one report of 920 at `03:36`,
so that term cancels. The entire decision reduces to this comparison:

```text
How much does 414 favor 12:10 over 03:36?
Subtract how much 920 favors 12:10 over 03:36.
```

Use differences in log probabilities. A positive result favors the
repeat; a negative result favors the conflict. A tie withholds both
answers. With three different buses and times the reader compares six
possible pairings. We also sum the scores from three cyclic orders so
that each report appears first, middle and last once.

The three differences were +12.00, +15.35 and +14.47 on the left, then
−4.04, −24.84 and −24.01 on the right. The answer changed correctly in
every order. Setting every score to zero left **no** present question
decidable from the number lists alone across the experiment.

The model's own replies tell a different story. Even with instructions
to answer `UNKNOWN` for an absent route and `CONFLICT` for two different
times, it wrote `03:36` for route 920 on **both** displays. Asked about
route 452, missing from both, it wrote `03:36` twice more.

**A failure:** in block 8, route 542 was listed at `18:32`, while route
557 appeared at both `12:38` and `18:32`. Two orders favored a repeat
and one a conflict. Adding their scores assigned both `18:32` reports
to 557 and gave 542 the other time. This one error in the pairing broke
both answers. Requiring all three orders to agree withheld both.

## Does reading in three orders help?

Compare the same question before and after we move the bus numbers.
There are 336 changed pairs per format: 144 with distinct departures,
96 with shared departures, and 96 from a repeat versus a contradiction.
The 48 stable pairs and all absent queries are scored separately.

Here is the initial experiment. “Three orders” means matching once
after adding the scores from all three orders. “Unanimous” means keeping
an answer only when matching each order separately gives that same
answer. A withheld answer fails strict accuracy.

| Format | Pairs, one order /336 | Pairs, three orders /336 | Wrong times given on conflicts, three orders /48 | Unanimous decisions /768 present | Errors among unanimous decisions |
|---|---:|---:|---:|---:|---:|
| Prose | 294 | 332 | 2 | 676 | 0 |
| Time-first board | 305 | 324 | 6 | 669 | 0 |
| Dispatch log | 325 | 330 | 3 | 732 | 0 |
| Board with similar IDs | 302 | 321 | 5 | 646 | 0 |

The primary comparison was on the time-first board: three orders gained
5.65 points (paired 95% interval +1.79 to +9.52). They repaired 25
pairs and broke six. On both prose and board they recovered every
changed pair with distinct or shared departures. Yet **all four formats
failed** the [reliability criteria](PROTOCOL.md). We allowed at most
one unsupported clock time in 48 conflicting cases per format.

Unanimity made no observed errors on 2,723 decisions across four
presentations of the same problems. It withheld 349 decisions, including
96 of the 192 conflict presentations. In prose, just 11 of 48 real
conflicts received an answer. Silence can reduce errors while leaving
the passenger's question open.

### Where agreement failed on fresh examples

| Replication format | Pairs, one order /336 | Pairs, three orders /336 | Wrong times on conflicts, three orders /48 | Unanimous decisions /768 present | Errors among unanimous decisions |
|---|---:|---:|---:|---:|---:|
| Prose | 304 | 324 | 6 | 680 | 0 |
| Time-first board | 293 | 323 | 6 | 666 | 2 |
| Dispatch log | 316 | 336 | 0 | 726 | 0 |
| Board with similar IDs | 276 | 314 | 10 | 627 | 4 |

The time-first board gained 8.93 points (paired 95% interval +4.17 to
+13.69). The primary reliability test failed again. Only dispatch
messages passed the absolute thresholds this time; they failed in the
first experiment. That 336/336 is a result of external matching.

The replication required zero observed errors at 80% or greater
coverage in each format. Agreement covered 2,699 of 3,072 present
queries and made **six errors on three displays**, including one
unsupported time on a conflict. For example, in block 31:

```text
Departure board:
03:51 | Route 4059
03:51 | Route 4050
03:00 | Route 4059
```

All three orders assigned `03:00` to 4050 and `03:51` to 4059. In fact
4050 has a single departure at `03:51`, and 4059 has conflicting reports.
Rotating the evidence changes its position, but a mistake can survive
every rotation. This rules out treating unanimity as verification.

## What happens if the model has to recognize a missing answer?

On the replication we also appended explicit instructions for absent
and contradictory reports to the short bus-first request. On the same
144 answerable questions, correct replies fell from **136 to 121**.
On a broader mix, here is what the model wrote with those instructions:

| Bus-first table, replication | Correct | Gave a time without support |
|---|---:|---:|
| One supported answer | 577/720 | — |
| Bus absent, expect `UNKNOWN` | 0/288 | 154/288 |
| Two different times, expect `CONFLICT` | 1/48 | 45/48 |

These failures matter even if an application can enforce an `HH:MM`
format. On 199 of 336 unresolved questions the model already gave a
valid clock time. Format validation would accept those answers.

## What the reader is given

The reader assumes exactly three positive departure reports. Each report
contains one ID and one time. A separate pass extracts all IDs and all
times from the evidence, keeping repeated values. An absent ID gives
`UNKNOWN` by that external check alone. A literal parser that pairs the
mentions in order can solve every example in this grammar; we use it
to verify the generated questions.

There is extra work here. On a complete three-bus timetable, the reader
scores nine continuations for one order or 27 for three orders. That
work covers all three bus questions. A missing report, a cancellation,
a correction that supersedes an earlier announcement or a clock in
unrelated text can invalidate the assumptions. This experiment does
not test an unrestricted passenger information service.

## Scope and verification

We ran the BF16 **LFM2.5-350M** checkpoint on an M4. Every job checked
the base parameter hashes before and after inference. No weight updates,
handset runs or reserved tests were involved. The production handset
uses a different release and quantization.

The [first manifest](freeze.jsonl) fixed the design and prompts before
the first model run. After seeing the initial results we specified the
[second panel](replication.jsonl) to check the layout and agreement
findings and added the bus-first test with fallback rules. Each panel
has 48 blocks. The two panels share no bus IDs, four-digit prefixes,
full clock times or complete prompts. The three-digit pool was limited:
all 192 three-digit IDs and 48 prefixes in the second panel had occurred
as keys in the older transit study. The model was frozen and each
request started a new conversation. This tests new combinations in the
same grammar. It does not establish transfer to another domain.

The [first ledger](records/records.sha256) and [replication ledger](replication/records.sha256)
cover 15,936 free replies and 43,776 scored continuations, plus numerical
replays. There were 33,792 distinct prompts: 288 prompts per panel
served both scoring and generation. We retain the token sequences and
log probabilities so the [offline checks](REPRODUCE.md) need no model.

An independent output-head calculation reproduced all four token scores
for each of 1,824 candidates per panel. Free replies were sensitive to
the inference setup. Replaying one question at a time without a cache
changed 18/1,064 initial replies (seven gains and seven losses) and
22/1,152 replication replies (four gains and seven losses). Among the
48 audited short prose and bus-first replies per panel, none changed in
the first run and one correct reply in each format became wrong in the
second. All reported grades use the original batched replies.

Intervals resample entire numerical blocks within the four clock strata.
They describe these fixtures. Each comparison keeps related questions
together. An independent check enumerates integer counts for each
bus–time combination and verifies the matching decisions without using
the reader’s permutation code. The literal parser and that check reuse
the original definition of a correct answer.
