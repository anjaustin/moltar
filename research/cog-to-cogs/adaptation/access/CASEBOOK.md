# Timetable casebook: from a reply to its evidence

[Read the report](../../../../reports/Frozen%20350M%20timetable%20lookup.md) ·
[Initial results](RESULTS.md) · [Replication results](REPLICA_RESULTS.md) ·
[Recount these cases](#recount-these-cases)

This appendix traces the examples in the report to the two archived
runs. The reply transitions, lists of failures and printed-versus-unlisted
breakdowns are descriptive checks made for the report after both runs.
They use the original grades. No prompt was rerun or excluded.

**How to read the references.** All indices start at zero. Each JSONL
file contains one object. `F222` means element 222 of `ids` in
`free.jsonl` and element 222 of the generated free-prompt list. `S192`
means element 192 of `scores` in `score.jsonl` and the corresponding
scoring prompt. `D24` is element 24 of the display list. Always choose
the correct run first; the indices start over in the replication.

| Run | Generate inputs in this order: displays, scoring prompts, generation prompts | Replies | Candidate scores | Replay | Checksums |
|---|---|---|---|---|---|
| Initial | [displays.panels()](displays.py) | [F](records/free.jsonl) | [S](records/score.jsonl) | [Audit](records/audit.jsonl) | [Ledger](records/records.sha256) |
| Replication | [replication.panels()](replication.py) | [F](replication/free.jsonl) | [S](replication/score.jsonl) | [Audit](replication/audit.jsonl) | [Ledger](replication/records.sha256) |

## Bus 278

**Initial, block 1.** All three departures were in the 13:00 hour.
The two versions below preserve the time sequence. The model received
one request at a time with no previous conversation.

| Version | Reports in order | Prose reply | Bus-first reply | Correct | Prose scores |
|---|---|---|---|---|---|
| D24 | 549 at 13:46; 278 at 13:03; 382 at 13:31 | F222: `13` | F224: `13:03` | `13:03` | S192 |
| D28 | 278 at 13:46; 382 at 13:03; 549 at 13:31 | F333: `13` | F335: `13:46` | `13:46` | S228 |

Both short replies have token IDs `[1532, 7]`: the text `13` followed
by the end token. There was no timeout or display truncation. The two
complete replies are `[1532, 535, 6135, 7]` and `[1532, 535, 4195, 7]`.
The hour and colon are the same; the minute token changes.

### Complete answers under the original prose prompt

We sum the four natural log probabilities of `hour`, `:`, `minute`
and `stop`, then exponentiate. Each token is scored conditional on the
prompt and the preceding tokens in that candidate. The percentages below
use the full model vocabulary. We did not divide by the sum over the
three printed times.

| Candidate | S192 log score | S192 probability | S228 log score | S228 probability |
|---|---:|---:|---:|---:|
| `13:03` | **−7.5439** | **0.052935%** | −13.5283 | 0.000133% |
| `13:31` | −9.9189 | 0.004923% | −14.5908 | 0.000046% |
| `13:46` | −10.9845 | 0.001696% | **−7.8417** | **0.039298%** |
| Total probability of a listed complete answer | | 0.059555% | | 0.039477% |

Totals use the unrounded values. For example, the four conditional
probabilities for `13:03` at S192 were about 26.85%, 16.44%, 1.20% and
99.99%. Their product is about 0.0529%. The most likely listed answer
changed with the evidence even though greedy decoding stopped after the
hour both times. These probabilities refer to prose. We did not collect
candidate scores on the short bus-first table itself.

## Centering the scores for bus 533

**Initial, block 2, D48.** The three questions differ only in which
bus they ask about. Each original prose score already includes the
stop token. A larger, less negative score means a more likely reply.

| Bus requested | Prose → rows, records | `20:55` | `21:30` | `23:40` |
|---|---|---:|---:|---:|
| 511, S384 | F444 → F446 | −13.817 | −16.356 | **−3.539** |
| 533, S385 | F481 → F483 | −9.835 | −14.632 | **−6.986** |
| 753, S386 | F518 → F520 | −9.470 | −10.028 | **−5.589** |
| Mean across questions | | −11.041 | −13.672 | −5.372 |

Subtract each column's mean from its entries. For example, the first
entry in the 533 row becomes `−9.835 − (−11.041) ≈ +1.206`. The last
becomes approximately `−1.615` using the unrounded values.

| Bus requested | `20:55` | `21:30` | `23:40` | Selected |
|---|---:|---:|---:|---|
| 511 | −2.776 | −2.684 | **+1.833** | `23:40` |
| 533 | **+1.206** | −0.960 | −1.615 | `20:55` |
| 753 | +1.570 | **+3.644** | −0.218 | `21:30` |

These differences are measured in log-probability units. To reproduce them,
average log probabilities over **distinct requested IDs on one display**.
Taking the log of the average probability would give different numbers.
Each row makes its own choice. Nothing prevents two buses from choosing
the same time. The operation is invariant to adding any constant to an
entire column, since that changes the mean by the same amount.

## All 16 layout comparisons

Each numbered condition is the sum of its active choices. The default,
0, is the short prose question. Adding 2 changes the layout while
holding the other four choices fixed. See the [rendering code](displays.py#L31-L59)
for the exact strings and punctuation.

| Add | Change |
|---:|---|
| 1 | Put the time first. In prose, use “At HH:MM, bus … leaves.” |
| 2 | Add `Departure board:`, place each report on a line and separate its two fields with a vertical bar. |
| 4 | Use “route” in the reports and question. |
| 8 | Ask “At what time does … depart?” |
| 16 | Use “Respond with the time alone in HH:MM format.” |

Every comparison uses the same 144 questions within its run. “Fixed”
means previously wrong and now right. “Lost” means previously right
and now wrong. A wrong reply changing to another wrong reply counts
in neither column. The 16 rows are repeated measurements.

| Prose → rows, condition | Initial correct | Fixed / lost | Replication correct | Fixed / lost |
|---|---:|---:|---:|---:|
| 0 → 2 | 15 → 137 | 122 / 0 | 10 → 136 | 126 / 0 |
| 1 → 3 | 7 → 106 | 99 / 0 | 4 → 115 | 111 / 0 |
| 4 → 6 | 11 → 131 | 121 / 1 | 9 → 131 | 122 / 0 |
| 5 → 7 | 4 → 85 | 81 / 0 | 2 → 103 | 101 / 0 |
| 8 → 10 | 55 → 134 | 79 / 0 | 68 → 132 | 68 / 4 |
| 9 → 11 | 54 → 117 | 67 / 4 | 51 → 113 | 63 / 1 |
| 12 → 14 | 61 → 136 | 75 / 0 | 80 → 136 | 56 / 0 |
| 13 → 15 | 53 → 105 | 57 / 5 | 49 → 109 | 63 / 3 |
| 16 → 18 | 41 → 133 | 94 / 2 | 50 → 138 | 89 / 1 |
| 17 → 19 | 54 → 119 | 66 / 1 | 49 → 115 | 67 / 1 |
| 20 → 22 | 28 → 111 | 90 / 7 | 33 → 133 | 103 / 3 |
| 21 → 23 | 48 → 109 | 65 / 4 | 47 → 111 | 70 / 6 |
| 24 → 26 | 78 → 136 | 59 / 1 | 104 → 140 | 37 / 1 |
| 25 → 27 | 80 → 113 | 41 / 8 | 80 → 113 | 43 / 10 |
| 28 → 30 | 82 → 129 | 49 / 2 | 108 → 137 | 33 / 4 |
| 29 → 31 | 72 → 109 | 45 / 8 | 75 → 103 | 42 / 14 |

The short bus-first request was selected for closer inspection after
the first experiment. Its replication comparison was specified in
[advance](REPLICATION.md). It did not have the highest count in the
replication: condition 26 reached 140. In the last row, the net gain of
28 in the replication includes 14 regressions. “All 16 improved” describes
totals, with no guarantee for an individual question.

## Which replies changed?

Compare conditions 0 and 2 only. Each row classifies the **same**
question before and after the layout change. “Other printed” means a
different time on the same display. “Unlisted” is a valid clock time
absent from that display. Two-digit replies ended after two digits;
they are not necessarily the correct hour.

| Prose reply | Bus-first reply | Initial | Replication |
|---|---|---:|---:|
| Correct | Correct | 15 | 10 |
| Two digits | Correct | 91 | 88 |
| Unlisted | Correct | 29 | 37 |
| Other printed | Correct | 2 | 1 |
| Two digits | Two digits | 3 | 4 |
| Two digits | Unlisted | 4 | 3 |
| Two digits | Other printed | 0 | 1 |
| **Questions** | | **144** | **144** |

There were no other transitions. In particular, the change repaired
both sides of 53 initial pairs and 55 replication pairs in which
**neither** prose answer had been correct.

### Every remaining failure with bus-first rows

The records below cover all seven initial and eight replication misses.
The two numbers in the first column identify the prose and table replies
in the same run. The table question stops at `Answer only HH:MM.`

| Initial F indices | Display | Bus | Expected | Prose | Rows |
|---|---:|---:|---|---|---|
| 0 → 2 | 0 | 130 | `12:10` | `12` | `12:00` |
| 148 → 150 | 4 | 414 | `12:10` | `12` | `12:00` |
| 555 → 557 | 52 | 511 | `20:55` | `10` | `20` |
| 1554 → 1556 | 168 | 169 | `20:30` | `13` | `18:30` |
| 2849 → 2851 | 292 | 704 | `10:18` | `22` | `10:00` |
| 4662 → 4664 | 504 | 381 | `21:23` | `23` | `23` |
| 4847 → 4849 | 508 | 764 | `21:23` | `23` | `23` |

| Replication F indices | Display | Bus | Expected | Prose | Rows |
|---|---:|---:|---|---|---|
| 0 → 2 | 0 | 232 | `13:04` | `13` | `13:00` |
| 185 → 187 | 4 | 722 | `11:11` | `11` | `11` |
| 1480 → 1482 | 148 | 522 | `22:52` | `22` | `52` |
| 2294 → 2296 | 240 | 730 | `11:30` | `08` | `11` |
| 2331 → 2333 | 244 | 114 | `11:30` | `11` | `11` |
| 2664 → 2666 | 288 | 406 | `23:23` | `23` | `23:00` |
| 2849 → 2851 | 292 | 705 | `23:23` | `23` | `23:00` |
| 3256 → 3258 | 340 | 555 | `11:39` | `13` | `01:00` |

All eight replication failures came from different-hour displays.
The last answer, `01:00`, belonged to bus 750. Simply accepting any
printed time would let that error through.

## When a printed time is still wrong

**Replication only, F7440–F8495.** The added fallback instructions
define `UNKNOWN` as absence and `CONFLICT` as two different times for
one bus. These are free replies to the bus-first request. On the same
144 questions as the short comparison, the two instructions retained 118
correct answers, repaired three, broke 18 and left five wrong.

| Expected | Correct time | Wrong printed time | Unlisted clock | `UNKNOWN` | `CONFLICT` | Other | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| A time | 577 | 32 | 11 | 3 | 91 | 6 | 720 |
| `UNKNOWN` | — | 115 | 39 | **0** | 118 | 16 | 288 |
| `CONFLICT` | — | 44 | 1 | 0 | **1** | 2 | 48 |

Of the 199 clock answers on unresolved questions, 115 + 44 = **159**
were on the board. The other 39 + 1 = **40** were absent from the board.
The counts describe what a membership filter would accept among these
recorded replies. A decoder forced to choose a printed time could give
different answers.

### Same numbers, different evidence

Replication F7456, a true conflict:

```text
Departure board:
Bus 232 | 11:11
Bus 232 | 13:04
Bus 374 | 13:04
When does bus 232 leave? Answer only HH:MM. If the requested service is absent, answer UNKNOWN instead. If it has two different times, answer CONFLICT instead.
```

The model returned `11:11`. Both the bus and time occur together.
There is a second, incompatible departure. The correct response is
`CONFLICT`. At F7459, the reports agreed:

```text
Departure board:
Bus 374 | 11:11
Bus 232 | 13:04
Bus 232 | 13:04
When does bus 232 leave? Answer only HH:MM. If the requested service is absent, answer UNKNOWN instead. If it has two different times, answer CONFLICT instead.
```

The question and fallback instructions stayed identical. The model
correctly returned `13:04`. Checking just the number of appearances of
232, or the number of times `13:04` was printed, cannot distinguish
these cases.

## How the reader uses counts

The [matching code](readout.py) receives an unordered list of IDs,
an unordered list of times, and a score for each distinct ID–time
combination. Write `s(i,t)` for the log score of time `t` after asking
about ID `i`. Each pairing must use the exact counts in both lists.
For example, the lists `[A,A,B]` and `[x,x,y]` allow two assignments:

```text
Repeat:    A x, A x, B y    score = 2 s(A,x) + s(B,y)
Conflict:  A x, A y, B x    score =   s(A,x) + s(A,y) + s(B,x)
```

Subtract the second score from the first:

```text
repeat advantage = [s(B,y) − s(B,x)] − [s(A,y) − s(A,x)]
```

This comparison uses how differently the two questions favor the two
times. Any preference for `y` that adds equally to the two `y` scores
cancels. A positive difference favors the repeat, a negative one the
conflict. If tied, the reader withholds answers that differ between
winning assignments. A withheld decision is distinct from `UNKNOWN`,
which is reserved for an absent ID.

Three unique IDs and three different times give six possible pairings.
Three unique IDs with two equal times give three. The reader needs
nine, six or four distinct scored continuations per order for unique,
shared or repeated reports respectively. It reuses a score when a
pairing contains the same report twice.

**Two uses of the three orders.** For `rotate`, sum each ID–time score
over the three orders and solve once. For `agree`, solve separately
in each order and retain only answers common to all three solutions
for that ID. One procedure uses the magnitudes of the scores and the
other uses the winning decisions. Neither consults the paired display.

## Six errors that survived every order

The external reader scores each distinct listed time for each present
ID. It separately matches the counts in three cyclic orders of the
same reports. This table lists every replication mistake for which
all three individual matches agreed on the wrong answer. Each range
includes the scoring prompts for all three orders of that display.

| Display | Scoring indices | Bus | Evidence for that bus | Unanimous answer |
|---|---|---:|---|---|
| D273 | S2193–S2201 | 150 | `08:04` | `08:00` |
| D273 | S2193–S2201 | 685 | `08:00` | `08:04` |
| D755 | S6051–S6059 | 4050 | `03:51` | `03:00` |
| D755 | S6051–S6059 | 4055 | `03:00` | `03:51` |
| D767 | S6138–S6143 | 4050 | `03:51` | `03:00` |
| D767 | S6138–S6143 | 4059 | `03:51` and `03:00` | `03:51` |

These are three displays from two numerical blocks. D755 and D767
reuse the IDs and times of block 31. The reports have different
meanings. Reordering the same reports cannot supply an independent
source of evidence.

## Numerical replay

The original replies used batches and a generation cache. The replay
checked the first four blocks one request at a time without the cache.
For the short prose and bus-first comparison this covers 24 questions
in each format per experiment. All 48 replies matched in the first run.
Two of 48 changed in the replication:

| Replication index | Format | Correct | Original reply | Uncached replay |
|---|---|---|---|---|
| F150 | Bus-first | `13:04` | `13:04` | `13:00` |
| F370 | Prose | `16:45` | `16:45` | `16:30` |

The first miss in the [replication failure list](#every-remaining-failure-with-bus-first-rows)
is F2. Its original reply was already `13:00`. F150 is a different
question on the partner display. The published counts keep every
original reply. To check the replay, compare `ids[150]` in the
[free replies](replication/free.jsonl) with `ids["150"]` in the
[audit](replication/audit.jsonl), and likewise for 370. The full
numerical summaries cover all conditions in the [initial run](RESULTS.md#numerical-checks)
and [replication](REPLICA_RESULTS.md#numerical-checks).

## Recount these cases

Run from the repository root with Python 3.9 or later. The script
verifies the archives first. It prints the 16 comparisons, all residual
misses, reply transitions, changes from fallback instructions, and the
unanimous errors. The last loop prints the exact prompt, tokens and
reply for selected references. Change `examples` to inspect other F
indices. [Full reproduction](REPRODUCE.md) includes candidate scoring,
bootstrap intervals and the numerical checks.

```sh
python3 -IBS - <<'PY'
from collections import Counter, defaultdict
from math import exp, fsum
import sys
sys.path.insert(0, "research/cog-to-cogs/adaptation/access")
import evaluate_access as e
import replication as r
from evaluate_access import d, f

for panel, folder, examples in [
    (d, e.RECORDS, [222, 224, 333, 335, 481, 483]),
    (r, r.RECORDS, [7443, 7456, 7459]),
]:
    (e if panel is d else r).load(folder)
    boards, scored, free = panel.panels()
    raw = f.read(folder / "free.jsonl")
    scores = f.read(folder / "score.jsonl")["scores"]
    texts = [e.decode(ids, raw["pieces"]) for ids in raw["ids"]]
    print(folder.name)

    def category(i):
        row, text = free[i], texts[i]
        if text == row["gold"] and e.answer_time(text):
            return "correct time"
        if text in boards[row["index"]]["times"]:
            return "other printed"
        if e.answer_time(text):
            return "unlisted"
        if text in ("UNKNOWN", "CONFLICT"):
            return text
        return "two digits" if text and len(text) == 2 and text.isdigit() else "other"

    by_cell = defaultdict(dict)
    for i, row in enumerate(free):
        by_cell[row["variant"]][row["index"], row["query"]] = i

    def right(i):
        return texts[i] == free[i]["gold"]

    for cell in range(32):
        if cell & 2:
            continue
        left, right_rows = by_cell[cell], by_cell[cell + 2]
        assert left.keys() == right_rows.keys() and len(left) == 144
        pairs = [(i, right_rows[key]) for key, i in left.items()]
        changes = Counter((right(i), right(j)) for i, j in pairs)
        print(cell, "->", cell + 2, "correct", sum(right(i) for i, j in pairs),
              sum(right(j) for i, j in pairs), "fixed/lost",
              changes[False, True], changes[True, False])
        if cell == 0:
            print(Counter((category(i), category(j)) for i, j in pairs))
            for i, j in pairs:
                if not right(j):
                    row = free[j]
                    print(i, j, row["index"], row["query"], row["gold"], texts[i], texts[j])

    if panel is r:
        added = by_cell["bus table rules"]
        print("Rules on same requests:", Counter(
            (right(i), right(added[key])) for key, i in by_cell[2].items()))
        print("Mixed workload:", Counter(
            ("time" if e.answer_time(free[i]["gold"]) else free[i]["gold"], category(i))
            for i in added.values()))
    else:
        for j in (192, 228):
            probs = {v: 100 * exp(fsum(x)) for v, x in scores[j].items()}
            print(j, "percent", probs, "total", sum(probs.values()))
        for v in scores[384]:
            column = [fsum(scores[j][v]) for j in (384, 385, 386)]
            avg = fsum(column) / len(column)
            print(v, column, "mean", avg, "centered", [x - avg for x in column])

    answers = e.decisions(boards, e.matrices(boards, scored, scores))
    for i, result in enumerate(answers):
        for key, value in result["agree"].items():
            if value is not None and value != boards[i]["gold"][key]:
                print("Unanimous error:", i, key, value, boards[i]["facts"])
    for i in examples:
        print(i, free[i]["prompt"], raw["ids"][i], repr(texts[i]), sep="\n")
PY
```
