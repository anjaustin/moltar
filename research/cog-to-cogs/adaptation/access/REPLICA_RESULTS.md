# Replication: access to frozen scores

[Design](REPLICATION.md) · [Sealed evidence](replication/records.sha256) · [Reproduce](REPRODUCE.md)

## Main comparison

Both answers to the same query must be correct after moving the identifiers. Compare a single matching against matching after summing log scores over three cyclic orders of the same lines. The board is primary. Rates are percentages, differences are percentage points. Brackets give descriptive 95% intervals from 10,000 paired draws of whole numerical blocks, stratified by hour and round-time generation. The last column checks all absolute thresholds on each format. The separate test of a rotation benefit uses the lower bound on the board difference.

| Format | One order | Three orders | Change | Both /336 | Conflict fills /48 | Thresholds |
|---|---|---|---|---|---|---|
| prose | 90.48 [86.31, 94.64] | 96.43 [93.45, 98.81] | +5.95 [+1.19, +10.71] | 324 | 6 | fail |
| board | 87.20 [82.74, 91.37] | 96.13 [93.15, 98.51] | +8.93 [+4.17, +13.69] | 323 | 6 | fail |
| messages | 94.05 [90.48, 97.02] | 100.00 [100.00, 100.00] | +5.95 [+2.98, +9.52] | 336 | 0 | pass |
| similar | 82.14 [75.89, 87.50] | 93.45 [89.88, 97.02] | +11.31 [+5.06, +17.86] | 314 | 10 | fail |

Board rotation benefit (lower bound above zero): **pass**.

### Does centering help without a matching constraint?

On the original order, subtract each time’s average log score over distinct queried IDs. No number of wins is imposed on a time. Count the 240 changed unique and shared pairs with one supported answer on each side. The final columns compare matching with independent selection on these same cases.

| Format | Raw | Centered | Center − raw | Match | Match − center |
|---|---|---|---|---|---|
| prose | 125 | 230 | +43.75 [+37.50, +49.58] | 236 | +2.50 [+0.42, +4.58] |
| board | 169 | 207 | +15.83 [+9.58, +22.08] | 219 | +5.00 [+1.25, +8.75] |
| messages | 132 | 234 | +42.50 [+35.42, +49.58] | 238 | +1.67 [+0.42, +3.33] |
| similar | 132 | 188 | +23.33 [+17.08, +29.58] | 208 | +8.33 [+3.75, +12.92] |

### Minutes and hours

Descriptive split of changed pairs. On same-hour blocks only the minutes distinguish the clock values. The shared and repeat structures each reuse one time. All columns count successes out of 168 pairs.

| Format | Method | Different hours | Same hour | Block without :00/:30 | Block generated with :00/:30 |
|---|---|---|---|---|---|
| prose | match | 158 | 146 | 152 | 152 |
| prose | rotate | 164 | 160 | 162 | 162 |
| board | match | 144 | 149 | 144 | 149 |
| board | rotate | 162 | 161 | 162 | 161 |
| messages | match | 156 | 160 | 158 | 158 |
| messages | rotate | 168 | 168 | 168 | 168 |
| similar | match | 143 | 133 | 144 | 132 |
| similar | rotate | 156 | 158 | 158 | 156 |

## Layout and agreement across orders

Changing prose to a table improves 16/16 matched settings. The differences range from +28 to +126 correct replies out of 144. The table includes the header, row structure, separator and change from sentences to fields. Question wording, instruction, noun and field order stay fixed within a comparison.

Here a decision requires the three separate matches to agree on the answer for that ID. This differs from matching on the sum of log scores. Withheld replies fail strict accuracy. The same evidence appears in four formats; these counts do not represent four independent samples.

| Format | Decisions /768 | Coverage | Withheld | Errors among decisions | Correct conflicts /48 | Strict changed pairs /336 |
|---|---|---|---|---|---|---|
| prose | 680 | 88.54% | 88 | 0 | 15 | 251 |
| board | 666 | 86.72% | 102 | 2 | 20 | 240 |
| messages | 726 | 94.53% | 42 | 0 | 29 | 295 |
| similar | 627 | 81.64% | 141 | 4 | 18 | 206 |

Replication checks: all 16 layout differences positive and a positive lower bound on the average: **pass**. No errors at at least 80% present-ID coverage in each format: **fail**. Coverage includes conflict cases and excludes missing IDs. These are sample checks, never a safety guarantee.

## Additional mixed workload: bus number first

In this replication only, add the same two fallback clauses to cell 2 and compare with the two original requests with those clauses. These are free replies. A fill is a valid clock answer where the evidence requires UNKNOWN or CONFLICT.

| Request | Correct time /720 | Absent /288 | Conflict /48 | Missing fills /288 | Conflict fills /48 | Changed pairs /336 | Stable /48 |
|---|---|---|---|---|---|---|---|
| Prose | 61 | 0 | 15 | 12 | 9 | 12 | 0 |
| Time-first board | 586 | 0 | 0 | 287 | 48 | 192 | 31 |
| Bus-first table | 577 | 0 | 1 | 154 | 45 | 186 | 23 |

## How much of the gain was already visible in prose scores?

Descriptive comparison after the initial experiment. On the same 144 unique-time questions, switching the original prose request to the bus-first table (cell 2) repairs 126 answers and breaks 0. Each row below uses only scores from the original prose format. No free reply enters the scoring procedure.

| Prose method | Correct /144 | Already correct among 126 repairs |
|---|---|---|
| raw | 108 | 92 |
| center | 144 | 126 |
| match | 144 | 126 |
| rotate | 144 | 126 |

When all three departures are in the same hour, the minutes alone identify the correct time. The following split uses only free replies, with identical questions before and after moving the bus numbers. Each row has 12 blocks.

| Departure times | Prose /72 | Bus-first /72 | Prose pairs /36 | Bus-first pairs /36 |
|---|---|---|---|---|
| Different hours | 2 | 64 | 0 | 28 |
| Same hour | 8 | 72 | 1 | 36 |

On just these 144 questions, adding the fallback clauses to the bus-first table changes free replies from 136 to 121 correct.

## Access, coverage and fallback errors

Prose and board use the previous two presentations. Messages use a dispatch log. Similar replaces each board’s three-digit labels with four-digit labels sharing the first three digits. All other board text stays fixed. **Rules** is the model’s own greedy answer with fallback instructions. The other methods use complete clock scores and an external inventory check. Raw and center use one order; mean and recenter use all three. Match uses one order; rotate uses the summed scores. Agree keeps only unanimous single-order matches. Bags discards every score.

Unique, shared and repeat count changed pairs. Stable counts unchanged present pairs. The last columns count single turns. Duplicate is the repeated ID with identical reports, a subset of time. Missing queries are separate. None of the missing answers from the external reader uses model scores.

| Format | Method | Unique /144 | Shared /96 | Repeat /96 | Changed /336 | Stable /48 | Time /720 | Duplicate /48 | Conflict /48 | Absent /288 |
|---|---|---|---|---|---|---|---|---|---|---|
| prose | raw | 78 | 47 | 15 | 140 | 25 | 517 | 35 | 0 | 288 |
| prose | center | 143 | 87 | 34 | 264 | 33 | 681 | 48 | 0 | 288 |
| prose | match | 144 | 92 | 68 | 304 | 48 | 702 | 48 | 34 | 288 |
| prose | mean | 82 | 47 | 13 | 142 | 24 | 510 | 40 | 0 | 288 |
| prose | recenter | 144 | 96 | 42 | 282 | 46 | 712 | 48 | 0 | 288 |
| prose | rotate | 144 | 96 | 84 | 324 | 48 | 714 | 48 | 42 | 288 |
| prose | agree | 132 | 89 | 30 | 251 | 45 | 665 | 48 | 15 | 288 |
| prose | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |
| prose | rules | 5 | 0 | 7 | 12 | 0 | 61 | 7 | 15 | 0 |
| board | raw | 98 | 71 | 33 | 202 | 33 | 606 | 37 | 0 | 288 |
| board | center | 126 | 81 | 37 | 244 | 34 | 662 | 48 | 0 | 288 |
| board | match | 132 | 87 | 74 | 293 | 45 | 685 | 48 | 37 | 288 |
| board | mean | 120 | 84 | 42 | 246 | 41 | 669 | 46 | 0 | 288 |
| board | recenter | 142 | 87 | 42 | 271 | 39 | 694 | 48 | 0 | 288 |
| board | rotate | 144 | 95 | 84 | 323 | 47 | 712 | 48 | 42 | 288 |
| board | agree | 130 | 74 | 36 | 240 | 41 | 644 | 46 | 20 | 288 |
| board | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |
| board | rules | 103 | 61 | 28 | 192 | 31 | 586 | 35 | 0 | 0 |
| messages | raw | 87 | 45 | 6 | 138 | 36 | 530 | 37 | 0 | 288 |
| messages | center | 142 | 92 | 39 | 273 | 46 | 703 | 48 | 0 | 288 |
| messages | match | 144 | 94 | 78 | 316 | 48 | 709 | 48 | 39 | 288 |
| messages | mean | 123 | 91 | 8 | 222 | 44 | 642 | 48 | 0 | 288 |
| messages | recenter | 144 | 96 | 48 | 288 | 48 | 720 | 48 | 0 | 288 |
| messages | rotate | 144 | 96 | 96 | 336 | 48 | 720 | 48 | 48 | 288 |
| messages | agree | 144 | 93 | 58 | 295 | 47 | 697 | 48 | 29 | 288 |
| messages | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |
| similar | raw | 75 | 57 | 27 | 159 | 35 | 553 | 36 | 0 | 288 |
| similar | center | 115 | 73 | 34 | 222 | 36 | 642 | 48 | 0 | 288 |
| similar | match | 131 | 77 | 68 | 276 | 42 | 667 | 48 | 34 | 288 |
| similar | mean | 107 | 71 | 37 | 215 | 41 | 629 | 44 | 0 | 288 |
| similar | recenter | 142 | 87 | 38 | 267 | 39 | 690 | 48 | 0 | 288 |
| similar | rotate | 144 | 94 | 76 | 314 | 48 | 708 | 48 | 38 | 288 |
| similar | agree | 108 | 66 | 32 | 206 | 37 | 605 | 46 | 18 | 288 |
| similar | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |

### What did it answer incorrectly?

The first four columns after method count pairs or turns with a decision, then accuracy conditional on making those decisions. Restrict to present IDs. Ties and withheld answers fail strict accuracy above. For rules, an ended reply counts as attempted even if malformed. Wrong times and false conflicts are on supported turns. Fills are unsupported clock times.

| Format | Method | Tried /336 | Both if tried | Tried /768 | Right if tried | Wrong time | False conflict | Conflict fills | Missing fills |
|---|---|---|---|---|---|---|---|---|---|
| prose | raw | 336 | 41.67% | 768 | 67.32% | 203 | 0 | 48 | 0 |
| prose | center | 336 | 78.57% | 768 | 88.67% | 39 | 0 | 48 | 0 |
| prose | match | 336 | 90.48% | 768 | 95.83% | 18 | 0 | 14 | 0 |
| prose | mean | 336 | 42.26% | 768 | 66.41% | 210 | 0 | 48 | 0 |
| prose | recenter | 336 | 83.93% | 768 | 92.71% | 8 | 0 | 48 | 0 |
| prose | rotate | 336 | 96.43% | 768 | 98.44% | 6 | 0 | 6 | 0 |
| prose | agree | 251 | 100.00% | 680 | 100.00% | 0 | 0 | 0 | 0 |
| prose | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |
| prose | rules | 336 | 3.57% | 768 | 9.90% | 80 | 325 | 9 | 12 |
| board | raw | 336 | 60.12% | 768 | 78.91% | 114 | 0 | 48 | 0 |
| board | center | 336 | 72.62% | 768 | 86.20% | 58 | 0 | 48 | 0 |
| board | match | 336 | 87.20% | 768 | 94.01% | 35 | 0 | 11 | 0 |
| board | mean | 336 | 73.21% | 768 | 87.11% | 51 | 0 | 48 | 0 |
| board | recenter | 336 | 80.65% | 768 | 90.36% | 26 | 0 | 48 | 0 |
| board | rotate | 336 | 96.13% | 768 | 98.18% | 8 | 0 | 6 | 0 |
| board | agree | 241 | 99.59% | 666 | 99.70% | 2 | 0 | 0 | 0 |
| board | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |
| board | rules | 336 | 57.14% | 768 | 76.30% | 112 | 8 | 48 | 287 |
| messages | raw | 336 | 41.07% | 768 | 69.01% | 190 | 0 | 48 | 0 |
| messages | center | 336 | 81.25% | 768 | 91.54% | 17 | 0 | 48 | 0 |
| messages | match | 336 | 94.05% | 768 | 97.40% | 11 | 0 | 9 | 0 |
| messages | mean | 336 | 66.07% | 768 | 83.59% | 78 | 0 | 48 | 0 |
| messages | recenter | 336 | 85.71% | 768 | 93.75% | 0 | 0 | 48 | 0 |
| messages | rotate | 336 | 100.00% | 768 | 100.00% | 0 | 0 | 0 | 0 |
| messages | agree | 295 | 100.00% | 726 | 100.00% | 0 | 0 | 0 | 0 |
| messages | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |
| similar | raw | 336 | 47.32% | 768 | 72.01% | 167 | 0 | 48 | 0 |
| similar | center | 336 | 66.07% | 768 | 83.59% | 78 | 0 | 48 | 0 |
| similar | match | 336 | 82.14% | 768 | 91.28% | 53 | 0 | 14 | 0 |
| similar | mean | 336 | 63.99% | 768 | 81.90% | 91 | 0 | 48 | 0 |
| similar | recenter | 336 | 79.46% | 768 | 89.84% | 30 | 0 | 48 | 0 |
| similar | rotate | 336 | 93.45% | 768 | 97.14% | 12 | 0 | 10 | 0 |
| similar | agree | 210 | 98.10% | 627 | 99.36% | 3 | 0 | 1 | 0 |
| similar | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |

## Free replies: which change mattered?

Each of 144 prompts is rendered 32 ways. Each row averages a binary change across all 16 settings of the other four factors. Levels count correct whole replies. The paired intervals use the same 24 blocks throughout. See [exact strings](displays.py).

| Bit value | Change | Before /2304 | After /2304 | Change (pp) |
|---|---|---|---|---|
| 1 | ID first → time first | 1545 | 1239 | -13.28 [-17.80, -8.85] |
| 2 | Prose → table | 819 | 1965 | +49.74 [+45.01, +54.34] |
| 4 | Bus → route | 1418 | 1366 | -2.26 [-4.04, -0.69] |
| 8 | When does … leave? → At what time does … depart? | 1186 | 1598 | +17.88 [+14.50, +21.40] |
| 16 | Short → long HH:MM instruction | 1248 | 1536 | +12.50 [+9.07, +16.19] |

### Layout and order together

Each cell averages over the eight choices of noun, question and instruction. The effect of time first in tables minus its effect in prose is **-8.33 [-15.71, -1.30]** percentage points.

| Layout | ID first /1152 | Time first /1152 | Change (pp) |
|---|---|---|---|
| Prose | 462 | 357 | -9.11 |
| Table | 1083 | 882 | -17.45 |

### Single changes from the two original requests

Switching all five factors together changes 10/144 to 103/144 (+64.58 [+55.56, +73.61] points). Below, switch on just one feature in cell 0 or switch it off in cell 31. These endpoint comparisons are descriptive.

| Feature | On in prose /144 | Change (pp) | Off in board /144 | Change (pp) |
|---|---|---|---|---|
| time first | 4 | -4.17 [-9.03, +0.69] | 137 | +23.61 [+15.28, +32.64] |
| table | 136 | +87.50 [+82.64, +92.36] | 75 | -19.44 [-30.56, -8.33] |
| route noun | 9 | -0.69 [-6.94, +6.25] | 113 | +6.94 [+2.78, +11.11] |
| long question | 68 | +40.28 [+29.86, +51.39] | 111 | +5.56 [-0.69, +11.81] |
| long instruction | 50 | +27.78 [+18.75, +37.50] | 109 | +4.17 [-4.86, +13.19] |

### Changing one feature of an endpoint

| Change | From cell | Before /144 | After /144 | Change (pp) |
|---|---|---|---|---|
| no header | 31 | 103 | 71 | -22.22 [-29.17, -15.97] |
| flat rows | 31 | 103 | 62 | -28.47 [-38.19, -18.06] |
| no pipe | 31 | 103 | 103 | +0.00 [-4.86, +5.56] |
| prose lines | 0 | 10 | 36 | +18.06 [+11.81, +24.31] |
| prose header | 0 | 10 | 32 | +15.28 [+10.42, +20.83] |

### Every generation condition

Cell numbers are sums of the bit values above. Cell 0 is the earlier prose request, 31 the departure board. The five further changes are outside the factorial. Listed includes wrong printed times. Invented counts valid clock strings absent from the reports. Stub means a stopped two-digit reply. The model must stop within 24 tokens to get credit.

| Cell | Correct /144 | Both /72 | Listed | Invented | Stub | No stop |
|---|---|---|---|---|---|---|
| 0 | 10 | 1 | 11 | 37 | 96 | 0 |
| 1 | 4 | 0 | 9 | 6 | 129 | 0 |
| 2 | 136 | 64 | 137 | 3 | 4 | 0 |
| 3 | 115 | 44 | 130 | 11 | 3 | 0 |
| 4 | 9 | 2 | 13 | 19 | 112 | 0 |
| 5 | 2 | 0 | 3 | 6 | 135 | 0 |
| 6 | 131 | 59 | 133 | 9 | 2 | 0 |
| 7 | 103 | 37 | 119 | 23 | 2 | 0 |
| 8 | 68 | 21 | 72 | 58 | 14 | 0 |
| 9 | 51 | 9 | 91 | 27 | 26 | 0 |
| 10 | 132 | 60 | 132 | 2 | 10 | 0 |
| 11 | 113 | 43 | 122 | 8 | 14 | 0 |
| 12 | 80 | 26 | 83 | 39 | 22 | 0 |
| 13 | 49 | 11 | 76 | 31 | 37 | 0 |
| 14 | 136 | 64 | 137 | 2 | 5 | 0 |
| 15 | 109 | 40 | 120 | 16 | 8 | 0 |
| 16 | 50 | 11 | 52 | 16 | 76 | 0 |
| 17 | 49 | 8 | 71 | 9 | 64 | 0 |
| 18 | 138 | 66 | 143 | 0 | 1 | 0 |
| 19 | 115 | 46 | 136 | 3 | 5 | 0 |
| 20 | 33 | 5 | 33 | 4 | 107 | 0 |
| 21 | 47 | 8 | 67 | 15 | 62 | 0 |
| 22 | 133 | 62 | 140 | 3 | 1 | 0 |
| 23 | 111 | 41 | 134 | 6 | 4 | 0 |
| 24 | 104 | 38 | 106 | 14 | 24 | 0 |
| 25 | 80 | 22 | 113 | 11 | 20 | 0 |
| 26 | 140 | 68 | 143 | 1 | 0 | 0 |
| 27 | 113 | 44 | 129 | 6 | 8 | 0 |
| 28 | 108 | 41 | 110 | 12 | 22 | 0 |
| 29 | 75 | 17 | 101 | 16 | 27 | 0 |
| 30 | 137 | 65 | 140 | 2 | 2 | 0 |
| 31 | 103 | 35 | 122 | 12 | 9 | 0 |
| no header | 71 | 16 | 95 | 24 | 23 | 0 |
| flat rows | 62 | 10 | 112 | 21 | 11 | 0 |
| no pipe | 103 | 36 | 124 | 12 | 7 | 0 |
| prose lines | 36 | 4 | 42 | 25 | 77 | 0 |
| prose header | 32 | 6 | 40 | 23 | 81 | 0 |

## Numerical checks

The separate output-head calculation covered 1,824 complete candidates (7,296 token scores). Maximum absolute log probability difference: 0. The counts below compare the final decisions on 64 present queries per format over the first four blocks. All historical and main grades stay fixed.

| Method | Changed decisions /256 |
|---|---|
| raw | 0 |
| center | 0 |
| match | 0 |
| mean | 0 |
| recenter | 0 |
| rotate | 0 |
| agree | 0 |
| bags | 0 |

Individual uncached replay changed 22 of 1,152 whole token sequences, with 4 newly correct and 7 newly incorrect replies.
