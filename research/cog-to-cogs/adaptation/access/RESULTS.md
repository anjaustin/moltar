# Initial experiment: access to frozen scores

[Design](PROTOCOL.md) · [Sealed evidence](records/records.sha256) · [Reproduce](REPRODUCE.md)

## Main comparison

Both answers to the same query must be correct after moving the identifiers. Compare a single matching against matching after summing log scores over three cyclic orders of the same lines. The board is primary. Rates are percentages, differences are percentage points. Brackets give descriptive 95% intervals from 10,000 paired draws of whole numerical blocks, stratified by hour and round-time generation. The last column checks all absolute thresholds on each format. The separate test of a rotation benefit uses the lower bound on the board difference.

| Format | One order | Three orders | Change | Both /336 | Conflict fills /48 | Thresholds |
|---|---|---|---|---|---|---|
| prose | 87.50 [82.74, 91.67] | 98.81 [97.02, 100.00] | +11.31 [+6.55, +16.07] | 332 | 2 | fail |
| board | 90.77 [86.61, 94.35] | 96.43 [94.05, 98.81] | +5.65 [+1.79, +9.52] | 324 | 6 | fail |
| messages | 96.73 [94.35, 98.81] | 98.21 [96.43, 100.00] | +1.49 [-0.89, +3.87] | 330 | 3 | fail |
| similar | 89.88 [85.42, 94.05] | 95.54 [92.86, 97.92] | +5.65 [+0.89, +10.71] | 321 | 5 | fail |

Board rotation benefit (lower bound above zero): **pass**.

### Does centering help without a matching constraint?

On the original order, subtract each time’s average log score over distinct queried IDs. No number of wins is imposed on a time. Count the 240 changed unique and shared pairs with one supported answer on each side. The final columns compare matching with independent selection on these same cases.

| Format | Raw | Centered | Center − raw | Match | Match − center |
|---|---|---|---|---|---|
| prose | 130 | 225 | +39.58 [+31.67, +47.92] | 236 | +4.58 [+1.67, +7.50] |
| board | 174 | 205 | +12.92 [+7.92, +18.33] | 219 | +5.83 [+2.08, +9.58] |
| messages | 125 | 231 | +44.17 [+37.92, +50.83] | 237 | +2.50 [+0.83, +4.17] |
| similar | 131 | 196 | +27.08 [+20.42, +33.75] | 218 | +9.17 [+5.83, +12.50] |

### Minutes and hours

Descriptive split of changed pairs. On same-hour blocks only the minutes distinguish the clock values. The shared and repeat structures each reuse one time. All columns count successes out of 168 pairs.

| Format | Method | Different hours | Same hour | Block without :00/:30 | Block generated with :00/:30 |
|---|---|---|---|---|---|
| prose | match | 148 | 146 | 142 | 152 |
| prose | rotate | 164 | 168 | 166 | 166 |
| board | match | 145 | 160 | 152 | 153 |
| board | rotate | 158 | 166 | 164 | 160 |
| messages | match | 157 | 168 | 164 | 161 |
| messages | rotate | 162 | 168 | 166 | 164 |
| similar | match | 148 | 154 | 148 | 154 |
| similar | rotate | 157 | 164 | 159 | 162 |

## Layout and agreement across orders

Changing prose to a table improves 16/16 matched settings. The differences range from +33 to +122 correct replies out of 144. The table includes the header, row structure, separator and change from sentences to fields. Question wording, instruction, noun and field order stay fixed within a comparison.

Here a decision requires the three separate matches to agree on the answer for that ID. This differs from matching on the sum of log scores. Withheld replies fail strict accuracy. The same evidence appears in four formats; these counts do not represent four independent samples.

| Format | Decisions /768 | Coverage | Withheld | Errors among decisions | Correct conflicts /48 | Strict changed pairs /336 |
|---|---|---|---|---|---|---|
| prose | 676 | 88.02% | 92 | 0 | 11 | 250 |
| board | 669 | 87.11% | 99 | 0 | 26 | 242 |
| messages | 732 | 95.31% | 36 | 0 | 32 | 301 |
| similar | 646 | 84.11% | 122 | 0 | 27 | 228 |

## How much of the gain was already visible in prose scores?

Descriptive comparison after the initial experiment. On the same 144 unique-time questions, switching the original prose request to the bus-first table (cell 2) repairs 122 answers and breaks 0. Each row below uses only scores from the original prose format. No free reply enters the scoring procedure.

| Prose method | Correct /144 | Already correct among 122 repairs |
|---|---|---|
| raw | 107 | 87 |
| center | 143 | 121 |
| match | 144 | 122 |
| rotate | 144 | 122 |

When all three departures are in the same hour, the minutes alone identify the correct time. The following split uses only free replies, with identical questions before and after moving the bus numbers. Each row has 12 blocks.

| Departure times | Prose /72 | Bus-first /72 | Prose pairs /36 | Bus-first pairs /36 |
|---|---|---|---|---|
| Different hours | 7 | 68 | 1 | 32 |
| Same hour | 8 | 69 | 1 | 33 |

## Access, coverage and fallback errors

Prose and board use the previous two presentations. Messages use a dispatch log. Similar replaces each board’s three-digit labels with four-digit labels sharing the first three digits. All other board text stays fixed. **Rules** is the model’s own greedy answer with fallback instructions. The other methods use complete clock scores and an external inventory check. Raw and center use one order; mean and recenter use all three. Match uses one order; rotate uses the summed scores. Agree keeps only unanimous single-order matches. Bags discards every score.

Unique, shared and repeat count changed pairs. Stable counts unchanged present pairs. The last columns count single turns. Duplicate is the repeated ID with identical reports, a subset of time. Missing queries are separate. None of the missing answers from the external reader uses model scores.

| Format | Method | Unique /144 | Shared /96 | Repeat /96 | Changed /336 | Stable /48 | Time /720 | Duplicate /48 | Conflict /48 | Absent /288 |
|---|---|---|---|---|---|---|---|---|---|---|
| prose | raw | 75 | 55 | 13 | 143 | 33 | 528 | 39 | 0 | 288 |
| prose | center | 141 | 84 | 29 | 254 | 42 | 680 | 48 | 0 | 288 |
| prose | match | 142 | 94 | 58 | 294 | 48 | 697 | 48 | 29 | 288 |
| prose | mean | 83 | 59 | 20 | 162 | 30 | 550 | 42 | 0 | 288 |
| prose | recenter | 144 | 94 | 46 | 284 | 47 | 715 | 48 | 0 | 288 |
| prose | rotate | 144 | 96 | 92 | 332 | 48 | 718 | 48 | 46 | 288 |
| prose | agree | 140 | 88 | 22 | 250 | 44 | 665 | 48 | 11 | 288 |
| prose | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |
| prose | rules | 4 | 1 | 5 | 10 | 0 | 75 | 10 | 13 | 2 |
| board | raw | 105 | 69 | 35 | 209 | 35 | 613 | 38 | 0 | 288 |
| board | center | 129 | 76 | 43 | 248 | 38 | 670 | 48 | 0 | 288 |
| board | match | 134 | 85 | 86 | 305 | 47 | 693 | 48 | 43 | 288 |
| board | mean | 118 | 81 | 40 | 239 | 40 | 662 | 47 | 0 | 288 |
| board | recenter | 143 | 89 | 42 | 274 | 40 | 698 | 48 | 0 | 288 |
| board | rotate | 144 | 96 | 84 | 324 | 48 | 714 | 48 | 42 | 288 |
| board | agree | 118 | 72 | 52 | 242 | 44 | 643 | 48 | 26 | 288 |
| board | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |
| board | rules | 100 | 60 | 33 | 193 | 34 | 595 | 38 | 0 | 0 |
| messages | raw | 86 | 39 | 1 | 126 | 36 | 527 | 43 | 0 | 288 |
| messages | center | 140 | 91 | 44 | 275 | 44 | 703 | 48 | 0 | 288 |
| messages | match | 144 | 93 | 88 | 325 | 47 | 712 | 48 | 44 | 288 |
| messages | mean | 125 | 88 | 8 | 221 | 45 | 642 | 48 | 0 | 288 |
| messages | recenter | 144 | 96 | 45 | 285 | 48 | 717 | 48 | 0 | 288 |
| messages | rotate | 144 | 96 | 90 | 330 | 48 | 717 | 48 | 45 | 288 |
| messages | agree | 144 | 93 | 64 | 301 | 47 | 700 | 48 | 32 | 288 |
| messages | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |
| similar | raw | 72 | 59 | 31 | 162 | 34 | 559 | 38 | 0 | 288 |
| similar | center | 120 | 76 | 42 | 238 | 30 | 651 | 47 | 0 | 288 |
| similar | match | 133 | 85 | 84 | 302 | 44 | 685 | 47 | 43 | 288 |
| similar | mean | 110 | 71 | 40 | 221 | 39 | 639 | 44 | 0 | 288 |
| similar | recenter | 142 | 86 | 43 | 271 | 37 | 692 | 48 | 0 | 288 |
| similar | rotate | 144 | 91 | 86 | 321 | 47 | 709 | 48 | 43 | 288 |
| similar | agree | 110 | 68 | 50 | 228 | 38 | 619 | 46 | 27 | 288 |
| similar | bags | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 288 |

### What did it answer incorrectly?

The first four columns after method count pairs or turns with a decision, then accuracy conditional on making those decisions. Restrict to present IDs. Ties and withheld answers fail strict accuracy above. For rules, an ended reply counts as attempted even if malformed. Wrong times and false conflicts are on supported turns. Fills are unsupported clock times.

| Format | Method | Tried /336 | Both if tried | Tried /768 | Right if tried | Wrong time | False conflict | Conflict fills | Missing fills |
|---|---|---|---|---|---|---|---|---|---|
| prose | raw | 336 | 42.56% | 768 | 68.75% | 192 | 0 | 48 | 0 |
| prose | center | 336 | 75.60% | 768 | 88.54% | 40 | 0 | 48 | 0 |
| prose | match | 336 | 87.50% | 768 | 94.53% | 23 | 0 | 19 | 0 |
| prose | mean | 336 | 48.21% | 768 | 71.61% | 170 | 0 | 48 | 0 |
| prose | recenter | 336 | 84.52% | 768 | 93.10% | 5 | 0 | 48 | 0 |
| prose | rotate | 336 | 98.81% | 768 | 99.48% | 2 | 0 | 2 | 0 |
| prose | agree | 250 | 100.00% | 676 | 100.00% | 0 | 0 | 0 | 0 |
| prose | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |
| prose | rules | 336 | 2.98% | 768 | 11.46% | 80 | 312 | 16 | 14 |
| board | raw | 336 | 62.20% | 768 | 79.82% | 107 | 0 | 48 | 0 |
| board | center | 336 | 73.81% | 768 | 87.24% | 50 | 0 | 48 | 0 |
| board | match | 336 | 90.77% | 768 | 95.83% | 27 | 0 | 5 | 0 |
| board | mean | 336 | 71.13% | 768 | 86.20% | 58 | 0 | 48 | 0 |
| board | recenter | 336 | 81.55% | 768 | 90.89% | 22 | 0 | 48 | 0 |
| board | rotate | 336 | 96.43% | 768 | 98.44% | 6 | 0 | 6 | 0 |
| board | agree | 242 | 100.00% | 669 | 100.00% | 0 | 0 | 0 | 0 |
| board | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |
| board | rules | 336 | 57.44% | 768 | 77.47% | 102 | 5 | 48 | 286 |
| messages | raw | 336 | 37.50% | 768 | 68.62% | 193 | 0 | 48 | 0 |
| messages | center | 336 | 81.85% | 768 | 91.54% | 17 | 0 | 48 | 0 |
| messages | match | 336 | 96.73% | 768 | 98.44% | 8 | 0 | 4 | 0 |
| messages | mean | 336 | 65.77% | 768 | 83.59% | 78 | 0 | 48 | 0 |
| messages | recenter | 336 | 84.82% | 768 | 93.36% | 3 | 0 | 48 | 0 |
| messages | rotate | 336 | 98.21% | 768 | 99.22% | 3 | 0 | 3 | 0 |
| messages | agree | 301 | 100.00% | 732 | 100.00% | 0 | 0 | 0 | 0 |
| messages | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |
| similar | raw | 336 | 48.21% | 768 | 72.79% | 161 | 0 | 48 | 0 |
| similar | center | 336 | 70.83% | 768 | 84.77% | 69 | 0 | 48 | 0 |
| similar | match | 336 | 89.88% | 768 | 94.79% | 34 | 1 | 5 | 0 |
| similar | mean | 336 | 65.77% | 768 | 83.20% | 81 | 0 | 48 | 0 |
| similar | recenter | 336 | 80.65% | 768 | 90.10% | 28 | 0 | 48 | 0 |
| similar | rotate | 336 | 95.54% | 768 | 97.92% | 11 | 0 | 5 | 0 |
| similar | agree | 228 | 100.00% | 646 | 100.00% | 0 | 0 | 0 | 0 |
| similar | bags | 0 | — | 0 | — | 0 | 0 | 0 | 0 |

## Free replies: which change mattered?

Each of 144 prompts is rendered 32 ways. Each row averages a binary change across all 16 settings of the other four factors. Levels count correct whole replies. The paired intervals use the same 24 blocks throughout. See [exact strings](displays.py).

| Bit value | Change | Before /2304 | After /2304 | Change (pp) |
|---|---|---|---|---|
| 1 | ID first → time first | 1418 | 1235 | -7.94 [-11.37, -4.51] |
| 2 | Prose → table | 743 | 1910 | +50.65 [+46.01, +55.34] |
| 4 | Bus → route | 1379 | 1274 | -4.56 [-6.34, -2.91] |
| 8 | When does … leave? → At what time does … depart? | 1139 | 1514 | +16.28 [+12.54, +19.84] |
| 16 | Short → long HH:MM instruction | 1211 | 1442 | +10.03 [+5.99, +13.76] |

### Layout and order together

Each cell averages over the eight choices of noun, question and instruction. The effect of time first in tables minus its effect in prose is **-16.06 [-23.00, -8.85]** percentage points.

| Layout | ID first /1152 | Time first /1152 | Change (pp) |
|---|---|---|---|
| Prose | 371 | 372 | +0.09 |
| Table | 1047 | 863 | -15.97 |

### Single changes from the two original requests

Switching all five factors together changes 15/144 to 109/144 (+65.28 [+55.56, +75.00] points). Below, switch on just one feature in cell 0 or switch it off in cell 31. These endpoint comparisons are descriptive.

| Feature | On in prose /144 | Change (pp) | Off in board /144 | Change (pp) |
|---|---|---|---|---|
| time first | 7 | -5.56 [-9.03, -2.08] | 129 | +13.89 [+2.78, +24.31] |
| table | 137 | +84.72 [+77.78, +91.67] | 72 | -25.69 [-35.42, -15.28] |
| route noun | 11 | -2.78 [-8.33, +1.39] | 113 | +2.78 [-4.17, +10.42] |
| long question | 55 | +27.78 [+18.75, +36.81] | 109 | +0.00 [-7.64, +8.33] |
| long instruction | 41 | +18.06 [+11.11, +25.00] | 105 | -2.78 [-9.72, +6.25] |

### Changing one feature of an endpoint

| Change | From cell | Before /144 | After /144 | Change (pp) |
|---|---|---|---|---|
| no header | 31 | 109 | 63 | -31.94 [-42.36, -21.53] |
| flat rows | 31 | 109 | 57 | -36.11 [-44.44, -27.08] |
| no pipe | 31 | 109 | 104 | -3.47 [-7.64, +0.69] |
| prose lines | 0 | 15 | 30 | +10.42 [+5.56, +15.28] |
| prose header | 0 | 15 | 32 | +11.81 [+6.25, +18.06] |

### Every generation condition

Cell numbers are sums of the bit values above. Cell 0 is the earlier prose request, 31 the departure board. The five further changes are outside the factorial. Listed includes wrong printed times. Invented counts valid clock strings absent from the reports. Stub means a stopped two-digit reply. The model must stop within 24 tokens to get credit.

| Cell | Correct /144 | Both /72 | Listed | Invented | Stub | No stop |
|---|---|---|---|---|---|---|
| 0 | 15 | 2 | 17 | 29 | 98 | 0 |
| 1 | 7 | 1 | 15 | 9 | 120 | 0 |
| 2 | 137 | 65 | 137 | 4 | 3 | 0 |
| 3 | 106 | 40 | 120 | 19 | 5 | 0 |
| 4 | 11 | 0 | 15 | 27 | 102 | 0 |
| 5 | 4 | 0 | 12 | 9 | 123 | 0 |
| 6 | 131 | 61 | 131 | 10 | 3 | 0 |
| 7 | 85 | 26 | 101 | 35 | 7 | 0 |
| 8 | 55 | 13 | 58 | 69 | 17 | 0 |
| 9 | 54 | 7 | 95 | 19 | 30 | 0 |
| 10 | 134 | 62 | 134 | 2 | 8 | 0 |
| 11 | 117 | 49 | 127 | 6 | 11 | 0 |
| 12 | 61 | 18 | 64 | 58 | 22 | 0 |
| 13 | 53 | 10 | 80 | 23 | 41 | 0 |
| 14 | 136 | 65 | 136 | 5 | 3 | 0 |
| 15 | 105 | 40 | 115 | 20 | 9 | 0 |
| 16 | 41 | 9 | 44 | 14 | 86 | 0 |
| 17 | 54 | 11 | 80 | 6 | 58 | 0 |
| 18 | 133 | 61 | 136 | 4 | 4 | 0 |
| 19 | 119 | 48 | 138 | 2 | 4 | 0 |
| 20 | 28 | 4 | 30 | 11 | 103 | 0 |
| 21 | 48 | 10 | 68 | 11 | 65 | 0 |
| 22 | 111 | 44 | 116 | 22 | 6 | 0 |
| 23 | 109 | 41 | 135 | 7 | 2 | 0 |
| 24 | 78 | 26 | 81 | 28 | 35 | 0 |
| 25 | 80 | 22 | 115 | 4 | 25 | 0 |
| 26 | 136 | 64 | 139 | 5 | 0 | 0 |
| 27 | 113 | 45 | 126 | 2 | 16 | 0 |
| 28 | 82 | 27 | 85 | 20 | 39 | 0 |
| 29 | 72 | 20 | 101 | 14 | 29 | 0 |
| 30 | 129 | 59 | 134 | 7 | 3 | 0 |
| 31 | 109 | 41 | 121 | 8 | 15 | 0 |
| no header | 63 | 14 | 84 | 36 | 23 | 0 |
| flat rows | 57 | 9 | 108 | 20 | 16 | 0 |
| no pipe | 104 | 35 | 118 | 10 | 16 | 0 |
| prose lines | 30 | 2 | 34 | 24 | 86 | 0 |
| prose header | 32 | 7 | 35 | 27 | 82 | 0 |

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

Individual uncached replay changed 18 of 1,064 whole token sequences, with 7 newly correct and 7 newly incorrect replies.
