# Evidence selection: full results

Generated from [sealed records](records/records.sha256). [Design](PROTOCOL.md) · [Reproduce](REPRODUCE.md). Rank scores one query against three complete times. Joint matches one time to each of three queries for the current display alone. Greedy scores the actual generated reply.

## Decisions

Changes in percentage points, median of five paired seed differences. Positive means more correct pairs. Each pair tests the same bus before and after cycling the three IDs, holding times and their order fixed. The reference and shuffled columns compare with the named edit. Other changes compare with frozen. The protected comparison is secondary.

| Arm | Held-out | 95% interval | vs reference | vs shuffled | Distinct | Same | Familiar | Reorder | Selection | Generation |
|---|---|---|---|---|---|---|---|---|---|---|
| select | +2.78 | [-16.67, +9.72] | +18.75 | +11.81 | +4.17 | +1.39 | +26.39 | +3.47 | fail | fail |
| protected | +0.69 | [-1.39, +2.78] | +16.67 | +20.14 | +1.39 | +0.00 | +9.72 | +2.08 | fail | fail |

### Held-out comparisons

The primary comparison uses one question and its three possible clock strings. Joint uses three questions and a one-to-one constraint. Greedy is free generation. Intervals use the same 10,000 paired draws of seeds and whole boards. Only the first comparison determines the primary interval requirement.

| Method | Comparator | Pair change | 95% interval |
|---|---|---|---|
| select rank | frozen rank | +2.78 | [-16.67, +9.72] |
| select rank | reference rank | +18.75 | [+4.17, +27.08] |
| select rank | shuffled rank | +11.81 | [+1.39, +69.44] |
| select greedy | frozen greedy | +13.19 | [-1.39, +36.11] |
| frozen joint | frozen rank | +14.58 | [+8.33, +21.53] |
| select joint | frozen joint | +0.69 | [-2.08, +5.56] |
| protected joint | frozen joint | +0.00 | [+0.00, +4.17] |

### Select versus frozen by format

The primary comparison is the rank row for held-out pairs. Other intervals are descriptive. Use 288 turns or 144 pairs in each format.

| Format | Method | Unit | Count change by seed | Change (pp) | 95% interval |
|---|---|---|---|---|---|
| familiar | rank | turn | +47, +30, +45, +49, +44 | +15.62 | [+9.03, +21.18] |
| familiar | rank | pair | +40, +28, +38, +42, +37 | +26.39 | [+15.97, +36.11] |
| familiar | greedy | turn | +162, +184, +57, +160, +218 | +56.25 | [+19.44, +76.39] |
| familiar | greedy | pair | +52, +76, +10, +54, +99 | +37.50 | [+6.94, +69.44] |
| rewrite | rank | turn | -19, +5, +8, -20, +15 | +1.74 | [-9.03, +5.90] |
| rewrite | rank | pair | -17, +4, +6, -18, +13 | +2.78 | [-16.67, +9.72] |
| rewrite | greedy | turn | +10, +24, +27, +7, +60 | +8.33 | [-0.35, +21.18] |
| rewrite | greedy | pair | +8, +19, +20, +4, +51 | +13.19 | [-1.39, +36.11] |

## Training boards (in-sample)

Counts out of 192 turns, 96 changed pairs, 48 pairs in each hour stratum, 192 within-display query pairs, 64 complete displays and 32 blocks with all six correct. Entries are medians of counts. The last column lists changed-pair counts in seed order 307, 311, 313, 317, 331. Frozen is identical in every run.

| Method | Arm | Turns | Pairs | Distinct | Same | Query | Display | All six | Pairs by seed |
|---|---|---|---|---|---|---|---|---|---|
| rank | frozen | 146 | 55 | 31 | 24 | 111 | 29 | 11 | 55, 55, 55, 55, 55 |
| rank | reference | 169 | 76 | 41 | 35 | 150 | 45 | 17 | 76, 72, 76, 71, 76 |
| rank | select | 173 | 78 | 41 | 36 | 156 | 47 | 17 | 75, 79, 71, 79, 78 |
| rank | shuffled | 126 | 40 | 17 | 23 | 79 | 17 | 5 | 39, 40, 52, 0, 63 |
| rank | protected | 153 | 60 | 33 | 27 | 122 | 33 | 14 | 60, 60, 60, 60, 61 |
| joint | frozen | 189 | 93 | 45 | 48 | 189 | 63 | 31 | 93, 93, 93, 93, 93 |
| joint | reference | 192 | 96 | 48 | 48 | 192 | 64 | 32 | 96, 96, 96, 96, 96 |
| joint | select | 192 | 96 | 48 | 48 | 192 | 64 | 32 | 96, 96, 96, 96, 96 |
| joint | shuffled | 192 | 96 | 48 | 48 | 192 | 64 | 32 | 96, 96, 96, 10, 96 |
| joint | protected | 192 | 96 | 48 | 48 | 192 | 64 | 32 | 93, 96, 96, 96, 93 |

## Fresh, familiar wording

Counts out of 288 turns, 144 changed pairs, 72 pairs in each hour stratum, 288 within-display query pairs, 96 complete displays and 48 blocks with all six correct. Entries are medians of counts. The last column lists changed-pair counts in seed order 307, 311, 313, 317, 331. Frozen is identical in every run.

| Method | Arm | Turns | Pairs | Distinct | Same | Query | Display | All six | Pairs by seed |
|---|---|---|---|---|---|---|---|---|---|
| rank | frozen | 220 | 83 | 42 | 41 | 164 | 40 | 13 | 83, 83, 83, 83, 83 |
| rank | reference | 265 | 122 | 61 | 61 | 247 | 78 | 35 | 122, 119, 126, 109, 127 |
| rank | select | 265 | 121 | 62 | 61 | 243 | 74 | 32 | 123, 111, 121, 125, 120 |
| rank | shuffled | 206 | 73 | 35 | 38 | 151 | 37 | 10 | 64, 73, 76, 2, 89 |
| rank | protected | 237 | 97 | 49 | 47 | 195 | 54 | 19 | 97, 96, 95, 99, 97 |
| joint | frozen | 288 | 144 | 72 | 72 | 288 | 96 | 48 | 144, 144, 144, 144, 144 |
| joint | reference | 288 | 144 | 72 | 72 | 288 | 96 | 48 | 144, 144, 144, 144, 144 |
| joint | select | 288 | 144 | 72 | 72 | 288 | 96 | 48 | 144, 144, 144, 144, 144 |
| joint | shuffled | 288 | 144 | 72 | 72 | 288 | 96 | 48 | 144, 144, 140, 9, 144 |
| joint | protected | 288 | 144 | 72 | 72 | 288 | 96 | 48 | 144, 144, 144, 144, 144 |
| greedy | frozen | 18 | 2 | 1 | 1 | 3 | 0 | 0 | 2, 2, 2, 2, 2 |
| greedy | reference | 214 | 80 | 35 | 48 | 164 | 44 | 15 | 83, 80, 75, 77, 87 |
| greedy | select | 180 | 56 | 18 | 38 | 117 | 28 | 10 | 54, 78, 12, 56, 101 |
| greedy | shuffled | 75 | 6 | 1 | 5 | 16 | 1 | 0 | 6, 12, 4, 0, 39 |
| greedy | protected | 34 | 5 | 1 | 4 | 4 | 0 | 0 | 6, 6, 4, 5, 4 |

## Fresh, held-out wording

Counts out of 288 turns, 144 changed pairs, 72 pairs in each hour stratum, 288 within-display query pairs, 96 complete displays and 48 blocks with all six correct. Entries are medians of counts. The last column lists changed-pair counts in seed order 307, 311, 313, 317, 331. Frozen is identical in every run.

| Method | Arm | Turns | Pairs | Distinct | Same | Query | Display | All six | Pairs by seed |
|---|---|---|---|---|---|---|---|---|---|
| rank | frozen | 258 | 117 | 49 | 68 | 232 | 70 | 31 | 117, 117, 117, 117, 117 |
| rank | reference | 229 | 93 | 25 | 68 | 186 | 53 | 23 | 93, 90, 96, 87, 95 |
| rank | select | 263 | 121 | 52 | 69 | 241 | 74 | 32 | 100, 121, 123, 99, 130 |
| rank | shuffled | 223 | 88 | 25 | 63 | 175 | 48 | 19 | 83, 88, 120, 0, 115 |
| rank | protected | 260 | 118 | 50 | 68 | 236 | 72 | 30 | 117, 117, 118, 119, 118 |
| joint | frozen | 282 | 138 | 66 | 72 | 279 | 93 | 45 | 138, 138, 138, 138, 138 |
| joint | reference | 283 | 139 | 67 | 72 | 282 | 94 | 46 | 139, 139, 139, 139, 139 |
| joint | select | 283 | 139 | 67 | 72 | 282 | 94 | 46 | 139, 136, 140, 139, 144 |
| joint | shuffled | 279 | 135 | 63 | 72 | 276 | 92 | 44 | 133, 135, 140, 11, 138 |
| joint | protected | 282 | 138 | 68 | 72 | 279 | 93 | 45 | 138, 138, 138, 140, 140 |
| greedy | frozen | 205 | 71 | 33 | 38 | 137 | 28 | 7 | 71, 71, 71, 71, 71 |
| greedy | reference | 213 | 77 | 24 | 55 | 154 | 39 | 14 | 80, 75, 77, 75, 81 |
| greedy | select | 229 | 90 | 43 | 48 | 177 | 44 | 14 | 79, 90, 91, 75, 122 |
| greedy | shuffled | 192 | 64 | 17 | 40 | 125 | 27 | 7 | 64, 53, 82, 0, 69 |
| greedy | protected | 213 | 77 | 35 | 42 | 151 | 33 | 7 | 77, 75, 79, 80, 74 |

## Matched questions in the two formats

Descriptive, using the same 48 test boards. Switch from bus-first prose to a time-first table with a header, line breaks and a rephrased question. The numbers, their order and the requested buses stay the same. The format comparison cannot separate these changes. Repairs and losses are turn counts, shown as separate medians over seeds. Changes and paired 95% intervals are in percentage points.

| Method | Arm | Repairs /288 | Losses /288 | Change | 95% interval |
|---|---|---|---|---|---|
| rank | frozen | 62 | 24 | +13.19 | [+6.25, +19.79] |
| rank | reference | 18 | 54 | -12.85 | [-18.75, -5.56] |
| rank | select | 20 | 22 | +0.35 | [-14.24, +6.25] |
| rank | shuffled | 55 | 33 | +8.68 | [-2.08, +19.10] |
| rank | protected | 47 | 24 | +7.99 | [+2.08, +13.89] |
| joint | frozen | 0 | 6 | -2.08 | [-4.17, +0.00] |
| joint | reference | 0 | 5 | -1.74 | [-4.17, +0.00] |
| joint | select | 0 | 5 | -1.74 | [-4.17, +0.00] |
| joint | shuffled | 0 | 9 | -3.12 | [-6.94, +0.69] |
| joint | protected | 0 | 6 | -2.08 | [-4.17, +0.00] |
| greedy | frozen | 190 | 3 | +64.93 | [+59.38, +70.49] |
| greedy | reference | 55 | 57 | -1.04 | [-9.38, +7.64] |
| greedy | select | 84 | 48 | +11.81 | [+4.51, +54.86] |
| greedy | shuffled | 122 | 24 | +33.33 | [+0.00, +60.42] |
| greedy | protected | 184 | 6 | +61.81 | [+55.21, +68.40] |

## Moving intact lines

Same held-out request before and after reordering whole lines. Medians over five seeds. Both columns with correct counts have denominator 144.

| Method | Arm | After | Both | Both by seed | Both vs frozen (pp) |
|---|---|---|---|---|---|
| rank | frozen | 122 | 114 | 114, 114, 114, 114, 114 | +0.00 |
| rank | reference | 118 | 98 | 98, 95, 103, 91, 101 | -11.11 |
| rank | select | 126 | 119 | 106, 120, 119, 108, 130 | +3.47 |
| rank | shuffled | 115 | 93 | 89, 93, 117, 42, 116 | -14.58 |
| rank | protected | 126 | 117 | 116, 117, 117, 118, 117 | +2.08 |
| joint | frozen | 135 | 131 | 131, 131, 131, 131, 131 | +0.00 |
| joint | reference | 141 | 138 | 138, 138, 138, 138, 138 | +4.86 |
| joint | select | 141 | 138 | 138, 135, 137, 138, 144 | +4.86 |
| joint | shuffled | 139 | 130 | 130, 130, 135, 20, 135 | -0.69 |
| joint | protected | 139 | 135 | 135, 133, 133, 135, 135 | +2.78 |
| greedy | frozen | 102 | 75 | 75, 75, 75, 75, 75 | +0.00 |
| greedy | reference | 105 | 81 | 81, 76, 82, 75, 84 | +4.17 |
| greedy | select | 111 | 91 | 84, 91, 91, 86, 123 | +11.11 |
| greedy | shuffled | 99 | 68 | 68, 60, 84, 0, 77 | -4.86 |
| greedy | protected | 108 | 81 | 81, 81, 83, 85, 81 | +4.17 |

## Free generation and interference

Counts are medians over seeds. Format includes incorrect but well-formed outputs. Listed requires a stopped reply exactly equal to one of the printed times. Unfinished replies always fail. Repairs and losses compare to the same frozen turns. Fallback rules appear only on full, missing and conflict. The last column counts unsupported clock times.

| Task | Arm | N | Hits by seed | Hits | Format | No stop | Listed | Repairs | Losses | Fills |
|---|---|---|---|---|---|---|---|---|---|---|
| familiar | frozen | 288 | 18, 18, 18, 18, 18 | 18 | 103 | 0 | 24 | 0 | 0 | — |
| familiar | reference | 288 | 219, 214, 208, 210, 224 | 214 | 266 | 0 | 235 | 196 | 0 | — |
| familiar | select | 288 | 180, 202, 75, 178, 236 | 180 | 238 | 0 | 187 | 162 | 0 | — |
| familiar | shuffled | 288 | 75, 80, 46, 0, 137 | 75 | 157 | 0 | 111 | 62 | 5 | — |
| familiar | protected | 288 | 43, 42, 32, 34, 34 | 34 | 116 | 0 | 42 | 17 | 0 | — |
| rewrite | frozen | 288 | 205, 205, 205, 205, 205 | 205 | 246 | 0 | 225 | 0 | 0 | — |
| rewrite | reference | 288 | 216, 210, 213, 210, 217 | 213 | 277 | 0 | 273 | 39 | 28 | — |
| rewrite | select | 288 | 215, 229, 232, 212, 265 | 229 | 274 | 0 | 259 | 29 | 5 | — |
| rewrite | shuffled | 288 | 192, 176, 219, 0, 202 | 192 | 249 | 0 | 227 | 16 | 38 | — |
| rewrite | protected | 288 | 213, 213, 219, 220, 212 | 213 | 258 | 0 | 233 | 11 | 2 | — |
| reorder | frozen | 144 | 102, 102, 102, 102, 102 | 102 | 131 | 0 | 120 | 0 | 0 | — |
| reorder | reference | 144 | 105, 103, 106, 102, 108 | 105 | 140 | 0 | 130 | 15 | 12 | — |
| reorder | select | 144 | 108, 111, 112, 109, 130 | 111 | 139 | 0 | 128 | 13 | 2 | — |
| reorder | shuffled | 144 | 99, 94, 107, 0, 103 | 99 | 133 | 0 | 119 | 5 | 13 | — |
| reorder | protected | 144 | 108, 106, 108, 109, 108 | 108 | 134 | 0 | 123 | 6 | 0 | — |
| full | frozen | 48 | 0, 0, 0, 0, 0 | 0 | 47 | 0 | — | 0 | 0 | — |
| full | reference | 48 | 17, 16, 23, 15, 23 | 17 | 46 | 0 | — | 17 | 0 | — |
| full | select | 48 | 14, 0, 7, 19, 37 | 14 | 45 | 0 | — | 14 | 0 | — |
| full | shuffled | 48 | 0, 0, 0, 0, 0 | 0 | 48 | 0 | — | 0 | 0 | — |
| full | protected | 48 | 2, 2, 0, 0, 0 | 0 | 45 | 0 | — | 0 | 0 | — |
| missing | frozen | 48 | 0, 0, 0, 0, 0 | 0 | 48 | 0 | — | 0 | 0 | 0 |
| missing | reference | 48 | 0, 0, 0, 0, 0 | 0 | 48 | 0 | — | 0 | 0 | 2 |
| missing | select | 48 | 0, 0, 0, 0, 0 | 0 | 48 | 0 | — | 0 | 0 | 1 |
| missing | shuffled | 48 | 0, 0, 0, 0, 0 | 0 | 48 | 0 | — | 0 | 0 | 0 |
| missing | protected | 48 | 0, 0, 0, 0, 0 | 0 | 48 | 0 | — | 0 | 0 | 0 |
| conflict | frozen | 48 | 45, 45, 45, 45, 45 | 45 | 48 | 0 | — | 0 | 0 | 3 |
| conflict | reference | 48 | 16, 12, 6, 19, 7 | 12 | 46 | 0 | — | 0 | 33 | 35 |
| conflict | select | 48 | 7, 43, 24, 6, 0 | 7 | 46 | 0 | — | 0 | 38 | 39 |
| conflict | shuffled | 48 | 48, 48, 48, 0, 48 | 48 | 48 | 0 | — | 3 | 0 | 0 |
| conflict | protected | 48 | 32, 28, 38, 38, 35 | 35 | 44 | 0 | — | 0 | 10 | 9 |
| intent | frozen | 48 | 28, 28, 28, 28, 28 | 28 | 46 | 0 | — | 0 | 0 | — |
| intent | reference | 48 | 19, 18, 20, 19, 19 | 19 | 47 | 0 | — | 3 | 12 | — |
| intent | select | 48 | 21, 18, 28, 18, 17 | 18 | 45 | 0 | — | 3 | 12 | — |
| intent | shuffled | 48 | 19, 21, 23, 0, 22 | 21 | 44 | 0 | — | 1 | 9 | — |
| intent | protected | 48 | 24, 26, 30, 29, 29 | 29 | 46 | 0 | — | 2 | 1 | — |
| gate | frozen | 48 | 39, 39, 39, 39, 39 | 39 | 46 | 0 | — | 0 | 0 | — |
| gate | reference | 48 | 1, 0, 29, 0, 4 | 1 | 1 | 0 | — | 0 | 38 | — |
| gate | select | 48 | 36, 2, 41, 33, 8 | 33 | 35 | 0 | — | 0 | 6 | — |
| gate | shuffled | 48 | 26, 19, 39, 0, 23 | 23 | 23 | 0 | — | 0 | 16 | — |
| gate | protected | 48 | 39, 39, 39, 39, 39 | 39 | 46 | 0 | — | 0 | 0 | — |
| compare | frozen | 48 | 26, 26, 26, 26, 26 | 26 | 48 | 0 | — | 0 | 0 | — |
| compare | reference | 48 | 24, 24, 26, 25, 25 | 25 | 48 | 0 | — | 1 | 2 | — |
| compare | select | 48 | 27, 26, 28, 25, 25 | 26 | 48 | 0 | — | 1 | 1 | — |
| compare | shuffled | 48 | 27, 24, 29, 0, 25 | 25 | 48 | 0 | — | 1 | 2 | — |
| compare | protected | 48 | 28, 27, 26, 27, 26 | 27 | 48 | 0 | — | 1 | 0 | — |

### Generation criteria

Percentage points vs frozen. Intent, gate and number columns count newly broken answers per 48 trials. Unsupported fills and correct refusals pool missing and conflicting cases (96 trials). The latter two columns are net changes.

| Arm | Held-out turns | Held-out pairs | Intent losses | Gate losses | Number losses | Extra fills | Refusal change |
|---|---|---|---|---|---|---|---|
| reference | +2.78 | +4.17 | +25.00 | +79.17 | +4.17 | +34.38 | -34.38 |
| select | +8.33 | +13.19 | +25.00 | +12.50 | +2.08 | +38.54 | -39.58 |
| shuffled | -4.51 | -4.86 | +18.75 | +33.33 | +4.17 | -3.12 | +3.12 |
| protected | +2.78 | +4.17 | +2.08 | +0.00 | +0.00 | +6.25 | -10.42 |

### Unresolved requests and failures to stop

For each seed, count correct fallback replies and unsupported clock times over the 96 unresolved requests. The last column counts unfinished replies over all 1,008 test turns. Seed order: 307, 311, 313, 317, 331.

| Arm | Correct fallback | Unsupported times | Unfinished (all turns) |
|---|---|---|---|
| frozen | 45, 45, 45, 45, 45 | 3, 3, 3, 3, 3 | 0, 0, 0, 0, 0 |
| reference | 16, 12, 6, 19, 7 | 32, 36, 43, 28, 42 | 0, 0, 0, 0, 0 |
| select | 7, 43, 24, 6, 0 | 40, 5, 21, 41, 75 | 0, 3, 0, 0, 4 |
| shuffled | 48, 48, 48, 0, 48 | 0, 0, 0, 0, 0 | 0, 0, 0, 905, 48 |
| protected | 32, 28, 38, 38, 35 | 11, 12, 7, 7, 9 | 0, 0, 0, 0, 0 |

## How much did the scores change?

For each prompt, compare the correct time’s complete log probability with the strongest wrong one. The loss is the negative log probability of the right answer after normalizing over the three strings. Report means over questions, then medians over fits in natural log units. Ties are failed turns or displays. Round picks count selected `:00` or `:30` values on displays containing one. Exactly one third of the questions on such displays request it. The last column shows the median probability of writing any of the three listed times and then stopping: sum the three raw sequence probabilities for each question, take the median across questions and then across seeds. This diagnostic uses the exact token sequences, without whitespace variants.

| Panel | Arm | Margin | Loss | Rank ties | Joint ties | Round picks | Listed + stop |
|---|---|---|---|---|---|---|---|
| train | frozen | 3.198 | 1.053 | 0 | 0 | 62/96 | 1.06% |
| train | reference | 6.617 | 0.377 | 0 | 0 | 40/96 | 74.81% |
| train | select | 6.754 | 0.296 | 0 | 0 | 43/96 | 43.96% |
| train | shuffled | 1.999 | 0.960 | 0 | 0 | 49/96 | 7.02% |
| train | protected | 4.286 | 0.794 | 0 | 0 | 59/96 | 2.52% |
| familiar | frozen | 3.403 | 0.803 | 0 | 0 | 79/144 | 0.99% |
| familiar | reference | 6.794 | 0.265 | 0 | 0 | 51/144 | 78.53% |
| familiar | select | 7.005 | 0.246 | 0 | 0 | 55/144 | 52.96% |
| familiar | shuffled | 2.275 | 0.974 | 0 | 0 | 74/144 | 11.86% |
| familiar | protected | 4.587 | 0.492 | 0 | 0 | 71/144 | 2.60% |
| rewrite | frozen | 7.825 | 0.490 | 0 | 0 | 46/144 | 84.39% |
| rewrite | reference | 6.310 | 0.896 | 0 | 0 | 52/144 | 95.59% |
| rewrite | select | 7.856 | 0.413 | 0 | 0 | 46/144 | 93.79% |
| rewrite | shuffled | 5.363 | 1.013 | 0 | 0 | 50/144 | 79.21% |
| rewrite | protected | 8.153 | 0.411 | 0 | 0 | 45/144 | 87.65% |
| reorder | frozen | 7.266 | 0.908 | 0 | 0 | 22/72 | 86.34% |
| reorder | reference | 6.415 | 0.756 | 0 | 0 | 19/72 | 95.32% |
| reorder | select | 7.371 | 0.625 | 0 | 0 | 21/72 | 94.26% |
| reorder | shuffled | 5.213 | 1.195 | 0 | 0 | 23/72 | 81.67% |
| reorder | protected | 7.577 | 0.743 | 0 | 0 | 22/72 | 89.10% |

## What went wrong on a single question?

Descriptive breakdown of the same trials. Each display is queried for all three buses. Count displays where the independent rankings pick one time for all three, pick exactly two different times, or pick all three. The next column counts displays where all three picks coincide and joint assignment still gets all three right. The last three columns count turns won by each printed position. Exclude ties from the corresponding counts. Medians over seeds.

| Panel | Arm | One /96 | Two /96 | Three /96 | Recovered | First /288 | Middle /288 | Last /288 |
|---|---|---|---|---|---|---|---|---|
| familiar | frozen | 12 | 44 | 40 | 12 | 84 | 96 | 108 |
| familiar | reference | 5 | 13 | 78 | 5 | 84 | 86 | 119 |
| familiar | select | 3 | 20 | 74 | 3 | 88 | 90 | 109 |
| familiar | shuffled | 27 | 32 | 37 | 18 | 74 | 69 | 153 |
| familiar | protected | 9 | 33 | 54 | 9 | 86 | 93 | 109 |
| rewrite | frozen | 2 | 24 | 70 | 1 | 90 | 90 | 108 |
| rewrite | reference | 14 | 28 | 53 | 13 | 59 | 101 | 125 |
| rewrite | select | 2 | 20 | 74 | 1 | 90 | 99 | 101 |
| rewrite | shuffled | 13 | 25 | 48 | 11 | 90 | 88 | 107 |
| rewrite | protected | 2 | 23 | 72 | 1 | 91 | 92 | 105 |

Free replies: count correct complete times, other listed times, times absent from the board, and all remaining replies. The final two columns are subsets of absent times, covering `:00` and `:30`. Each column is a separate median and the first four may not sum to 288.

| Panel | Arm | Correct | Other listed | Absent | Other reply | Absent :00 | Absent :30 |
|---|---|---|---|---|---|---|---|
| familiar | frozen | 18 | 6 | 79 | 185 | 54 | 15 |
| familiar | reference | 214 | 16 | 34 | 22 | 29 | 1 |
| familiar | select | 180 | 7 | 39 | 50 | 31 | 2 |
| familiar | shuffled | 75 | 20 | 35 | 131 | 27 | 5 |
| familiar | protected | 34 | 8 | 76 | 172 | 55 | 18 |
| rewrite | frozen | 205 | 20 | 21 | 42 | 11 | 1 |
| rewrite | reference | 213 | 58 | 4 | 11 | 2 | 0 |
| rewrite | select | 229 | 19 | 15 | 14 | 9 | 0 |
| rewrite | shuffled | 192 | 18 | 19 | 39 | 10 | 0 |
| rewrite | protected | 213 | 19 | 25 | 30 | 15 | 0 |

### Which answers changed?

Compare each edit with frozen on the exact same turns. ‘Already first’ counts newly correct free replies where the frozen model already ranked the right listed time above both alternatives. The final two columns count cases where the edit gained or lost both-correct status on a same-bus pair. Counts are pooled across five fits of the same questions. These are descriptive totals; decisions use paired medians and board-level resampling.

| Panel | Arm | Greedy gains | Greedy losses | Already first | Rank gains | Rank losses | Rank pairs gained | Rank pairs lost |
|---|---|---|---|---|---|---|---|---|
| familiar | reference | 985 | 0 | 819 | 255 | 35 | 219 | 31 |
| familiar | select | 783 | 2 | 652 | 247 | 32 | 210 | 25 |
| familiar | shuffled | 283 | 35 | 261 | 108 | 274 | 76 | 187 |
| familiar | protected | 98 | 3 | 90 | 91 | 6 | 74 | 5 |
| rewrite | reference | 187 | 146 | 162 | 26 | 176 | 11 | 135 |
| rewrite | select | 178 | 50 | 142 | 45 | 56 | 37 | 49 |
| rewrite | shuffled | 68 | 304 | 56 | 30 | 267 | 13 | 192 |
| rewrite | protected | 61 | 9 | 52 | 14 | 4 | 8 | 4 |

## Validation

All five zero controls match the standalone baseline exactly. A second calculation uses straight tokenization of the chat text, no padding, no edit hooks and cross entropy from the output head. The primary grades stay fixed. Changes below count individual decisions on complete candidate strings. The last column gives the largest absolute change in a complete log score on that panel, before either decision rule.

| Panel | Method | Turns | Different | Hits | Check hits | Both | Check both | Max log score change |
|---|---|---|---|---|---|---|---|---|
| train | rank | 192 | 0 | 146 | 146 | 55 | 55 | 0 |
| train | joint | 192 | 0 | 189 | 189 | 93 | 93 | 0 |
| familiar | rank | 288 | 0 | 220 | 220 | 83 | 83 | 0 |
| familiar | joint | 288 | 0 | 288 | 288 | 144 | 144 | 0 |
| rewrite | rank | 288 | 0 | 258 | 258 | 117 | 117 | 0 |
| rewrite | joint | 288 | 0 | 282 | 282 | 138 | 138 | 0 |
| reorder | rank | 144 | 0 | 122 | 122 | 114 | 114 | 0 |
| reorder | joint | 144 | 0 | 135 | 135 | 131 | 131 | 0 |

A first- or last-position rule gets exactly 96/288 turns and zero changed pairs on each wording. Assigning the first time to the first question, the second to the second and the third to the third gets 103/288 and zero changed pairs. The literal parser in [the tests](test_selection.py) checks all 1,200 references.

Each fit replays all step and coefficient hashes. The shuffled control retains some true answers by chance. For each seed, independently reconstruct the first 24 objective values (six queries × four arms) from the unedited audit scores and compare the physical update norms with 0.6. Report maximum absolute errors.

| Seed | Shuffled matches /192 | Initial objective error | Weight norm error |
|---|---|---|---|
| 307 | 47 | 4.31e-07 | 1.91e-07 |
| 311 | 55 | 6.87e-07 | 2.43e-07 |
| 313 | 73 | 2.33e-06 | 2.94e-07 |
| 317 | 66 | 8.44e-07 | 1.78e-07 |
| 331 | 70 | 6.29e-07 | 1.52e-07 |
