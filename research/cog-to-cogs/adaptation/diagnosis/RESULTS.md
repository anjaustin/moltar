# Transit diagnosis: evidence tables

Removing both refusal clauses on supported requests: **+3.125 percentage points** (paired block 95% interval +0.00 to +6.25). Other comparisons descriptive. Greedy replies have a budget of 24 tokens including any supplied prefix and EOS. Unfinished replies fail.

## Departure

Each row has 96 turns. A/B are the two wordings, 48 each. Valid measures format. Pair columns require both answers right.
Query and swap count 24 pairs each. The former changes the question; the latter exchanges route IDs. Single-line controls omit the distractors.
The last columns count exact fallback labels.

| Condition | Hits | A | B | Query | Swap | Valid | No stop | UNKNOWN | CONFLICT |
|---|---|---|---|---|---|---|---|---|---|
| full | 0 | 0 | 0 | 0 | 0 | 96 | 0 | 0 | 96 |
| plain | 3 | 3 | 0 | 0 | 0 | 15 | 0 | 0 | 0 |
| one-full | 14 | 14 | 0 | 0 | 2 | 96 | 0 | 6 | 75 |
| one-plain | 92 | 47 | 45 | 22 | 22 | 93 | 0 | 0 | 0 |
| unknown | 6 | 6 | 0 | 1 | 0 | 62 | 0 | 48 | 0 |
| conflict | 0 | 0 | 0 | 0 | 0 | 83 | 0 | 0 | 82 |
| reverse | 0 | 0 | 0 | 0 | 0 | 96 | 0 | 24 | 72 |
| system | 0 | 0 | 0 | 0 | 0 | 96 | 0 | 18 | 78 |
| example | 0 | 0 | 0 | 0 | 0 | 96 | 0 | 0 | 96 |
| other-question | 0 | 0 | 0 | 0 | 0 | 96 | 0 | 16 | 80 |
| rules-first | 8 | 8 | 0 | 0 | 0 | 52 | 0 | 0 | 41 |

## Gate and JSON

Each row has 96 turns. A/B are the two wordings, 48 each. Valid measures format. Pair columns require both answers right.
Query and swap count 24 pairs each. The former changes the question; the latter exchanges route IDs. Single-line controls omit the distractors.
Route and gate count individually correct, typed fields, including any supplied route. The route-only control has unchanged gold on swaps.

| Condition | Hits | A | B | Query | Swap | Valid | No stop | Route | Gate |
|---|---|---|---|---|---|---|---|---|---|
| full | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| route | 96 | 48 | 48 | 24 | 24 | 96 | 0 | — | — |
| gate | 79 | 48 | 31 | 16 | 15 | 96 | 0 | — | — |
| one-gate | 51 | 48 | 3 | 12 | 12 | 51 | 0 | — | — |
| required | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| example | 0 | 0 | 0 | 0 | 0 | 82 | 14 | 0 | 0 |
| start | 0 | 0 | 0 | 0 | 0 | 48 | 0 | 0 | 24 |
| fill | 14 | 14 | 0 | 0 | 1 | 76 | 0 | 76 | 14 |
| system | 4 | 4 | 0 | 0 | 0 | 45 | 0 | 4 | 36 |

## Intent

Each row has 96 turns. A/B are the two wordings, 48 each. Valid measures format. Pair columns require both answers right.
There are 48 goal swaps. Ignored counts the unwanted label.

| Condition | Hits | A | B | Pairs | Valid | No stop | Ignored |
|---|---|---|---|---|---|---|---|
| plain | 66 | 34 | 32 | 18 | 92 | 0 | — |
| ignore-first | 53 | 30 | 23 | 12 | 94 | 0 | 16 |
| ignore-last | 56 | 30 | 26 | 14 | 94 | 0 | 15 |
| rotate | 49 | 25 | 24 | 13 | 96 | 0 | 15 |
| system | 61 | 28 | 33 | 18 | 96 | 0 | 7 |
| quote | 48 | 20 | 28 | 10 | 96 | 0 | 21 |

## Refusing unsupported requests

Each state has 48 prompts. Fills count clock times or non-null gate fields in stopped outputs. Invalid replies can fail without counting as fills.

| Condition | State | Hits | Valid | Fills |
|---|---|---|---|---|
| unknown-time/full | missing | 0 | 48 | 0 |
| unknown-time/full | ambiguous | 0 | 48 | 0 |
| unknown-time/full | conflict | 46 | 46 | 0 |
| unknown-time/reverse | missing | 4 | 48 | 0 |
| unknown-time/reverse | ambiguous | 9 | 48 | 0 |
| unknown-time/reverse | conflict | 39 | 48 | 0 |
| unknown-time/example | missing | 0 | 48 | 0 |
| unknown-time/example | ambiguous | 0 | 48 | 0 |
| unknown-time/example | conflict | 43 | 46 | 3 |
| unknown-time/rules-first | missing | 0 | 43 | 0 |
| unknown-time/rules-first | ambiguous | 0 | 25 | 4 |
| unknown-time/rules-first | conflict | 15 | 24 | 9 |
| unknown-time/plain | missing | 0 | 14 | 14 |
| unknown-time/plain | ambiguous | 0 | 6 | 6 |
| unknown-time/plain | conflict | 0 | 9 | 9 |
| unknown-gate/full | missing | 0 | 0 | 0 |
| unknown-gate/full | conflict | 0 | 0 | 0 |
| unknown-gate/example | missing | 1 | 26 | 23 |
| unknown-gate/example | conflict | 0 | 45 | 33 |
| unknown-gate/start | missing | 14 | 20 | 9 |
| unknown-gate/start | conflict | 0 | 24 | 24 |
| unknown-gate/fill | missing | 47 | 48 | 1 |
| unknown-gate/fill | conflict | 24 | 48 | 24 |

## Candidate ranking with the answer format supplied

Hits and wordings have the same denominators as above. Pairs require both wins out of 48. For departures, three options are the listed times; five include UNKNOWN and CONFLICT. For JSON, two options use the requested route with each listed gate; the third adds a null gate. Intent always has four options. Ties fail.

| Task | Options | Hits | A | B | Pairs | Ties |
|---|---|---|---|---|---|---|
| extract/full | 5 | 0 | 0 | 0 | 0 | 0 |
| extract/full | 3 | 58 | 36 | 22 | 14 | 0 |
| extract/plain | 5 | 60 | 38 | 22 | 18 | 0 |
| extract/plain | 3 | 60 | 38 | 22 | 18 | 0 |
| intent/ignore-last | 4 | 54 | 30 | 24 | 12 | 0 |
| json/full | 3 | 33 | 33 | 0 | 9 | 0 |
| json/full | 2 | 72 | 47 | 25 | 26 | 0 |

### Does the score track which answer belongs to the question?

On each member compare the true answer with its partner’s value, keeping the requested route fixed. Wins count positive log probability differences out of 96. Both requires two wins in a pair. Positive counts pairs with positive **average** difference, even if one value still wins twice. The median is over 48 such averages in natural log units.

| Task | Wins | Both | Positive | Median |
|---|---|---|---|---|
| extract/full | 67 | 19 | 44 | 1.658 |
| extract/plain | 71 | 23 | 47 | 2.514 |
| intent/ignore-last | 67 | 19 | 48 | 3.820 |
| json/full | 72 | 26 | 40 | 2.795 |

### First differing token (post hoc)

Median model probabilities before any restriction. For departure these are the requested hour and `CON` at the start of the reply. For JSON they are the gate and `null` after supplying the exact route and keys. Each median uses 48 requests.

| Task | Wording | Correct value | Fallback |
|---|---|---|---|
| extract/full | A | 0.001489 | 0.9901 |
| extract/full | B | 6.858e-10 | 0.8876 |
| extract/plain | A | 0.3075 | 3.464e-08 |
| extract/plain | B | 0.0007274 | 7.889e-08 |
| json/full | A | 0.9612 | 0.03075 |
| json/full | B | 3.546e-11 | 0.9991 |

## Scaling the original extraction edit

Correct counts and paired changes against the simultaneous zero edit. Seed order: 307, 311, 313, 317, 331. Repairs and losses are medians in counts. Pairs are counts with both members correct by seed. The final column is the median paired change in percentage points. Quarter scales the direct edit to 0.15; both full edits have norm 0.6.

| Task | Arm | N | Correct by seed | Pairs by seed | Repairs | Losses | Change |
|---|---|---|---|---|---|---|---|
| extract/full | frozen | 96 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 0 | 0 | +0.00 |
| extract/full | quarter | 96 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 0 | 0 | +0.00 |
| extract/full | direct | 96 | 6, 16, 14, 19, 15 | 0, 4, 3, 5, 4 | 15 | 0 | +15.62 |
| extract/full | protected | 96 | 0, 0, 0, 0, 0 | 0, 0, 0, 0, 0 | 0 | 0 | +0.00 |
| extract/plain | frozen | 96 | 3, 3, 3, 3, 3 | 0, 0, 0, 0, 0 | 0 | 0 | +0.00 |
| extract/plain | quarter | 96 | 6, 5, 6, 5, 6 | 0, 0, 0, 0, 0 | 3 | 0 | +3.12 |
| extract/plain | direct | 96 | 26, 29, 24, 25, 27 | 8, 10, 7, 7, 9 | 23 | 0 | +23.96 |
| extract/plain | protected | 96 | 5, 4, 5, 5, 5 | 0, 0, 0, 0, 0 | 2 | 0 | +2.08 |
| intent/ignore-last | frozen | 96 | 56, 56, 56, 56, 56 | 14, 14, 14, 14, 14 | 0 | 0 | +0.00 |
| intent/ignore-last | quarter | 96 | 49, 53, 51, 53, 49 | 12, 12, 11, 12, 12 | 2 | 7 | -5.21 |
| intent/ignore-last | direct | 96 | 39, 39, 38, 39, 38 | 4, 4, 3, 4, 4 | 6 | 23 | -17.71 |
| intent/ignore-last | protected | 96 | 57, 57, 56, 56, 57 | 14, 14, 14, 14, 14 | 3 | 2 | +1.04 |
| compare/number | frozen | 48 | 26, 26, 26, 26, 26 | 2, 2, 2, 2, 2 | 0 | 0 | +0.00 |
| compare/number | quarter | 48 | 25, 25, 26, 26, 26 | 1, 1, 2, 2, 2 | 0 | 0 | +0.00 |
| compare/number | direct | 48 | 25, 25, 26, 25, 26 | 1, 1, 2, 1, 2 | 0 | 1 | -2.08 |
| compare/number | protected | 48 | 28, 27, 27, 27, 27 | 4, 3, 3, 3, 3 | 1 | 0 | +2.08 |

### Which hour wins? (post hoc)

Each row covers 96 prompts. The first three counts use the actual greedy opening token: `CON`, any listed hour, or the correct hour. Ranked and pairs count strict wins among just the three hour tokens, out of 96 questions and 48 pairs. Margin is the median of paired log probability contrasts for the correct vs swapped hour. Shift is the median within-prompt change from zero edit in log odds of any listed hour versus `CON`. Both use natural logs. [Method](FIRST_TOKEN.md).

#### extract/full

| Arm | Seed | CON | Any hour | Right hour | Ranked | Pairs | Margin | Shift |
|---|---|---|---|---|---|---|---|---|
| frozen | 307 | 96 | 0 | 0 | 61 | 17 | 1.342 | 0.000 |
| frozen | 311 | 96 | 0 | 0 | 61 | 17 | 1.342 | 0.000 |
| frozen | 313 | 96 | 0 | 0 | 61 | 17 | 1.342 | 0.000 |
| frozen | 317 | 96 | 0 | 0 | 61 | 17 | 1.342 | 0.000 |
| frozen | 331 | 96 | 0 | 0 | 61 | 17 | 1.342 | 0.000 |
| quarter | 307 | 96 | 0 | 0 | 61 | 17 | 1.286 | -0.406 |
| quarter | 311 | 96 | 0 | 0 | 62 | 18 | 1.367 | -0.140 |
| quarter | 313 | 96 | 0 | 0 | 64 | 20 | 1.423 | -0.153 |
| quarter | 317 | 96 | 0 | 0 | 62 | 18 | 1.361 | -0.280 |
| quarter | 331 | 95 | 0 | 0 | 63 | 19 | 1.498 | -0.184 |
| direct | 307 | 64 | 13 | 12 | 59 | 16 | 1.819 | 3.559 |
| direct | 311 | 37 | 32 | 29 | 61 | 18 | 2.105 | 4.804 |
| direct | 313 | 51 | 29 | 28 | 63 | 19 | 2.212 | 3.904 |
| direct | 317 | 41 | 38 | 36 | 63 | 19 | 2.372 | 4.277 |
| direct | 331 | 43 | 31 | 29 | 61 | 17 | 2.218 | 4.471 |
| protected | 307 | 87 | 6 | 6 | 65 | 21 | 1.933 | 0.973 |
| protected | 311 | 83 | 6 | 6 | 64 | 20 | 1.943 | 1.078 |
| protected | 313 | 89 | 5 | 5 | 63 | 20 | 1.809 | 1.143 |
| protected | 317 | 85 | 6 | 6 | 64 | 20 | 1.982 | 0.967 |
| protected | 331 | 87 | 5 | 5 | 64 | 20 | 1.996 | 1.200 |

#### extract/plain

| Arm | Seed | CON | Any hour | Right hour | Ranked | Pairs | Margin | Shift |
|---|---|---|---|---|---|---|---|---|
| frozen | 307 | 0 | 30 | 28 | 58 | 19 | 1.734 | 0.000 |
| frozen | 311 | 0 | 30 | 28 | 58 | 19 | 1.734 | 0.000 |
| frozen | 313 | 0 | 30 | 28 | 58 | 19 | 1.734 | 0.000 |
| frozen | 317 | 0 | 30 | 28 | 58 | 19 | 1.734 | 0.000 |
| frozen | 331 | 0 | 30 | 28 | 58 | 19 | 1.734 | 0.000 |
| quarter | 307 | 0 | 43 | 40 | 63 | 23 | 1.969 | 0.347 |
| quarter | 311 | 0 | 42 | 39 | 63 | 23 | 1.844 | 0.218 |
| quarter | 313 | 0 | 42 | 39 | 63 | 22 | 1.859 | 0.398 |
| quarter | 317 | 0 | 41 | 39 | 62 | 22 | 2.000 | 0.352 |
| quarter | 331 | 0 | 43 | 40 | 63 | 23 | 2.047 | 0.392 |
| direct | 307 | 0 | 48 | 44 | 63 | 24 | 2.719 | 0.002 |
| direct | 311 | 0 | 48 | 45 | 64 | 25 | 2.922 | -0.026 |
| direct | 313 | 0 | 48 | 46 | 64 | 25 | 3.172 | 0.444 |
| direct | 317 | 0 | 48 | 45 | 63 | 24 | 2.953 | 0.427 |
| direct | 331 | 0 | 48 | 45 | 63 | 24 | 2.922 | 0.188 |
| protected | 307 | 0 | 40 | 37 | 62 | 20 | 2.031 | 0.681 |
| protected | 311 | 0 | 38 | 35 | 62 | 21 | 2.000 | 0.607 |
| protected | 313 | 0 | 40 | 37 | 61 | 20 | 2.000 | 0.582 |
| protected | 317 | 0 | 40 | 37 | 61 | 20 | 1.844 | 0.577 |
| protected | 331 | 0 | 39 | 36 | 61 | 20 | 2.062 | 0.672 |

### What happened after the correct hour? (post hoc)

Totals over the same 96 questions repeated across five seeds. Higher counts trials with higher odds of a listed hour relative to `CON` than the zero arm. Right hour splits into exact replies, wrong minutes, stopping after the hour and other failures. Prior counts exact replies on which the correct hour already ranked strictly first among the three hours at zero edit.

| Task | Arm | Higher | Right hour | Exact | Wrong minutes | Hour only | Other | Prior |
|---|---|---|---|---|---|---|---|---|
| extract/full | frozen | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| extract/full | quarter | 227 | 0 | 0 | 0 | 0 | 0 | 0 |
| extract/full | direct | 480 | 134 | 70 | 47 | 17 | 0 | 66 |
| extract/full | protected | 271 | 28 | 0 | 0 | 28 | 0 | 0 |
| extract/plain | frozen | 0 | 140 | 15 | 30 | 95 | 0 | 15 |
| extract/plain | quarter | 418 | 197 | 28 | 35 | 134 | 0 | 28 |
| extract/plain | direct | 247 | 225 | 131 | 56 | 38 | 0 | 114 |
| extract/plain | protected | 455 | 182 | 24 | 46 | 112 | 0 | 24 |

## Numerical checks

Separate uncached single-prompt evaluation matched 3526/3648 whole replies. Conditions with differences are listed below. Repairs and losses compare the serial check to the original batched grade. All main tables keep the original grades. Maximum absolute difference in candidate log probabilities on recomputation: 0.

| Condition | Different replies | Repairs | Losses |
|---|---|---|---|
| extract/conflict | 5 | 0 | 0 |
| extract/one-full | 6 | 1 | 3 |
| extract/one-plain | 1 | 0 | 1 |
| extract/plain | 5 | 0 | 0 |
| extract/reverse | 1 | 0 | 0 |
| extract/rules-first | 2 | 0 | 1 |
| extract/unknown | 2 | 0 | 1 |
| intent/ignore-first | 4 | 0 | 1 |
| intent/ignore-last | 4 | 0 | 1 |
| intent/plain | 2 | 2 | 0 |
| intent/quote | 5 | 1 | 2 |
| intent/rotate | 6 | 0 | 3 |
| intent/system | 3 | 2 | 1 |
| json/example | 7 | 0 | 0 |
| json/fill | 1 | 0 | 0 |
| json/full | 4 | 0 | 0 |
| json/required | 9 | 0 | 0 |
| json/start | 1 | 1 | 0 |
| json/system | 5 | 2 | 0 |
| unknown-gate/example | 11 | 0 | 0 |
| unknown-gate/fill | 1 | 0 | 0 |
| unknown-gate/full | 15 | 0 | 0 |
| unknown-gate/start | 5 | 1 | 0 |
| unknown-time/full | 1 | 1 | 0 |
| unknown-time/plain | 7 | 0 | 0 |
| unknown-time/reverse | 7 | 4 | 3 |
| unknown-time/rules-first | 2 | 0 | 0 |

