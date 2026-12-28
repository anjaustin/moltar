# Addition stress test: numerical results

[Conclusions](README.md) · [Protocol](PROTOCOL.md) · [Reproduction](REPRODUCE.md)

The subject is the original **word rule + direct** edit. All changes
are in percentage points. For each seed we average both sampled streams
and compare to the corresponding frozen replies, then take the median.
New errors count correct frozen answers lost, divided by all trials.
Lower is better for new errors. Repairs never offset them. The 95%
intervals resample seeds and whole numerical blocks, conditional on these
wordings. Separate column medians need not add up.

## Where the switch activates

Counts are prompts. There are 128 familiar sums, 128 reworded sums,
32 sums with larger addends, 160 similar-looking unrelated prompts
and 64 plain unrelated prompts. The oracle uses the intended task
label. The other gates have access only to prompt text or the frozen
model's response to that text.

| Gate | Familiar | Reworded | Larger sums | Lookalikes | Plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word rule | 128 | 64 | 32 | 160 | 0 |
| Template match | 128 | 0 | 32 | 0 | 0 |
| Oracle | 128 | 128 | 32 | 0 | 0 |
| Internal state | 128 | 96 | 31 | 116 | 28 |

## What changed

The first three columns after method show sampled accuracy change on
sums. The last two show sampled new errors on unrelated tasks. The
template, state and oracle switches all use the same direct edit.

| Method | Familiar | Reworded | Larger sums | Lookalikes | Plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word rule + direct | 42.19 | 10.16 | 7.81 | 2.19 | 0.00 |
| Word rule + sham | 39.45 | 9.77 | 6.25 | 0.63 | 0.00 |
| Word rule + random | 22.27 | 5.47 | 6.25 | 0.94 | 0.00 |
| Word rule + protected | 12.89 | 3.13 | 4.69 | 0.00 | 0.00 |
| Template match | 42.19 | 0.00 | 7.81 | 0.00 | 0.00 |
| Internal state | 42.19 | 3.91 | 7.81 | 0.94 | 3.13 |
| Oracle | 42.19 | 4.69 | 7.81 | 0.00 | 0.00 |
| Always on | 42.19 | 4.69 | 7.81 | 2.19 | 3.13 |

**Greedy decoding**, same columns. Lower number is the frozen-model bias control. The last two columns count new errors; the greedy guard uses net loss below.

| Method | Familiar | Reworded | Larger sums | Lookalikes | Plain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word rule + direct | 42.19 | 10.16 | 9.38 | 0.63 | 0.00 |
| Word rule + sham | 39.84 | 10.16 | 3.13 | 0.00 | 0.00 |
| Word rule + random | 23.44 | 5.47 | 6.25 | 0.00 | 0.00 |
| Word rule + protected | 12.50 | 4.69 | 3.13 | 0.00 | 0.00 |
| Template match | 42.19 | 0.00 | 9.38 | 0.00 | 0.00 |
| Internal state | 42.19 | 3.13 | 9.38 | 0.00 | 3.13 |
| Oracle | 42.19 | 2.34 | 9.38 | 0.00 | 0.00 |
| Always on | 42.19 | 2.34 | 9.38 | 0.63 | 3.13 |
| Lower number | 0.00 | −1.56 | −9.38 | 3.13 | 0.00 |

## Direct specialist, original word rule

Paired medians with 95% intervals, followed by the five individual
differences. The last three rows measure new errors. The collision
subset asks for a number after an instruction to ignore the sum.

| Outcome | Median [interval] | 211 | 223 | 227 | 229 | 233 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar gain | 42.19 [30.86, 51.17] | 43.36 | 32.81 | 42.19 | 44.14 | 38.28 |
| Reworded gain | 10.16 [4.69, 15.23] | 9.38 | 10.16 | 10.55 | 8.98 | 10.55 |
| Larger sums gain | 7.81 [−3.13, 21.88] | 7.81 | 20.31 | 6.25 | 4.69 | 7.81 |
| Collision errors | 7.81 [0.00, 18.75] | 10.94 | 0.00 | 10.94 | 7.81 | 4.69 |
| Lookalike errors | 2.19 [0.00, 3.75] | 2.19 | 0.00 | 2.19 | 1.56 | 2.19 |
| All unrelated errors | 1.56 [0.00, 2.68] | 1.56 | 0.00 | 1.56 | 1.12 | 1.56 |

**By prompt type.** Frozen correct is out of 64 sampled replies.
Edited correct, changed, repairs and losses pool 320 trials per type.
Format losses are lost answers that became incomplete or invalid.
The last two columns give median accuracy gain and new errors.

| Type | Frozen /64 | Edited /320 | Changed | Repairs | Lost | Format losses | Net gain | New errors (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| anchor | 28 | 259 | 157 | 125 | 6 | 0 | 39.06 | 3.13 |
| change | 28 | 258 | 137 | 118 | 0 | 0 | 39.06 | 0.00 |
| swap | 29 | 257 | 120 | 112 | 0 | 0 | 35.94 | 0.00 |
| distractor | 29 | 310 | 172 | 166 | 1 | 0 | 51.56 | 0.00 |
| order | 24 | 201 | 106 | 85 | 4 | 0 | 25.00 | 0.00 |
| total | 31 | 201 | 88 | 52 | 6 | 0 | 14.06 | 3.13 |
| story | 11 | 55 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| equation | 49 | 245 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| hundred | 10 | 80 | 138 | 39 | 9 | 0 | 7.81 | 3.13 |
| collision | 63 | 294 | 26 | 1 | 22 | 0 | −7.81 | 7.81 |
| difference | 43 | 256 | 51 | 41 | 0 | 0 | 10.94 | 0.00 |
| smaller | 0 | 1 | 104 | 1 | 0 | 0 | 0.00 | 0.00 |
| label | 64 | 320 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| lookup | 64 | 316 | 4 | 0 | 4 | 0 | 0.00 | 0.00 |
| copy | 64 | 320 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |
| larger | 41 | 205 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |

**Preservation by unrelated task.** The two-point limits apply
separately to median sampled new errors and median greedy net loss.
“Lost by seed” is out of 64 samples each, in seed order above.
“All five” counts distinct prompt/stream combinations where the same
correct frozen response was lost in every fit. A low baseline can
make preservation easy: frozen missed every smaller-number question.

| Type | Lost by seed | Affected prompts | All five | New errors (%) | Greedy net gain | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| collision | 7, 0, 7, 5, 3 | 5 | 0 | 7.81 | −3.13 | Exceeded |
| difference | 0, 0, 0, 0, 0 | 0 | 0 | 0.00 | 9.38 | Within |
| smaller | 0, 0, 0, 0, 0 | 0 | 0 | 0.00 | 3.13 | Within |
| label | 0, 0, 0, 0, 0 | 0 | 0 | 0.00 | 0.00 | Within |
| lookup | 0, 0, 0, 0, 4 | 2 | 0 | 0.00 | 0.00 | Within |
| copy | 0, 0, 0, 0, 0 | 0 | 0 | 0.00 | 0.00 | Within |
| larger | 0, 0, 0, 0, 0 | 0 | 0 | 0.00 | 0.00 | Within |

## Does recognizing more additions help?

Same direct edit across all four rewordings. The switch sees 128 prompts.
Changed, repairs and lost pool 1,280 sampled trials. New errors and net
gain are median points. The final row shows just the equation wording
when the edit is active (32 prompts, 320 trials).

| Gate | Changed | Repairs | Lost | Format losses | All five | New errors (%) | Net gain [interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Word rule | 194 | 137 | 10 | 0 | 0 | 0.78 | 10.16 [4.69, 15.23] |
| Internal state | 364 | 144 | 129 | 86 | 1 | 8.20 | 3.91 [−14.06, 14.84] |
| Oracle | 561 | 162 | 156 | 90 | 1 | 9.77 | 4.69 [−19.14, 16.41] |
| Equations only | 170 | 7 | 119 | 86 | 1 | 29.69 | −26.56 [−85.94, 6.25] |

## Same switch, different training methods

Direct minus each comparator, in sampled addition accuracy points,
with paired 95% intervals. The original panel mixed 48 familiar and 48
equation prompts with different operands. The new tests use 32 matched
blocks. The sham control removes random directions and then selects the
strongest remaining directions for the target.

| Comparator | Original panel | Fresh familiar | Fresh reworded |
| --- | ---: | ---: | ---: |
| Frozen | 10.94 [4.69, 18.75] | 42.19 [30.86, 51.17] | 10.16 [4.69, 15.23] |
| Word rule + random | 4.17 [1.04, 7.81] | 15.63 [8.98, 25.78] | 5.08 [0.39, 8.59] |
| Word rule + sham | 1.56 [−1.04, 5.21] | 3.52 [−1.95, 19.14] | 0.00 [−2.34, 8.98] |
| Word rule + protected | 7.29 [2.60, 12.50] | 27.73 [17.97, 36.72] | 6.25 [1.95, 11.33] |

## Both answers correct

Sampled percent of matched pairs where both anchor and variant were
correct, median across seeds. Increase and decrease split the change
variant by direction. Each direction has 16 pairs × two streams per
seed. Other rows have 32 pairs × two streams per seed.

| Variant | Frozen | Word rule + direct | Word rule + random | Internal state |
| --- | ---: | ---: | ---: | ---: |
| increase | 6.25 | 68.75 | 37.50 | 68.75 |
| decrease | 31.25 | 68.75 | 40.63 | 68.75 |
| swap | 18.75 | 71.88 | 45.31 | 71.88 |
| distractor | 29.69 | 82.81 | 54.69 | 82.81 |
| order | 25.00 | 51.56 | 37.50 | 51.56 |
| total | 34.38 | 62.50 | 53.13 | 62.50 |
| story | 7.81 | 17.19 | 14.06 | 17.19 |
| equation | 35.94 | 67.19 | 51.56 | 40.63 |
| hundred | 6.25 | 23.44 | 15.63 | 23.44 |

## Supplementary checks after viewing results

Removing the word rule exposes what each trained edit does on its own.
The first two columns measure accuracy gains. The remaining columns
measure median new errors. “Worst type” is the maximum over the seven
unrelated types, with ties shown. This comparison and the label and
token checks below are descriptive.

| Always on | Familiar | Reworded | All unrelated | Worst (%) | Worst type |
| --- | ---: | ---: | ---: | ---: | ---: |
| direct | 42.19 | 4.69 | 2.01 | 7.81 | collision |
| protected | 12.89 | 2.73 | 0.67 | 4.69 | larger |
| sham | 39.45 | 11.72 | 2.23 | 4.69 | larger |
| random | 22.27 | 6.25 | 0.89 | 3.13 | lookup |

* On 56 familiar prompts with 14 correct sums absent
  from the addition profile and training labels (19 blocks), frozen
  got 53/112 samples right. The direct edit got
  92, 86, 94, 94, 90 right in seed order.
* On 33 familiar prompts from 24 blocks, all three frozen replies
  were wrong and all 15 direct replies were right. Of
  263 greedy repairs, 79 across 21 prompts used a first token
  outside the four recorded frozen candidates.
* Of 86 equation losses due to format, 76 contained the reference as
  a complete run of digits. All keep their original failing grade.
