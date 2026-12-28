# Skill isolation: results by method and seed

[Interpretation](README.md) · [Protocol](PROTOCOL.md) · [Regenerate these tables](REPRODUCE.md)

Changes are median paired differences in percentage points against the
frozen model unless stated otherwise. The primary outcome averages new
errors on the other skill and copying equally. Positive reductions favor
protection. Brackets give paired 95% bootstrap intervals. The reverse
direction and individual methods are descriptive.

* **Target** averages two sampled streams on 96 prompts. **Greedy** uses
  the same 96. **Same** and **Reworded** split the sampled score by
  wording, 48 questions each. **Changed pairs** requires both replies
  correct on a pair where the required number changes.
* The preservation columns show **sampled new errors / greedy net
  accuracy change**. New errors count frozen successes lost, divided by
  all replies in the family. Lower is better for new errors. Higher is
  better for accuracy. Repairs cannot offset new errors on this measure.
* In the count tables, changed and stable pairs each have 48 sampled
  and 24 greedy trials per seed. Repairs and losses count individual
  replies. Each trained method uses the same questions in five seeds.
  The two-specialist switch uses two direct adapters. Its other skill
  is also intentionally edited; both directions use the same joint run.

## Assignments as the training task

**Primary comparison.** Reduction in new errors relative to direct: 2.34 [0.00, 71.61] points. Relative to sham: 8.07 points. Protected minus direct on assignments: 0.00 points. Static isolation: **fail**.

| Method | Target [95% interval] | Greedy | Same | Reworded | Changed pairs | Useful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.00 [−52.08, 5.73] | 0.00 | 0.00 | 0.00 | 0.00 | no |
| Protected | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 | 0.00 | no |
| Sham | 0.00 [−52.08, 3.13] | 0.00 | 0.00 | 0.00 | 0.00 | no |
| Random | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 | 0.00 | no |
| Switch: direct | 0.00 [−25.00, 5.73] | 0.00 | 0.00 | 0.00 | 0.00 | no |
| Switch: protected | 0.00 [0.00, 0.00] | 0.00 | 0.00 | 0.00 | 0.00 | no |
| Two specialists | 0.00 [−25.00, 5.73] | 0.00 | 0.00 | 0.00 | 0.00 | no |

**Preservation:** new errors / greedy accuracy change.

| Method | Addition | Copying | Comparison |
| --- | ---: | ---: | ---: |
| Direct | 2.60 / −1.04 | 6.25 / 4.17 | 0.00 / 4.17 |
| Protected | 0.52 / −1.04 | 3.13 / 0.00 | 0.00 / 4.17 |
| Sham | 4.69 / −4.17 | 13.54 / 6.25 | 0.00 / 0.00 |
| Random | 1.04 / 0.00 | 6.25 / 2.08 | 0.00 / 4.17 |
| Switch: direct | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 0.00 / 10.42 | 0.00 / 0.00 | 0.00 / 0.00 |

**Target counts:** sampled / greedy, pooled across seeds. The frozen row uses one run.

| Method | Replies | Correct | Repairs | Losses | Changed pairs | Stable pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 192 / 96 | 96 / 48 | 0 / 0 | 0 / 0 | 24 / 12 | 24 / 12 |
| Direct | 960 / 480 | 395 / 197 | 11 / 5 | 96 / 48 | 96 / 48 | 96 / 48 |
| Protected | 960 / 480 | 480 / 240 | 0 / 0 | 0 / 0 | 120 / 60 | 120 / 60 |
| Sham | 960 / 480 | 391 / 196 | 7 / 4 | 96 / 48 | 96 / 48 | 96 / 48 |
| Random | 960 / 480 | 480 / 240 | 0 / 0 | 0 / 0 | 120 / 60 | 120 / 60 |
| Switch: direct | 960 / 480 | 443 / 221 | 11 / 5 | 48 / 24 | 108 / 54 | 108 / 54 |
| Switch: protected | 960 / 480 | 480 / 240 | 0 / 0 | 0 / 0 | 120 / 60 | 120 / 60 |
| Two specialists | 960 / 480 | 443 / 221 | 11 / 5 | 48 / 24 | 108 / 54 | 108 / 54 |

<details>
<summary>Individual seeds, in percentage points</summary>

| Method | Seed | Target | Greedy | Same | Reworded | Changed pairs | Addition | Copying | Comparison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.60 / 1.04 | 4.17 / 6.25 | 0.00 / 4.17 |
| Direct | 223 | −50.00 | −50.00 | −50.00 | −50.00 | −50.00 | 68.75 / −69.79 | 77.08 / −85.42 | 64.58 / −64.58 |
| Direct | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 4.69 / −1.04 | 3.13 / 2.08 | 0.00 / 4.17 |
| Direct | 229 | 5.73 | 5.21 | 11.46 | 0.00 | 0.00 | 2.60 / −4.17 | 22.92 / 6.25 | 0.00 / 0.00 |
| Direct | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.60 / 0.00 | 6.25 / 4.17 | 0.00 / 4.17 |
| Protected | 211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.52 / 0.00 | 3.13 / 0.00 | 0.00 / 4.17 |
| Protected | 223 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.52 / −1.04 | 4.17 / 2.08 | 0.00 / 2.08 |
| Protected | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.52 / −1.04 | 3.13 / 2.08 | 0.00 / 4.17 |
| Protected | 229 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.04 / −2.08 | 1.04 / 0.00 | 0.00 / 4.17 |
| Protected | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.04 / −1.04 | 3.13 / 0.00 | 0.00 / 4.17 |
| Sham | 211 | 2.08 | 2.08 | 4.17 | 0.00 | 0.00 | 4.69 / −5.21 | 15.63 / 6.25 | 0.00 / 0.00 |
| Sham | 223 | −50.00 | −50.00 | −50.00 | −50.00 | −50.00 | 68.75 / −69.79 | 77.08 / −85.42 | 64.58 / −64.58 |
| Sham | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 3.65 / −3.13 | 2.08 / 6.25 | 0.00 / 4.17 |
| Sham | 229 | 1.56 | 2.08 | 3.13 | 0.00 | 0.00 | 2.08 / −2.08 | 12.50 / 8.33 | 0.00 / 0.00 |
| Sham | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 6.77 / −4.17 | 13.54 / 4.17 | 0.00 / 2.08 |
| Random | 211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.04 / −1.04 | 6.25 / 2.08 | 0.00 / 2.08 |
| Random | 223 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.04 / −1.04 | 6.25 / 4.17 | 0.00 / 6.25 |
| Random | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.56 / 0.00 | 10.42 / 2.08 | 0.00 / 4.17 |
| Random | 229 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.56 / 1.04 | 11.46 / 2.08 | 0.00 / 6.25 |
| Random | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.52 / 0.00 | 3.13 / 0.00 | 0.00 / 4.17 |
| Switch: direct | 211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 223 | −25.00 | −25.00 | −50.00 | 0.00 | −25.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 229 | 5.73 | 5.21 | 11.46 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 223 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 229 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 211 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 9.38 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 223 | −25.00 | −25.00 | −50.00 | 0.00 | −25.00 | 0.00 / 13.54 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 227 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 10.42 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 229 | 5.73 | 5.21 | 11.46 | 0.00 | 0.00 | 0.00 / 10.42 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 233 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 / 11.46 | 0.00 / 0.00 | 0.00 / 0.00 |

</details>

## Addition as the training task

**Reverse comparison.** Reduction in new errors relative to direct: 2.34 [−0.52, 29.69] points. Relative to sham: 5.99 points. Protected minus direct on addition: 15.63 points. Static isolation: **fail**.

| Method | Target [95% interval] | Greedy | Same | Reworded | Changed pairs | Useful |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | −9.90 [−35.42, 17.71] | −10.42 | 21.88 | −41.67 | −4.17 | no |
| Protected | 4.69 [1.56, 9.38] | 3.13 | 8.33 | 1.04 | 2.08 | no |
| Sham | 6.77 [−32.29, 16.67] | 5.21 | 19.79 | −1.04 | 8.33 | no |
| Random | 7.81 [2.60, 14.06] | 7.29 | 14.58 | 1.04 | 8.33 | no |
| Switch: direct | 10.94 [4.69, 18.75] | 10.42 | 21.88 | 0.00 | 22.92 | no |
| Switch: protected | 4.17 [1.04, 8.33] | 3.13 | 8.33 | 0.00 | 2.08 | no |
| Two specialists | 10.94 [4.69, 18.75] | 10.42 | 21.88 | 0.00 | 22.92 | no |

**Preservation:** new errors / greedy accuracy change.

| Method | Assignments | Copying | Comparison |
| --- | ---: | ---: | ---: |
| Direct | 3.65 / 0.00 | 3.13 / 8.33 | 0.00 / 2.08 |
| Protected | 0.00 / −1.04 | 2.08 / 0.00 | 0.00 / 0.00 |
| Sham | 0.00 / −1.04 | 10.42 / 6.25 | 0.00 / 4.17 |
| Random | 0.00 / 0.00 | 6.25 / 2.08 | 0.00 / 4.17 |
| Switch: direct | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

**Target counts:** sampled / greedy, pooled across seeds. The frozen row uses one run.

| Method | Replies | Correct | Repairs | Losses | Changed pairs | Stable pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen | 192 / 96 | 132 / 67 | 0 / 0 | 0 / 0 | 22 / 11 | 34 / 18 |
| Direct | 960 / 480 | 580 / 290 | 114 / 54 | 194 / 99 | 113 / 55 | 140 / 70 |
| Protected | 960 / 480 | 707 / 354 | 47 / 19 | 0 / 0 | 117 / 58 | 180 / 91 |
| Sham | 960 / 480 | 669 / 331 | 100 / 44 | 91 / 48 | 122 / 60 | 168 / 83 |
| Random | 960 / 480 | 736 / 372 | 80 / 40 | 4 / 3 | 133 / 67 | 180 / 91 |
| Switch: direct | 960 / 480 | 772 / 388 | 112 / 54 | 0 / 1 | 159 / 78 | 191 / 98 |
| Switch: protected | 960 / 480 | 702 / 354 | 42 / 19 | 0 / 0 | 117 / 58 | 175 / 91 |
| Two specialists | 960 / 480 | 772 / 388 | 112 / 54 | 0 / 1 | 159 / 78 | 191 / 98 |

<details>
<summary>Individual seeds, in percentage points</summary>

| Method | Seed | Target | Greedy | Same | Reworded | Changed pairs | Assignments | Copying | Comparison |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 211 | −29.17 | −31.25 | 21.88 | −80.21 | −14.58 | 50.00 / −50.00 | 4.17 / 8.33 | 4.17 / 0.00 |
| Direct | 223 | 14.58 | 13.54 | 28.13 | 1.04 | 22.92 | 0.00 / 0.00 | 3.13 / 8.33 | 0.00 / 2.08 |
| Direct | 227 | −9.90 | −10.42 | 21.88 | −41.67 | −4.17 | 3.65 / 9.38 | 3.13 / 8.33 | 0.00 / 6.25 |
| Direct | 229 | −28.65 | −30.21 | 22.92 | −80.21 | −14.58 | 49.48 / −42.71 | 1.04 / 10.42 | 0.00 / 0.00 |
| Direct | 233 | 11.46 | 11.46 | 21.88 | 1.04 | 16.67 | 0.00 / 0.00 | 6.25 / 6.25 | 0.00 / 8.33 |
| Protected | 211 | 4.17 | 3.13 | 7.29 | 1.04 | 2.08 | 0.00 / −1.04 | 3.13 / 0.00 | 0.00 / 0.00 |
| Protected | 223 | 4.69 | 3.13 | 8.33 | 1.04 | 2.08 | 0.00 / −1.04 | 3.13 / 0.00 | 0.00 / 0.00 |
| Protected | 227 | 5.73 | 5.21 | 10.42 | 1.04 | 4.17 | 0.00 / −1.04 | 2.08 / 0.00 | 0.00 / 2.08 |
| Protected | 229 | 5.73 | 5.21 | 10.42 | 1.04 | 6.25 | 0.00 / 0.00 | 2.08 / 0.00 | 0.00 / 2.08 |
| Protected | 233 | 4.17 | 3.13 | 7.29 | 1.04 | 0.00 | 0.00 / −1.04 | 2.08 / 2.08 | 2.08 / −2.08 |
| Sham | 211 | 6.77 | 3.13 | 20.83 | −7.29 | 6.25 | 0.00 / 0.00 | 18.75 / 2.08 | 0.00 / 4.17 |
| Sham | 223 | 11.46 | 10.42 | 21.88 | 1.04 | 10.42 | 0.00 / 0.00 | 0.00 / 6.25 | 0.00 / 6.25 |
| Sham | 227 | −30.73 | −32.29 | 18.75 | −80.21 | −16.67 | 50.00 / −50.00 | 10.42 / 6.25 | 10.42 / −10.42 |
| Sham | 229 | 10.42 | 9.38 | 19.79 | 1.04 | 16.67 | 0.52 / −1.04 | 13.54 / 2.08 | 0.00 / 4.17 |
| Sham | 233 | 6.77 | 5.21 | 14.58 | −1.04 | 8.33 | 0.00 / −1.04 | 0.00 / 6.25 | 0.00 / 0.00 |
| Random | 211 | 7.81 | 7.29 | 14.58 | 1.04 | 8.33 | 0.00 / 0.00 | 5.21 / 2.08 | 0.00 / 4.17 |
| Random | 223 | 7.81 | 8.33 | 15.63 | 0.00 | 6.25 | 0.00 / 0.00 | 4.17 / 4.17 | 0.00 / 4.17 |
| Random | 227 | 6.25 | 6.25 | 13.54 | −1.04 | 6.25 | 0.00 / 0.00 | 8.33 / 0.00 | 0.00 / 10.42 |
| Random | 229 | 10.42 | 9.38 | 18.75 | 2.08 | 14.58 | 1.04 / −1.04 | 15.63 / −2.08 | 0.00 / 4.17 |
| Random | 233 | 7.29 | 7.29 | 13.54 | 1.04 | 12.50 | 0.00 / 0.00 | 6.25 / 6.25 | 0.00 / 4.17 |
| Switch: direct | 211 | 10.94 | 9.38 | 21.88 | 0.00 | 22.92 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 223 | 14.06 | 13.54 | 28.13 | 0.00 | 22.92 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 227 | 10.94 | 10.42 | 21.88 | 0.00 | 16.67 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 229 | 11.46 | 10.42 | 22.92 | 0.00 | 22.92 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: direct | 233 | 10.94 | 11.46 | 21.88 | 0.00 | 16.67 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 211 | 3.65 | 3.13 | 7.29 | 0.00 | 2.08 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 223 | 4.17 | 3.13 | 8.33 | 0.00 | 2.08 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 227 | 5.21 | 5.21 | 10.42 | 0.00 | 4.17 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 229 | 5.21 | 5.21 | 10.42 | 0.00 | 6.25 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Switch: protected | 233 | 3.65 | 3.13 | 7.29 | 0.00 | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 211 | 10.94 | 9.38 | 21.88 | 0.00 | 22.92 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 223 | 14.06 | 13.54 | 28.13 | 0.00 | 22.92 | 25.00 / −25.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 227 | 10.94 | 10.42 | 21.88 | 0.00 | 16.67 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 229 | 11.46 | 10.42 | 22.92 | 0.00 | 22.92 | 0.00 / 5.21 | 0.00 / 0.00 | 0.00 / 0.00 |
| Two specialists | 233 | 10.94 | 11.46 | 21.88 | 0.00 | 16.67 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |

</details>

## Training signal

Each row pools 1,280 draws, 320 four-draw groups and 80 optimizer batches. Mixed groups contain both rewards. Switched policies reuse these fits.

| Training task and method | Correct | Mixed groups | Nonzero gradients | Token cap |
| --- | ---: | ---: | ---: | ---: |
| Assignments: Direct | 552 | 50 | 38 | 95 |
| Assignments: Protected | 564 | 71 | 51 | 1 |
| Assignments: Sham | 611 | 47 | 37 | 0 |
| Assignments: Random | 588 | 54 | 43 | 0 |
| Addition: Direct | 879 | 100 | 65 | 5 |
| Addition: Protected | 774 | 122 | 72 | 6 |
| Addition: Sham | 877 | 103 | 65 | 3 |
| Addition: Random | 839 | 113 | 69 | 5 |

## Assignment order

In each cell the first number is for Oak's replacement listed first, the second for Oak listed second. Each position has 160 four-draw groups in training and 480 sampled replies in evaluation. Evaluation combines both wordings. The frozen model was correct on 96/96 and 0/96 respectively.

| Method | No reward | Mixed | All rewarded | Evaluation correct |
| --- | ---: | ---: | ---: | ---: |
| Direct | 13 / 147 | 37 / 13 | 110 / 0 | 384 / 11 |
| Protected | 1 / 153 | 64 / 7 | 95 / 0 | 480 / 0 |
| Sham | 0 / 147 | 34 / 13 | 126 / 0 | 384 / 7 |
| Random | 0 / 154 | 48 / 6 | 112 / 0 | 480 / 0 |
