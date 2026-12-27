# P2 results for all eight projection methods

[Decision and examples](README.md) · [Methods](PROTOCOL.md) ·
[Projection diagnostics](STRUCTURE.md) · [Record hashes](records/records.sha256)

## Median evaluation accuracy

![Paired transfer estimates and 95% intervals. All include zero.](transfer.svg)

Each cell gives **sampled / greedy** accuracy in percent. For sampling,
average two pass@1 streams before taking the median over training seeds.
The frozen baseline has one run. The last column uses the median of
within-seed **sampled transfer** differences in percentage points, with
paired 95% bootstrap intervals. Only A6 versus A3 was primary.

| Projection | Development (48) | Transfer (64) | Retention (32) | Transfer vs A3 |
|---|---:|---:|---:|---:|
| Frozen | 52.08 / 50.00 | 42.97 / 46.88 | 46.88 / 50.00 | — |
| A3 random | 50.00 / 50.00 | 50.00 / 53.13 | 35.94 / 43.75 | reference |
| A4 activation | 52.08 / 50.00 | 50.00 / 50.00 | 46.88 / 50.00 | 0 [−9.38, +7.03] |
| A5 high Fisher | 50.00 / 50.00 | 51.56 / 51.56 | 32.81 / 43.75 | +1.56 [−2.34, +10.94] |
| A5 low Fisher | 52.08 / 50.00 | 42.97 / 45.31 | 46.88 / 50.00 | −7.03 [−14.84, +0.78] |
| A5 mixed | 50.00 / 50.00 | 50.78 / 51.56 | 37.50 / 40.63 | +0.78 [−3.13, +7.81] |
| **A6 combined** | **50.00 / 50.00** | **51.56 / 50.00** | **43.75 / 46.88** | **+2.34 [−4.69, +9.38]** |
| A7 random | 51.04 / 50.00 | 47.66 / 45.31 | 46.88 / 50.00 | +0.78 [−7.03, +4.69] |
| A7 guided | 51.04 / 50.00 | 46.09 / 46.88 | 46.88 / 50.00 | −3.13 [−9.38, +2.34] |

Every interval includes zero. High Fisher and A6 had the same sampled
median. Against high Fisher, A6 repaired 32 transfer replies and lost
34, with a paired median of zero. Low Fisher came closest to leaving
greedy replies unchanged: 27 of 720 differed from frozen, compared with
168 for A6. Each A7 arm used the same alternative blocks within a seed.

## Task breakdown

Correct replies pooled over the five training seeds, **sampled / greedy**.
The denominator row applies to each trained method. The single frozen
run is [listed separately](README.md#how-demanding-were-the-new-tests).
The repeated measurements share prompts and sampling streams.

| Method | Sums | Assignments | Extrema | Rules | Copy | Predecessor |
|---|---:|---:|---:|---:|---:|---:|
| Trials | 240 / 120 | 240 / 120 | 320 / 160 | 320 / 160 | 160 / 80 | 160 / 80 |
| A3 | 4 / 2 | 239 / 120 | 149 / 73 | 166 / 87 | 122 / 73 | 0 / 0 |
| A4 | 8 / 0 | 240 / 120 | 140 / 70 | 170 / 83 | 146 / 80 | 0 / 0 |
| A5 high | 4 / 2 | 240 / 120 | 146 / 72 | 186 / 94 | 112 / 71 | 0 / 0 |
| A5 low | 10 / 2 | 240 / 120 | 140 / 70 | 138 / 76 | 150 / 80 | 0 / 0 |
| A5 mixed | 2 / 1 | 240 / 120 | 147 / 71 | 179 / 91 | 117 / 69 | 1 / 0 |
| A6 | 6 / 2 | 238 / 120 | 140 / 70 | 190 / 94 | 120 / 72 | 0 / 0 |
| A7 random | 6 / 1 | 240 / 120 | 143 / 71 | 167 / 84 | 139 / 76 | 1 / 0 |
| A7 guided | 6 / 2 | 240 / 120 | 144 / 72 | 151 / 79 | 137 / 77 | 0 / 0 |

## Completion and paired behavior

All **7,872 transfer** and **3,936 retention** replies were complete
integers. On these panels conditional accuracy equals overall accuracy.
Every correct evaluation reply took two tokens including EOS. All 1,066
truncations and all 470 completed invalid replies occurred on worded
sums. No evaluation reply met the repeated-span criterion.

For sampled development, the first two columns count failures out of
480 replies per trained method. The third is correct / completed, keeping
invalid completions in the denominator. A method that truncates many
hard sums can score well among its remaining completions.
The last two columns count sampled **transfer** pairs with both
answers correct, out of 160 in each condition.

| Method | Truncated | Invalid | Conditional development | Change required | Answer fixed |
|---|---:|---:|---:|---:|---:|
| A3 | 80 | 68 | 243/400 | 14 | 74 |
| A4 | 53 | 33 | 248/427 | 20 | 71 |
| A5 high | 88 | 51 | 244/392 | 15 | 81 |
| A5 low | 30 | 20 | 250/450 | 11 | 70 |
| A5 mixed | 154 | 26 | 242/326 | 12 | 78 |
| A6 | 85 | 56 | 244/395 | 19 | 77 |
| A7 random | 98 | 31 | 246/382 | 17 | 72 |
| A7 guided | 82 | 40 | 246/398 | 17 | 72 |

## Training signal and cost

Each method used 1,280 full-vocabulary draws across 320 prompt groups
and 80 batches. “Mixed” counts four-draw groups that supplied both
reward values. “Nonzero” counts batches with a nonzero policy gradient.
With momentum, a zero-gradient batch can still move the adapter.

| Method | Rewarded | Mixed sums | Mixed assignments | Nonzero | Hit token cap |
|---|---:|---:|---:|---:|---:|
| A3 | 972 | 65 | 61 | 73 | 6 |
| A4 | 925 | 66 | 82 | 75 | 7 |
| A5 high | 1,014 | 60 | 44 | 66 | 11 |
| A5 low | 916 | 65 | 83 | 75 | 6 |
| A5 mixed | 1,013 | 61 | 48 | 70 | 14 |
| A6 | 985 | 57 | 45 | 64 | 12 |
| A7 random | 965 | 65 | 67 | 73 | 11 |
| A7 guided | 1,002 | 65 | 49 | 70 | 7 |

Both rewards occurred in 983/2,560 groups (38.4%), compared with
58/1,152 (5.0%) in P1. Both families supplied gradients. The tasks,
optimizer and projections changed, so this is a comparison of signal
availability only. Of 640 batches, 566 had nonzero gradients. All
40 final weight norms were between 0.59999992 and 0.60000029 before
rounding. No base parameters changed.

On the M4, calibration took 6.19 seconds. Setup for the structural pass
took 0.94 s, profiling 6.93 s, projection construction and saving 0.016 s
and the separate diagnostic 2.54 s. The training comparison gave every
method identical forward, backward and reward budgets. A fully random
adapter used alone could skip the supervised profile and omit computation
at inactive sites. Four methods ran per batch; two groups ran concurrently.
The ten group times summed to 714.43 s for fitting and 1,054.02 s for
evaluation, with medians of 71.62 and 97.33 s. These overlapping wall
times include contention. They cannot establish a compute advantage.

## Reproducibility checks

* [Audit](records/audit.jsonl): perturbing the other policies left the
  selected policy's logits and gradient unchanged at fixed shape. Cross-policy
  derivatives were zero. A smaller batch changed logits by up to 0.125,
  even though all 16 greedy token choices matched. All scored arms used
  the same batch shape. Zero adapters reproduced the frozen responses.
* [Profiling](records/profile.jsonl): all 40 projection digests,
  spectra and captured energies reproduced from a second live pass
  and from the saved measurements. The `targets` field inherited from
  P1 in the calibration inventory lists the **old** default sites.
  See `maps` in the P2 profile for the actual sites and projection hashes.
* **Fresh training replay:** with the same maps in a separate working
  directory, seed 101 group 0 reproduced all four coefficient vectors,
  1,024 training responses, logged gradient norms and 1,728 evaluation
  replies. Replay timings were excluded from the totals above.
* [PEFT round trip](records/compatibility.jsonl): A3 and A6 at seed 101
  each used 64 trainable bytes, 120,480 bytes of serialized adapter
  tensors including factors and maps, and 126,547 bytes including
  metadata and model card. On eight calibration prompts, both reloaded
  adapters reproduced the batched logits exactly at the prompt and after
  the gold integer. Gradient cosines exceeded 0.999999. The BF16
  checkpoint was 708,984,464 bytes. We retained hashes and measurements
  only; [reproduction instructions](REPRODUCE.md) cover regeneration.
