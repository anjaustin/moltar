# What did 16 shared coefficients change?

**Decision: stop after P1.** Random TinyLoRA worked end to end on
BF16 LFM2.5-350M. The gain under recommended sampling depended on two
room updates. All five primary adapters gave exactly the same greedy
replies as the frozen model. Every trained configuration missed every
development arithmetic question. The pilot provides no evidence of
transferable reasoning improvement.

[Prospective plan](PROTOCOL.md) · [Frozen baseline and merge](baseline_report.md) ·
[Training](train.py) · [Offline recount and live reproduction](REPRODUCE.md)

## Five training seeds

Each entry counts correct complete answers out of 48, in seed order
41, 43, 47, 53, 59. Each adapter had 72 training prompts, 288 sampled
replies and 18 optimizer steps. Evaluation used the same 24 pairs,
templates and sampling seed in every arm. The intervals resample whole
pairs and training seeds. Changes are in percentage points against the
frozen model under the same decoder.

| Decoder | Frozen | Adapter | Correct by seed | Median change | Paired 95% interval |
|---|---:|---|---|---:|---:|
| Recommended | 19 | TinyLoRA | 21, 21, 20, 21, 21 | +4.17 | 0 to +10.42 |
| Recommended | 19 | LoRA | 20, 20, 20, 18, 21 | +2.08 | −2.08 to +6.25 |
| Greedy | 20 | TinyLoRA | 20, 20, 20, 20, 20 | 0 | 0 to 0 |
| Greedy | 20 | LoRA | 20, 20, 20, 20, 21 | 0 | 0 to +2.08 |

The [gate](PROTOCOL.md#p1) required a positive lower bound, a positive
greedy median and no median loss of correct pairs in either family.
TinyLoRA met only the last condition. With recommended sampling, each
primary TinyLoRA run passed **5/16 changed-target pairs**, exactly the
frozen count. On the eight unchanged-target controls, four runs passed
four pairs and one passed three; the frozen model passed three.

Two prompts explain all nine additional correct responses across the
five sampled runs. On item 26, East moves to room 28 and West to room
10. Asked about West, the frozen model answered 28. Every primary
TinyLoRA run sampled 10. Change West's room to 29 in item 27 and every
run still answered 28. On item 34, four runs recovered the correct
room, 12, which frozen greedy decoding already gave. The paired control
changed only East's room. See [every response](records/eval_results.csv).

## Training signal and completion

All **2,304/2,304** register-update training samples were correct.
Only **71/2,304** arithmetic training samples were correct. Four
draws on a prompt earned different rewards in **58/1,152** groups,
all in arithmetic. With the leave-one-out baseline, every other group
contributed zero policy gradient. Only 55 of 288 batches had a nonzero
gradient. Adam can still move parameters on a zero-gradient step via
its running moments. The observed room gains therefore occurred even
though the update prompts supplied no within-group learning signal.

The frozen, primary TinyLoRA and six exploratory TinyLoRA runs
completed every development reply. In the primary TinyLoRA runs,
accuracy conditional on completion was 104/240 with sampling and
100/240 greedy, the same as overall accuracy. For LoRA, the corresponding
figures were 99/236 and 101/235, versus 99/240 and 101/240 overall.
All nine truncations were item 11, ending with `19 - 16 + 27 =`.
The red shelf actually started with 26 books. There were no invalid
completed formats or repeated spans. These totals pool repeated
measurements of the same 48 prompts.

## Rank, vector length and sharing

The six exploratory settings only used seed 41. Each column of
scores counts individual answers and complete pairs out of 48 and
24. The final column gives the Frobenius norm of the combined weight
update before BF16 rounding. Directions count the measured rank of the
random maps stacked across targets in each sharing group.

| Rank | Groups × u | Directions | Recommended | Greedy | Adapter bytes | Update norm |
|---:|---:|---:|---:|---:|---:|---:|
| 4 (primary) | 1 × 16 | 16 | 21 / 9 | 20 / 9 | 126,378 | 0.337 |
| 2 | 1 × 16 | 16 | 20 / 8 | 21 / 9 | 65,954 | 0.264 |
| 8 | 1 × 16 | 16 | 21 / 9 | 21 / 9 | 253,370 | 0.427 |
| 4 | 1 × 8 | 8 | 21 / 9 | 20 / 9 | 124,289 | 0.335 |
| 4 | 1 × 32 | 32 | 21 / 9 | 20 / 9 | 130,538 | 0.416 |
| 4 | 1 × 64 | 64 | 21 / 9 | 20 / 9 | 138,858 | 0.364 |
| 4 | 2 × 8 | 8 + 8 | 20 / 8 | 20 / 9 | 124,408 | 0.298 |

The primary TinyLoRA vector had 16 FP32 entries (64 bytes) versus
14,336 for LoRA (57,344 bytes). Including all factors, projections,
configuration and model card, TinyLoRA used 126,378 bytes and LoRA
64,862. Median training time was 13.46 and 14.01 seconds respectively
on the M4, with median setup times of 0.85 and 0.58 seconds.
The 16 training loops took 224.27 seconds in total. Setup includes
model loading and the frozen-weight check. Other checks ran concurrently
for part of the experiment. The arms matched sample and step budgets;
their update norms, arithmetic costs and wall times differed. These
timings cannot establish a compute advantage.

## What remains open

The rank-four smoke adapter [passed save, reload and merge](baseline_report.md#adapter-compatibility).
The reinforcement-learning comparisons used unmerged adapters.
The [logs](records/training_log.jsonl) and [configurations](records/adapter_config.json)
cover every trained arm. The two reserved partitions were never scored.
No guided directions, curvature estimates, quantized deployments or
production changes were attempted. The proposed advantages of structural
guidance and localization remain untested. The sampled improvement alone
cannot distinguish recovery of an existing skill from training noise.

The main constraint for another pilot is reward variation. A useful
next experiment would screen a separate calibration split for tasks
where the model sometimes earns and sometimes misses the full-answer
reward. Freeze fresh training and development inputs before testing that
change. Keep the current development failures in the record.
