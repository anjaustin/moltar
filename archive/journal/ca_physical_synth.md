# What learned, what stayed still, and what ran on the Moto

**19–20 December 2026.** The Moto's MediaTek AIE computed **two logical ticks per frame**. Five frames carried a prepared field through an entire learning example and a query. The phone's PowerVR GPU ran a feedback loop inside one dispatch. In a separate GPU experiment a 32-switch circuit attained the minimum possible error count on an exhaustive test of unseen inputs.

| Question | Evidence | Boundary |
|---|---|---|
| Did the AIE execute cellular computation? | The first series tested 18 successive ticks, all 64 local contexts, all 16 Boolean operations on all four input pairs and a disjunction exercise. The second tested ten ticks in five frames and all 512 local inputs of a new encoding. With interventions and repeats, **27 jobs returned 46,364,400 matching bytes**. | The host submitted each frame. In the first series it also supplied scheduled inputs and timed connections. In the second it transported individual measured bits between frames with no further launches on the grid. |
| Did an accelerator sustain feedback without intermediate host decisions or transport? | **Yes, on the GPU.** In one OpenCL dispatch, 256 histories made 1,536 checks and 282 revisions. Removing the return wire caused 336 incorrect issued forecasts. Removing the two error copies prevented every revision. | The clock, wiring and finite input histories were supplied in advance. This was bounded execution, with no live environmental sensor. Autonomous recurrence on the **AIE itself** remains open. |
| Did it learn a rule that applies to unseen inputs? | **Yes, under an explicit model class.** A separate GPU dispatch tested every target and ordered training pair for four parities. The learner answered all 9,024 determined unseen queries correctly. It made 2,688 errors in 5,376 ambiguous cases. | Each ambiguous transcript supported equally many targets for each answer. No predictor restricted to the same evidence could do better in total. A conventional consistent learner tied the result. |

## The AIE: what changes inside a frame?

Give a switch two successive arrivals. The first changes its direction, the second takes the other exit, and the final orientation looks untouched. This happened at **538 sites in the first two-tick frame**. The AIE returned the intermediate state and both sets of departures. To get the next input the host copied one bit per direction to the corresponding neighbor and one switch bit back to the same site. The AIE evaluated the logic of the two ticks by a single feed-forward calculation. There was no intermediate host read. [Why the new encoding works](ca_physical_reflect.md#5-two-ticks-in-one-frame)

In one trial the teacher said `11 → 0`. For a disjunction of the two raw bits this rules out both. At tick 2 each exclusion pulse visited a record, at 3 it reached the working switch, and at 4 the unseen query `01` arrived. At tick 9 the answer was **0**. Reverse just the two record directions: both records still receive their writes, but the pulses miss the working switches and the answer becomes **1**. The training word, label and query were initially present as pulses at different distances. The result is a single update and read on a prepared grid.

**A failed freeze test.** Through tick 9 the 32 written records across intact and diverted trials had zero later visits. Continuing the packed field on CPU let stray traffic reach six of them, first at tick 34. A placement with eight trials along a descending diagonal keeps every other trial outside each trial's possible inputs. Lean checks the isolation argument. Replaying all 64 trials in eight such batches on CPU preserved every measured trial through the answer and left every record quiet through drain. That layout has not run on the phone. [Measurements and control](ca_physical_turbo.md#4-two-ticks-per-aie-frame)

## The GPU: one change in the teacher, one change in the future

Four candidate rules take the XOR of input bits `(0,3)`, `(2,3)`, `(0,1)` or `(1,2)`. Bit 0 is the least significant. The circuit predicts 1 if any remaining candidate says 1. After predicting, it eliminates candidates contradicted by the label. The accelerator computed these parities from single-bit launches.

Here are three lanes of the [actual GPU response](../research/ca_routing/physical/parity/gpu.xz). All received words `2`, `4`, then the same sequence of unlabeled queries `0…15`. Both teaching predictions were `1,1`. The query `6` combines the two taught bits. Neither example alone forces the answer.

| Lane | Labels for 2, 4 | What changed | Answer on 6 |
|---:|---|---|---:|
| 36 | `0,0` | Two eliminations at tick 18, one at 44. Only `(0,3)` remains. | **0** |
| 292 | `0,1` | Same first change. At tick 50 the other candidate is eliminated. Only `(2,3)` remains. | **1** |
| 1,060 | `0,0` | Cut the path into the records. No eliminations. | **1** |

The first and second label signals can enter only after ticks 13 and 39 respectively. The query above was read at tick 149. Candidate identities and answers never appear in the kernel input as target fields. An [independent reader](../research/ca_routing/physical_audit.py#L148-L219) checks that indistinguishable histories produced identical intermediate traces before the next label.

## What “frozen” means here

The second design puts the record directly below the working switch. On elimination, a pulse visits that record once. Its northward departure updates the working switch. **After 2,304 writes there were zero further visits across 565,248 frozen bit-ticks.** Cutting the connection into the records caused 2,712 errors on the 9,024 determined queries.

The working copies still flipped 43,776 times after their corresponding records were written. An isolated record in the first design could be removed without changing its prediction. The second design requires the record for the update; later reads still use the working copy. These are counts of simulated switch transitions executed in hardware. The experiment measured neither transistor inactivity nor energy savings.

## How far the proof goes

For any finite list of `n` binary candidates that includes the target, the elimination rule makes at most `n−1` mistakes on any clean sequence. When the list has the XOR symmetry of the tested parities, **`2^mistakes ≤ n`**. For the four physical candidates, two mistakes are attainable and three are impossible. The proof also bounds generalization error for independently drawn examples and shows why an unrestricted unseen label cannot be guaranteed. [Learning theorems](../research/ca_routing/Learning.lean) · [Switch and circuit proofs](../research/ca_routing/LearningCells.lean)

The [general construction](../research/ca_routing/tables.py) can evaluate any finite collection of Boolean truth tables on fixed-width inputs with switches and timed copies. The class is built into the wiring; examples select among its members. On CPU it passed every table through three input bits. A single 1,042-site circuit also learned 16 three-input rules and answered 64/64 held-out queries. The general construction grows exponentially with input width. A mislabeled example can eliminate the truth permanently. Discovering the candidate class, recovering from bad labels while preserving frozen decisions, and closing the loop inside the AIE are separate unsolved problems.

**Replay the independent evidence readers offline, from the repository root:**

```sh
python3 -B -I -S research/ca_routing/physical_audit.py
python3 -B -I -S research/ca_routing/paired_audit.py
```

[Experiments, controls and reproduction](ca_physical_turbo.md) · [Derivations and wiring](ca_physical_reflect.md) · [Dependencies](ca_physical_nodes.md) · [Experimental brief](ca_physical_raw.md) · [Research report](../reports/Computing%20with%20cellular%20routing.md)
