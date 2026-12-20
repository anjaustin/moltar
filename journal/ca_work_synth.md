# When learning makes a machine quieter

**20 December 2026 · [Research report](../reports/Learning%20and%20computational%20activity.md) · [Reproduce](../research/ca_work/README.md)**

**Keeping the surviving explanations together reduced both logical work and measured execution time on the Moto CPU during calibration.** We could predict which of two layouts would win, then change the winner by reversing the order of the lessons. Each comparison held the observations, requests and answers fixed.

## What changed

An eight-pin instrument asks which input an output follows. Each lesson rules out incompatible pins. We ran one sweep of all 256 possible input bytes after each of four lessons. Each layout returned exactly the same 672 definite answers and 352 deferrals, with zero wrong decisions. Grouping the surviving candidates saved **2,415 switch transitions and 1,610 transmitted pulses per session**, including teaching. The clock still ran for 22,664 ticks.

The Moto ran a C simulator that visits occupied switches and follows their links. Each timing panel covered eight sessions, one per possible pin. In the first experiment, reversing the physical pin indices kept the survivors together. In the second, we reversed which index bits the lessons established first.

| First three drives | Layout that grouped survivors | Paired elapsed wins | Median time saved per 8,192 requests |
|---|---|---:|---:|
| `AA CC F0` | Reversed | 24/24 | 142,884.5 ns |
| `F0 CC AA` | Straight | 24/24 | 146,077.5 ns |

The fourth drive was always `69`. When all requests waited until calibration ended, both layouts took exactly the same query work. The remaining timing differences changed sign across trials. [Raw data and controls](ca_work_turbo.md#physical-results)

## Why this is useful

The number of remaining possibilities does not specify the work. For each branch in the tree, ask whether its surviving pins produce **zero, one or two distinct answers**. These counts determine how much traffic the tree must carry. Two instruments with exactly the same knowledge can pay different costs to apply it. [Law and placement proof](ca_work_reflect.md)

The best execution method changed too. During calibration the fixed scan beat event processing in all 96 comparisons. When requests waited until identification, event processing beat the scan in all 96. A conventional byte mask was much faster than either simulation. These tests measured in-memory CPU execution on one handset. They establish no energy saving or accelerator speedup.

## What broke

* A learner can do extra work. The archived PowerVR run had 288 first-question windows with extra arrivals from teaching. One AIE tile used 50 visits against 49 in a control that returned the same answer. [Historical traces](ca_work_turbo.md#where-the-archived-accelerators-disagree)
* The reader continues to touch every input. With one surviving pin among 1,024, it needed 3,102 visits. Only 30 were in the tree. [Scaling](ca_work_turbo.md#removal-and-scaling)
* A quiet machine can be wrong. A new simulated recovery circuit preserved all retired banks at every tick while recovering all 368 cases with at most one bad calibration round. With two bad rounds, it accepted 168 wrong identifications. It requires three rounds and a fresh bank. [Recovery](ca_work_turbo.md#can-old-banks-stay-completely-still-during-recovery)

## Decision

Use conventional bit masks for a product with eight pins. For cellular research, test whether the learned state can also suppress sensor reads. Count addressing, confirmation and recovery as part of the service. The current input protocol forces three visits per pin even after the answer is known. That is the next constraint to change.

**Lincoln Manifold Method:** [RAW](ca_work_raw.md) · [NODES](ca_work_nodes.md) · [REFLECT](ca_work_reflect.md) · [TURBOCHARGER](ca_work_turbo.md) · [Research report](../reports/Learning%20and%20computational%20activity.md)
