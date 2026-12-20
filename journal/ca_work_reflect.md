# What changes when a branch goes quiet?

**[Dependencies](ca_work_nodes.md) · [Test record](ca_work_turbo.md)**

**A lesson removes future switching only where its excluded candidates would have caused activity, and only a machine that can skip that activity can turn it into saved execution.**

## A cost law for a particular circuit

Use the [direct reader](../research/ca_applications/activity.py). Let there be `n=2^d` pins, `d≥1`, in a complete binary OR tree. Present a bit vector and its complement, once each. A leaf receives two consecutive pulses in exactly one of these presentations. Each pair of pulses makes two visits at W and one at V, even if the pin was excluded. The **first** arrival at V qualifies for the tree. The other time slot has no copy.

For level `j` partition the ordered leaves into aligned blocks of length `2^j`. Let `Bⱼ` be the number of distinct **(block, answer bit)** pairs represented among live leaves. A block contributes 0 if empty, 1 for unanimity, 2 for disagreement. `B₀=m` is the number of surviving pins. `B_d` counts the active output rails. A parent receives two pulses per firing child and the child paths meet at one output. [The join law](../research/ca_routing/LearningCells.lean) allows either initial output orientation.

```text
leaf visits         = 3n
fired timed copies  = 2 Σ[j=0..d−1] Bⱼ
tree visits         =   Σ[j=1..d] (2 Bⱼ₋₁ + Bⱼ)
total visits        = 3n + 2m + 3 Σ[j=1..d−1] Bⱼ + B_d
scheduled copies    = 8(n−1)
scheduled ticks     = 2(2+3d)
```

Removing a leaf erases its own contribution at level zero and can remove at most one (block, bit) pair per higher level. Every loss propagates up its own path until another witness appears. The change in total visits lies in `[2,3d]` for a single removal, including removal of the last possible pin. For one **unpaired** presentation it can be zero. Without the complement, a requested zero may never exercise that candidate. After identification the remaining work on a pair is exactly `3n+3d`. Thus this reader **cannot** have sublinear visit cost in `n`, even with perfect knowledge.

The same number of explanations and the same root answer can leave different numbers of occupied blocks. Conversely, one query may occupy exactly the same blocks before and after a layout change. Counting uncertainty in the output alone loses the information needed to calculate work.

## The matched comparison

The logical teaching drives are `AA, CC, F0, 69`. Physically permute pin `i` to the reversal of the three binary digits of `i`, including the input wires for **every** query and lesson. This maps the physical drives to `F0, CC, AA, 69`. The label stream stays unchanged. The public permutation is fixed before the hidden pin is chosen. Matching labels therefore keeps exactly the same **logical** candidates. A coordinate permutation also preserves complement. The outputs must agree byte for byte even on ambiguous prefixes.

After the first lesson the two layouts leave a parity class of indices or one contiguous half. After two they leave two separated pins or one sibling pair. At the same level, forming larger blocks by merging disjoint groups cannot increase the number of distinct bits represented. The alignment of a power-of-two surviving subcube with the tree determines how soon these merges happen. After identification there is just one path in either layout. Count teaching separately: a particular physical branch can cost more to train even if later questions cost less.

## Generalization after the crossover test

The following arguments extend the finite experiment. Their assumptions matter: a complete balanced tree, equal cost per visit, and clean observations that fix successive low-order index bits. The [Lean file](../research/ca_work/Work.lean) checks the local join, path differences, cost accounting and implications of the level bounds. The placement and workload arguments below are written proofs.

**Which individual requests benefit?** Let `t` of the `d` index bits have been learned, with `1≤t<d`. There are `m=2^(d−t)` survivors. The straight layout leaves a residue class modulo `2^t`. Reversing index bits puts all survivors in one aligned block of size `m`. At any internal level `1≤j<d`, the number of occupied blocks of size `q=2^j` is

```text
straight  S = min(m, n/q)     (one survivor per occupied block or all blocks occupied)
reversed  A = max(1, m/q)     (one block or m/q full blocks)
```

If `q≥m`, then `A=1` and `S≥2`. Otherwise both `m` and `n/q` are at least `2m/q` since `q≥2` and `n≥2m`. Hence `2A≤S`. Each occupied block can contribute either one or two distinct answer polarities. Even the largest possible reversed count is no larger than the smallest possible straight count. The leaves and root match. The cost law gives weakly lower visit and message counts **for every requested word**, relative to this particular spread layout. At `t=d` the costs coincide. At `t=0` equal total cost over the whole uniform sweep follows by permuting the words; the per-word inequality need not hold.

**Which placements minimize the sweep?** Across all `2^n` queries and complements, a block containing `u` surviving pins sends `F(u)=2^(n+1)−2^(n+1−u)` signals. The marginal cost `F(u+1)−F(u)=2^(n−u)` strictly decreases with `u`. Move one survivor from a smaller nonempty block to an equally or more occupied block with room: the total strictly decreases. Thus packing blocks to capacity, with at most one partial block, minimizes the sum at that level. Distributing counts as evenly as possible maximizes it. A contiguous aligned group achieves every minimum simultaneously. The residue class achieves every maximum. Summing the nonnegative level coefficients proves the result for the whole sweep. Neither result asserts one uniquely optimal order or optimality for skewed requests. [Placement search and a counterexample](ca_work_turbo.md#placement-and-workload)

**What does one removal save?** On the affected rail, walk from a removed leaf toward the root. Each silent sibling costs the old execution three visits that disappear. At the first active sibling two visits disappear and the unchanged parent stops the difference. The other rail is unchanged. The exact saving belongs to `{3j+2 : 0≤j<d} ∪ {3d}`. [Proofs](../research/ca_work/Work.lean) `difference`, `pairedDifference`, `strictBound` and `noOtherWitness` cover the sibling recurrence and bounds. This calculation refers to the query program after drain. The PowerVR boundary case illustrates why that qualification is necessary.

## Recovery contract

Assume a fixed hidden wire and three observation rounds. At most one round may be arbitrarily corrupted. Each other round has a correct majority on each of the four triplets. A completed bank has a singleton or empty set of live pins. Snapshot the presence and absence of each pin with two visits to its working switch, then retire the bank completely. A trace of an old decision can influence later computations through previously scheduled copies; a new visit to that bank is forbidden.

Let `aᵢ,bᵢ,cᵢ` denote the three eligibility bits for pin `i`. Two rounds justify releasing a pin only on `aᵢ AND bᵢ`. If A and B disagree, either could be the sole faulty observer. With three rounds, write a new exclusion exactly when at least two of `!aᵢ,!bᵢ,!cᵢ` are true. A correct pair therefore reinstates the true pin and excludes every other one. Two mistaken agreeing rounds can outvote the truth. A changed device is outside the fixed-wire guarantee.

Delayed copies, the observation rounds, spare switches and voting clock are part of the design. This is a bounded protocol. It leaves open whether revision can be made cheap, initiated by the learner itself, or repeated indefinitely with finite immutable storage.
