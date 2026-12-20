# A switch that rules out a hypothesis

**A contradiction can write its own exclusion exactly once, and the pulse leaving that record can change every later prediction.** The guarantee depends on which contradictions are conclusive. This section separates the learning algorithm, the circuit implementing it, and the two device interfaces.

## 1. Which claim is possible?

Fix a binary function `f`, a finite list of labeled examples and an input `x` absent from that list. Any deterministic learner returns some bit `p` there. Define `g` to agree with `f` everywhere except possibly at `x`, where it returns `1−p`. The learner has exactly the same evidence and fails on `g`. The argument permits arbitrarily much memory. See [`unrestricted`](../research/ca_routing/Learning.lean#L153-L163).

The constructive question is therefore about **a specified class**. We use two established algorithms: [eliminating active literals after negative examples](https://cs.ox.ac.uk/people/varun.kanade/teaching/CLT-MT2018/lectures/mistakebound-online.pdf) and [Mitchell's version spaces](https://ijcai.org/proceedings/1977/68). We explicitly store a bit per candidate. The [finite-class generalization argument](https://www.cs.princeton.edu/courses/archive/spring13/cos511/scribe_notes/0212.pdf) and the mistake-bound viewpoint also have established precedents. The engineering question is whether the same cellular dynamics can perform the necessary computation, make feedback causal and enforce inactivity after exclusion. We make no priority claim.

Let `V` be a finite list of binary functions. Predict with `OR {h(x) : h ∈ V}` before updating. The empty OR is zero.

* **Disjunction mode.** The target is the OR of a sublist `G`. For `y=0` remove every `h` with `h(x)=1`; for `y=1` change nothing. No constituent of `G` can be removed on clean data.
* **Single-target mode.** The target is a member of `V`. Remove all candidates with `h(x)≠y`. Induction gives the exact remaining list: the candidates agreeing with every label. The circuit uses both label polarities in this mode.

In both modes retained true constituents preclude false negatives. Every false positive removes at least one active candidate. Starting with `n` entries this gives at most `n−|G|` mistakes in disjunction mode and `n−1` in single-target mode, including repetitions and adversarial ordering. A negative training point can never turn positive later; each positive training point retains its witness. [Membership, consistency and mistake proofs](../research/ca_routing/Learning.lean#L11-L128)

The prediction can be an OR outside the original class. On a population of `N>0` entries, with duplicates allowed, draw `m` times independently with replacement. An output wrong on `k` or more entries is consistent with at most `(N−k)^m` of the `N^m` ordered samples, for `0≤k≤N`. The output is a vote over a sublist, so at most `2^n` choices suffice. Thus:

```text
Pr[at least k population errors] ≤ min(1, 2^n · (N−k)^m / N^m).
```

Lean proves this [integer counting inequality](../research/ca_routing/Learning.lean#L165-L274) for every finite population. The same finite union bound gives `2^n (1−ε)^m` for risk at least `ε` under any fixed distribution with measurable candidates and i.i.d. draws. This last probability statement is a mathematical corollary; the Lean file uses lists and integers. The bound can be loose. Clean labels and a target inside the specified family are essential.

## 2. When all uncertainty is a tie

A list is symmetric here if, for every pair `a,b` of members, replacing all `h` by `h XOR a XOR b` permutes the list. All operations are pointwise. This holds for a singleton. Appending a copy of an existing symmetric list translated by an arbitrary Boolean function preserves symmetry. This constructs affine families, including all linear parities and the four masks `9,12,3,6` used on the phone. [Construction and instance](../research/ca_routing/Learning.lean#L374-L460)

If `a,b` survive the same examples they agree on those examples, so translating by `a XOR b` preserves consistency. Whenever they disagree at a query, translation flips every answer there. It pairs candidates predicting zero with candidates predicting one. Consequently:

1. On a unanimous query the vote is correct. On an ambiguous query every answer makes exactly half the surviving targets wrong. Under equal weight per compatible target the vote minimizes errors for every transcript.
2. Every online mistake halves the surviving count. Correct answers can shrink it further. The truth survives, hence `2^mistakes ≤ n` for every finite sequence. In the tested bank target `9` and inputs `2,4` attain two errors.

These statements follow from [symmetry preservation, optimality and halving](../research/ca_routing/Learning.lean#L276-L372). For unequal weights or arbitrary classes the OR can favor a minority. For instance a bank of three rules with outputs `0,0,1` at a point gives a positive vote. A majority vote makes fewer mistakes there under equal weights.

The hardware census used all 256 ordered input pairs including repeats, every target once per pair, and all 16 subsequent queries without any query labels. Group solely by `(a,y₁,b,y₂,x)`, excluding `x=a` and `x=b`. Within a group the learner can make only one prediction. A group with `n₀,n₁` true labels costs at least `min(n₀,n₁)` mistakes. There were 9,660 groups. Of these, 2,304 had counts `(1,1)` and 192 had `(2,2)`; every other group was unanimous. The lower bound is exactly `2,304 + 2·192 = 2,688`. This remains a lower bound on the expected mistakes of a randomized predictor. It excludes giving a predictor the target, the lane number, or other trials as side information.

## 3. Where the decision occurs

Each rectangle is open to the north and east. An occupied site toggles and sends a pulse north for old zero or east for old one. Equal-time arrivals merge. The only additions are fixed copies of **occupancy** from specified sites to boundary ports at strictly later ticks, with delays and fan-out. Within an example use the following five sites per candidate:

```text
 V   (tap)
 ↑
 W   (working exclusion)    G → Z   (comparison and tap)
 ↑
 R   (write-once exclusion)
```

All start at zero. The two terminal switches have no successors. Their orientations can vary. At example boundaries `R=W=b`, with `b=1` meaning excluded; `G=0`. Both taps may carry leftover traffic in the local proof.

**Predict.** For four raw input positions, drive `G` on ticks `0…3` from the single bits selected by its fixed parity mask. Drive twice at `4,5`, then repeat the four raw launches at `6…9`. At `Z` the arrivals at `5,6` give `h(x),1−h(x)`. The repeated input restores `G`. Copy the tick-5 pulse to `W` at `6,7`. The first north departure arrives at `V` on 7 iff `h(x) AND NOT b`. The second drive restores `W`.

**Reduce.** For equal-time outputs `L,R` at time `s`, use a new `2×2` rectangle. Drive its northwest site from `L` at `s+1,s+2` and southeast site from `R` at `s+2,s+3`. Only the second left and first right departures reach the northeast sink, both at `s+3`. Coincidence gives OR. Both sources restore and the sink's orientation has no downstream effect. Two levels emit the four-way vote at tick 13. [Local and tree proofs](../research/ca_routing/LearningCells.lean#L58-L91)

**Eliminate.** After the vote run two six-tick phases, starting at `u=14` for `d=h(x)` and `u=20` for `d=1−h(x)`. For each phase always copy the appropriate tap into `W` at `u,u+1`. Only the phase matching the teacher bit receives two strobes into `G`, at `u,u+4`. A query omits both phases.

| Source | Destination | Time | Purpose |
|---|---|---|---|
| `V` at `u+1` | `G` | `u+2,u+3` | Read only if `d AND NOT b` |
| `Z` at `u+3` | `R` | `u+4` | Write only if the label also enabled this phase |
| North departure of `R` | `W` | `u+5` | Direct geometric propagation, no extra wire |

The two phases implement `b′=b OR (h(x) XOR y)`. Only the first disagreement while `b=0` visits `R`. A residual arrival at `V` is consumed by the next row or a final drain tick. [Lean checks both phases, raw-bit evaluation and arbitrary streams](../research/ca_routing/LearningCells.lean#L93-L231). `fresh` clears only audit counters, preserving orientations and pending pulses. [Python wiring](../research/ca_routing/identify.py#L35-L88)

In the earlier [disjunction implementation](../research/ca_routing/learn.py#L91-L145), `R` was an isolated sink. `Z` drove `R` and `W` in parallel. That makes the record redundant for prediction. [Its five-tick law](../research/ca_routing/LearningCells.lean#L36-L56) is useful for the AIE exercise; the stronger experiment puts `R` in series with `W`. Both architectures have a live working copy. The [forced-visit proof](ca_proofs_reflect.md) explains the need for selective wiring: an upstream source visited infinitely often on an ordinary directed path would force continuing downstream visits.

## 4. Arbitrary finite Boolean classes

The learning law assumes access to candidate outputs. For fixed-width binary words the rule itself can supply them. A two-site horizontal rectangle receives `a,b,b,a` in four consecutive slots. The second site emits `a AND b` at 2 and `NOT a AND b` at 3. The first site restores and any last departure drains at 4. Taking `b=1` produces both input polarities.

Compute each table by recursively splitting on one raw bit. Combine the two child values as `(!x AND left) OR (x AND right)` using two such pairs and one OR rectangle. This is a Shannon expansion with both branches evaluated; no host choice depends on the bit. The [structural proof](../research/ca_routing/LearningCells.lean#L233-L286) covers arbitrary widths and terminal orientations. [The compiler](../research/ca_routing/tables.py) sends each result into the existing parity probe twice as its sole selected bit. The probe now returns that Boolean result and its complement.

For input width `w≥1`, pad the list of candidates to a power of two `n` by duplicating its last entry. Duplicates preserve the set of possible labels. They need not preserve relative weights for a symmetry argument. The implementation uses `2w` sites to expose both polarities, `8n(2^w−1)` for the tables and `9n−4` for learning and reduction. The table prefix takes `4+6w` ticks. The last arrival at a horizontal sink is harmless during the next stage. These resource formulas and the connection from local proofs to Python offsets are manual derivations checked on finite instances. Lean verifies the primitive dynamics, recursive Boolean semantics, stream laws and abstract learner separately. It does not verify Python, OpenCL, Android, or the transistor implementation.

The construction is exponential in `w` even before choosing the class. It establishes expressiveness with timed copies and general learning **relative to a supplied finite family**. It does not derive that family from examples or establish universal computation on one bare rectangle.

## 5. Two ticks in one frame

**Return a departure where the switch makes the decision.** This changes which physical outputs represent a logical state.

With the original encoding, a pointwise stage followed by a `3×3` spatial stage sees only one position to the west. On an all-east row compare an empty start with a single pulse at column 0. All channels computed at column 2 agree after one frame for any pointwise function and any spatial function of that neighborhood. Yet at tick 2 only the second start has a pulse at column 2. More generally a same-site readout of radius `r<k` cannot return the tick-`k` occupancy there for every input. [Locality proof](../research/ca_routing/NativeLimit.lean) · [Scalar witness](../research/ca_routing/test_physical.py#L20-L36)

The new representation assigns one bit to each incoming direction, `w` from the west and `s` from the south, plus orientation `b`. Let `i=w+2s+4b`. The two seven-bit planes are `4i` and constant `32`. Occupancy is `p=w OR s`. The same measured quantizer `Q(a)=clamp(⌊(a+8)/16⌋,0,127)` gives five pointwise ramps `h(t)=Q(16·4i−2t·32)=4·max(i−t,0)` at `t=0,1,3,4,5` and a constant `K=Q(2·32)=4`. The following expressions are linear combinations folded into the spatial coefficients:

```text
E = h(4) − h(5)                = 4·(p AND b)
N = h(0) − h(1) − h(3) + h(4) = 4·(p AND NOT b)
U = h(0) − h(1) − h(4) + h(5) = 4·(p XOR b)
A = E_west + N_south           ∈ {0,4,8}
```

| Channel | Spatial calculation | Interpretation |
|---:|---|---|
| 0 | `Q(2A)` | `p₁`, including two arrivals merged into one |
| 1 | `Q(4U)` | `b₁` |
| 2 | `Q(A+2U−K)` | `p₁ AND b₁`, second east departure |
| 3 | `Q(A−2U+K)` | `p₁ AND NOT b₁`, second north departure |
| 4 | `Q(2A+4U)` | `p₁+b₁`, whose low bit is `b₂` |
| 5, 6 | `Q(4E), Q(4N)` | First east and north departures |

The first two channels expose the intermediate logical state for checking. All seven are outputs of the same spatial stage. No output channel feeds another in hardware. The largest spatial sum of absolute coefficients is 28, within the reviewed limit of 32. [Weights](../research/ca_routing/paired.py#L32-L56)

For the next frame, route the low bit of channel 2 one site east into bit 2 of plane one. Route the low bit of channel 3 one site north into bit 3. Copy the low bit of channel 4 locally into bit 4. Missing neighbors supply zeros. These three bits have disjoint destinations. A host that treated channel 4 as “nonzero” would be wrong when the raw value is 2. Simultaneous arrivals travel separately and the next pointwise stage handles them. The physical transport is still an operation between submissions.

[Lean](../research/ca_routing/NativePair.lean) proves the local equations, the exact intermediate readings and, by induction, that `n` frames with those connections implement `2n` ticks from any prepared field without further input. The proof uses the nonnegative quadrant. Restricting to any southwest rectangle gives the open finite grid since signals can never come back from its north or east exterior. The proof assumes the arithmetic model. [The reader](../research/ca_routing/paired_audit.py) separately checks that the physical outputs and each next input have the specified relation.

## 6. A single example and a query in one open grid

The lower-left corner of a trial is `(0,0)`. The first arm runs along row 8. Its negative teacher, feature gate, record and working switch start at columns `0,1,2,3` with directions east, north, east, east. The second arm is its reflection across the diagonal, interchanging north and east. All data are in the initial pulse field. The first gate receives raw bit `x₀` at tick 0. The teacher pulse arrives at tick 1 iff `y=0`. Only a second visit sends that pulse east, precisely `d₀=x₀ AND NOT y`. The reflected arm computes `d₁` in the same way.

```text
time 0        1        2         3          4                  9
   example → teacher → record → working ← query via delay → common sink
```

The record sends its first pulse onward to the working switch, changing which way the subsequent question goes. The query starts at `(3,4)` and `(4,3)` and reaches both working sites at tick 4. An eligible query pulse travels another five steps to `(8,8)`. At tick 8 this site can carry an earlier signal from the writes. At tick 9 its occupancy is `(q₀ AND NOT d₀) OR (q₁ AND NOT d₁)`. Reversing the two record directions diverts the updates and changes the answer to `q₀ OR q₁`. The probe can change the working switches. This protocol promises one query. [Initial geometry](../research/ca_routing/paired.py#L59-L89)

[Lean checks](../research/ca_routing/Bare.lean) all 64 settings of the six input and intervention bits. No pulse leaves the `11×11` tile through the observation at tick 9. In isolation the tile drains by tick 14 and no record receives any visit after tick 2. In a larger plane, exits from other tiles can arrive later. For permanent isolation, keep every other trial entirely north or entirely east of the tile and start the surrounding space empty. Origins `(11k,11(7−k))`, `0≤k<8`, satisfy this condition. The [induction on southwest rectangles](../research/ca_routing/NativePair.lean#L131-L159) covers every subsequent tick. A pulse can never travel west or south.
