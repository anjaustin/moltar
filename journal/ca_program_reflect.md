# What routing computes, and what it can remember

**A pair of separate visits turns a switch into a reusable comparator; merging the visits changes which computation a later signal encounters.**

The [implementation and timing diagrams](../research/ca_routing/README.md) fix the input convention. The [Lean file](../research/ca_routing/Routing.lean) checks the local arithmetic, the nine-cell transducer, a row identity, the slice truth tables and the induction for addition. The arguments below connect those pieces, including the physical placement of slices. Coordinates increase east and north. Open edges absorb pulses.

## 1. Local arithmetic

Use `Q(s) = clamp(floor((s+8)/16),0,127)`, as in the [measured model](../research/aie_file_input/devonn.md#two-programmable-stages). For binary pulse and switch inputs `p,b`, the pointwise stage gives:

```text
E = Q(6p+6b)     = p AND b
N = Q(16p−16b)   = p AND NOT b
H = Q(16b−16p)   = b AND NOT p
```

The spatial stage gives `p' = Q(8E_west + 8N_south)` and `b' = Q(16N + 16H)`. The first maps one or two arrivals to 1. The two terms in the second are mutually exclusive, giving XOR. This closes the binary domain for the next tick. Lean `coefficients` covers the 64 possible local contexts. The proof assumes this quantizer; the earlier device experiments provide evidence for the arithmetic over their tested inputs.

## 2. A limit on memory, and a way to write every configuration

At one switch, with `v` separate visits and initial bit `b`, the final bit is `(v+b) mod 2`. The number sent east is `e = floor((v+b)/2)`; the number sent north is `v−e`. This follows by alternating directions (`splitVisits`). Apply this in increasing order of `x+y`. Every predecessor is already accounted for. With no mergers, external counts and the initial field determine the settled field. Reordering a fixed collection of isolated pulses cannot change it. Departure **times** can still differ.

For a row of width `w`, let `U` and `V` be its initial and final little-endian words, `k` the number entering from the west, `s_x` the counts entering from below and `r` the number leaving east. Summing `b+v = b' + 2e` with place weights `2^x` cancels the internal carries:

```text
V + 2^w r = U + k + Σ_x 2^x s_x.                         (rowLaw)
```

One isolated west pulse increments the row. More generally, start with the bottom row and choose

```text
k = (target − U − Σ_x 2^x s_x) mod 2^w.
```

Use the visit counts to compute arrivals at the next row. Induct northward. Pulses on a higher row cannot return to a finished one. Each row has exactly one admissible `k` in `[0,2^w)`. Thus, for fixed starting bits and no other inputs, the `h` west counts in that range are in bijection with all `2^(wh)` settled fields. [The compiler](../research/ca_routing/fabric.py) computes these counts. It requires knowledge of the initial field, and the injections can be serialized to prevent mergers.

This gives a scaling cost. In this west-only protocol the bottom row alone can require `2^w−1` pulses from blank. Even allowing every south and west site, there are only `d=w+h−1` distinct injection sites. With at most `L` pulses and no mergers there are at most `binomial(L+d,d)` distinguishable count vectors (weak compositions with a slack variable). Covering every field requires at least `2^(wh)` such vectors. This bound concerns full-state writing; a restricted family of useful programs may be cheaper. It does not apply to histories with mergers.

## 3. How six pulses restore an entire program

For a pulse at `(x,y)` at tick `t`, define its label `λ=t−x−y`. All motion preserves `λ`. Pulses with different labels cannot occupy the same site at the same time. A frame sends exactly one pulse across every incoming boundary edge, with distinct labels. At the southwest corner two boundary edges supply two visits. Induct on `x+y`: each predecessor supplies exactly one pulse across its outgoing edge to the site. The site therefore receives two visits, flips twice, and sends exactly one pulse each way. The proof includes sites on the outer boundary, with one missing predecessor supplied externally.

At a fixed site the smaller label arrives first. Initial bit 1 sends the minimum east and maximum north; bit 0 does the reverse. This proves both restoration and an interpretation as a grid of comparators. Every output edge fires exactly once, so total counts alone cannot carry a result in these frames. The order of arrival can.

On the `3×3` grid the ordinary schedule has labels `−1 or 3` for A, `0 or 4` for B, and `2,6,5,7` for the remaining four pulses. Only label 2 can reach site 8 at tick 6. Exactly the true data pulses precede this probe. Each site sees the same order it would see if the pulses were routed one at a time in label order: induct on the incoming edges, then sort their two labels. This justifies the separate path oracle in the tests.

## 4. Changing an operation while computing

Move the `B=0` slot from tick 5 to 4. Its label is now 3. Only `00` supplies two pulses with that label. Both follow the probe in label order, so the answer is preserved. The two can merge at one site. For example, in state 43 they meet at site 4 at tick 5. The corresponding missing visit breaks the restoration identity.

There is an exact check on this explanation. After a single merger, inject one isolated pulse at the merger site when everything has drained. This supplies the missing visit. By induction on downstream counts, the resulting settled field must equal the field of the balanced frame. All 216 affected states passed this intervention. The test restores the switch field; it cannot reconstruct the two individual arrival histories from the merged pulse.

`oneFrame` checks all 16 transitions of the four-mode example against the synchronous update, including the zero residual pulse field. `streams` inducts on input lists: apply `oneFrame`, then apply the induction hypothesis to the exact next field and the remaining input. `boot` constructs the first state using pulses, and `fourthPower` checks that four `00` frames restore **every** one of the 512 initial fields. In the four-mode example the chosen operation depends on the count of `00` modulo four. A second timing symbol is needed for the demonstrated order-sensitive memory (`orderMemory`).

## 5. A connected arithmetic circuit of arbitrary finite width

For a probe of label `P`, represent any label `l` by the pair `[l<P, l≤P]`: early `11`, probe `01`, late `00`. Minimum takes componentwise OR and maximum takes componentwise AND (`compareCuts`, `twoVisits`). This is exact even when several different labels occupy the same class. The actual pulses still have distinct labels.

### Single slice

A `3×5` slice has south inputs `[late, C, late]`, west inputs `[A, probe, B, late, late]` in increasing row order, and a result at local `(2,3)`. True data arrive early; false data arrive late. The result is whether a probe visits that site. The carry is whether the rightmost north output is strictly early. Lean `tile` connects all 15 comparators in row order. `fullAdder` checks all eight cases for switch word 9180:

```text
sum + 2 carry_out = A + B + C.
```

The other two north edges are never early. `operations` checks the other 16 selected patterns against their truth tables for both carry inputs. Each computes its function of `A,B` and emits no early north label. This prevents a stale carry from entering a subsequent instruction.

### Placement and timing

Place slice `i` at southwest corner `(i,5i)` for `0 ≤ i < m`. All other cells start at 1. The rectangle has width `m+2`, height `5m`. Number the south edges west to east then the west edges south to north, starting at zero. Edge `j` has default label `3m+1+j`. Replace the following labels:

* South edge 1 gets label 0 for a true initial carry.
* West edges at rows `5i` and `5i+2` get `2i+1` and `2i+2` respectively for true operand bits.
* West edge at `5i+1` gets probe label `P_i=3m−i`.

Inject at tick `λ+x+y`. Labels belong to disjoint ranges: true data `0..2m`, probes `2m+1..3m`, defaults above `3m`. The previous restoration argument applies to the entire rectangle.

Induct over slices. At the bottom of slice `i`, all vertical inputs are late relative to `P_i` except the possible carry at global column `i+1`. This holds for `i=0` by construction. In the columns to the left of the slice a 1 sends the earlier pulse east. A late vertical input therefore remains late vertically; the horizontal input retains its class. To the right, the same rule keeps all vertical outputs late, regardless of what the slice sends east. The slice receives exactly its prescribed classes.

At the top of the slice only column `i+2` can be early. This is precisely the middle column of the next slice. An early pulse here must be a true data label: probes already injected into these rows have labels at least `P_i`, and no later slice can send anything south. Hence it remains early for `P_(i+1)`. Conversely, every label at least `P_i` is strictly late for the next probe, including the current probe itself. This proves the induction step without inspecting or reinjecting any carry.

The sum observation is at `(i+2,5i+3)` at tick `P_i+6i+5 = 3m+5+5i`. Add a final zero-operand slice to expose the last carry. Lean `addition` proves the result of composing the ADD slices by induction on the operand pairs. The placement induction above connects that abstract composition to the synchronous rectangle. The largest label is `9m+2` and the largest coordinate sum is `6m`, so the last possible visit is tick `15m+2`. Exactly `15m+3` scheduled steps include that departure.

## 6. What does not scale automatically

The label argument relies on unit travel time, synchronous updates, distinct labels during reads and open edges. The pulse-generation clock, observation times and programming interface are part of the machine. Removing those conditions changes the problem. In particular, every active path strictly increases `x+y`; a finite instance cannot sustain activity without input. The proof establishes a family of finite programmable circuits. It gives no criterion for learning or intelligence.
