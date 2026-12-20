# How cellular routing computes and remembers

**Moltar · 19–20 December 2026**

Send `00` twice to nine switches prepared in state 43 using Moltar’s slot-4 protocol. At the same site and tick the first answer is **0**, the second **1**: the first query changed AND into NOR. Each switch chooses where the next pulse goes, so the stored field selects a computation without an instruction lookup. A downstream register can count occurrences of a selected condition: in **8,160 matched CPU cases**, diverting one departure preserved every displayed answer and suppressed all 1,530 writes ([stream proof](../research/ca_routing/Routing.lean#L105-L196); [register controls](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L35-L77)). The meaning of “state becomes the address” depends on access: one observation protocol distinguishes **72 behaviors** across prepared starts, of which **eight** are reachable from blank. The same rule passes carry directly between adder slices; correcting a polarity uses an external return path and ties a one-bit register ([access census](../research_notes/Computing%20with%20cellular%20routing/reachability.md#L18-L35); [addition](../journal/ca_program_reflect.md#L55-L83); [feedback audit](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md#L1-L41)).

**Handset result.** The Moto’s MediaTek AIE computed two logical cellular ticks in one frame. Five frames carried a prepared training example and query through ten ticks, with the host transporting individual bits between frames. The phone’s PowerVR GPU ran the reconsideration circuit inside one dispatch. A separate GPU program learned from two examples and attained the exact error floor on 14,400 unseen queries. [Results and limits](../journal/ca_physical_synth.md) · [Independent readers](../journal/ca_physical_turbo.md#reproduce-without-a-handset)

## Moving one pulse by one tick changes the next operation

A cell stores a switch bit `b` and a pulse bit `p`. An occupied cell sends its pulse **north for 0, east for 1**, then flips. An idle switch holds. With the southwest corner at `(0,0)`, site `(x,y)` occupies bit `x + width·y` of the switch word. Every tick injects, samples, then updates all cells together ([implementation](../research/ca_routing/fabric.py#L103-L161)):

```text
b′ = b XOR p
p′ = (p_west AND b_west) OR (p_south AND NOT b_south)

6  7  8  ← sample pulse at tick 6
3  4  5
0  1  2
```

Two simultaneous internal arrivals produce **one visit**. The runner rejects injection onto an occupied cell. Pulses leaving the rectangle disappear. Every step increases `x+y` by one, so after the last injection a `w×h` rectangle drains within `w+h−1` updates, counting the departure update. A *settled* field has no pulses and keeps its switches indefinitely under this rule ([edge masks](../research/ca_routing/fabric.py#L30-L39); [drain argument](../journal/ca_program_reflect.md#L85-L87)).

One query lasts 12 ticks, numbered from zero. The input `AB` controls two of six launches. The other four provide a reference pulse, called the **marker**, and traffic needed to restore the switches. The only returned bit is occupancy at site 8 before departure on tick 6. Lean samples just before that tick’s injection and Python just after it; the injection at site 0 cannot change this sample. The truth-table integer stores that answer at bit `A+2B`, so the row order throughout is `00,10,01,11` ([schedule](../research/ca_routing/README.md#the-nine-cell-experiment); [Lean clock](../research/ca_routing/Routing.lean#L63-L80)).

| Injection site | Tick | Label `λ = tick − x − y` |
|---|---|---|
| 1 | 0 if A, else 4 | −1 or 3 |
| 3 | 1 if B, else the chosen slot | 0 or `slot−1` |
| 0 | 2 and 6 | 2 and 6 |
| 2 | 7 | 5 |
| 6 | 9 | 7 |

### Why an ordinary read restores every switch

Every hop advances time and position sum together. Thus `λ` stays constant along a path; a pulse needs no tag. With **slot 5**, all six labels are distinct. Each incoming boundary edge supplies one pulse, including two separate launches at the origin. Now proceed in order of increasing `x+y`. Each cell receives two distinct visits, flips twice and sends exactly one pulse along each outgoing edge. This proves the same conditions for its successors. The initial switch determines which exit gets the earlier arrival. Every cell acts as a reusable comparator, and only label 2 can reach `(2,2)` at tick 6 ([placement-independent proof](../journal/ca_program_reflect.md#L39-L45); [two-visit identity](../research/ca_routing/Routing.lean#L198-L226)).

The count law explains why timing carries the answer. For `v` separate visits, `e=⌊(v+b)/2⌋` pulses go east, `v−e` go north and the final switch is `(v+b) mod 2`. Without losses, initial switches and boundary counts therefore determine all settled counts, regardless of order. This is directed rotor-routing with exits treated as sinks; Holroyd and colleagues advance their pointer before departure, so their initial pointer sits one position behind Moltar’s selected exit ([Holroyd et al., Lemma 3.9](https://arxiv.org/pdf/0801.3306v4#page=14); [Lean `splitVisits`](../research/ca_routing/Routing.lean#L25-L37)).

Bond and Levine’s abelian-network burning test gives the same restoration: two visits per cell consume one arrival from each predecessor, with exactly the missing predecessors supplied from the boundary. The label argument guarantees those visits are separate on this clock. Since every output fires once, counting to the end of the frame loses the result. Counting visits through label 2 and subtracting visits strictly before label 2 recovers precisely what the sampler sees ([Bond & Levine, Theorem 5.5](https://arxiv.org/pdf/1409.0170v2#page=22); [specialization and count difference](../research_notes/Computing%20with%20cellular%20routing/rotors.md#L21-L26)).

All **512 × 4** ordinary reads restore and drain. All 16 two-input functions occur even with switch 8 initially zero. The independent path test routes just the true data pulses in label order and then follows the marker. Freezing the switches during a query leaves only 320 constant-zero and 192 constant-one tables ([Lean `gates` and `allStates`](../research/ca_routing/Routing.lean#L82-L151); [walk oracle](../research/ca_routing/test_fabric.py#L26-L34); [exhaustive checks](../research/ca_routing/test_fabric.py#L102-L111); [freeze control](../research/ca_routing/test_fabric.py#L196-L208)).

**Two faults separate readout from reuse.** Word 73 gives these visit times at site 8:

| `AB` | `00` | `10` | `01` | `11` |
|---|---|---|---|---|
| Occupied ticks | 7, 10 | 6, 10 | 6, 10 | 4, 10 |
| Sample at 6 | 0 | 1 | 1 | 0 |
| Sample at 7 | 1 | 0 | 0 | 0 |

Moving only the sampler turns XOR into NOR with identical routing. Conversely, omit the tick-9 launch on a `00` read of 43. The answer remains 0, yet the field ends at 491; the next ordinary `10` answers 1 instead of 0. A correct output can conceal damage to the program ([timing sweep and omission](../research_notes/Computing%20with%20cellular%20routing/timing.md#L56-L65); [strict rejection](../research/ca_routing/test_fabric.py#L200-L208)).

### A missing visit writes the next program

Advance false B to **slot 4**. Only `00` now gives both data pulses label 3. At any shared site the label-2 marker passes first. In the four fields below the data pulses meet at site 4 on tick **5**, one tick *before* the sample. “Answer in the old mode, then advance” describes the observable contract. The write can begin before the observer reads the answer ([timing proof](../journal/ca_program_reflect.md#L47-L53); [transition checks](../research/ca_routing/Routing.lean#L146-L196)).

| Settled word | Function | Answers `00,10,01,11` | Next word on `00` |
|---:|---|:---:|---:|
| 43 | AND | `0001` | 283 |
| 283 | NOR | `1000` | 139 |
| 139 | NAND | `1110` | 187 |
| 187 | OR | `0111` | 43 |

The other three inputs hold. Four separately drained injections at sites `0,0,0,3` take blank through `0 → 73 → 218 → 483 → 43`. Blank already reads as AND; the preload chooses **which future follows AND**. Repeated slot-4 `00` from blank follows `0 → 48 → 416 → 144 → 0`. Lean checks the boot and all 16 transitions of the named cycle, then proves the entire answer sequence and final switch and pulse fields for **every finite input list from any of its four modes**. A continuous 116-tick CPU run from blank, including boot, gave `00011110` on `(10,00)` repeated four times and returned to 43 ([`boot`, `oneFrame`, `streams`](../research/ca_routing/Routing.lean#L170-L196); [replay record](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L32-L43)).

Lean also checks that slots 4 and 5 agree on every current answer and that four triggers restore every start. Python finds the exact periods: 296 fields fixed, 24 of period two and 192 of period four. Each of the **216 changes** has one merger: 128 at site 4, 32 each at 5 and 7, 24 at 8. Only 192 change the table. The 24 at site 8 preserve it because both exits leave the grid. In every changed case, supplying one isolated pulse at the merger site after drain restored the original field. That diagnostic uses interior access ([`allStates` and `fourthPower`](../research/ca_routing/Routing.lean#L146-L158); [intervention](../research/ca_routing/test_fabric.py#L132-L162); [table changes](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L73-L76)).

There is an exact explanation. Imagine setting aside the discarded member of every coincident pair and releasing all of them after drain. The remaining steps form a legal partial execution with multiplicity preserved. By the abelian pausing law, completing it gives the loss-free field. For a single merger in an otherwise balanced frame, the observed change therefore undoes one ordinary rotor addition at that site. The external counts alone cannot tell us where to make that correction. Propp queues simultaneous arrivals; Cooper and colleagues explicitly study synchronous coalescence on undirected graphs. The repair argument here uses the directed grid and its recorded losses ([Propp, pp. 7–8](https://arxiv.org/pdf/1007.2389v2#page=7); [Cooper et al., abstract](https://doi.org/10.1007/978-3-319-25258-2_31); [Bond & Levine, Lemmas 2.1–2.2](https://arxiv.org/pdf/1409.0170v2#page=7); [loss identity and finite checks](../research_notes/Computing%20with%20cellular%20routing/rotors.md#L69-L76)).

**Order requires its own control.** The four-mode cycle remembers a count of `00` modulo four. Now let `E` mean `00` at slot 4 and `D` mean `00` at slot 6. From zero, `ED` follows `0 → 48 → 48`; `DE` follows `0 → 32 → 272`. Both return `00` as their two answers. The same ordinary `01` then returns **0 versus 1**. Over all starts reversing these frames gives 440 identical fields, eight different fields with equal next tables and 64 different next tables ([Lean `orderMemory`](../research/ca_routing/Routing.lean#L160-L168); [all starts](../research/ca_routing/test_fabric.py#L164-L178); [prefix answers](../research/ca_routing/model_replay.py#L143-L146)).

A finer intervention uses six consecutive launches at sites `0,0,0,0,2,0` versus `0,0,0,2,0,0`, followed by four empty ticks. Only the first merges, at site 5 on tick 5. The resulting words are 41 (AND) and 9 (XOR). Exchanging **bit 5 alone** exchanges the complete tables. Drain fully between launches and both histories end at 9. This locates the retained distinction in one switch and the cause in overlapping traffic ([Lean `change`](../research/ca_routing/Routing.lean#L95-L103); [transplant and serialization](../research/ca_routing/test_fabric.py#L119-L130); [recount](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L45-L46)).

## One routed answer can decrement a register

Can a result do work if nobody samples it? Railway cellular machines make the question concrete: Margenstern’s bit module has separate read and complement-write entries, with explicit paths for their outcomes. Here every visit flips the same kind of cell. A useful test is to let a gate suppress **one** visit in a neighboring binary counter, then remove the observer entirely ([Margenstern, §2.1, Figs. 1–2](https://arxiv.org/pdf/2102.04292#page=3); [Propp’s toggle counter](https://arxiv.org/pdf/1007.2389v2#page=4); [construction](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L153-L162)).

### The receiver sees a pulse even when the answer is false

For an `n`-bit word `M`, `n≥1`, use a rectangle of width `W=n+3` and height 3. Put selector `u` at the origin, a 1 at `(2,2)`, and the low bit of `M` immediately to its east. All other auxiliary switches start at zero. The diagram gives initial bits, with the register extending rightward:

```text
0   0   1  →  M₀  M₁  …  Mₙ₋₁
0   0   0      0   0  …    0
u   0   0      0   0  …    0
               ↑   ↑       ↑
           reference and later launches
```

Use the ordinary six gate launches in their original coordinates. Add `(3,0)` at tick `4+c`, where `c` enables writes, and `(x,0)` at `2x+4` for `4≤x<W`. The schedule costs `n+6` pulses and `2W+6` ticks. It knows `n,A,B,c` only. The result at `(2,2)` on tick 6 and the settled register obey ([generator](../research_notes/Computing%20with%20cellular%20routing/memory_check.py#L13-L33); [independent derivation](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L11-L33)):

```text
f  = A AND (u OR B)          u=0 selects AND; u=1 passes A
M′ = (M − c·f) mod 2ⁿ        every switch outside M restores
```

**Hand proof for any finite width.** Let `α` and `β` be the ordinary data labels. The origin gives its east and north exits `(6,2)` for `u=0` or `(2,6)` for `u=1`. Each remaining zero sends its smaller label north. Comparing across the bottom row sends `5` or `max(2,α)` up its right edge; `(1,1)` sends `max(2,α,β)` or `6` east, respectively. The smaller of these two inputs to `(2,1)` goes up, beats label 7 at `(2,2)` and goes east. Call that departing label `L` ([edge derivation](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L15-L25); [edge assertions](../research_notes/Computing%20with%20cellular%20routing/memory_check.py#L95-L105)).

| `u` | East labels from the lower two rows | Top east label `L` | `L` for `00,10,01,11` |
|---|---|---|---|
| 0 | 6, 5 | `max(2,α,β)` | `4,4,3,2` |
| 1 | 5, 6 | `max(2,α)` | `3,2,3,2` |

The gate always sends something east. Its event reaches bit 0 at tick `5+L`. The reference has label `1+c`, beats the lower two departures, travels north twice and arrives at `6+c`. With writes enabled, bit 0 is occupied at tick 7 **on every input**. Exactly when `L=2` the two arrivals coincide there, removing the second distinct visit. With writes disabled the reference arrives at 6, ahead of every gate event ([arrival check](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L23-L29)).

After column 3 the lower rows carry labels 5 and 6 east. Each subsequent column introduces a larger label `x+4` and sends the smallest of the three up to the register. Thus bits `1,2,3,…` receive vertical labels `5,6,8,9,…` as far as needed. Each exceeds the possible horizontal input: at most 4 at bit 1 and at most the preceding vertical label thereafter. No further tie occurs. The largest label is bounded by `W+3` and the largest `x+y` by `W+1`, so the frame includes drain ([width argument](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L25-L29)).

Let `d₀=c·f` and let `dⱼ₊₁` mark a missing east departure from bit `j`. That bit gets `2−dⱼ` visits. With just one, an old 0 becomes 1 and sends north, continuing the borrow; an old 1 becomes 0 and sends east, stopping it. Hence `b′ⱼ=bⱼ−dⱼ+2dⱼ₊₁`. Summing with binary place weights gives **`M′=M−d₀+2ⁿdₙ`**. The final borrow occurs precisely on a write from zero. Exact restoration elsewhere and drain allow repetition: successive frames subtract the sum of enabled predicates modulo `2ⁿ` ([local count law](../research/ca_routing/Routing.lean#L21-L37); [borrow proof](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L25-L33)).

### Diverting one departure leaves the answer intact and stops every write

**Worked trace.** Start at `n=2, M=0, u=0, c=1`. With `11`, bit 0 receives one visit at 7 and bit 1 one at 11. Both zeros become ones: **0 → 3**, which distinguishes decrement from increment. With `10`, the respective visits are `7,9` and `10,11`; the register stays zero. In an identical next `00` frame with `c=1`, `(4,2)` at relative tick 8 sees the old low bit, **1 versus 0**. Keep `10` fixed and set only `u=1`: now the first frame writes. This is memory that changes a later route ([worked trace and limits on the taps](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L69-L77)).

**Finite CPU evidence.** For widths 1 through 8 the 510 width/word pairs times all 16 choices of `u,A,B,c` gave **8,160 transitions: 1,530 writes, 24 of them wraps, and 6,630 holds**. A second evaluator sorted absolute arrival times by site and coalesced ties. It agreed with the tick engine across 6,485,760 site/tick comparisons, including empty ticks. Repeated frames and a common next `00` ran without a reload ([arrival evaluator](../research_notes/Computing%20with%20cellular%20routing/memory_check.py#L36-L61); [checks and totals](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L35-L56)).

| Intervention | Result |
|---|---|
| Remove all probes | Same settled field and mergers in 8,160/8,160 cases. |
| Change only `u` | Different next words in 510/4,080 pairs, exactly `10` with `c=1`. |
| Change `(2,2)` from 1 to 0 | The first event goes north and label 7 goes east. Same `f`, zero writes and exact restoration of the altered field in 8,160/8,160 controls. |
| Supply one isolated visit at `(3,2)` after a merger | Exact original field in 1,530/1,530 repairs, using interior access. |

The diversion holds the observed predicate fixed while breaking its effect. The write needs the directed departure and the timing reference; it works without a host decision between gate and register. This construction and its proof are separate from the Lean development ([control code](../research_notes/Computing%20with%20cellular%20routing/memory_check.py#L113-L154); [validation](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L58-L77)).

## A blank start reaches eight of 72 behaviors

The nine-cell machine has three useful descriptions: the nine switches, the four answers it gives *now*, and the function mapping each future input sequence to its answer string. For the last description, regard a settled frame as a Mealy machine transition: one input gives one answer and a successor. Fields are equivalent when every permitted future input sequence gives the same answer string. The observer gets no switch values, exit directions, merger logs or initial answer ([Vaandrager & Melse, Definitions 2.1–2.2](https://drops.dagstuhl.de/storage/00lipics/lipics-vol348-concur2025/html/LIPIcs.CONCUR.2025.34/LIPIcs.CONCUR.2025.34.html#S2.SS2); [local observer](../research_notes/Computing%20with%20cellular%20routing/observability.md#L14-L21)).

**Frame legend.** Read strings left to right, one complete 12-tick frame per character. A digit reads its numbered truth-table bit and holds the field. `E` and `D` read bit 0, `F` reads bit 1. `D` and `F` have identical settled transitions. Slot 6 permits a merger on **both** `00` and `10`: the false-B pulse shares label 5 with the launch at site 2. The 12 nominal choices reduce to eight distinct schedules, seven distinct answer/successor maps and three switch transformations: identity, `E`, `D` ([coordinate replay](../research_notes/Computing%20with%20cellular%20routing/reachability.py#L38-L77); [independent census](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L49-L80)).

| False-B slot | `00` | `10` | `01` | `11` |
|---|:---:|:---:|:---:|:---:|
| 5 | `0` | `1` | `2` | `3` |
| 4 | `E` | `1` | `2` | `3` |
| 6 | `D` | `F` | `2` | `3` |

Start with all words in one class. Repeatedly group them by the vector of `(answer, previous class of successor)` for every legal letter. By induction, round `k` captures agreement on every test of at most `k` frames. Once the partition repeats, no continuation can split it. A separate search follows transitions from blank. The distinction matters because a single start need not reach the entire machine ([Klimann, §3.1](https://doi.org/10.4230/LIPIcs.STACS.2013.502); [partition code](../research/ca_routing/test_fabric.py#L70-L100); [independent closure check](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L51-L79)).

| Allowed slots | Classes across all starts after 1, 2, 3 frames | Stable | From blank: fields / tables / behaviors |
|---|---|---:|---:|
| 5 | 16, 16, 16 | 16 | 1 / 1 / 1 |
| 4 | 16, 43, 44 | 44 | 4 / 4 / 4 |
| 4, 5, 6 | 16, 62, 72 | **72** | **16 / 4 / 8** |

Only bits `4,5,7,8` can change at frame boundaries. The other five sites always receive their two visits from the boundary and earlier sites. Bit 8 can only select which open edge a pulse takes after being observed. Flipping it commutes with every frame and preserves every answer. Thus any boot reaches at most 16 fields and eight behaviors. Blank attains both bounds with tables `{0,4,8,12}`. Words 0 and 4 both currently give AND, yet `D3` gives different second answers. Conversely, even with bit 8 fixed low, words 2 and 5 stay put and answer zero forever ([invariant](../research_notes/Computing%20with%20cellular%20routing/observability.md#L19-L21); [witnesses](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L287-L292); [AND pair](../research/ca_routing/test_fabric.py#L93-L100)).

**Preloading changes the reachable set.** A single isolated pulse at site 6 loads 64, whose component has eight tables, the maximum. Word 43 remains within its four modes even under mixed slots. Across all starts the mixed alphabet gives 310 closed components of fields and 29 after merging equivalent behaviors. With separately drained setup pulses allowed at `0,1,2,3,6`, breadth-first search reaches all 512 fields from zero; the longest shortest preload is 12 pulses, or seven to reach a representative of any mixed behavior. Site 0 alone cycles through 16 fields and ten tables. Setup pulses are excluded during identification ([component census and distances](../research_notes/Computing%20with%20cellular%20routing/reachability.md#L18-L35); [preload check](../research_notes/Computing%20with%20cellular%20routing/reachability.py#L90-L105); [single-port test](../research/ca_routing/test_fabric.py#L113-L117)).

### Why no fixed input can reset two unknown fields

**Hand proof from the update rule.** Fix any schedule, independent of the hidden field, legal on the starts being compared, and run to drain. The entire arrival train at site `i` depends on external injections and initial switches strictly upstream. Even a tie is decided before consulting the receiving switch. Therefore

```text
final bit i = initial bit i XOR parity of occupied ticks at i
```

Recover the old switches in increasing rank `x+y`. At each site the recovered predecessors already determine that parity. This triangular inversion makes the settled map injective on its valid domain and a permutation when total. OR still loses pulse multiplicity. Repeating one total schedule twice fixes rank zero; if `K` repetitions fix every lower rank, the next rank sees the same XOR mask in two successive blocks of `K`. Thus the order divides `2^(w+h−1)`. A repeated fixed schedule cannot implement a three-cycle or merge two distinct states in a closed finite encoding with a well-defined logical transition ([update](../research/ca_routing/fabric.py#L112-L148); [derivation](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L223-L236); [small-grid checks](../research_notes/Computing%20with%20cellular%20routing/rotors.md#L75-L76)).

Every gate letter’s inverse is a positive power of the same letter. Both preserve behavioral equivalence, so they permute classes too. The mixed alphabet generates **1,024 permutations of the fields and 16 permutations of the classes**. This is why a probe can restore each unknown start to itself even though no common sequence can drive them all to blank ([permutation census](../research_notes/Computing%20with%20cellular%20routing/reachability.md#L28-L35); [quotient argument](../research_notes/Computing%20with%20cellular%20routing/observability.md#L43-L45)).

This constraint separates superficially similar cellular machines. Morita’s three-by-three circuit stores a one-hot state in direction-sensitive rotary elements connected by return paths. On `a₁`, two states reach the same next state and give different outputs. That transition violates the fixed-schedule condition above for a closed Moltar encoding. In Macias’s Processing Integrated Grid a neighbor can clock new truth-table bits into a cell through a configuration mode. Moltar keeps the physical graph and rule fixed; each occupied site changes its selected exit. The comparisons turn on which signals can return and which state can be overwritten ([Morita, Table 2 and Fig. 4](https://arxiv.org/pdf/1309.1264#page=4); [Macias, §2, Figs. 2–4](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=3); [comparison](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L29-L46)).

In particular, a cell at `(x,y)` can depend only on sites with both coordinates at most its own. A disjoint block to its east cannot send information back west to it. That rules out arbitrary fixed-location wiring. It leaves a separate question about computations that move across fresh space: Goles and colleagues lay successive simulated times along diagonals, and Ollinger’s simulation framework allows translation. The finite circuits here establish neither instruction fetch nor a universal simulation ([dependency argument and scope](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L65-L74); [Goles et al., Proposition 10](https://hal.science/hal-01472161/document#page=20); [Ollinger, §2](https://arxiv.org/pdf/0906.3213#page=2)).

### Eighteen frames identify the behavior and return every switch

Distinguishing a known pair, identifying an unknown start and returning it intact are different tasks. Fields 0 and 15 agree through every two-frame test; `EE2` gives `001` versus `000`. Three frames suffice for any distinguishable pair under mixed slots. A single three-bit transcript can name at most eight possibilities. For permutation transitions, a trace determining the final class also determines the initial class: invert the common input history. Rivest and Schapire use that principle for machines with state outputs; the measurements here charge one frame for every answer ([Groz, Bremond & Simao, §§2.1–2.3](https://proceedings.mlr.press/v93/groz19a/groz19a.pdf#page=3); [Rivest & Schapire, §6](https://people.csail.mit.edu/rivest/pubs/RS93a.pdf#page=34); [pair certificate](../research_notes/Computing%20with%20cellular%20routing/identification_check.md#L39-L46)).

These are **exact minima** for identifying the initial behavior among all prepared starts, on one copy, without a reset. Adaptive depth is worst case; a fixed word chooses all frames in advance. Only the last column requires exact return of the original nine bits ([search](../research_notes/Computing%20with%20cellular%20routing/reachability.py#L132-L197); [independent certificates](../research_notes/Computing%20with%20cellular%20routing/identification_check.md#L31-L57)).

| Slots | Adaptive | Fixed, with witness | Fixed and restoring, with witness |
|---|---:|---|---|
| 5 | 4 | 4 · `0123` | 4 · `0123` |
| 4 | 7 | 9 · `123E123E1` | 10 · `123E1E3E2E` |
| 4, 5, 6 | **9** | **11** · `23EEF23E2F3` | **18** · `23E2F23FEF3FEFFEFF` |

The earlier analytical construction gave a **34-frame upper bound** for mixed slots and 13 for slot 4. Both replay successfully. The shorter mixed witness `H = 23E2F23FEF3FEFFEFF` yields exactly 72 transcripts and restores **512/512** fields. Remove the final `FF`: the 16-frame prefix still identifies all classes and returns every class, yet restores only **448/512 fields**. Even `DD` takes 0 to 256 invisibly. A repeated code alone cannot establish physical return. The minimum for class-only restoration and the adaptive minimum with mandatory restoration remain open here ([earlier construction](../research_notes/Computing%20with%20cellular%20routing/observability.md#L48-L58); [witness checks](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L270-L300)).

**Why the minima are sharp.** The independent checker tracks surviving initial classes and their current positions. An adaptive choice must win on both possible replies. Depth eight fails and nine succeeds, with the winning tree replayed on all starts. For a fixed word, a closed set of 21 classes answers zero to everything except `2,3`, forcing at least five such reads. Even learning every table along four state-changing moves separates at most 71 classes. In ten frames, only one arrangement of five moves and five reads survives the subset and table tests. Its four `D/F` choices yield 53, 63, 65 and 71 codes ([decision tree](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L184-L236); [ten-frame exclusion](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L152-L181)).

For exact restoration, two separate four-cycles force the counts of `E` and of combined `D/F` moves each to be divisible by four. A word of at most 17 frames has at most 12 moves after reserving the five reads. Up to cyclic rotation, the restoring paths with 0, 4, 8 or 12 moves distinguish at most 4, 12, 17 or 21 of the subset, even granting both informative reads at every prefix. Only three 12-move paths reach 21; every selection of five read columns on them distinguishes at most **20**. This excludes all shorter restoring words ([certificate and rotation argument](../research_notes/Computing%20with%20cellular%20routing/identification_check.md#L15-L29); [executable exclusion](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L105-L149)).

The operational test used **only the transcript** to decode `H` against a known model. Before issuing a challenge, the decoder committed to its answer and destination class. A second `H` checked the destination; three further copies of the challenge undid a move, since each move’s fourth power is identity. All **512 × 12 = 6,144** trials passed, including a separate full-field comparison by the verifier. This tests identification in the specified model. Certifying an unknown implementation would require a fault model and independent coverage assumptions ([trial code](../research_notes/Computing%20with%20cellular%20routing/identification_check.py#L239-L267); [Vaandrager & Melse, Theorem 3.11](https://doi.org/10.4230/LIPIcs.CONCUR.2025.34)).

## Fifteen switches pass a carry to the next digit

An observer can see something that no individual wire carries. Word 139 reads NAND at site 8. On the four ordinary inputs its north departure labels are `2,−1,0,−1` and its east labels `3,2,2,0`. The sample sees label 2 on **either** path. Each exit alone misses true cases. Across all **512 × 6 = 3,072** field/exit pairs, testing `λ<2` on one exit yields only zero, A, B, AND or OR. Restrict an exit to exactly two distinct labels and call the earlier one true: only A or B survives ([edge census and reproducible coordinate walk](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L89-L151)).

### The sum detects a rank; the carry travels on one edge

For a reference label `P`, classify an event by the pair `([λ<P],[λ≤P])`. Early, marker and late become `11,01,00`. Minimum acts as componentwise OR; maximum acts as AND. Cook, Filmus and Lê use the same three codes for a comparator with an unknown middle value. Komarath, Sarma and Sunil allow acceptance by equality to a designated lattice element. Here the middle value is a pulse at a reserved time. A site reports it if either incoming edge changes between the two threshold evaluations. Both evaluations describe **one execution** ([Cook et al., Theorem 32](https://arxiv.org/html/1208.2721v2#S7.SS2); [Komarath et al., Definition 1](https://arxiv.org/pdf/1503.00275v2#page=8); [Lean `compareCuts`](../research/ca_routing/Routing.lean#L198-L226); [marker derivation](../research_notes/Computing%20with%20cellular%20routing/timing.md#L19-L30)).

Search over all **32,768** fields of a `3×5` slice found eight meeting the full-adder contract and representatives of every two-input Boolean function. Each slice accepts operand bits A, B and carry-in C, with true early and false late. The 16 selected logic words ignore carry-in and send no early pulse north, clearing carry for the next instruction. The 17 selected words each take at most nine isolated boundary pulses from blank. Here is ADD word **9180**; `N` and `E` are the initial exits and `*` marks the result site `(2,3)` ([classifier](../research/ca_routing/test_fabric.py#L37-L56); [search and synchronous tests](../research/ca_routing/test_fabric.py#L211-L231); [layout](../research/ca_routing/README.md#building-a-word-from-connected-slices)).

```text
                         carry
                           ↑
          late  →    N  E  N
          late  →    E  N  N *
             B  →    E  E  E
        marker  →    E  E  N
             A  →    N  N  E
                     ↑  ↑  ↑
                  late  C  late
```

Let `K=A+B+C`. For the strict threshold set the marker input `q=0`; for the inclusive threshold use `q=1`. Write `Tⱼ=[K+q≥j]`. Propagating the comparisons through the first two rows gives north bits `A∧q`, `(A∨q)∧C`, `A∨q∨C`. The next row introduces B and puts `T₂` below the sample. The west input to the sample is `A∧B∧C∧q=T₄`. Thus the number of visits through either threshold is `T₂+T₄=⌊(K+q)/2⌋`. The difference on including the marker is 1 exactly for **K=1 or 3**: the marker ranks second or fourth among the three data labels and itself. The rightmost north edge carries `T₂` at the strict threshold, giving carry exactly for **K≥2** ([two independent reductions](../research_notes/Computing%20with%20cellular%20routing/rotors.md#L25-L26); [rank table](../research_notes/Computing%20with%20cellular%20routing/timing.md#L23-L32); [tile recurrence](../research/ca_routing/Routing.lean#L228-L264)).

For example, with exactly one true input the marker itself travels out on the carry edge. It supplies a sum of 1 and a carry of 0. With two true inputs an earlier pulse takes that edge and the sample misses the marker. Huemer and Steininger’s sorting adder also takes carry from the second threshold, using separate true and false rails and additional logic for sum. In xSFQ, complementary excite and relax phases restore first- and last-arrival elements. Moltar restores an arbitrary initial direction by delivering two distinct visits, even when the labels belong to the same logical class ([Huemer & Steininger, §V](https://doi.org/10.1109/Austrochip51129.2020.9232987); [Tzimpragos et al., §III.C, Theorem 1](https://par.nsf.gov/servlets/purl/10300822#page=5)).

The rank explanation also sets a limit. Hold the program, fillers and single marker fixed. Turn data bits on one at a time, each change making a launch earlier. Both threshold bits on any edge are monotone, so the marker can occupy that edge for only one contiguous interval along this sequence. One site has two incoming edges and can report at most two runs of ones. Three-input parity uses both runs. Five-input parity would need three, at weights 1, 3 and 5, and is impossible with this single sample in a balanced frame ([argument and assumptions](../research_notes/Computing%20with%20cellular%20routing/timing.md#L34-L38)).

### Why the next slice interprets the pulse correctly

Place slice `i` at `(i,5i)` and fill all unused sites with 1. The rightmost north output at column `i+2` becomes the next slice’s **middle south input**. For `m` slices number boundary edges from zero along the south and then the west. Edge `j` defaults to label `3m+1+j`. Replace that with 0 for true initial carry, `2i+1` and `2i+2` for true operands A and B, and `Pᵢ=3m−i` for each marker. Launch at `λ+x+y` ([layout and operand-only schedule](../research/ca_routing/fabric.py#L164-L208)).

A filler 1 sends the earlier event east, keeping other vertical inputs late. Only a true data label can be early on the carry edge: every marker already in these rows has label at least `Pᵢ` and no later slice can send a pulse south. True data labels remain early for the next marker; even `Pᵢ` itself is late relative to `Pᵢ₊₁`. This proves the connection by induction without a carry read, internal injection or host arithmetic ([geometric proof](../journal/ca_program_reflect.md#L69-L83)).

**Proof boundary.** Lean checks the comparator identities, the selected logic tables, all eight triples for 9180 including the two unused north edges, and `sum+2·carry_out=A+B+C`. It proves arbitrary finite *abstract* ripple addition by induction over little-endian operand pairs. The placement and clock argument above connects that recurrence to the rectangle by hand. The Lean development contains no general equivalence proof between the Python simulator and a timed rectangle of arbitrary size ([`operations`, `fullAdder`, `addition`](../research/ca_routing/Routing.lean#L246-L286); [scope audit](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L133-L139)).

The clocked simulator passed all **9,248** cases for adjacent instruction pairs and **8,192** six-bit additions including carry-in. All-ones plus one propagated through widths 1, 8, 16, 17, 32 and 64. Flip switch 22 in a `5×15` layout and `3+1` changes from 4 to 2. Both programs restore themselves; the first carry departure shifts from label 2 to 9 against a receiving marker of 8. The edge still fires. Conversely, `(0,ADD,0)` and `(0,XOR,0)` agree on all 128 three-bit operand/carry cases: the lower constant clears incoming carry and the upper one discards outgoing carry. Logic alone gives at least `16^n` distinct functions by choosing inputs at any differing digit. Counting all `17^n` strings as distinct would fail this control ([tests](../research/ca_routing/test_fabric.py#L232-L253); [edge trace](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L144-L154); [capacity argument](../research/ca_routing/README.md#L111-L115)).

### Programming cost can dominate the read

The balanced word circuit preserves its program. `compute` installs the field directly. To write it through ports from a **known** field, let `U,V` be initial and final row values, `k` the west count, `sₓ` arrivals from below and `r` east overflow. Weighting the local visit identity by binary place value cancels internal carries ([Lean `rowLaw`](../research/ca_routing/Routing.lean#L39-L61); [writer](../research/ca_routing/fabric.py#L61-L92)):

```text
V + 2^w r = U + k + Σₓ 2^x sₓ
k = (target − U − Σₓ 2^x sₓ) mod 2^w
```

Solve south to north. A later row cannot alter an earlier one. Each row has one residue `0≤k<2^w`, so these west counts cover every field exactly once for that start and protocol. This extends the rotor counter to a rectangular loader. The bottom row alone can require `2^w−1` west pulses. Even allowing all `d=w+h−1` distinct south and west sites, loss-free histories of at most `L` pulses give at most `binomial(L+d,d)` count vectors. Covering every field requires at least `2^(wh)` vectors. That bound leaves the cost of selected useful programs and histories with mergers open ([row induction and counting bound](../journal/ca_program_reflect.md#L19-L37); [rotor group and port criterion](../research_notes/Computing%20with%20cellular%20routing/rotors.md#L45-L55); [Dhar et al., first-column generators for a different sandpile](https://arxiv.org/pdf/cond-mat/9408020#page=11)).

For `n` operand bits, `m=n+1` includes an ADD with zero operands to expose final carry. The layout uses `(m+2)×5m` sites and `6m+2` read pulses. Sample `(i+2,5i+3)` at `3m+5+5i`; the last tick sampled is `8m`, with `15m+3` scheduled updates including drain. These are exact counts for this construction ([schedule](../research/ca_routing/fabric.py#L179-L208); [recalculated costs](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L156-L166)).

| Bits | Grid | Read pulses | Last sample / updates | West pulses, blank → all ADD | Setup verification |
|---:|---|---:|---:|---:|---|
| 8 | 11×45 | 56 | 72 / 138 | 47,916 | Individual walks, then `255+1=256` |
| 17 | 20×90 | 110 | 144 / 273 | 53,674,274 | Count propagation |
| 64 | 67×325 | 392 | 520 / 978 | 24,791,837,651,566,668,841,256 | Count propagation |

The last two rows evaluate the plan arithmetically. The loader also passed every ordered pair of `3×2` fields by both counts and explicit walks, and all 32,768 blank-to-target `3×5` plans by counts. Minimum setup costs over all protocols remain unknown ([loading tests](../research/ca_routing/test_fabric.py#L255-L282)).

## Feedback assigns one polarity and exposes a second context

What would count as specialization? The `ED` and `DE` experiment shows that history matters. To test correction, ask for a prediction *before* the label, intervene on the return path, stop teaching, and check both the new mapping and any earlier mapping that must survive. In physical coupled learning, Dillavou and colleagues use label-dependent clamping and local changes to shared capacitors; their XOR demonstration trains all four rows. Miconi, Stanley and Clune separate parameters learned across episodes from plastic connections within an episode. Regan and colleagues disable plasticity during evaluation to measure its contribution ([Dillavou et al., Figs. 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC11252732/); [Miconi et al., §§4.4–4.5](https://proceedings.mlr.press/v80/miconi18a/miconi18a.pdf); [Regan et al., Figs. 17–18](https://pub.sakana.ai/cmm#plastic-results)).

Two cellular studies illustrate a stronger transfer test. In Proroković’s preprint cells retain matrices across labelled examples, then freeze memory for different test images. Guichard and Nichele’s *MetaLearnNCA* preprint trains a second cellular rule to update a spatial program, aggregates changes across examples and tests damage to the resulting field. Both systems use training across tasks and broadcast labels ([Proroković, §§2–4](https://arxiv.org/html/2609.29281v2#S2); [Guichard & Nichele, §§3–6](https://arxiv.org/html/2610.08479v1); [comparison of learning protocols](../research_notes/Computing%20with%20cellular%20routing/learning.md#L13-L32)). For Moltar the immediate question is smaller: how much of an observed improvement can a fixed controller and a single retained bit explain?

### One example determines the entire first task

Load 171 with isolated sites `0,0,0,3,6,6`. Its `E` cycle is `171 → 411 → 267 → 315 → 171`, reading A, XNOR, NOT A and XOR. Use endpoints `S[0]=171`, `S[1]=267`. A balanced slot-5 read `R(a,b)` predicts `p=a XOR q` at endpoint `S[q]`. The teacher then supplies `y`. Latch the original `p` and send four complete write frames, always `B=0`, ignoring their answers ([design and boot](../research_notes/Computing%20with%20cellular%20routing/learning.md#L42-L56); [controller](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L84-L134)):

```text
(A,slot) = (p,5−y) twice, then (1−p,4+y) twice
```

Only `E` moves during these writes. A disagreement sends two `E`s and exchanges endpoints. Hence `q′=q XOR p XOR y=a XOR y`. The host supplies the return path, latch, complements, teacher timing and sequencing. The grid performs the conditional toggle. Both old polarities can reach the same endpoint because their predictions select different schedules, exactly the assumption excluded by the fixed-reset proof. Each example costs one read plus four writes, **30 pulses and 60 ticks**, excluding boot and final probes. All 16 `(q,a,b,y)` cases and repeats passed. A conventional register storing `q := a XOR y` matched **every live prediction and endpoint**. The seed and timing were designed after inspecting transitions ([exact reduction](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md#L15-L41); [register check](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L137-L184)).

Teach two consecutive polarities `h,k` without resetting between them. In each block show both `a` values at `b=0`, in either order, with label `a XOR polarity`. Stop writing and score both values of `a` at `b=1` against `a XOR k`. The four polarity pairs and four order combinations give **16 histories, 32 final probes per arm**. Both errors in a history always agree. The withheld rows vary an irrelevant input; one labelled row already fixes this task ([protocol and controls](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md#L17-L41)).

| Intervention, each run separately | Final errors / 32 |
|---|---:|
| Live return; identical recorded return; one-bit register | 0 each |
| Discard write results; reset before probes; force `p=0`; force `y=0`; substitute `p=a` | 16 each |
| Open loop: `(a,5−y)` twice, then `(0,5)` twice | 16 |
| Swap labels within each block; transplant the opposite final endpoint; replay block two from opposite `h` with the same `k` | 32 each |
| Replay only the first prediction from opposite `h`, then resume live feedback | 0 |

Discarding write results preserves within-frame switching. The open loop succeeds after block one and fails on histories starting with `h=1`; it also changes the mix of launch times. The `p=a` control preserves those timing counts. More revealing is replay: if block two starts with `a=v`, its live predictions are `(v XOR h, (1−v) XOR k)`. An opposite-`h` donor changes the first bit; its second recorded bit still equals the label, suppressing a needed correction. Live feedback on the second example repairs every case. Changing both donor polarities cancels the two errors; pooling the four donor choices gives **64/128** errors. The 32/32 result is a targeted intervention, with no interpretation as chance performance ([tape checks](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L142-L184); [mechanism](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md#L33-L41)).

### Two contexts require one more observation under this interface

Now require `R(a,b)=a XOR q[b]` for two independent polarities. From any established pair, one example must immediately set `q[b]=a XOR y` and preserve `q[1−b]`. Fix one common boot, the same decoder and the three legal slots. Allow **any finite write sequence** selected solely from `(a,b,p,y)`, with no history across examples, extra observations, reload or adaptive stopping. This tests selective assignment at update boundaries ([contract and exhaustive closure](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md#L43-L61)).

Only 16 of 512 boots reach all four required tables, in four cycles like the one above. `D` fixes every member, so every write sequence reduces to a rotation by its number of `E`s modulo four. At `a=b=p=0,y=1`, state 171 needs 411 (**+1**) while 315 needs 267 (**+3**). The controller sees the same tuple. In each cycle the 32 equally weighted assignments form eight pairs needing shifts `(0,0)` and eight needing `(1,3)`. At most `8·2+8·1` can succeed: **24/32 per cycle**. More writes cannot resolve that ambiguity ([cycle enumeration](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L49-L81); [rotation certificate](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L201-L229)).

**Positive control.** Read `p=R(a,b)` and `r=R(a,1−b)` before writing. The host computes `t=b XOR r`, `d=p XOR t`. With `B=0`, send `(t,5−y)`, `(1−t,4+y)`, then `(1−d,4)` three times. On the cycle `00 → 10 → 11 → 01 → 00` in `(q[0],q[1])`, the first two writes advance `t XOR y` steps and the last three subtract `d` modulo four. Agreement cancels the motion; otherwise the direction flips exactly the addressed polarity. The host holds the inputs and replies, selects the opposite context, computes two XORs and complements, and sequences label-dependent timings. This costs **two reads, five writes, 42 pulses and 84 ticks**. One additional answer suffices; the schedule and host logic have no minimality claim ([policy and proof](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md#L63-L89)).

| Policy | Any assignment error / 128 | Taught row / 128 | Opposite `a`, same context / 128 | Other context / 256 |
|---|---:|---:|---:|---:|
| Original four writes | 64 | 0 | 0 | 128 |
| Copy `p` over `r` | 32 | 32 | 32 | 64 |
| Invert `r` | 64 | 64 | 64 | 128 |
| Intact second answer | **0** | **0** | **0** | **0** |

The 128 assignments cover all 16 eligible words and both values of `a,b,y`. Copy and invert execute the same second read; copying reaches the one-answer optimum. The intact policy also preserved the exact word on repeat. Teaching both contexts once at the same `a`, in both orders, then probing the opposite `a` gave **0/512** errors with matched labels, **256/512** with swapped labels, and **1,024/2,048** across all teacher/target pairings. All swap errors came from unequal polarities. Perfect scores on taught rows concealed collateral writes under the original policy. The extra answer enables a designed, externally controlled two-bit assignment. Blind transfer to a new task family and any advantage over conventional storage remain untested ([assignment and teacher controls](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py#L187-L248)).

## When can a frozen answer change?

For strict freezing, a protected switch must remain unchanged at every intermediate tick. In the open grid, every two visits to a switch use both exits. A path of length `d` therefore transmits at least `⌊n/2ᵈ⌋` visits from any `n` source visits, counting the path delay. A merger preserves at least one arrival. If a site eventually stays silent, no run from rest can reach it using only the first run's recurring input sites, even with different timing or different initial orientations. Lean also establishes the earlier fixed-frame period bound. With traffic still pending, the initial state can be transient: the decoder “any switch set” on a blank `2×2` board changes permanently after one launch and stays true under continued launches at the origin, while every switch keeps moving. [Path and recurrence proofs](../research/ca_routing/Persistence.lean) · [Counterexample](../journal/ca_proofs_reflect.md#2-constant-answers-and-quiet-storage-are-different-conditions)

The [manual lock](../journal/ca_frozen_synth.md) keeps twelve switches quiet and accepts an external one-use permission. A [separate 18-site circuit](../journal/ca_proofs_synth.md) computes its own revision signal under a specified policy. The first contradiction sets a warning outside the protected record. Agreement clears it. A second consecutive contradiction opens the record for one revision. The host supplies the clock, raw input timing and **22 fixed timed copies** of sampled bits per check, including fan-out and return paths. This extra wiring allows activity to reach the record only on selected ticks. [All connections](../journal/ca_proofs_reflect.md#4-where-the-comparison-and-decision-occur) · [Lean proof for every finite stream](../research/ca_routing/Reconsider.lean#L100-L170)

The requirements to hold on agreement, ignore a single exception following agreement, and accept two equal readings force a unique binary forecast, with exactly four distinguishable states. A deterministic causal predictor that rejects all bursts of up to `k` errors must wait through `k` readings before accepting a permanent change. Across 2,048 unrestricted ten-reading histories the two-reading policy tied both holding enrollment and copying the previous reading. In 256 raw four-pair histories the offline arithmetic model matched all 208,396,800 map bytes, including 25,428 protected rectangle-ticks with zero core changes. [Policy and information proofs](../research/ca_routing/Reconsider.lean#L207-L323) · [Measurements, controls and reproduction](../journal/ca_proofs_turbo.md)

## Which unseen answers can the machine learn?

Choose a finite bank of candidate rules. Each has a working switch and a record directly below it. The machine predicts 1 when any surviving rule says 1. A contradictory label sends one pulse through the corresponding record. Its northward departure changes the working switch, so that candidate stops contributing. After the first write the record stays completely still. This realizes [version-space elimination](https://ijcai.org/proceedings/1977/68) with a fixed readout. The candidate family and wiring are supplied in advance. [Circuit and timing](../journal/ca_physical_reflect.md#3-where-the-decision-occurs)

For a clean sequence from one of `n` candidates there are at most `n−1` mistakes. For an affine family of parities, every ambiguous observation splits the compatible candidates evenly. Every error halves their number, giving `2^mistakes ≤ n`. The four rules on the phone permit exactly two mistakes in the worst case. Lean also proves a finite-population generalization bound and constructs a counterexample to any guarantee for an unrestricted unseen label. [Learning proofs](../research/ca_routing/Learning.lean) · [Local switches, arbitrary streams and Boolean tables](../research/ca_routing/LearningCells.lean)

The PowerVR ran every ordered pair of training inputs for each of four parity rules. Single raw bits entered the circuit. The first prediction came at tick 13 and the first possible label pulse at 14. All 16 queries then ran without labels. Of **14,400 unseen queries**, the evidence forced 9,024 answers, all correct. This included 3,648 answers where several targets still fit. The remaining 5,376 trials were equally split between incompatible truths given the same observable evidence. Both the circuit and a conventional first-consistent-candidate predictor made **2,688 errors**, the minimum possible overall. Cutting the path into the records caused 2,712 errors on previously determined queries. The working copies changed 43,776 times after corresponding records were written. All 565,248 frozen record bit-ticks had zero visits. [Measurements](../journal/ca_physical_turbo.md#3-a-class-learned-from-raw-bits) · [Counting argument](../journal/ca_physical_reflect.md#2-when-all-uncertainty-is-a-tie)

The [general compiler](../research/ca_routing/tables.py) uses timed copies, two-site conjunctions and a merger for OR to evaluate any supplied finite list of fixed-width Boolean tables. Its size grows exponentially in input width. On CPU a single 1,042-site circuit learned all 16 rules of the form `g(a,b) XOR c` from examples with `c=0`, then passed all 64 held-out queries with `c=1`. Incorrect labels can permanently exclude the truth.

## What the evidence covers and how to replay it

**Original hardware series.** On the Moto G Power 5G (2023), XT2311-4, the MediaTek camera AIE ran two programmable convolution stages within the factory detector schedule. Changing spatial coefficients alone changed 170,187 of 172,800 final bytes and preserved earlier maps. A separate seven-job challenge matched predicted outputs and recorded an AIE interrupt during each enqueue; two setup controls had none. These earlier jobs used different coefficients ([original measurements](../research/aie_file_input/devonn.md#L3-L16); [challenge and traces](../research/aie_file_input/red_team.md#L23-L43); [original registry check](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L218-L223)).

**First cellular AIE series.** The unchanged client ran the cellular patch for 18 linked frames, followed by a one-tap intervention and a repeat. IRQ 120 advanced 598→618. All 34,344,000 predicted payload bytes matched. Removing eastward propagation changed exactly 258 bytes. All 16 two-input Boolean operations worked on every input pair with restoration. The disjunction circuit passed 64 unseen queries after two target-selected negative examples. The host transferred measured channels and supplied the clock and fixed links. [Hardware controls and safety](../journal/ca_physical_turbo.md#1-native-aie-execution)

**Two ticks per AIE frame.** A pulse can travel two cells in two ticks. A pointwise layer followed by a `3×3` spatial layer cannot see that far from the destination. Instead, return the second departure at its source. Give the next input a separate bit for each incoming direction and one for the switch. Each variable bit comes from one measured output bit. Lean proves the locality limit and the equivalence of `n` such frames to `2n` updates under the measured arithmetic. The host still submits the next job. [Limit](../research/ca_routing/NativeLimit.lean) · [Construction](../research/ca_routing/NativePair.lean) · [Equations](../journal/ca_physical_reflect.md#5-two-ticks-in-one-frame)

Five physical frames ran ten logical ticks on one open field with no later injections. The first frame covered every one of 512 local triples in the new representation. With a coefficient change and repeat, all **12,020,400 bytes** matched and IRQ 120 advanced 618→625. The initial field held 32 one-example disjunction trials and 32 controls. In the trial `11 → 0`, query `01`, the answer was 0. Diverting both record departures preserved their writes and changed the answer to 1. The working switches received the query at tick 4, and the common detector issued the answer at tick 9. [Measurements and controls](../journal/ca_physical_turbo.md#4-two-ticks-per-aie-frame)

**How long was it frozen?** Across both arms all 32 written records remained untouched for the seven ticks after writing through the answer. A CPU continuation from the final measurements broke a stronger claim: six records received stray pulses, first at tick 34. An isolated trial drains by 14. Placing eight trials on a descending diagonal keeps each outside the others’ possible inputs for all time. Eight CPU batches reproduced all 64 trials and preserved every record through drain. [Tile proof](../research/ca_routing/Bare.lean) · [Continuation](../research/ca_routing/paired_audit.py)

**Physical feedback.** On the same phone, one GPU dispatch ran 256 histories of the 18-site policy with all return paths inside the kernel. It made 282 revisions in 1,536 checks and issued every specified forecast. Cutting the return wire produced 336 incorrect forecasts. Cutting the error path suppressed every revision. The inputs were preloaded and execution was bounded. Autonomous recurrence on the AIE, sustained throughput and energy savings remain open. [PowerVR evidence](../journal/ca_physical_turbo.md#2-bounded-autonomous-feedback-on-powervr)

**Quantized CPU model.** For `Q(s)=clamp(⌊(s+8)/16⌋,0,127)`, the pointwise channels `e=Q(6p+6b)`, `n=Q(16p−16b)`, `h=Q(16b−16p)` identify eastbound pulses, northbound pulses and idle switches set to 1. The spatial stage computes `p′=Q(8e_west+8n_south)` and `b′=Q(16n+16h)`. One arrival and two both map to 1. Lean checks all 64 binary local contexts **assuming Q**. The replay packs coefficients once for a digest, then evaluates the logical arrays through the scalar reference. The host initializes fields, injects, samples, feeds back output channels 0 and 1 and absorbs exterior exits. No mask separates connected digits ([arithmetic proof](../research/ca_routing/Routing.lean#L10-L19); [scalar reference](../research/aie_file_input/network_test.py#L101-L140); [feedback loop](../research/ca_routing/model_replay.py#L54-L95)).

The scalar replay matched a separate binary scatter for **894,758,400 map bytes across 863 full-plane ticks**. Its 6,301 cases include all nominal nine-cell frames, 136 selected slice cases, continuous and reordered histories, 17 uniform eight-bit programs and `131071+1=131072` on 17 bits. With the same operands 173 and 107, AND, XOR, OR and ADD returned 41, 198, 239 and 280. The byte count includes padding, repeated lanes and zeros. The new identification, decrement and feedback studies ran separately on CPU ([case list and digests](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L192-L214); [replay assertions](../research/ca_routing/model_replay.py#L118-L153)).

### Reading and replay guide

The [experimental brief](../journal/ca_program_raw.md) and [test dependencies](../journal/ca_program_nodes.md) organize the Lincoln Manifold Method around publicly checkable claims. The [mathematical argument](../journal/ca_program_reflect.md), [counterexamples](../journal/ca_program_turbo.md) and [synthesis](../journal/ca_program_synth.md) cover the original machine. The following questions link the findings to the additional checks.

| Question | Constraint | Test | Conclusion |
|---|---|---|---|
| What can state select? | One bit at a fixed tick | [Reachability](../research_notes/Computing%20with%20cellular%20routing/reachability.md) and [restoring identification](../research_notes/Computing%20with%20cellular%20routing/identification_check.md) | Preparation determines access; the transcript predicts future behavior. |
| What persists? | Fix the launches, remove observation | [Divert the gate departure](../research_notes/Computing%20with%20cellular%20routing/memory_check.md) | A timed merger writes the downstream register. |
| What composes? | No host action between digits | [Trace and perturb the carry](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L144-L154) | The next slice consumes an early arrival. |
| What specializes? | Keep the other assignment intact | [Replace the second reply](../research_notes/Computing%20with%20cellular%20routing/feedback_check.md) | The external controller needs information about both contexts. |

From the repository root, use standard-library Python with assertions enabled and Lean 4.23.0. The full routing suite passed 64 tests and 158 named Lean results across eleven files. The original [reproduction record](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L11-L24) includes compiler dependencies and deliberate failures; the [source digests](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L225-L258) identify the baseline inputs. The [physical ledger](../journal/ca_physical_turbo.md#evidence-ledger) covers both subsequent archives.

```sh
python3 -B -I -S research/ca_routing/physical_audit.py
python3 -B -I -S research/ca_routing/paired_audit.py
python3 -B -S research/ca_routing/native.py
python3 -B -S research/ca_routing/paired.py
python3 -B -S research/ca_routing/gpu.py
python3 -B -S research/ca_routing/gpu.py --parity
python3 -B -I -S research/ca_routing/check_proofs.py --mutations
python3 -B -S -m unittest discover -s research/ca_routing -v
python3 -B -S research/ca_routing/model_replay.py
python3 -B -I -S 'research_notes/Computing with cellular routing/reachability.py'
python3 -B -I -S 'research_notes/Computing with cellular routing/identification_check.py'
python3 -B -I -S 'research_notes/Computing with cellular routing/memory_check.py'
python3 -B -I -S 'research_notes/Computing with cellular routing/feedback_check.py'
```

The [coordinate search](../research_notes/Computing%20with%20cellular%20routing/reachability.py) also runs with `--scalar-only`. The [independent certificate](../research_notes/Computing%20with%20cellular%20routing/identification_check.py) reads the engine directly and does not import that search. The [register replay](../research_notes/Computing%20with%20cellular%20routing/memory_check.py) compares absolute arrivals with synchronous ticks. The [feedback replay](../research_notes/Computing%20with%20cellular%20routing/feedback_check.py) prints each control and denominator. The expected SHA-256 for all scalar maps in replay order is `4175644e342967e16848243bb619c6a1ca2e7f4c92df9f3d77922f3c1548c732` ([record](../journal/ca_program_turbo.md#L46-L53)).

## Conclusion: can a gate feed another copy of itself?

A useful next standard is **the signal accepted by the receiver**. In balanced operation, at a common early/late threshold each comparator preserves the number of early bits. Changing one independent input changes just one wire across each complete cut, ruling out two simultaneous copies with fixed auxiliaries. Two such paths with alternating boundary endpoints must meet in a planar crossing; at their first meeting either single extra bit takes the same OR exit, erasing which input supplied it. Those restrictions apply to that single-threshold encoding. Goles and colleagues specify reusable blocks by compatible ports, a common delay and closure under repeated operation; their dynamical crossing uses a different protocol. A useful claim of general composition needs comparable accounting for clocks, ancillary inputs, outputs and reuse ([Cook et al., §1](https://arxiv.org/html/1208.2721v2#S1); [grid argument](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L238-L242); [Goles et al., Definition 5](https://hal.science/hal-01472161/document#page=14); [Fredkin & Toffoli, §3](https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/fredkin_toffoli82.pdf#page=8)).

**Proposed next experiment, unrun.** In one open rectangle, let a first stored bit select `f=A AND (u OR B)` and a second independently select `g=f AND (v OR X)` with fresh input `X`. Use the first gate’s eastbound code: label 2 means true, 3 or 4 means false. Declare ports, fixed timing offsets, auxiliary traffic and allowed exits in advance. Require stage two to accept both false phases and emit `g` in the same code, then attach a third identical receiver. Fix all launches from operands and geometry alone. Test all **32** selector/input combinations and **256** ordered pairs of input triples with selectors held fixed. Score each receiving edge, result, exit, final switch and residual pulse separately. Vary the sampler independently of the launches. Reject a candidate on any mismatch, lost restoration, hidden injection, crop or answer-dependent retiming. A failed layout rules out that candidate; a successful one still needs a closure proof for arbitrary streams. The decisive observation is the third receiver using the regenerated signal ([composition proposal](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L244-L254); [pulse-level validation in PyLSE, §§5.1–5.2](https://hardekbc.github.io/files/christensen22pylse.pdf#page=10); [timing controls](../research_notes/Computing%20with%20cellular%20routing/timing.md#L60-L72)).
