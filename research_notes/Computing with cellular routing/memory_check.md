# Independent check: a stored AND/A choice drives a conditional decrement

## What reaches the register, and why does the sign come out negative?

### Takeaway

**The construction works as stated.** With width `W=n+3`, height 3 and `n≥1`, the prepared field implements `f=A AND (u OR B)` and `M′=(M−c·f) mod 2ⁿ`. Every other switch, including `u`, restores. The gate sends a pulse east even for false; the receiver uses its time. [Claim checked](cellular.md#L153-L162) · [Local rule](../../research/ca_routing/fabric.py#L112-L148) · [Replay](memory_check.py#L75-L111)

### Cited Findings

- A visit routes on the old bit (`0` north, `1` east), then toggles it. Equal-time internal arrivals give one visit. A hop preserves `λ=t−x−y`, so two separate visits at a zero switch send the smaller label north and the larger east. [Update](../../research/ca_routing/fabric.py#L121-L148) · [Label proof](../../journal/ca_program_reflect.md#L39-L45)
- Start with only `(0,0)=u`, `(2,2)=1` and the `n` little-endian bits at `(3+j,2)` potentially set. Use the six [gate injections](../../research/ca_routing/fabric.py#L151-L161), plus `(3,0)` at `4+c` and `(x,0)` at `2x+4` for `4≤x<W`. The [replay](memory_check.py#L13-L33) checks the coordinate list against the remapped engine schedule.

### Inferences

**Hand proof for all widths.** The gate has distinct labels `α=−1/3` for A true/false, `β=0/4` for B true/false, and `2,6,5,7`. The origin sends `(east,north)=(6,2)` for `u=0` and `(2,6)` for `u=1`. Comparing across row 0 sends `5` or `max(2,α)` up at its right end. At `(1,1)` the east label is `max(2,α,β)` or `6`, respectively. Comparing these at `(2,1)` sends `F` up. Label `7` comes from the west into `(2,2)`, so that final 1 sends `F` east and `7` north. [Gate labels](timing.md#L11-L12) · [Edge checks](memory_check.py#L95-L103)

| `u` | East labels from rows 0, 1 | Top east label `F` | `F` for `AB=00,10,01,11` | `F=2` |
|---|---|---|---|---|
| 0 | `6,5` | `max(2,α,β)` | `4,4,3,2` | AND |
| 1 | `5,6` | `max(2,α)` | `3,2,3,2` | A |

The gate sees `F` at `4+F` and bit 0 receives it at `5+F`. The reference `R=1+c` beats both lower gate outputs, goes north twice and arrives at bit 0 at `6+c`. Equality occurs only for `c=1,F=2`, at tick 7. **With `c=1`, `(3,2)` is occupied at tick 7 even when false.** A write removes the second distinct visit. With `c=0` the reference arrives at 6, strictly before every `F`. [Schedule and expected merger](cellular.md#L157-L160) · [Independent arrival evaluation](memory_check.py#L36-L61)

The two lower rows carry the pair `{5,6}` east from column 3. Each subsequent column takes a fresh, larger label `x+4` from below, passes the smaller of the previous pair up to the register and carries the remaining two labels east. Thus `L₁,L₂,L₃,…=5,6,8,9,…`, truncated to fit. Any horizontal input at bit 1 is at most 4; thereafter it is at most the preceding vertical label. This excludes further ties. All nonregister sites get two visits; no injected pulse hits an occupied site. [Comparator law](../../journal/ca_program_reflect.md#L41-L45) · [Vertical and visit checks](memory_check.py#L95-L111)

Let `d₀=c·f` and `dⱼ₊₁` indicate a missing east departure from bit `j`. There are `2−dⱼ` visits. With one visit, old 0 becomes 1 and sends north, continuing the borrow; old 1 becomes 0 and sends east, stopping it. The [local count identity](../../journal/ca_program_reflect.md#L21-L26) gives `b′ⱼ=bⱼ−dⱼ+2dⱼ₊₁`, hence **`M′=M−d₀+2ⁿdₙ`**, with `dₙ=1` exactly on a write from zero. Arithmetic wraps; the grid has open edges. For `n=1` a write toggles the sole bit; `n=2` already distinguishes `0→3` from increment. [Edge masks](../../research/ca_routing/fabric.py#L35-L39) · [Wrap and exit checks](memory_check.py#L104-L111)

All labels are at most `W+3` and all ranks at most `W+1`, so even the departure at the upper bound `2W+4` fits in `2W+6` ticks starting at 0. Drain and exact field closure let the proof iterate: subtract the sum of enabled predicates modulo `2ⁿ`, with no reload. [Frame length](memory_check.py#L19-L33) · [Drain check](../../research/ca_routing/fabric.py#L144-L148)

### Gaps

This is a hand proof for the specified initialization, clock and open edges. The existing [Lean stream theorem](../../research/ca_routing/Routing.lean#L173-L196) concerns a different nine-cell transition. I found no error in the stated decrement or sampling formulas. [Scope of the claim](cellular.md#L160-L162)

## What did the finite replay establish?

### Takeaway

The [original snippet](cellular.md#L164-L204) and the [independent replay](memory_check.py#L75-L154) both passed **8,160** transitions. There were **1,530 writes**, including **24 wraps**, and **6,630 holds**. Run from the repository root:

```sh
python3 -B -S 'research_notes/Computing with cellular routing/memory_check.py'
```

### Cited Findings

- The script uses the standard library and the unchanged local [fabric.py](../../research/ca_routing/fabric.py#L95-L161). Its second evaluator processes sites in row order, sorts absolute arrival times, coalesces exact ties and alternates departures. It computes no predicate or borrow to steer traffic. One engine rerun per site compares every occupied **and empty** tick: `Σₙ 16·2ⁿ·3W·(2W+6) = 6,485,760` comparisons. Full final fields, merger masks, exit counts, labels and taps also passed. The last occupied tick observed was `max(11,2W+2)` in every case. [Evaluator](memory_check.py#L36-L61) · [Comparisons](memory_check.py#L82-L111)
- Each nominal case also passed an unobserved run and two uninterrupted, precommitted two-frame runs: repeat the same data and enable; or append common `00,c=1`. These checks include second-frame taps, both mergers when writing twice, and exact final state. They are additional checks on the same cases. [Concatenation](memory_check.py#L69-L81) · [Checks](memory_check.py#L113-L136)

### Inferences

For `n=1…8`, there are `2+4+…+256=510` width/word pairs and 16 settings each. The 4,080 disabled cases all hold. Of 4,080 enabled cases, AND writes on `11` (510), A on `10,11` (1,020); the other 2,550 hold. Three writes from zero per width account for all wraps. [Enumeration and checks](memory_check.py#L95-L111) · [Totals](memory_check.py#L139-L154)

### Gaps

The enumeration stops at eight bits. The [original snippet](cellular.md#L177-L195) checks selected samples and final results; it only requests the engine's two-visit check for `c=0`. The [replay](memory_check.py#L82-L111) checks visits for both settings. The frame length is sufficient; no minimality claim is needed. [Engine semantics](../../research/ca_routing/fabric.py#L127-L148)

## Does the stored choice cause the write without a host decision?

### Takeaway

**Yes.** For fixed `n,M,A,B,c`, changing only `u` changes the next word exactly on `10,c=1` (510 of 4,080 pairs). Diverting the gate's first departure north preserves the sampled answer and abolishes every write. [Paired and diversion controls](memory_check.py#L113-L136)

### Cited Findings

- The [schedule](memory_check.py#L13-L33) takes only `n,A,B,c`; the [engine](../../research/ca_routing/fabric.py#L121-L148) never feeds probe results into routing. Removing probes preserved state and mergers in all 8,160 cases. In 8,160 matched controls, changing only `(2,2)` from 1 to 0 preserved `f`, yielded two visits everywhere and restored the entire altered field. The east label becomes `7` while `F` exits north. The clock and all lower traffic stay fixed. [Control](memory_check.py#L113-L117) · [Direction rule](../../journal/ca_program_reflect.md#L41-L43)
- After each of the 1,530 mergers, one isolated post-drain pulse at `(3,2)` restored the entire starting field. This intervention supplies the missing visit using **internal** access, solely for diagnosis. [Repair check](memory_check.py#L118-L119) · [Isolated walk](../../research/ca_routing/fabric.py#L41-L55)

### Inferences

For `n≥2`, `(4,2)` at `7+c` sees the reference sent east iff the **old** low bit is 1, including on a tie. For `1≤j<n−1`, the last visit at bit `j` uses `Lⱼ`; it goes east iff the bit ends at **0**. Thus `(4+j,2)` at `6+j+Lⱼ` samples the complement of that **new** bit. The next vertical input is later. `n=1` has only the gate tap; `n=2` adds only the old-low tap. [Tap locations](memory_check.py#L28-L33) · [Decoding](memory_check.py#L64-L66)

**Worked trace.** Take `n=2,M=0,u=0,c=1`. On `11`, bit 0 gets one visit at 7 and bit 1 only its vertical visit at 11; both zeros become ones. On `10`, bit 0 gets visits at 7 and 9, bit 1 at 10 and 11; both restore. A common next `00,c=1` sees 1 versus 0 at `(4,2)` at relative tick 8 (absolute 24) and leaves 3 versus 0. Holding `10` fixed and changing `u` to 1 gives the same write as `11`. [Arrival and tap checks](memory_check.py#L85-L105) · [Common suffix and selector check](memory_check.py#L125-L132)

### Gaps

The last east exit has no interior receiver. The clock, initialized field and phase-specific coincidence are essential. This establishes a reusable driven counter with a fixed consumer; arbitrary gate cascades, autonomous operation and physical timing tolerance remain untested. [Original scope](cellular.md#L206-L208) · [Timing caveats](timing.md#L70-L72)
