# A cellular machine that changes the operation it performs

Nine switches start at zero. Four pulses set up AND. Send pairs of input bits. Each `00` returns the current answer and changes the operation for the next pair:

```text
         00        00         00        00
     AND ────► NOR ────► NAND ────► OR ────► AND
```

The other three pairs leave the operation in place. Every answer is one pulse bit at the same site and time. The local rule, ports and input encoding stay fixed throughout the stream. [Lean](Routing.lean) checks this statement for **every finite input sequence** from the four indicated states, including the entire final switch and pulse fields.

This is a deterministic finite-state transducer. The changing four-mode machine and connected adder were tested on CPU, including the [quantized arithmetic model](../aie_file_input/devonn.md#two-programmable-stages). [Hardware experiments](../../journal/ca_physical_synth.md) ran the cellular rule, all 16 two-input Boolean functions with restoration and two disjunction experiments on the Moto's AIE. Its PowerVR GPU ran an autonomous feedback interval and a parity learner in OpenCL.

## What ran on the phone

**AIE.** The [first series](native.py) ran 18 successive ticks, one per frame. The [second series](paired.py) computed two logical ticks per frame, returning the intermediate state and the second departures at their sources. The host copied the bits into their destinations and submitted each new frame. All **46,364,400 payload bytes** across 27 jobs, including coefficient interventions and repeats, matched predictions. [Same-site locality limit](NativeLimit.lean) · [Two-tick construction and composition](NativePair.lean)

One prepared field carried the example, teacher and query as pulses. Five frames ran ten ticks with no subsequent launches. Reversing the two record directions changed five of 32 answers. The records stayed quiet after their writes through the read. In a CPU continuation, stray traffic later reached six written records. An [isolated tile](Bare.lean) and a [diagonal placement](../../journal/ca_physical_turbo.md#4-two-ticks-per-aie-frame) preserve the records through drain. The placement change was tested on CPU.

**PowerVR.** Each [work item](feedback.cl) owned one complete input history, including its return wires. Removing the forecast return caused 336 incorrect forecasts in 1,536 checks.

The [raw-bit learner](identify.py) issued predictions before the labels arrived. Across four possible parity targets and every ordered pair of training inputs, it achieved the minimum possible 2,688 errors on 14,400 unseen queries. It answered all 9,024 queries determined by the evidence correctly. A [conventional baseline](physical_audit.py) tied it. Each eliminated candidate's record received one visit, then remained quiet while the working copy was still used.

```sh
python3 -B -I -S research/ca_routing/physical_audit.py
python3 -B -I -S research/ca_routing/paired_audit.py
python3 -B -S research/ca_routing/native.py
python3 -B -S research/ca_routing/paired.py
python3 -B -S research/ca_routing/gpu.py
python3 -B -S research/ca_routing/gpu.py --parity
python3 -B -S -m unittest discover -s research/ca_routing -v
python3 -B -I -S research/ca_routing/check_proofs.py --mutations
```

All commands above are offline. The [proof checker](check_proofs.py) uses Lean 4.23.0 on `PATH` or accepts `--lean /path/to/lean`. [Exact measurements and controls](../../journal/ca_physical_turbo.md) · [Proofs and timing diagrams](../../journal/ca_physical_reflect.md) · [First manifest](physical/manifest.json) · [Two-tick manifest](paired/manifest.json). The [arbitrary truth-table compiler](tables.py) was tested on CPU. Its class is supplied in advance.

## Reproduce

From the repository root, with standard-library Python (tested with 3.9.6) and Lean 4.23.0:

```sh
python3 -S research/ca_routing/test_fabric.py -v
lean research/ca_routing/Routing.lean
python3 -S research/ca_routing/model_replay.py
```

The three commands are independent. The last runs the full scalar convolution for every tick. [Verification record](../../journal/ca_program_turbo.md) · [Mathematical argument](../../journal/ca_program_reflect.md) · [Research summary](../../journal/ca_program_synth.md).

To see the state changes, run this in `research/ca_routing`:

```python
from fabric import ADD, Grid, compute, gate

state = Grid(3, 3).load(0, (0, 0, 0, 3))  # four isolated pulses
for a in (1, 0)*4:
    r = gate(a, 0, late_b=4).run(state)
    print((a, 0), r.answer, state, "->", r.state)
    state = r.state

for op in (8, 6, 14, ADD):
    print(compute([op]*8, 173, 107))  # 41, 198, 239, 280
```

## The nine-cell experiment

Each site holds a pulse `p` and a switch `b`. With no pulse the switch holds. A pulse departs north if `b=0`, east if `b=1`, then flips the switch. Updates are synchronous. Two arrivals merge by OR. Pulses leaving the rectangle disappear. The next state is

```text
b' = b XOR p
p' = (p_west AND b_west) OR (p_south AND NOT b_south)
```

Bit `x + width*y` of a switch word gives the site at `(x,y)`, with the southwest corner at `(0,0)`. In diagrams north is up. Times start at zero; inject, observe, then update.

```text
   6   7   8  ◄── observe pulse at tick 6
   3   4   5
   0   1   2
```

One frame lasts 12 ticks. Each of the six incoming edges contributes one pulse. Unlisted times have no injections. There are two distinct edges at site 0.

| Site | Injection tick |
|---|---|
| 1 | 0 for `A=1`, 4 for `A=0` |
| 3 | 1 for `B=1`, otherwise `late_b` |
| 0 | 2 (probe) and 6 |
| 2 | 7 |
| 6 | 9 |

**Read and restore (`late_b=5`).** Every site gets exactly two visits. The second visit restores its switch. All 512 initial patterns return intact with zero pending pulses for all four pairs. All 16 Boolean functions occur, even with the switch at the readout site initially zero. [The seeds](Routing.lean) reach one representative of each from blank in at most seven isolated boundary pulses. Truth-table bit `A + 2*B` is the answer, so AND is 8 and XOR is 6.

**Change on `00` (`late_b=4`).** The two late data pulses can meet. In the following four states they meet at site 4 at tick 5. This changes the subsequent traffic while preserving the current probe's answer. `run` returns the resulting field directly. The mode names are used only in the specification.

| Old switch word | Operation | Answers for `00,10,01,11` | Word after `00` |
|---:|---|---|---:|
| 43 | AND | 0 0 0 1 | 283 |
| 283 | NOR | 1 0 0 0 | 139 |
| 139 | NAND | 1 1 1 0 | 187 |
| 187 | OR | 0 1 1 1 | 43 |

**Remember order.** Let `E` and `D` both send `00`, with `late_b` equal to 4 and 6 respectively. From zero, `E,D` leaves word 48 and `D,E` leaves word 272. Both histories return `0,0` and fully drain. An identical read of `A=0,B=1` then returns **0 versus 1**. The two histories use the same multiset of timed frames. The order of the two frames is the only intervention.

## Which patterns count as different states?

Specify the available inputs and outputs first. Here the observer can send any sequence of legal frames and see one answer per frame. Two settled patterns are equivalent if every such sequence produces identical answers. The [exhaustive test](test_fabric.py) repeatedly partitions the 512 patterns by the answer and successor class for every legal input. From a single initial class, step `k` separates exactly the patterns distinguishable in at most `k` frames. Once a partition repeats, no longer sequence can refine it.

| Allowed `late_b` | After one frame | After two | After three | At the fixed point |
|---|---:|---:|---:|---:|
| 5 | 16 | 16 | 16 | 16 |
| 4 | 16 | 43 | 44 | 44 |
| 4, 5, 6 | 16 | 62 | 72 | 72 |

For example, words 0 and 4 both perform AND. Give each a `D` frame and then read `11`. They now answer 0 and 1. A current truth table does not fully describe future behavior. The numbers above concern the entire initial state space; the four-mode example visits just four states.

## Building a word from connected slices

The same rule on a `3×5` rectangle accepts two bits and a carry. A search over all 32,768 switch patterns found eight that perform full addition under the specified interface. The search also found all 16 two-input Boolean operations with carry cleared. [Synthesis](test_fabric.py) uses comparisons of arrival times; [execution](fabric.py) shifts the actual pulse masks and toggles switches.

One ADD pattern is word 9180. `E` and `N` below indicate the initial direction, and `*` marks the sum observation next to the site:

```text
                      carry out
                          ↑
    late ──►       N  E  N
    late ──►       E  N  N *
       B ──►       E  E  E
   probe ──►       E  E  N
       A ──►       N  N  E
                   ↑  ↑  ↑
                late  C  late
```

The next slice starts one column east and five rows north. Its middle input is exactly the preceding slice's rightmost north edge. There is no crop, carry read, arithmetic or injection between slices. The external schedule depends only on width and operands. `compute` initializes the requested field; `Grid.write_counts` gives an alternative way to reach it from a known field with boundary pulses alone.

For an `n`-bit word use `m=n+1` slices, including a final addition with two zero operands to expose overflow. This construction occupies `(m+2) × 5m` sites, injects `6m+2` pulses and takes `15m+3` ticks including drain. The last output is sampled at tick `8m`. These are counts for this specific construction. At 17 operand bits the layout is `20×90`, with 110 pulses and 273 ticks. Each of those ticks was replayed in the CPU convolution model.

The logic-only programs give at least `16^n` distinct word functions: two programs differing at position `i` have some operand pair distinguishing output `i`. Counting all `17^n` instruction strings as distinct functions would overstate capacity. For example `(0,ADD,0)` and `(0,XOR,0)` are indistinguishable: the lower digit clears carry and the upper digit discards it.

## Interpretation and limits

The changing **logical** circuit is the pattern of directions and pending pulses. Physical neighbors and coefficients stay fixed. A settled state can select a computation and a controlled collision can update it. The balanced word circuit preserves its program; the four-mode state transition was established separately on nine cells.

All motion inside one rectangle is north or east. Once injection stops, a `w×h` rectangle drains within `w+h−1` updates. The controller and reusable learners add scheduled copies of occupancy with delays and fan-out. The host implements those connections in the scalar model and first AIE series. The GPU kernel implements them within its dispatch. The second AIE series uses only geometric neighbors after initialization. Learning guarantees require a specified class and clean labels. Autonomous AIE feedback, unbounded operation, hardware speedup, energy savings and priority remain open.
