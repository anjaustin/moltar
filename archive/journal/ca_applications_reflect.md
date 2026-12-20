# What the grid can do for an instrument

**20 December 2026 · [Constraints](ca_applications_nodes.md) · [Tests](ca_applications_turbo.md)**

**A useful interface lets a pulse's time, exit or absence carry the answer, with an explicit policy for ties and for the state left behind.**

## 1. A column selects one event

Start a rectangle pointing north. Admit at most one event per row from the west. An event at `(x,y)` on tick `t` has label `λ=t−x−y`. Moving one step preserves it. A missing input is allowed. Consider an entire run through drain, comparing labels only at the same site.

| Inputs at a site, one per incoming edge | North | East | Visits |
|---|---|---|---:|
| Empty | — | — | 0 |
| Just `a` | `a` | — | 1 |
| `a` and `a` together | `a` | — | 1 |
| Distinct `a,b` | smaller | larger | 2 |

This table follows from the [synchronous rule](../research/ca_routing/fabric.py): the first visit goes north, a second goes east, simultaneous internal arrivals merge before the switch acts. Each outgoing edge therefore fires at most once. Induction over `x+y` proves the table's input condition at every site. For equal labels on the west edge use an extra, initially east-facing launch column: it takes one pulse per row and delivers it internally. This avoids injecting onto an occupied site.

Scan a column from south to north. Its upward event is the running minimum. The **set** sent east is the set seen so far less that minimum. A new smaller input releases the previous minimum; a larger one goes east itself; an equal minimum merges. Thus each column removes exactly one distinct value, in increasing order. Gaps are harmless. With `k` columns the north exits give up to the first `k` distinct labels; larger ones can leave the east boundary. No global minimum, arrival comparison or list sorting enters the launch schedule.

Three applications follow from the same geometry. Count rows `y=0,…,n−1` from the bottom, with the launch column at `x=0`. Observe north arrivals on a blank row `y=n`, column `x=1+r`, where `r` starts at zero. The timestamp is `t=λ+n+1+r`.

* **Remove duplicate event bins.** For nonnegative sample `v` launch on tick `v+y`. Equal values share a label. There is no way to recover multiplicity from those north exits alone.
* **Select the first k samples, including ties.** Launch at `n·v+2y`. Now `λ=n·v+y`. Integer division by `n` recovers the value and remainder recovers the source. This preserves each vote at the cost of a longer time range.
* **Compact a binary sensor snapshot.** Launch each hit at tick zero. `λ=−y` is already distinct. The outputs give hit addresses in descending row order by `y=n+1+r−t`. No encoder delay, address bits or subsequent launches are required. A receiver must timestamp exits. A detector that ignores time sees only a prefix of occupied columns.

The last two applications depend on a shared clock. Delay a pulse by one tick and the receiver may report a different source, even if it sees the same number of events. A front end that handles arbitrary queues, backpressure or several hits per input would need a different contract.

## 2. A reusable voting rectangle

The one-shot field can be left pointing in different directions. Reuse requires a stronger protocol. Give every west and south edge exactly one input with globally distinct labels. By the same induction, every site gets two visits, sends one pulse each way and returns to its starting position. The [balanced-frame result](ca_program_reflect.md#3-how-six-pulses-restore-an-entire-program) applies. This is restoration; every participating switch moves.

To compute `at least k of n`, use width `k+1`, height `n+1`, all switches initially north:

| Tick | Launch |
|---|---|
| `0` | Each true input on its own west port `y<n` |
| `n+1` | Each false input on its own west port, and one marker on west port `y=n` |
| `n+k+2` | All south ports |

True labels are nonpositive, the marker is 1, false labels are in `[2,n+1]` and south labels start at `n+2`. Before the marker, if there are `m` true events, the first `min(m,k+1)` columns have sent an early pulse to the top row. Therefore the marker crosses exactly the first `k` switches of that row to reach `(k,n)` iff `m≥k`. Read occupancy there at the **single fixed tick `n+k+1`**. No later label can arrive at that time. A schedule of `2(n+k)+3` ticks covers the last possible departure. Repeating this operation requires neither inspection of the field nor a reset.

This frame also solves the one-shot readout's reuse problem. Before the marker, observe the first arrivals on the top row. With no launch rail the address is `n+x−t`. The same pulse train now gives a list of the first `k+1` active addresses, a threshold bit, and restoration. The input driver must retain the mask long enough to send the complementary phase.

## 3. Which decisions should become permanent?

Consider a passive connection from one of eight driven pins to a single observed pin. A legal device copies its selected input bit. Apply patterns `AA, CC, F0` in hex, low bit first within each byte. The three responses spell the source index, least significant bit first. This conventional decoder attains the information lower bound of three binary observations. It will also accept any three corrupted responses.

Add `69` (`FF XOR AA XOR CC XOR F0`). Each legal four-bit transcript now has **odd parity**, and all eight odd words occur. A single wrong response, stuck low or stuck high cannot match a pin. Two wrong responses can identify the wrong pin. For repeated measurements use three samples per pattern and two identical voting rectangles, one for each polarity. Their marker pulses can drive the [existing elimination circuit](../research/ca_routing/identify.py) over eight singleton masks using fixed delayed copies. The two votes use complementary raw input rails. The known pin and the expected majority never enter that wiring.

For a later input byte `x`, query `x` and its eight-bit complement. The learner returns the OR of the surviving candidates' predictions. Each remaining pin contributes to exactly one of the two answers:

| Answers | Meaning |
|---|---|
| `10`, `01` | All remaining pins agree on 1, or all agree on 0 |
| `11` | Some predict each value; defer |
| `00` | No consistent pin remains; reject the calibration |

This solves one problem with freezing: a later contradiction can prevent an answer from being trusted. Rejected runs still require a fresh bank. A wrong exclusion stays written. The result is conditional on the single-wire model and the fault budget; it cannot certify an arbitrary cable.

## 4. Two ticks on a mask

Set all switches north, load one pulse at each foreground pixel and leave an empty row above each image. Let `a` be the pixel at a site and `s` the pixel immediately south. The first tick leaves `b₁=a`, `p₁=s`. In the [paired encoding](../research/ca_routing/paired.py), loop 66 returns:

| Channel, zero-based | Value | Use |
|---|---|---|
| 2 | `s AND a` | Adjacent foreground pair |
| 3 | `s AND NOT a` | First blank after a vertical run |
| 4 | `a+s` | Low bit marks each transition, including both ends of a run |

Read upward from a zero base. XOR the transition bits cumulatively to recover each pixel. The guard closes any run touching the edge. This is an invertible binary difference transform. A wire can expose the low bit; any packing, gathering of indices or entropy coding is extra work. A new image starts from fresh initial conditions. Continuing the old field would give another computation.

## 5. Making the residual state audible

A sequencer can intentionally keep its switches between notes. A pair of pulses arriving together makes one visit. A separation of one tick makes two. Let both preparations drain, then feed the same clock at the southwest corner. Assign each boundary exit a pitch. The time of the earlier collision can then change the pitch order heard long afterwards. An ordinary sequencer can store the resulting loop directly. Here the control available to a performer is the timing of the preparation itself.

## 6. A state inspection protocol suggested by the instrument

**Corner clock.** Send one pulse at a time into the southwest corner. If `P` pulses restore the field, each switch has an even visit count and sends half of those visits to each neighbor. At `(x,y)` with `d=x+y` the visit count must therefore be `P·binom(d,x)/2ᵈ`, by Pascal's rule. Conversely, if all these counts are even, induction on `d` forces exactly these visits and restoration for **every** initial field. Hence the smallest restoring period is

```text
P = max over sites of 2^(x+y+1−ν₂(binom(x+y,x)))
```

Here `ν₂` is the exponent of two dividing a positive integer. The denominators after cancellation are powers of two, so their least common multiple is their maximum. The full-cycle count at each exit is independent of the starting bits. Only the ordered exit stream can convey the state in this experiment. The [finite searches](../research/ca_applications/inspection.py) establish its identifying power on two sizes. The period proof alone does not establish identification.

**A general alternative with more input ports.** Let the width be `w`, `q=2^w`. Use a train from each west port in turn, starting on the bottom row. Let `U` be a row's initial word and `s=Σ 2^x·sₓ` the weighted arrivals from below over the scan. Start on the bottom with all `sₓ=0`. Choose

```text
k = q + ((−s) mod q)
```

west arrivals. The [row balance](ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration) gives `V+q·east=U+s+k`, so `V=U`. Each site has even visits. To predict the next row start with `carry=k`, then replace it by `(carry+sₓ)/2` at column `x`. This is both the new east count and the north count at that column. Induction makes every train length independent of the unknown switches.

Launch each train on consecutive ticks, leaving one empty tick before starting one row higher. Labels are globally distinct and increasing. At each site all earlier-label effects precede later ones even when pulses coexist. Just before its own train, a row therefore acts like a counter at `B=(U+s) mod q`. Its first east overflow occurs on pulse `j=q−B` (one-based). Recover `U=(k−j) mod q`. A detector one column east of the field, sampled `w` ticks after each launch, can only see the matching pulse because labels are unique. The detector column cannot send anything back. This works at any positive finite width and height. Its input cost is between `h·2^w` and `h·(2^(w+1)−1)` pulses.

Both protocols **touch** the state. Use them during a maintenance window where restoration is sufficient. Neither meets a strict freeze requirement. A monitor that must preserve every intermediate bit needs a separate observation path.

## 7. Does learning reduce subsequent activity?

Use the same eight candidate pins and read the same byte and its complement after each training prefix. Every surviving pin that sees a 1 can produce a pulse at a leaf of the [OR tree](../research/ca_routing/identify.py). A node receives two copies for each firing child. These toggle the corresponding input switch twice. One pulse per firing child reaches the common output at the same tick; OR merges a pair. The output switch has no internal successor. Thus if child outputs are `L,R` the node adds exactly `2L+2R+(L OR R)` visits. This accounts for **every** switch transition in the tree.

Eliminating candidates can only remove leaf signals. For any fixed query it cannot increase tree visits. Removing a firing leaf from a tree with a parent eliminates at least its two input visits. In a complementary query pair every remaining pin fires exactly once, so removing any pin strictly reduces tree activity on that pair. [Lean](../research/ca_applications/Applications.lean) checks the monotonicity and strict inequality for the abstract tree, independent of depth. The mapping from timed copies to this cost and the complementary input argument are given here.

Over all bytes and complements, a subtree with `m` surviving pins fires `F(m)=512−512/2^m` times. At a join, sum `2F(m_left)+2F(m_right)+F(m_left+m_right)`. Two equal-sized surviving sets can cost different amounts. Keeping four neighboring leaves lets whole subtrees go quiet; keeping one leaf in each pair keeps all four pairs in use. A test that halves the uncertainty can therefore be more or less effective at reducing switching, depending on its alignment with the wiring.

The rest of the machine has costs the tree cannot eliminate. The general parity evaluator still exercises every candidate. For a single-wire hypothesis the queried bit is already the value of that candidate. The [specialized reader](../research/ca_applications/activity.py) drives the candidate's working switch twice with the raw bit, omitting the parity calculation. The first north departure indicates an eligible 1, the second visit restores the switch. Every candidate still receives input even if its record is locked. Training and query wiring are separate design choices; no new query wiring is chosen when a lesson arrives.
