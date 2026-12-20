# What a permanently quiet switch tells us about the wiring

**Under the original rule, a switch that stays quiet forever is unreachable from every repeatedly used input.** It is possible to protect a result in that region, or to write to it using those inputs. No choice of initial orientations enables both. A timed connection that passes selected events can separate those roles.

## 1. A path forces activity

Count a visit when a site acts, including a merger as one visit. Every visit reverses the switch. Any two consecutive visits send exactly one signal in each direction. For an edge `i → j`, let `Vᵢ(t,n)` count visits in the half-open interval `[t,t+n)`. Every departure toward `j` reaches it one tick later. A coincident arrival from a second predecessor can reduce two visits to one, but it cannot reduce one to zero. Thus

```text
Vⱼ(t+1,n) ≥ floor(Vᵢ(t,n) / 2)
Vₖ(t+d,n) ≥ floor(Vᵢ(t,n) / 2ᵈ)     for a path i → … → k of d edges.
```

The [Lean proof](../research/ca_routing/Persistence.lean#L48-L114) carries an extra bit indicating whether the next visit selects the edge. This accounts for arbitrary starting phases and end effects. The bound counts distinct source visits. There is no upper bound on elapsed time if the source can pause. On a single row of zeros with one launch per tick at the left edge, each switch passes every second visit rightward. The first visit at distance `d` comes from launch number `2ᵈ`, arriving at zero-based tick `2ᵈ−1+d`. This gives equality.

**The consequence for a programmable lock is stronger than eventual traffic.** Suppose a site `k` eventually stays quiet in one history. Choose a second history with any starting orientations and no pending traffic. Its input sites can be any subset of the sites used infinitely often in the first history. If `k` were ever visited in the second history, trace that visit back to an injection. Its source has a path to `k`. Infinitely many visits to that source in the first history force infinitely many at `k`, a contradiction. [Lean: `cause`, `recurring`, `frozenForAll`](../research/ca_routing/Persistence.lean#L116-L180)

This applies even if traffic never drains and the two histories have unrelated timing. It also applies to networks with cycles that obey the specified local edge law. For example, if repeated `11` leaves the corrected record permanently quiet, the same set of recurring input sites cannot write an initially incorrect record from rest. A one-time programming port escapes the hypothesis. So does a separately gated path. Ordinary OR collisions, more switches and moving the recurrent launches to different ticks on the same ports do not.

## 2. Constant answers and quiet storage are different conditions

There is a second restriction for finite open rectangles. Give two initial fields the same pending arrivals and the same fixed input schedule. All edges increase `rank=x+y`. At each site the sequence of incoming activations is fixed by the lower ranks, before its own bit is used. Its ending bit has the form

```text
bᵢ′ = bᵢ XOR parityᵢ(initial lower ranks, initial pending, launches).
```

The lowest differing rank therefore still differs at the end. This proves injectivity even if we only compare a subset of legal starts. The [formal version](../research/ca_routing/Persistence.lean#L193-L301) permits OR at an occupied input, extending the update to all starts. Restricting it to the simulator's legal domain preserves injectivity.

**Identical frames with the same pending field at every boundary.** Two iterations restore rank zero. If `K` iterations restore all lower ranks, the next `K` iterations repeat the same toggles at the new rank, restoring that rank too. In a `w×h` rectangle the period divides `2^(w+h−1)`. The [rectangle theorem](../research/ca_routing/Persistence.lean#L391-L411) iterates the switch map with the specified pending field at each start. Full drain is sufficient. On any legal repeated run satisfying that condition, every starting field recurs. Even a many-to-one decoder of the entire switch field cannot converge permanently to a value different from the initial reading. This closes the [earlier hand argument](../reports/Computing%20with%20cellular%20routing.md#why-no-fixed-input-can-reset-two-unknown-fields).

**Continuous traffic.** The initial state need not recur. Inject only at site 0 every tick on a blank `2×2` rectangle. The pairs `(switch word, pending word)` evolve as

```text
(0,0) → (1,4) → (4,2) → (7,12) → (10,10) → (1,4) → …
```

The decoder “at least one switch set” goes from false to true forever. Every switch still changes. The [weaker continuous theorem](../research/ca_routing/Persistence.lean#L303-L389) covers arbitrary initial pending traffic: if the drive has period `L>0` and there are `D=w+h−1` ranks, the whole state at time `t≥D` repeats at `t+L·2ᴰ`. Once activations are periodic, a switch either repeats or complements over a period, so it repeats after two. Each subsequent rank costs one tick for incoming traffic and at most another doubling of the period. This proof allows transients. The path bound in §1 needs neither periodicity nor drain.

## 3. Specify what should deserve a revision

The machine sees `E=A AND B`. Its forecast `P` is issued before the current observation. Choose the following contract on binary histories, initialized by the first reading `q`:

1. Hold when the current reading agrees with the forecast.
2. If the previous reading agreed with the current forecast, tolerate one contrary reading.
3. After two equal readings, forecast that value.

Let `R` be the previous reading. If `E=R`, condition 3 determines the next forecast. If they differ, one of those two binary readings agrees with `P`, so condition 1 or 2 forces a hold. Thus **every deterministic history-dependent rule meeting the contract has the same forecast**. Even unlimited additional memory cannot change the answer. [Lean: `Policy`, `meets`, `unique`](../research/ca_routing/Reconsider.lean#L207-L270)

Store `W=P XOR R` instead of `R`. The update uses just two bits:

```text
D = P XOR E          disagreement
C = W AND D          revise
P′ = P XOR C
W′ = (NOT W) AND D
```

After every check `P′ XOR W′ = E`. Two equal readings yield `(E,0)` from every state. Starting correct with a clear warning, no revision occurs on any sequence of isolated errors against a fixed target, including a final unpaired error. [Lean: `twoEqual`, `isolated`, `stable`, `lastTwo`](../research/ca_routing/Reconsider.lean#L174-L218)

**Memory cost.** Starting from either enrollment, `P,P` reaches `(P,0)` and appending `!P` reaches `(P,1)`. Different values of `P` issue different forecasts immediately. Equal `P` with unequal `W` give different next forecasts after `!P`. Hence four distinguishable states are necessary and sufficient for this forecast interface. This counts logical states. It gives no minimal number of physical switches or clocked connections. [Lean: `reachable`, `distinguish`](../research/ca_routing/Reconsider.lean#L280-L294)

**Information cost.** A lasting change and a burst of `k` errors can have exactly the same first `k` readings. Any causal forecaster sees the same prefix and must act identically then. Rejecting all bursts of length at most `k` forces a delay through the first `k` readings of a clean change. Rejecting every finite burst prevents ever accepting a permanent change. This applies to any deterministic predictor with access to the observations alone. For one isolated error the earliest guaranteed response is the second reading, and this circuit attains it. [Lean: `earliest`, `ambiguity`, `delay`, `noPerfectFilter`](../research/ca_routing/Reconsider.lean#L271-L326)

## 4. Where the comparison and decision occur

The [previous lock](ca_frozen_synth.md) takes an explicit external grant and stays locked under any contradiction without it. That API is unchanged. The [new circuit](../research/ca_routing/reconsider.py) implements a separate automatic policy. The stored result lives in the original twelve-site `6×2` field `M`, with enrollment `q`, two-bit counter `m` and issued forecast `q XOR low(m)`. Three two-site rectangles hold a sensor `S`, working prediction `H` and warning `W`. Each uses the original rule. The second switch of each pair has no in-board successor. Its occupancy can be sampled regardless of its orientation.

**Extra resource.** A link samples one site's occupancy at a fixed tick and copies that bit to a specified boundary input on a later tick. All links have fixed timing, including when the copied bit is zero. The host implements these copies, their delays, fan-out, the frame clock, input encoding and open edges. The simulator computes no predicate, mismatch, permission or repair choice in the link code. Its data-dependent launches come from the sampled bits. Sampling only selected ticks breaks the hypothesis that an ordinary edge always delivers every departure in its direction. In particular, a continually active warning circuit can send zero to all eleven core launches indefinitely.

**Boot.** Run the [original setup, enrollment and prediction](ca_prior_reflect.md#schedule-and-signal-path) on `M` from blank. Copy occupancy at `M₁₁@87` to `H₀@88`. At tick 96 the machine is drained with `m=0`, `P=q`, `W=0`. During each following 35-tick check, drive `S₀` at `2, 3 if A else 6, 4 if B else 8, 9`; drive `H₀` at `0,1,7` and `W₀` at `9,10`. Nothing else is launched independently.

These are all [22 check connections](../research/ca_routing/reconsider.py#L29-L44). `site@tick` denotes occupancy before departure. Multiple targets mean separate copies.

| Source | Destination(s) | Purpose |
|---|---|---|
| `S₁@5,7,9` | `H₀@6,8,10`, respectively | The one early or late data event |
| `H₁@8` | `W₀@11,12` | Two copies of `D` |
| `W₁@10` | `W₀@13` | Clear the previous warning |
| `W₁@13` | `W₀@14` | Set the new warning |
| `W₁@12` | `H₀@13,14` | Read the working forecast on a revision |
| `H₁@14` | `H₀@15` | Clear that working copy |
| `W₁@12` | `M₄@13,14; M₅@16; M₀@20; M₂@21; M₀@22; M₁@24; M₄@24; M₆@25; M₃@28; M₅@32` | Eleven launches of the fixed decrement and forecast sequence |
| `M₁₁@26` | `H₀@27` | Load the newly issued forecast |

**Evidence and comparison.** `H₁@1` gives the old forecast before the first sensor launch. The first and third visits to `S₀` go north. The third is the later data time, arriving at `S₁` on tick 5 exactly for `11`, otherwise at 7 or 9. Only the early event toggles `H₀` before its fixed tick-7 launch. Its east departure therefore yields `P XOR E` at `H₁@8`. Exactly one data event and three fixed launches restore `H₀` by tick 11. Nothing feeds the sensor.

**Decision.** Two fixed visits read and restore the old warning. When `D=1`, two further visits split between the exits of `W₀`. The first goes east if the old warning was set, giving `C` at `W₁@12`. Otherwise the second goes east, giving the new warning at tick 13. Copying the old warning and then the new one back into `W₀` clears it and sets the correct next value.

**Revision.** With `C=0` no input reaches the protected field at any tick. With `C=1` the same bit starts the decrement, issues a fresh forecast, and schedules the two visits that read and restore `H₀`. The copied old bit clears `H₀`; the returned bit from `M` refills it. Decrementing `m` modulo four flips parity, so the returned forecast equals the disputed reading. The next check starts drained, with the warning cleared. Each revision touches every protected switch. The stored enrollment value is restored at the frame boundary.

The [packed Lean circuit](../research/ca_routing/Reconsider.lean#L9-L170) and [four-board Python implementation](../research/ca_routing/reconsider.py#L47-L124) specify the same experiment separately. The formal proof concerns the Lean circuit. It checks each prepared transition, accumulates all visits by OR, and composes those transitions for arbitrary finite streams. The [test record](ca_proofs_turbo.md) covers Python, independent board replays and the CPU arithmetic model. There is no proof that a physical AIE implements the feedback connections.
