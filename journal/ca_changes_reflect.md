# Describing the machine entirely by changes

**One transition tells us that a site was active, which neighbor it affected, and which neighbor it will affect next time.**

## A local observation

Let `b` be the bit before a tick and `c` the bit after. In the [normal update](../research/ca_routing/fabric.py#L121-L143) the site has occupancy `a` after injection and `c = b XOR a`. Its two outgoing signals are `a AND b` to the right and `a AND NOT b` upward. The complete table is:

| Before | After | Occupied | Right | Up |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 1 | 0 |
| 1 | 1 | 0 | 0 | 0 |

Thus occupancy is `|c−b|`. A fall means a rightward departure; a rise means an upward departure. These are exact identities, including when both incoming signals are present. One arrival and two simultaneous internal arrivals can produce the same transition. Its sign identifies the **destination**; its magnitude cannot identify the source or recover multiplicity.

There are two distinguishable local states when both exits can be observed. One activation separates them: it selects different exits. Two states also suffice: retain just the next exit and exchange the choice after use. A detector that reports only local occupancy cannot see this distinction in that activation. [Lean checks the identities and the symmetry](../research/ca_routing/Changes.lean#L27-L63): exchange the output conventions throughout the wiring and complement every switch, and the same sites receive activity.

The [quantized model](../research/ca_routing/Routing.lean#L10-L19) implements the same decomposition on binary inputs. Its three active pointwise functions flag a fall, a rise, and a high bit that stays high. The spatial stage combines a fall on the left with a rise below by OR, and reconstructs the new bit from a local rise or a sustained high value. This describes the model with the cellular coefficients.

## An evolution rule without separately stored pulses

Write `bᵢ(t)` for switch `i` just before tick `t` and `Δᵢ(t) = bᵢ(t+1) − bᵢ(t)`. Given a settled start, set `b(−1)=b(0)`. Take absent neighbors to have zero change.

```text
active here now = external activation here now
               OR the left neighbor fell last tick
               OR the neighbor below rose last tick

if active:  bᵢ(t+1) = 1 − bᵢ(t)
otherwise:  bᵢ(t+1) = bᵢ(t)
```

It follows that two consecutive switch pictures suffice to continue with any supplied input stream. The first pair gives zero pending arrivals. After each update, the local table recovers exactly the departures needed by the next update. Induction gives equality at every prefix, including prefixes with traffic still moving. [Lean `traces` and `fromRest`](../research/ca_routing/Changes.lean#L65-L95) establish this for arbitrary wiring of the stated form and every finite list of drives. Both formal rules use OR to add a drive. The runner rejects external injection into an occupied site; equality of the pre-injection fields gives identical legality checks.

One switch picture during motion can be ambiguous. In a horizontal two-site row initially `00`, activate the left site twice on consecutive ticks. Its rise exits upward and its fall goes right. Immediately before tick 2 the switches are `00`, exactly as after two idle ticks. Under silence the right site now changes in just one run. At rest a single picture suffices. This is a sufficiency result and a counterexample for this particular representation; it gives no global storage lower bound.

## A description without stepping a clock

For a finite open rectangle, the same dynamics can be evaluated from the input schedule one site at a time. For each activation at `(x,y)` on tick `t`, use the number `k=t−x−y`. It remains the same at the next site because a hop increases both the time and the position sum by one. It is computed from the schedule, and requires no information carried by a signal.

1. At each site take the **set union** of the numbers coming from the left and below. Equal numbers at that site coincide. Add the site's external numbers, first rejecting a conflict with an internal arrival.
2. In increasing order, send entries 1, 3, 5, … along the initially selected exit and entries 2, 4, 6, … along the other. The choice left behind changes exactly when the set size is odd.
3. Pass the two sets to their respective neighbors. A detector at `(x,y,t)` reports whether `t−x−y` belongs to the local set.

In order of increasing `x+y`, all incoming sets are already determined. The local table proves steps 1–2 for each site, so induction gives the entire trace. Any strictly increasing replacement of the numbers, shared by launches and detector, preserves union, order and ties. Use legal new launch times and allow the new frame to drain. The proof depends on the directed geometry and equal hop times. Raw launch order alone ignores distance. A detector held to an absolute tick can see a different answer.

This is a hand proof; [the two Python implementations](../research/ca_routing/test_changes.py#L18-L85) evaluate these descriptions independently. The second needs only the ordering of distinct numbers and their equalities to determine routing. The first works online without the future schedule.
