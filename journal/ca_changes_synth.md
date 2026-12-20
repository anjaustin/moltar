# What does one site actually do?

**A site remembers which of two neighbors to affect next. Each time it acts, it affects that neighbor and reverses its choice.** When two neighbors activate it in the same tick it acts once. When they activate it in separate ticks it acts twice.

At the boundary, specify **where and when** to act. Inside, there is a fixed pattern of connections, a delay of one tick per connection, and one persistent choice per site. Each site responds to the presence of activity. The signal carries no sender identity, operand or operation name.

| Local change | Effect one tick later | Choice left for the next activation |
|---|---|---|
| No change | None | Same |
| `0 → 1` | Activate the site above | Right |
| `1 → 0` | Activate the site to the right | Up |

The original detector asks whether a site is occupied this tick. Equivalently, it asks **did this bit change?** The sign of that same change determines the destination. Its endpoint persists. [Proof](ca_changes_reflect.md) · [Lean](../research/ca_routing/Changes.lean)

## One tick of difference

Use two rows of three sites. In the diagram each arrow shows the initial choice. Watch the upper right site.

```text
   left →       middle →      watched ↑
   unused ↑     bottom ↑      unused ↑
```

From blank, activate the upper left site three times, draining between activations. This prepares the picture. Now give the left and bottom sites one activation each. They both direct activity at the middle. Change just the timing of the bottom activation.

| | Together | One tick apart |
|---|---|---|
| External activations | Left and bottom at 0 | Left at 0, bottom at 1 |
| Middle | Falls at 1 | Falls at 1, rises at 2 |
| Watched site through tick 2 | Changes at 2 | Changes at 2 |
| After all traffic stops | Middle points up | Middle points right |

Every other switch agrees. Now activate the left site at ticks 3 and 4 in both cases. The first goes out of the grid; the second reaches the middle at tick 5. In one run the middle sends activity up and out. In the other it sends activity right. **The watched site changes at tick 6 only in the second run.** The earlier timing difference has become a difference in where the next event goes. [Exact replay](../research/ca_routing/test_changes.py#L152-L163)

## What the whole arrangement computes

It transforms a pattern of arrivals into **a pattern of departures and a changed readiness to respond**. An observer can select part of that activity as an answer. A connected neighbor experiences the change directly.

* **Coincidence:** combine simultaneous internal causes into one local event.
* **Alternation:** distribute successive distinct events between two exits. The earlier and later of two events separate automatically.
* **Retention:** an odd number of events reverses the next choice. An even number restores it. This can happen within a single computation or persist until a later one.

Two consecutive switch pictures suffice to reproduce every step from rest, including activity still moving between sites. One picture suffices after drain. In the rectangle, even the spacing between events can be removed if their order and ties after accounting for distance are preserved, and the detector moves with them. In 6,144 retimed CPU cases every such reading agreed. Leaving the detector at its old tick changed 2,704 readings without changing a single final field.

[Measurements and replay](ca_changes_turbo.md) · [Derivation](ca_changes_reflect.md) · [Dependencies](ca_changes_nodes.md) · [Experimental brief](ca_changes_raw.md) · [Larger constructions](../reports/Computing%20with%20cellular%20routing.md)
