# What is the smallest useful intermediate result?

There is no implementation-independent count of operations here. A lookup table could store one answer per prompt. An implementation could also parse the two documents, compare the times and then consult the routes. The programs could give identical answers on every prompt. The number of operations depends on what we allow as one operation.

We can give an exact minimum for a specific division of work, and test what happens inside the frozen model separately.

## Specify the information boundary

Assume two known buses, distinct same-day departures, and one distinct destination per bus. One component sees the schedule and the question. Another sees the routes. Only one message passes from the first component to the second. The second must give the requested destination. Neither gets the answer key. In this section we require a destination alone, with no explanation.

| Earlier departure | Request | Bus to look up | If K goes to Knoll and M to Moss | If K goes to Moss and M to Knoll |
|---|---|---|---|---|
| K | First | K | Knoll | Moss |
| K | Last | M | Moss | Knoll |
| M | First | M | Moss | Knoll |
| M | Last | K | Knoll | Moss |

**Necessity.** Hold the routes fixed and consider the first and third rows. A receiver with no message sees identical inputs and would have to produce different answers. It needs at least two distinguishable messages. The first and second rows also show that the question matters. Looking across either row shows that the assignment matters.

**Sufficiency.** Send K or M. The receiver looks up that bus. This uses exactly one bit. The sender must distinguish which time is earlier and which relation is requested. It can combine the two decisions into a single selection. A direct circuit can fuse them. Neither needs to write out the times or an explanation.

**Why vary both times?** Given 09:08, 09:24 and 09:47, hold K at 09:24. Changing M from 09:08 to 09:47 reverses the answer. Hold M at 09:24 instead. Changing K between the extremes also reverses the answer. Any solution that ignores either time must fail somewhere. Shuffling the order of mentions preserves the required answer. These are different tests.

**Why vary both assignments?** An intermediate choice that only ever leads to Moss could be a preference for a destination. Both assignments force the same earlier bus to lead to different answers. Requiring the complete table tests this dependency. It does not prove the sequence of operations in the network.

## When one bit ceases to suffice

For the same routes, a tie, a missing time and conflicting sources can all preclude a unique choice. An interface that must also say *why* needs five distinguishable messages: K, M, tie, missing and conflict. The same fixed-route argument requires at least five states, or three bits for a fixed-length binary message. Sending the state is sufficient under these assumptions. An explicit correction changes which premise is current; when it resolves the issue it needs no extra state. If the receiver must quote the times or cite the sources, this proof no longer bounds what it needs to receive from above.

The [tests](test_relations.py) check the eight decisions against an independent reading of every ordinary schedule. The [protocol](PROTOCOL.md) varies the inputs, the [score experiment](SCORES.md) tests selective changes of preference, and the [activation intervention](CAUSAL.md) tests which positions can transfer an observed reply. A bit in this interface, a response token, and a 1,024-coordinate vector in the network are distinct objects.
