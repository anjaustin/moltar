# What a row of switches computes

Each cell holds a pulse bit `p` and a switch bit `b`. At each synchronous tick, the old switch position determines whether a pulse travels east or north. A pulse flips the switch on departure. A cell without a pulse retains its switch position. Simultaneous arrivals merge by OR.

Use the [measured quantizer](../research/aie_file_input/devonn.md#two-programmable-stages), `Q(s) = clamp(floor((s+8)/16), 0, 127)`. Three pointwise mixtures suffice for binary inputs:

| Hidden value | Formula | Meaning |
|---|---|---|
| `E` | `Q(6p + 6b)` | Pulse at a 1: leave east |
| `N` | `Q(16p − 16b)` | Pulse at a 0: leave north |
| `H` | `Q(16b − 16p)` | A 1 with no pulse |

The second stage computes `p′ = Q(8E_west + 8N_south)` and `b′ = Q(16N + 16H)`. The first is an OR; the second is XOR of the original two bits since `N` and `H` are mutually exclusive. Both filters satisfy the measured coefficient limits.

## Why addition follows from the path

At each cell, `b + p = b′ + 2E`. In an isolated horizontal row with no arrivals from the south, an eastbound pulse goes to the next higher binary place. Its value there equals the carry's value here. Summing over the row with weights `2^i` preserves the value in stored bits plus pending pulses, accounting for injections and overflow. A pulse at the west end adds one. A northbound departure marks the first zero encountered. This holds for any row length with these boundary conditions.

## What “state” has to include

Two rows can have identical switch patterns and different pending pulses. Their futures will differ. A useful visible shape must include the moving signals or specify a time when the row has settled. For a proposed module, compare what every permitted next input can observe at its ports. Distinct internal patterns may implement the same behavior.

The exit selects one of a row's ports. It does not uniquely name the initial word: every even word selects port zero. A larger fabric must define which distinctions each operation needs to preserve. In the current rule simultaneous arrivals at one site become one pulse, and signals travel only north and east. That limits both information preservation and feedback.
