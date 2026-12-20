# An idle region cannot supply a fresh answer

For activation `a`, the local rule gives `b′ = b XOR a`. Hence `b′=b` implies `a=0`. Both outgoing signals `a AND b` and `a AND NOT b` vanish. If a region never changes, two values stored there cannot be distinguished through its outgoing traffic under that condition. [Lean: `silent`](../research/ca_routing/Frozen.lean#L45-L48)

For a binary forecast, two frozen records can issue different forecasts before locking. A controller that must distinguish them later needs at least two distinguishable states elsewhere, assuming no direct switch readout or access to the earlier inputs. One bit suffices. The [host](../research/ca_routing/frozen.py#L42-L68) saves the actual forecast tap. The host also compares this bit with the new observation and checks the one-use repair permission. This moves the comparison outside the protected circuit.

## One rectangle, two roles

```text
         protected sites       reader
       7  8  9  10  11  12       13       ← sample at tick 3
       0  1  2   3   4   5        6       ← four launches
```

Extend the original grid by one column on the right. Every site still uses the same rule. The upper row's site numbers increase by one. Original east exits now enter the reader. [Geometry](../research/ca_routing/frozen.py#L10-L25)

**Initialize.** From blank, run the [old setup, enrollment and forecast](ca_prior_reflect.md#schedule-and-signal-path) in the extended grid. At tick 87 sample site 12. After 96 ticks the protected field holds `q=A AND B, M=0`, site 6 is zero, site 13 is one and the rectangle has drained. [Startup proof](../research/ca_routing/Frozen.lean#L50-L54)

**Check.** Launch at site 6 at ticks `0`, `1 if A else 4`, `2 if B else 6`, and `7`. Site 6 sends the first and third activations up. The third is the later of the two data launches. It reaches site 13 on tick 3 exactly when both bits are one. The other two activations exit to the right. Four visits at 6 and two at 13 restore both. The initial switch at 13 is irrelevant because both its exits leave the rectangle. Nothing travels left. This proves inactivity for arbitrary protected bits from rest; the [Lean check](../research/ca_routing/Frozen.lean#L56-L63) covers the prepared fields.

**Repair.** The only enable condition is `grant AND (cached forecast XOR reading)`. After the eight check ticks, a true enable sends the same 22-tick sequence every time: one decrement followed by the old forecast query. The counter becomes `M−1 mod 4`, so its parity flips. The new tap at site 12, tick 13 of the repair, must equal the reading. It replaces the cached bit. The extra column absorbs the east exits; site 6 is clear again. The next check defaults to locked. [Permission and invariant](../research/ca_routing/Frozen.lean#L65-L106)

The [formal visit mask](../research/ca_routing/Frozen.lean#L8-L19) accumulates the union of all occupied sites. A second visit cannot cancel a first one in this mask. Every check without a repair has mask `8256 = 2⁶ + 2¹³`. [Induction for arbitrary locked streams](../research/ca_routing/Frozen.lean#L108-L123)
