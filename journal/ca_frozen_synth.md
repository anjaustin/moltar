# A corrected result stays frozen

**A locked check changes none of the twelve original switches, even temporarily.** Two new sites read fresh evidence. Disagreement alone leaves the lock in place. A repair requires explicit permission for that check, and only runs on a mismatch. The corrected result locks immediately.

The [previous comparison](ca_prior_synth.md) ended with the right field but still flipped switches 118 or 120 times on a correct forecast. The new reader made **zero changes to the protected sites in 32,768 checks**. [Lean proves the lock for every finite sequence](../research/ca_routing/Frozen.lean#L108-L123), including repeated contradictions.

```python
# From research/ca_routing/
from frozen import Frozen

s = Frozen.start(1, 1)                       # forecast 1
e, s = s.check(0, 0, repair=True)            # one authorized correction to 0
e, s = s.check(1, 0)                         # agrees; protected sites idle
e, s = s.check(1, 1)                         # disagrees; still locked
assert (e, s.forecast) == (1, 0)
```

A silent switch cannot send a signal. The host therefore retains the last issued forecast bit and compares it with the new reading. A corrupted copy can hide a mismatch. The lock protects a result even if it becomes stale. The model establishes switch inactivity; hardware power savings remain unmeasured.

[Measurements and controls](ca_frozen_turbo.md) · [Construction and proof](ca_frozen_reflect.md) · [Dependencies](ca_frozen_nodes.md) · [Experiment brief](ca_frozen_raw.md) · [Implementation](../research/ca_routing/frozen.py)
