# When can a frozen answer change?

**A first contradiction can change how the machine treats the next observation while the stored answer stays completely still.** We built a circuit in which a second consecutive contradiction changes the answer. Agreement cancels the warning. The next check starts with the answer protected again.

That distinction needs a particular kind of connection. In the original grid every two visits to a switch use both exits. On any path of length `d`, `2ᵈ` source visits force at least one visit at the far end, even through collisions. So a continuously driven circuit cannot keep a reachable switch permanently quiet. More strongly, **if a switch eventually stays quiet, no machine starting at rest on the same wiring can ever reach it using only those recurring input sites**. Changing initial switch settings or timing cannot help. [Lean proof](../research/ca_routing/Persistence.lean#L79-L180)

## A second bit gives the first contradiction somewhere to go

The original [manual lock](ca_frozen_synth.md) still requires explicit authorization. This separate design adds a sensor, a working copy of the forecast and a warning, each built from two switches. The twelve original switches hold the protected record. The host implements **22 fixed, timed copies** of occupancy bits per check, including delays, fan-out and return paths. These connections are an extension to the open grid. The switches compute the comparison and the decision to revise. The host supplies the clock and input timing; it supplies no per-check permission or prediction.

Start by enrolling zero. Each observation is `A AND B`, measured independently of the record. Here are seven checks on the same machine:

| Observation | Forecast before | Warning after | Core changes | Forecast after |
|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 0 | 0 |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 1 | 0 | 0 |
| 1 | 0 | 0 | 30 | 1 |
| 1 | 1 | 0 | 0 | 1 |
| 0 | 1 | 1 | 0 | 1 |
| 0 | 1 | 0 | 31 | 0 |

Try it in `research/ca_routing`:

```python
from reconsider import H, M, W, boot, observe, run

state = run(boot(0, 0)).final
for e in (1, 0, 1, 1, 1, 0, 0):
    r = run(observe(e, e), state)
    state = r.final
    changes = sum(bin(row[M]).count("1") for row in r.activity)
    print(e, r.samples()[0], state[W] & 1, changes, state[H] & 1)
```

[Lean checks every finite stream from blank](../research/ca_routing/Reconsider.lean#L100-L170), including the protected visit mask across every tick and complete drain. In the CPU replay of 256 histories there were 702 holds and 66 revisions. All **25,428 protected rectangle-ticks** had zero changes in the core. The six other switches changed **13,155** times during the checks. All **208,396,800** bytes from the offline AIE arithmetic model matched the independent binary calculation. There was no handset run or energy measurement.

## What the rule can know

I chose three requirements: hold on agreement, tolerate one exception following agreement, and accept two equal readings. They [force a unique binary forecasting rule](../research/ca_routing/Reconsider.lean#L207-L294), even if the predictor can remember the entire history. Exactly four distinguishable states suffice and are necessary: two forecasts, each with or without a pending warning.

**The limit comes from the evidence.** At the moment the machine has seen `11`, the histories `1100` and `1111` are indistinguishable. The same revision will be a mistake in one and useful in the other if the first two readings are noise in the first history. More generally, [any causal predictor](../research/ca_routing/Reconsider.lean#L296-L323) that rejects every burst of up to `k` bad readings has to wait through the first `k` readings of a genuine change. Reject every finite burst and it can never accept a lasting change. The circuit attains the earliest possible response for `k=1`.

The forecast policy was designed. It finished correct on all 110 tested histories with two clean readings of a changed target followed by only isolated errors. Across all 2,048 unrestricted ten-reading histories it tied both holding the initial value and copying the latest reading. The proof supplies a guarantee under explicit assumptions. It leaves open how to select those assumptions from evidence.

[Measurements and reproduction](ca_proofs_turbo.md) · [Proofs, counterexample and wiring](ca_proofs_reflect.md) · [Dependencies](ca_proofs_nodes.md) · [Experimental brief](ca_proofs_raw.md) · [Research report](../reports/Computing%20with%20cellular%20routing.md)
