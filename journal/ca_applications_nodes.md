# Applications: interfaces and dependencies

**20 December 2026 · [Brief](ca_applications_raw.md)**

## Observations

1. **One-bit traffic.** A visit selects an exit and toggles a switch. The payload has no address. A detector can observe location, clock, or both. [Rule](../research/ca_routing/README.md#the-nine-cell-experiment)
2. **Time carries information.** `λ = tick − x − y` stays constant along a path. Equality allows coalescence. A second visit at a later tick takes the other exit. [Phase argument](ca_program_reflect.md#3-how-six-pulses-restore-an-entire-program)
3. **The clock stops mattering after drain.** A finite open field empties. Its switch pattern persists. Draining traffic and restoring the pattern are separate requirements. [Memory](ca_changes_synth.md)
4. **Useful silence has a cost.** A record can affect the future on its write. If it must then stay frozen, any later effect has to survive elsewhere. [Records and working copies](ca_physical_synth.md#what-frozen-means-here)
5. **Physical boundary.** The tested MediaTek AIE exposes intermediate state, both departures and a stored sum for two ticks. Longer chains use the host. The PowerVR experiment supplies extra wiring within a bounded dispatch. [Hardware ledger](ca_physical_turbo.md)
6. **Conventional competitors.** A priority encoder, a bit scan, a median, XOR between rows, a small decoder and a step sequencer all have simple implementations. A cellular implementation alone gives no performance comparison.

## Candidate applications and tensions

7. **Sparse event readout and rank filters** (1–3). Can a line of switches select the earliest pulse and send the rest to the next line? A duplicate timestamp may mean one shared event or two independent observations. Choosing the wrong interpretation changes the answer.
8. **Voting and instrument calibration** (2, 4, 7). A vote can screen evidence before eliminating an explanation. A wrong majority can lock in a bad calibration. A monitor should distinguish insufficient information from inconsistent information.
9. **Binary image processing** (1, 5, 6). Can the existing two-tick return mark both boundaries of an ink run? A sparser result may still cost more bits than a bitmap after addresses and framing.
10. **Performance and rhythm** (1–3). A steady clock feeding a routing field could drive different voices. Does a small change to timing have an audible consequence after both inputs have stopped? The lack of a reset may be desirable here.
11. **Test and qualification** (3–6). A controller can reject transient changes. A synthetic workload can reveal wrong timing, bad bit transport or a hidden transition. These address different risks from sensor accuracy and hardware reliability.

**Scope decision.** Test the distinction between equal events and equal votes, the cost of reuse, a bad lesson, a real image collection and a timing intervention. Keep the original proofs, captures, predictions and launchers unchanged. Use explicit ordinary baselines. A deployment or scientific priority claim would require a separate investigation.
