# Verification: forced visits, recurrence and conditional revision

19 December 2026 · Python 3.9.6 · Lean 4.23.0 · CPU only. [Findings](ca_proofs_synth.md) · [Proofs and wiring](ca_proofs_reflect.md)

## Reproduction

Run from the repository root, with Lean 4.23.0 on `PATH`:

```sh
python3 -B -S research/ca_routing/test_persistence.py -v
python3 -B -S research/ca_routing/test_reconsider.py -v
python3 -B -S -m unittest discover -s research/ca_routing -v
lean research/ca_routing/Persistence.lean
lean research/ca_routing/Reconsider.lean
python3 -B -S research/ca_routing/reconsider_replay.py
```

**10/10 new and 41/41 total Python routing tests passed.** Lean accepted [22 open-network results](../research/ca_routing/Persistence.lean#L413-L434) and [19 circuit and prediction results](../research/ca_routing/Reconsider.lean#L325-L343), bringing the total to **95** across six files. The files print the axioms of the named results. Only standard Lean axioms occur (`propext`, `Quot.sound`, `Classical.choice`); no proof placeholders or native decision shortcuts were used. Ruff passed over `research/ca_routing`. All [28 archived file digests](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L225-L258) matched.

## Attack 1: can timing or a collision suppress activity forever?

The [path test](../research/ca_routing/test_persistence.py#L35-L89) drove a row of zeros from its left edge. At all distances `0…12` the first activation was at tick `2ᵈ+d−1`. The upper endpoint was tick 4,107, with all 4,095 earlier source visits insufficient.

For `2×2`, each of three ticks could drive any subset of the three boundary sites. Two more ticks drained the board. Of `512 × 16` schedule/start pairs, **4,608** had legal injections, **1,024** of these with an internal merger. We checked all five distinct ordered reachable endpoint pairs and all nonempty time windows with room for the delayed endpoint. **211,968** comparisons passed, including **32,960** with a positive lower bound and **47,104** in histories containing mergers. The two distance-two paths share endpoints and give one inequality.

All 176 nonempty partial maps were injective. The 200 total schedules gave the following orders on the 16 physical states:

| Order | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| Schedules | 5 | 40 | 134 | 21 |

The other 136 schedules had no legal start. The maximum attained `2^(2+2−1)`. The [formal argument](../research/ca_routing/Persistence.lean#L193-L301) does not rely on these small examples.

**Counterexample to dropping drain.** Continuous launches at site zero from blank on `2×2` give switch words `0 → 1 → 4 → 7 → 10 → 1 → …`. No launch overlaps a pending arrival. Every switch moves while the decoder `word != 0` stays true after its first change. This refutes immediate recurrence in general. [Continuous tests](../research/ca_routing/test_persistence.py#L91-L113)

With a two-tick periodic drive we tested all 64 launch patterns, all 16 starting words and all 16 pending words. This test uses the broader mathematical OR rule, including overlaps at an input. In all **16,384** histories the state at tick 3 equaled the state at tick 19. In **768**, ticks 2 and 18 differed; in **2,560**, ticks 3 and 11 differed. Neither shortening the initial allowance by one tick nor halving the period bound works in general.

## Attack 2: does the external controller still decide?

The circuit receives two raw bits at independently chosen times. A check has nine base launches and 22 fixed opportunities to copy an earlier occupancy bit. Only the sensor receives data-dependent base launches. Every launch into the protected machine copies exactly the same site at tick 12. Its value comes from the warning switch's first departure in response to two copies of the disagreement. The [fixed wiring test](../research/ca_routing/test_reconsider.py#L54-L73) checks the ports, times and raw input dependence. [Full timing table](ca_proofs_reflect.md#4-where-the-comparison-and-decision-occur)

**Every valid transition.** We varied eight protected codes, the warning, four input pairs, and all eight settings of the three terminal switches. Each of **512** checks took 35 ticks. The forecast, evidence, discrepancy, old warning, revision and new warning matched a specification using the last two readings. The initial 13 ticks never touched the protected field. A hold left all twelve core switches unchanged on all 35 ticks. A revision touched all twelve, restored the enrollment and decremented the counter once.

| Check | Cases | Extra launches from links | Changes outside core | Core changes |
|---|---:|---:|---:|---:|
| Agreement, clear warning | 128 | 1 | 15 | 0 |
| Agreement cancels warning | 128 | 2 | 17 | 0 |
| First disagreement | 128 | 4 | 19 | 0 |
| Second disagreement | 128 | 18 | 24 or 25 | 30 or 31 |

On a revision, the extra outside change occurs when the old forecast was one. The protected field changes 30 times for an even initial counter and 31 for an odd one. The 512 transitions cover the invariant code, including terminal configurations that enrollment may never reach. They do not cover arbitrary corrupt initial configurations. [Transition checks](../research/ca_routing/test_reconsider.py#L74-L97)

**Independent execution.** The primary Python implementation steps packed boards and pulls earlier samples when each link comes due. The tests reconstruct the resulting inputs and replay each board using the original pulse engine, consecutive switch snapshots and ordered arrival sets. They check every site's activity, final bits, drain and mergers. For all 256 four-pair histories they also concatenate the inputs from blank through all three checks without resetting between them. The independent board replays share the recorded inputs; the separate Lean circuit writes out the clock and links directly. [Trace comparison](../research/ca_routing/test_reconsider.py#L37-L52) · [Continuous test](../research/ca_routing/test_reconsider.py#L98-L120)

**Reachability.** Beginning with both enrollment outcomes, the cumulative counts of switch fields at depths zero through eight were `2, 6, 10, 14, 18, 22, 26, 30, 32`. One further expansion added none. With the issued forecast as the only observation, successive refinements produced `2, 4, 4` classes, eight fields each. Every class corresponds to one `(P,W)`. [Computation](../research/ca_routing/test_reconsider.py#L122-L150) · [Proof of reachability and separation](../research/ca_routing/Reconsider.lean#L280-L294)

## Attack 3: remove the information paths

Use all 64 combinations of protected code, warning and input with the three terminal bits initially zero. [Interventions](../research/ca_routing/test_reconsider.py#L152-L182)

| Intervention | Result |
|---|---|
| Delete each of the 22 links separately | Every deletion broke at least one case. **376/1,408** cases failed the joint check of the six signals and logical endpoint. |
| Disconnect all eleven launches into the core | Every diagnostic signal remained right. All **16** required revisions were missed. |
| Disconnect the newly issued forecast from the working switch | All protected updates were correct, but **4** working forecasts were stale. |
| Invert the initial working bit alone | All 64 readings remained correct, all 64 discrepancy signals reversed, **16** extra revisions and **16** missed revisions. |

Single-deletion failures, in [link order](../research/ca_routing/reconsider.py#L29-L44): `16,12,24,32,32,32,16,4,16,12,16,16,16,16,16,16,16,16,16,16,16,4`. This tests dependence on a specific implementation. It gives no lower bound of 22 links for other designs.

In separate in-memory Lean tests, specialize the transition statement to `q=0, m=0, A=B=1`, all terminal bits zero. Both controls passed: `W=0` holds, `W=1` revises. For the hold, forcing `c=true` or adding a core launch on tick 0 made `decide +kernel` reject the proposition. For the revision, it also rejected forcing `c=false`, sampling the discrepancy one tick late, suppressing the return at tick 27, and disabling toggles.

## Attack 4: compare against simpler predictions

Score the forecast **before** each new reading. All 256 raw four-pair histories give 768 forecasts. The two-reading policy was wrong **276** times; predicting the last reading or holding enrollment was wrong **288** times each. Constant zero was wrong **192** times because only `11` gives a positive reading.

To remove the imbalance, test every ten-bit observation sequence from each of the two starting predictions. Use `00` and `11` for readings zero and one. Across all 2,048 histories each of the two-reading policy, latest reading and holding enrollment made **10,240/20,480** errors. For each prefix the two possible next readings occur equally often, so every deterministic causal predictor must tie on this set.

**Restricted source.** Give the evaluator a fixed target opposite the enrollment. Require the first two readings to equal that new target and forbid adjacent erroneous readings thereafter. This leaves exactly 110 histories from the preceding enumeration. The machine sees the same inputs and receives no labels. [Source test and counterexamples](../research/ca_routing/test_reconsider.py#L184-L225)

| Predictor | Errors against observations / 1,100 | Errors against target / 1,100 | Wrong endpoint / 110 |
|---|---:|---:|---:|
| Two-reading rule | 480 | 220 | 0 |
| Latest reading | 588 | 328 | 42 |
| Enrollment | 840 | 1,100 | 110 |

The circuit revised exactly once per restricted history. Its two initial wrong forecasts are the cost of waiting. The assumption matters: enrolled on zero, `1100` makes the circuit adopt one and then reverse. The same first two observations in `1111` lead to the same first revision. The procedure can also lose on clean changes: the latest-reading baseline gets the second forecast right when the new value persists.

## Live CPU arithmetic replay

The [replay](../research/ca_routing/reconsider_replay.py) packs 256 machines in one pair of `120×90` planes with gaps at open edges. It starts blank and runs 96 boot ticks plus three 35-tick checks. It **pushes actual model samples** to their future input slots as they are observed. No recorded decisions or simulator outputs supply any inputs. Only after the entire run does it score the forecasts and revisions using a separate previous-reading reference. The three full maps from the [unchanged scalar reference](../research/aie_file_input/network_test.py#L105-L140) are compared with the [binary scatter](../research/ca_routing/model_replay.py#L18-L38) on every tick.

```text
256 histories; 702 holds; 66 repairs
25428 protected rectangle-ticks, 0 flips; 1980 repair flips
13155 changes outside the core during checks
201 full-plane ticks; 208396800 bytes
SHA-256 75f4f30a7e75109fb347ecfcdfb5814d2c0726af224cad90318a712baf39fe26
```

Two runs agreed. The protected intervals are `702×35 + 66×13`, excluding boot. The check for protected changes uses the XOR of consecutive output switch maps, including the ticks before a revision. The full-plane model still executes over idle regions. No device was contacted; these counts do not measure physical computation time or energy.
