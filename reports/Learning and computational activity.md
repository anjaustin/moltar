# Can learning reduce the work of using what was learned?

**20 December 2026 · Moltar cellular routing · Protocol recorded before the new trials**

[Results](#results) · [Experimental record](../journal/ca_work_turbo.md) · [Reproduction](../research/ca_work/README.md)

**Finding.** On the Moto CPU, two arrangements of the same simulated cellular circuit learned from identical observations and returned identical answers. During calibration, the arrangement that kept the remaining possibilities together finished first in every paired event-driven comparison. Reversing the lessons reversed the winning arrangement. After identification the layouts needed exactly the same query activity. A conventional byte mask was much faster on this task.

## The research question

Give a machine the same question before and after evidence arrives. Can it reach a correct decision with less internal activity, protect the evidence at every instant, and still correct a bad decision? If two machines give the **same answer to every question at every stage**, can the arrangement of the knowledge alone change the cost?

This study separates four propositions:

1. A lesson can permanently remove internal traffic on later queries.
2. Arranging related candidates together can reduce activity even at identical accuracy, uncertainty and coverage.
3. A physical implementation can exploit that difference in elapsed time or energy.
4. A later correction is possible without touching an already retired bank.

Each proposition needs its own evidence. The intended use is an instrument that has to serve requests during calibration. The candidate class is supplied in advance. Failure to identify the device, an incorrect confident answer and a delayed answer have different consequences.

## Starting evidence

An [eight-pin instrument](../journal/ca_applications_synth.md) learns which input wire an output follows. Each labeled observation rules out every pin that predicts the wrong value. Each pin has a permanent exclusion record and a working switch. At each tick an occupied switch routes north or east according to its previous state, then toggles. Internal simultaneous arrivals merge. Separate rectangles communicate by fixed, delayed copies of occupancy. The clock and the copies are part of the mechanism.

Probe with a byte and its complement. The pair of output bits encodes possible one, possible zero: `10` means yes, `01` no, `11` defer and `00` inconsistent. The last two cases must remain visible. In the [original CPU experiment](../journal/ca_applications_turbo.md#3-does-the-amount-of-work-fall), a complete sweep of 256 pairs took 18,238 switch transitions with eight surviving pins, 8,448 with one and only 6,144 with none. The quietest case had failed. In a separate test, changing the lesson order affected the number of tree visits. That comparison did not hold every intermediate answer fixed.

The [prior hardware experiments](../journal/ca_physical_synth.md) showed that the Moto's MediaTek AIE could evaluate two ticks per frame and its PowerVR GPU could sustain bounded feedback and learn a parity rule. Hardware readback records the logical states. Neither experiment measured the physical energy of an individual query.

## What counts as work

| Measure | Counting rule | What it can establish |
|---|---|---|
| Switch transitions | Count occupancy before each update, cross-check against consecutive state XORs | Logical activity, including apparently restored sites |
| Active footprint | Union of sites visited during the interval | How many switches participate at least once |
| Copies | Report scheduled slots and copies that actually carry a pulse separately | Potential and actual inter-rectangle traffic |
| Latency | Count ticks including drain; time a complete in-memory computation separately | The logical schedule and the execution time on the named processor |
| Useful results | Keep yes, no, defer, reject and confidently wrong distinct | Whether reduced activity preserved the service |
| Protection | After first write forbid **every** later visit to that record. After retirement forbid visits anywhere in the retired bank. | Intermediate immobility, stricter than returning the same final word |
| Energy | Require an attributable, calibrated measurement over the work interval | No energy conclusion from switch counts, timing or a single battery reading |

Charge all working switches, including terminal taps whose state will never be used again. Separate the price of learning from later use. Include control work, input encoding and result collection in a timed session. Exclude only setup outside the declared timing boundary. A bank that eliminates the truth has failed regardless of its activity.

## Competing explanations

* **Question mix.** Fewer live pins can change which queries defer. Test a wire permutation that keeps every logical answer identical. Also hold back all requests until calibration is complete.
* **Excess machinery.** A byte mask can solve this task using ordinary word operations. Include it as a conventional baseline. A sparsely active circuit may still lose to it in every condition.
* **A fixed execution engine.** Scanning a fixed set of wires can consume nearly the same resources with or without pulses. Compare the same circuit under a fixed scan and event processing. Han, Mao and Dally's [Deep Compression, Appendix A, Table 8](https://arxiv.org/html/1510.00149v5) provides a useful warning: for AlexNet FC6 on Titan X their sparse operation beat dense at batch one and lost at batch 64. The figures concern a different task and processor.
* **Cost displaced into the driver.** Counting only downstream branches omits work that every input still causes. Include complete teaching sessions and explicit finite scaling checks.
* **Silence caused by a fault.** Compare a disabled write path, contradictory histories and two consistent wrong witnesses. Preserve the strongest counterexample to each claim.

## Experiments and rejection criteria

The [model and predictions](../journal/ca_work_reflect.md) specify the counts and the recovery rule. These are the tests to be run, in order of evidence type. Keep the old source, prediction files and captures byte-for-byte unchanged.

1. **Retrospective hardware test.** Recheck both capture manifests. Compare every intact PowerVR parity lane to its interrupted-write counterpart for the same two examples and the same 16 questions. Count the complete query interval; check for spillover at the teaching boundary. Score correctly answered unseen questions separately. Check the AIE's traffic and fixed payload cost using returned intermediate states. A single increase refutes per-question monotonicity for the interval in question. No causal power measurement is available in these captures.
2. **Cost and scaling.** Test the formula against tick simulation, including empty, singleton and conflicting sets, all eight-bit words and all eight-pin subsets. Remove a pin, omit the complementary query, and search for a violation of strict savings. Try sizes from two to at least 128 pins with named inputs. Reject a formula on the first count discrepancy. Expose any irreducible work at the leaves.
3. **Identical service.** Compare straight and reversed physical pin numbering on all eight targets with the same four logical lessons. In each session run four sweeps, either one after each lesson or all four at the end. Include the two three-input voters. Count the entire session and split training from inference. Require identical response streams and zero wrong definite answers. A query saving after full identification would contradict the tree model. A total-session saving is a separate question.
4. **Correction.** Use three independent banks and a fresh working bank. Check every triple of four-bit majority transcripts, including impossible devices. Every clean or singly faulty case must recover the true pin; disagreement must withhold early authorization. Recheck every subsequent byte, and observe retired regions at each tick. Attack with two correlated faults. A later visit, lost truth within budget, or external choice of the winning pin invalidates the design.
5. **Physical execution.** If the pinned Moto is available and cool, run bounded, unprivileged CPU code after a host cross-check. Use both layouts, both request schedules, repeated counterbalanced runs and a conventional mask baseline. Preserve raw durations, complete outputs for validation, flags and source identities. Require matching outputs. Report timing reversals and paired wins, not just the fastest result. Do not infer power from frequency or time. Use no new FDVT submissions, persistent tuning, system-service changes or unbounded workloads.

The [questions](../journal/ca_work_raw.md) and [dependencies](../journal/ca_work_nodes.md) record why these controls matter. The tests address a finite architecture. They cannot establish priority, unrestricted learning, autonomous AIE recurrence or an advantage for all sparse systems.

## Results

### The strongest comparison holds every answer fixed

The instrument has eight possible connections. A technician applies four test patterns. Three observations per pattern feed the majority voters. During calibration the instrument may already have enough information to answer a customer's request. For example, if only pins 0 and 2 remain, it can report zero on `00` and one on `05`. It must defer on `01`.

Number the pins from 0 to 7. In one layout the leaves of the tree follow that order. In another, reverse the three binary digits of each index, so the physical order becomes `0,4,2,6,1,5,3,7`. Apply the same change to the test leads and to the input wires for every customer request. No hidden pin or survivor list goes into the query circuit. Both machines now learn exactly the same logical facts.

Suppose the first test learns that the wire has an even index. In the straight layout, the four surviving pins occupy all four sibling pairs. In the second layout, they occupy one half of the tree. The other half no longer receives signals from the leaves. The external answers agree because the set of possible **logical** pins is identical. Internally, fewer distinct branches carry the answers.

| During calibration, per 1,024 requests | Scattered survivors | Grouped survivors |
|---|---:|---:|
| Correct definite answers | 672 | 672 |
| Deferrals | 352 | 352 |
| Wrong definite answers | 0 | 0 |
| Query transitions | 41,568 | 39,168 |
| Teaching transitions | 695 or 704 | 680 or 689 |
| Timed copies carrying pulses, questions and teaching | 12,011 or 12,017 | 10,401 or 10,407 |
| Clock ticks, including drain | 22,664 | 22,664 |

The two totals in each range depend on the hidden pin. For **every** pin the grouped layout saved exactly 2,415 switch transitions and 1,610 transmitted pulses, with no change in the requested input, returned byte stream or schedule. The complete-stage checks compared 1,450,496 simulated ticks across two logical lesson orders, two placements, two schedules and all eight pins. They found zero later visits to written records across 9,410,880 protected bit-ticks.

### The time difference followed the lessons

We ran a native C implementation of the cellular simulator as an unprivileged process on CPU 6 of the Moto. Each timed panel included all eight instruments, their teaching and 8,192 requests. The event implementation visits the occupied switches and follows their links. The fixed scan computes the neighbor update in parallel with word operations and checks every scheduled copy. Both use exactly the same clock. A separate conventional program keeps an eight-bit set of possible pins.

| Logical lesson order | Straight placement | Reversed placement | Faster event layout |
|---|---:|---:|---|
| `AA CC F0 69` | 2,436,576.5 ns | 2,291,961.5 ns | Reversed in 24/24 pairs |
| `F0 CC AA 69` | 2,259,961 ns | 2,406,654 ns | Straight in 24/24 pairs |

These are medians of elapsed nanoseconds for complete panels. The second order was a follow-up experiment: if one particular input mapping were intrinsically faster, changing which index bits the instrument learned first should leave it ahead. The prediction made before the second run was that the winner would reverse. It did, including when the faster layout ran first and when it ran second. The two captures and every paired difference are available in the [measurement record](../journal/ca_work_turbo.md#physical-results).

Three controls narrow the conclusion:

* **Wait until calibration ends.** Both layouts then used exactly 33,792 query transitions. All 1,024 requests per instrument were decidable. The small difference in teaching remained. The event timing comparisons went in both directions.
* **Change the executor.** The fixed scan beat the event implementation in all 96 matched block/layout comparisons during calibration. After calibration the event implementation beat the scan in all 96. The cost of locating and dispatching events matters. The better way to run a particular cellular circuit can change as it learns.
* **Use ordinary software.** For the first order the byte mask took a median of 4,923 ns for the same panel. The task is a natural fit for a few machine-word operations. Use the mask for an eight-pin product. The cellular instrument is useful for isolating how knowledge changes internal work.

The measurements establish a timing effect in software running on one phone. Both sessions were bounded, with no new accelerator submissions. The phone did not expose an attributable energy reading for this work. No claim about joules, thermal savings, physical switching in silicon or inference speed on the AIE follows.

### A quantitative answer to the uncertainty question

The remaining number of hypotheses alone cannot predict the work. Count how many different answers have to cross each boundary in the tree. A block that has no surviving pin contributes zero; a unanimous block contributes one; a divided block contributes two. Call the sum at level `j` of a complete depth-`d` tree `Bⱼ`, where the leaves are level zero. Let `m` of `n=2^d` pins remain and take `d≥1`. For one complementary request the exact switch count in the direct reader is

```text
3n + 2m + 3(B₁ + … + B_{d−1}) + B_d.
```

The first term is the cost of sending both polarities to the working leaves. Each leaf receives two visits and sends one to its terminal, even when excluded. The rest counts active branches. Removing a candidate saves two visits at the first sibling that supplies the same signal, plus three for each lower level where its signal was unique. If the signal was unique all the way to the root, the saving is `3d`. The [derivation](../journal/ca_work_reflect.md) separates the geometric argument from the [machine-checked bounds](../research/ca_work/Work.lean).

This gives four practical limits.

1. **The input cost persists.** With one known pin the cost is exactly `3n+3d`. At 1,024 pins we observed 3,102 visits, of which 3,072 were at the leaves. The circuit still pays a linear cost. Making the output tree perfectly selective cannot remove it.
2. **Strict savings depend on the interface.** All 262,144 single removals on complementary requests saved between two and nine transitions in the eight-pin circuit. On the first presentation alone, 131,072 saved nothing.
3. **A placement is optimal for a workload.** Across all 40,320 assignments, 128 minimized the tree work for uniform sweeps after the first two lessons. Another arrangement beat the reversed one 46 to 52 visits on a particular repeated question with the same answer. [Counterexample](../journal/ca_work_turbo.md#placement-and-workload)
4. **Learning must repay its own cost.** For a request already determined in every nonempty state, the untrained reader used 59 visits and the identified reader 33. Counting all four lessons, the first strict cumulative saving came on request 27 or 28, depending on pin and layout. This is a switch-count comparison against the same circuit left untrained.

### What earlier accelerator data actually show

The original PowerVR parity learner provides a second task. In 6,312 unseen cases where the answer was determined and both the intact and interrupted-write circuits answered correctly, 3,648 had fewer query visits with learning and 2,664 tied after isolating the final teaching arrivals.

Raw timing boundaries matter. In 288 first-question windows the intact circuit used **more** visits. A final teaching pulse was still in flight. The affected terminal had no further connection on that tick. Separating this cost changes its attribution and leaves total work unchanged. On the AIE, one matched trial taught `01→0`, asked `11`, and returned one in both conditions. The intact tile used 50 visits against 49 with the writes diverted. The monotone result concerns a particular reader after drain. [Archived evidence and exact controls](../journal/ca_work_turbo.md#where-the-archived-accelerators-disagree)

### Correct a decision and preserve its history

We built a second, simulated circuit with three calibration banks, one reusable voting rectangle and a fresh working bank. It takes a final snapshot of each completed calibration. From then on, **every switch** in the old bank stays still. Fixed delayed copies of the snapshots are its only later influence.

Two matching calibrations can authorize a wire early. Disagreement withholds permission. A third calibration supplies the deciding evidence. For each pin, two votes for exclusion write that pin's record in the fresh bank. The external driver never chooses a winner. For example, suppose the actual wire is pin 0. A bad first calibration identifies pin 3. The second says 0, so the checkpoint withholds authorization. The third also says 0. The fresh bank now answers for pin 0 while the first bank still records its mistaken identification.

The guarantee assumes a stationary connection and at most one arbitrary faulty round. Across all 4,096 triples of majority transcripts, all 368 histories within that fault model recovered the right wire. The first bank had confidently chosen the wrong pin in 56 of those cases. The old banks received zero visits across 349,700,096 protected site-ticks through recovery, and zero during the subsequent reads. No final-state-only check could certify this.

The price was 356 switches, 616 ticks, 576 external launches and 1,960 scheduled copies. Some copies had to carry state across 473 ticks. Both time and spare storage are real costs. Two faulty rounds could make a wrong decision look well supported: there were 168 such acceptances among 5,400 target-weighted histories with exactly two faulty majority words. This is bounded correction by redundancy. It does not discover when the physical system changes or know which witness to trust outside the assumed budget. [Full construction and interventions](../journal/ca_work_turbo.md#can-old-banks-stay-completely-still-during-recovery)

## Limits and next decisions

The useful design rule is to **place candidates likely to be ruled out together on shared branches**. Apply it when the machine has requests to serve between lessons and when the executor can skip inactive branches. Measure the whole service, including the work that stays fixed and the answers that must be deferred. The evidence supports this rule for the tested learner, with a proof for the specified uniform workloads and index partitions.

Two questions now have sharper tests:

* **Can a learned decision stop an unnecessary input read?** The `3n` term dominates after identification. A new interface could request values only from still-relevant sensors. Compare it against both the current full-vector protocol and conventional indexed reads. Count address generation, sensor wakeups and verification probes. It fails if the driver has to scan every sensor to assemble the supposedly sparse request.
* **Can the executor change with the state?** The two existing executors exchanged places in the timing results. Test a policy chosen before evaluation that charges for monitoring and switching methods. Require identical state at the handoff and identical future response streams. An aggregate speedup would have to include the cost of choosing the method. These experiments measured the two fixed policies separately.

For energy, a repeat needs a calibrated supply or attributable rail measurement, a synchronized work interval, an idle control and repeated trials on more than one device. The next device experiment should preserve every timed input and output while adding that measurement. The reviewed accelerator submission plans stay sealed.

**Evidence trail.** [Brief](../journal/ca_work_raw.md) · [Dependencies](../journal/ca_work_nodes.md) · [Mathematics](../journal/ca_work_reflect.md) · [Tests and controls](../journal/ca_work_turbo.md) · [Synthesis](../journal/ca_work_synth.md) · [Source and reproduction](../research/ca_work/README.md)
