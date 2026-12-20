# Where the cellular machine could earn its keep

**20 December 2026 · [Listen to the machine](../research/ca_applications/one_tick.wav) · [Run the experiments](ca_applications_turbo.md#reproduce-from-the-repository-root)**

**The strongest research direction is a machine that does less work as it learns. The simplest application for the Moto's AIE is finding the boundaries of runs in binary images. The most surprising one came from making music.**

The new experiments ran on CPU. One analysis reread the previous Moto capture. The [handset results](ca_physical_synth.md) establish the underlying two-tick operation and separate examples of GPU feedback and learning. The applications below have yet to run on the handset.

## A panel that learns its wiring

Imagine an instrument with eight inputs. A technician needs to find which one a single output follows. Try patterns that successively divide the candidates in half. When several explanations still fit, the instrument can sometimes answer anyway: if all remaining pins are high, the output must be high. Otherwise it can say “undetermined.” If no candidate fits, it should reject the calibration.

We built that simulated instrument from two cellular majority voters, the existing learner and fixed timed links. Four groups of three readings identify the pin if each group contains at most one error. One wrong majority rejects the calibration. Two wrong majorities can confidently identify the wrong pin. [All 4,096 reading histories and fault tests](ca_applications_turbo.md#2-can-a-fixture-reject-bad-calibration)

Now ask exactly the same questions at each stage. With the reader specialized for pin selection, the results were:

| Remaining possibilities | Switches that changed at least once | Total switch changes |
|---:|---:|---:|
| 8 | 37 | 18,238 |
| 4 | 33 | 14,048 |
| 2 | 27 | 10,624 |
| 1 | 22 | 8,448 |

Each row covers all 256 input bytes and their complements. The clock stayed at 5,632 ticks. Every eliminated candidate's record stayed still after its write. The working switches kept doing some work. The branches collecting answers from eliminated groups could go completely quiet.

**What you teach first matters.** One first lesson leaves four candidates scattered around the circuit. Another leaves four neighbors. Both reduce the number of possibilities by half. The scattered set cost 7,904 changes in the output tree; the neighboring set cost 6,272. Each cost is for the same query sweep. Once the pin is identified, that difference disappears. [All six lesson orders](ca_applications_turbo.md#3-does-the-amount-of-work-fall) · [Cost argument](ca_applications_reflect.md#7-does-learning-reduce-subsequent-activity)

This suggests a design rule for configurable instruments: **arrange related possibilities together, then ask questions that retire whole branches early**. It matters when the instrument works between lessons. A conventional decoder is simpler for eight pins. The research opportunity is to see when eliminating traffic translates into lower measured cost. An accelerator that executes every site on every clock may see no saving.

## Applications by interface

| What someone needs | What the cells supply | Evidence and decision |
|---|---|---|
| **Ink, mask or inspection-image processing** | One two-tick field marks vertical transitions, ends and adjacent foreground pairs. | Reconstructed 407,808 pixels from 1,593 handwritten masks. Both tested encodings lost to compressed original bitmaps. Use the boundaries as features. [Data](ca_applications_turbo.md#4-a-two-tick-application-on-real-masks) |
| **Sparse switch panels, event sensors and priority readout** | One simultaneous mask becomes an ordered list of active addresses. A reusable version can also signal a quorum. | All 4,096 twelve-bit masks passed. Requires a shared clock. A CPU bit scan is the practical baseline. [Trials](ca_applications_turbo.md#1-can-one-launch-represent-a-vote-an-address-or-a-timestamp) |
| **Timestamp deduplication and median selection** | A column lets one earliest event through and passes the remaining values east. Timing decides whether equal readings count once or separately. | Both modes passed 9,375 cases each. Preserve ties for a median. Deduplicate only when equal bins genuinely mean the same event. [Construction](ca_applications_reflect.md#1-a-column-selects-one-event) |
| **Monitoring noisy equipment** | A previous controller holds a forecast through one contradiction, then revises on confirmation. The new fixture checks consistency before trusting a calibration. | Separate circuits. The controller ran on PowerVR with prepared histories. Shared sensor faults and permanently bad lessons remain risks. [Controller evidence](ca_physical_synth.md) |
| **Boundary diagnostics for inaccessible tiles** | A known pulse train can disclose an unknown state through its exits and return the field to its original state. | All 65,536 four-by-four fields separated by pulse 21 and restored at 32. A full cycle tolerates one wrongly reported port. The inspection moves the switches. [Limits](ca_applications_turbo.md#5-an-instrument-and-a-maintenance-test) |
| **Musical instruments and teaching** | A performer changes a later melody by moving a single preparatory pulse one tick. | [12-second recording](../research/ca_applications/one_tick.wav): first phrase, second phrase, then both. Ten of sixteen positions changed. Both phrases use identical pitch counts. [Score](../research/ca_applications/music.py) |

The musical and diagnostic examples are the same machine. A histogram of exit pitches contains no information about the starting program over a full cycle. In the two squares we tested, the **order** of those pitches reveals every switch.

## Three experiments worth pursuing

1. **On the AIE:** submit a synthetic mask with isolated dots, touching runs, alternating stripes and edge contacts using a separately reviewed plan. Freeze every predicted byte first. Require the observed transition bits to reconstruct every column, including the guards. An intervention suppressing second east departures should remove pair detections and preserve both boundaries. Compare against a CPU row XOR, including transfer and readout. Existing live plans stay sealed.
2. **On an event-driven implementation:** run the two extreme teaching orders with identical interleaved queries, then repeat with all queries postponed until calibration ends. Record clocks, actual messages, elapsed time and energy per completed answer, including the driver. If activity falls while measured cost stays fixed, the useful result is a routing property. An efficiency claim would need additional evidence.
3. **For learning that can recover:** preserve a bad calibration as history, quarantine it on contradiction and test a fresh working bank against new observations. Demand zero later visits to old records. Count every spare switch, extra label and decision delay. A trustworthy way to select between conflicting histories is still needed.

These results support specific finite computations. They leave scientific priority, general intelligence, autonomous AIE recurrence, unbounded adaptation and any hardware advantage open.

**Lincoln Manifold Method:** [Application brief](ca_applications_raw.md) · [Constraints](ca_applications_nodes.md) · [Derivations](ca_applications_reflect.md) · [Measurements and counterexamples](ca_applications_turbo.md) · [Method](https://github.com/anjaustin/lmm)
