# Keeping a measurement independent of a stored expectation

**The geometry can protect a reading. A second question is which prediction the machine compares against that reading.**

## What transfers from The Reflex

The [article](https://entropywalker.substack.com/p/the-prior-should-be-a-voice-not-a) separates a measurement, a prior, the restriction on information flow between them, detection of conflict, and the response to conflict. The following observations concern the [public source at `04af558`](https://github.com/EntroMorphic/the-reflex/tree/04af5580f2e3cf079e844326a8cc1a6aa6ee300e). I did not run the ESP32 firmware.

* **The useful restriction is specific.** The [enrollment code](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_live_input.c#L228-L242) installs input signatures and explicitly zeros the hidden columns of `W_f`. The interrupt handler [computes TriX scores from the dot products](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/gie_engine.c#L358-L420) before [applying bias to the hidden-state update](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/gie_engine.c#L445-L470). For identical encoded input, signatures and mapping, that bias has no direct term in the score. Maintaining zero coefficients is a firmware invariant. A claim about permanently absent silicon connections would require separate evidence.
* **Separate enrollment from classification.** The [reported Test 11](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/data/apr11_2026/SUMMARY.md#L31-L38) gives 32/32 on four enrolled patterns. During enrollment [packet IDs group observations into templates](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_live_input.c#L106-L134). The reported configuration then masks the ID coordinates in both [signatures](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_live_input.c#L171-L180) and [encoded inputs](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/gie_engine.c#L1354-L1387). The input includes recent packet timing. An independence test must hold that history fixed too.
* **Check exactly what gets compared.** In the separate transition test, 14C, [packet truth synchronizes the test](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_kinetic.c#L832-L868) and [a CPU score filters samples](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_kinetic.c#L870-L883). The code [adds the current hidden vector to a sum indexed by the true ID, then selects a sum by TriX prediction](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_kinetic.c#L895-L957). Once eligible, the comparison is between that vector and the signs of the selected sum. When the ID and prediction agree, this sum already includes the current vector. The [first-15 accuracy counter uses `core_pred`](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/embedded/main/test_kinetic.c#L972-L984), as the code comments explain. This harness leaves a fully label-independent transition policy unestablished. That limitation is separate from Test 11's masked classification.
* **Score the response separately.** The project's [three reported bias comparisons](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/data/apr11_2026/SUMMARY.md#L56-L71) change the magnitude-sensitive separation metric by +0.4, −7.0 and −9.8 on an 80-unit scale. The authors [identify the adverse mean effect](https://github.com/EntroMorphic/the-reflex/blob/04af5580f2e3cf079e844326a8cc1a6aa6ee300e/docs/PRIOR_SIGNAL_SEPARATION.md#L348-L356). The engineering lesson for this experiment is to commit a forecast before exposure, keep scoring labels outside the controller and test several successive updates.

## A twelve-site implementation

Use the [unchanged rule](../research/ca_routing/fabric.py#L112-L148). A visit sends activity up for 0 or right for 1, then reverses the choice. Two simultaneous internal arrivals give one visit. The rectangle below shows site numbers and initial choices.

```text
              read  ref  conflict  counter
                ↓    ↓    ↓       ↓    ↓
    site:  6    7    8    9      10   11      bit:  0   1   q   1   lo  hi
           0    1    2    3       4    5            0   0   0   0    0   0
```

`q` retains the property seen during enrollment. `M=lo+2·hi` is a counter. The forecast is `P=q XOR lo`. One fixed query reads `P` directly from activity at site 11. Its value can differ from `q`. The high bit at 11 is useful for checking exact restoration. Both its exits leave the rectangle, so its initial value cannot affect any occupancy reading inside.

**Structural isolation.** Only switches 0, 1 and 6 can affect arrivals at 7. The three switches receive activity only from one another and the external drive. Given matching initial choices there, matching pending arrivals at 0, 1, 6, 7 and matching drives on those four sites, induction gives identical activity at 7 for every tick. This allows different drives and different initial state everywhere else, including different initial **switch values at 7 itself**. [Lean checks the general statement](../research/ca_routing/Prior.lean#L138-L171). It does not require balanced frames or enrollment. A controller changing which input gets presented, its upstream timing or the detector would change the premises. Legality of an injection elsewhere is a separate condition.

### Schedule and signal path

One frame is 18 ticks from 0. Each data bit independently controls one time at site 0: `A` launches at 0 if true and 3 otherwise; `B` at 1 if true and 5 otherwise. Also launch at sites 1, 6, 5 on ticks 7, 8, 15 respectively. These are the remaining launches and taps, listed as `site@tick`:

| Frame | Additional launches | Detector |
|---|---|---|
| Enroll | `2@5,6,7` and `4@12` | `7@3` |
| Hold | `2@4, 3@11, 4@13` | `7@3, 9@6` |
| Record | `2@4, 3@11, 4@6` | `7@3, 9@6` |
| Predict, using fixed `00` | `2@4, 3@11, 4@7` | `11@9` |
| Read low bit, using fixed `00` | `2@4, 3@11, 4@4` | `11@6` |

The [encoder](../research/ca_routing/test_prior.py#L33-L46) receives only the two raw bits and the frame type. Write `k=t−x−y` for an arrival. Each hop preserves `k`. Site 0 sends the earlier of the data events up and the later right. The later value `F` reaches 7 through 1. It is 1, 3 or 5. The other input to 7 has value 7. Hence the detector at `7@3` sees **`E=A AND B`**; only two early launches give `F=1`. Site 7 sends `F` onward.

**Enrollment.** Ten separately drained activations of site 6 prepare `q=M=0` from blank. In the enrollment frame, site 2 passes values 3 and 5 up to site 8. If `E=0`, one coincides with `F`, leaving two visits. If `E=1`, three distinct visits remain. Starting from `q=0`, both cases send one event east, while `q` becomes `E`. All other bits restore and the grid drains. This is a one-time load with an initial condition. [Formal setup and enrollment](../research/ca_routing/Prior.lean#L63-L72)

**Comparison.** Hold and record send a reference of value 2 up to site 8. Exactly when `E=1`, `F` has already toggled site 8 by the time the reference arrives. The reference goes right iff `D=q XOR E`. Site 9 reports this on tick 6 and sends it on. In the record frame a second reference arrives from below at 10. A coincidence there at tick 7 removes one visit iff `D=1`. A missing visit [propagates a borrow](../research_notes/Computing%20with%20cellular%20routing/memory_check.md#L25-L29). The two-bit field becomes `M−D mod 4`. Holding delays the second reference, suppressing the write and preserving both observations. [Checked transitions](../research/ca_routing/Prior.lean#L81-L89)

**Forecast and error.** In the predict frame `F=5`. The event reaching 10 from the left has value 2 if `q=1`, otherwise 5. The vertical reference there has value 3. Its eastward departure therefore reads `q XOR lo` at 11. In the low-bit frame the reference has value 0, before either horizontal possibility, so the same site reports `lo`. Both reads restore. Immediately after a record, another low-bit read reports

```text
low(M−D) = lo XOR D = (q XOR lo) XOR E = P XOR E.
```

This is the **actual forecast error**, while site 9 reports disagreement with the enrolled reference. Both signals are accessible through the grid. [Lean `sensors` and `actualError`](../research/ca_routing/Prior.lean#L74-L102)

### Policy 1: return the old low bit

Predict, read and latch the **old** low bit, then record the new pair. The host uses that latched bit to select four idle ticks for zero or `4@0, 4@1, 5@3` for one. The latter decrements the counter once. No label, reference, forecast, current reading or disagreement selects the tail. The host supplies clocks, sequencing, one bit of temporary storage and the conditional launches. This costs `18+18+18+4=58` ticks and 24 or 27 boundary activations per example, excluding setup, enrollment and optional diagnostics.

```text
M′ = M − D − lo  (mod 4)
low(M′) = D
P′ = q XOR D = E
```

[Lean proves this update and the resulting stream](../research/ca_routing/Prior.lean#L104-L136). After the initial forecast, every forecast equals the previous observation. Without a return, the low bit alternates on repeated disagreement. The prior can remain unchanged while the next response changes.

It is equivalent to first subtracting `lo`, which clears the low bit, then subtracting the new `D`. The return can therefore be selected before seeing the current pair. When `lo=D=1`, the old forecast was already right, yet this changes the high bit. To keep the whole field intact on a correct forecast, use the error as the return signal.

### Policy 2: compute the error, undo the comparison, act on the error

The record `R` subtracts `D`. A five-tick sequence `N` negates `M` modulo four: activate site 4 on ticks 0, 1, 2, 3 and site 5 on ticks 0 and 3. Site 10 has two visits, at ticks 1 and 3. Site 11 receives from below at 1 and 4. It also receives from the left at 2 if `lo=1`, or 4 if `lo=0`. Thus the high bit flips iff `lo=1`, giving `0→0, 1→3, 2→2, 3→1`. The other bits restore. [Checked negation](../research/ca_routing/Prior.lean#L173-L181)

```text
ticks    0–17       18–35     36–53       54–58   59–76       77–81   82–85
drive    Predict    Record    Read low    N       Record      N       Tail
sample   P at 9     E at 21   error at 42         replay               use error
                    D at 24                       same pair
```

The first three samples are for scoring. **Only site 11 at tick 42 selects the tail.** Let `C=P XOR E` be this error bit. Replaying the pair gives the same `D`, so the two negations turn the second subtraction into an addition:

```text
M → M−D → −(M−D) → −(M−D)−D → M → M−C      (mod 4)
P′ = P XOR C = E
```

At tick 82 every switch has its initial value and the grid is quiet. The final four ticks use the same idle or decrement schedules as policy 1. All switches restore at the end iff the forecast was correct. This costs **86 ticks and 44 or 47 launches** per example. The sequencer must reproduce the two raw input times, retain the error bit and select the tail. The grid computes the error internally. [Encoder and branch](../research/ca_routing/test_prior.py#L73-L84) · [Restoration and forecast proofs](../research/ca_routing/Prior.lean#L201-L244)

**A second way to corrupt the response.** If the replay carries a different property `E₂`, the second decrement uses `D₂=q XOR E₂`. The state before the tail is now `M−D+D₂`. The original samples and error are unchanged, yet the next forecast is `E₂`. [Lean proves the effect for any replay](../research/ca_routing/Prior.lean#L183-L215). With a live source that cannot supply the original events twice, the sequencer must buffer them or use a different protocol.

### Why the returned bit matters

Fix the input. Require a common schedule that is legal, drains and ends in the eight allowed fields for every one of those starts. Pair the starts with the same `q,hi` and opposite `lo`. Under the same launches each pair receives identical activity up to and including site 10. Site 10 therefore toggles equally often in both and its choices stay opposite. The two final reference bits still agree. Their forecasts must differ. [Lean proves this for arbitrary finite schedules](../research/ca_routing/Prior.lean#L246-L288).

There are four such pairs. **Exactly four of eight starts** can finish with the desired next forecast under a common schedule. Both one-bit policies attain **eight of eight**. Thus one binary choice is necessary and sufficient here, with the current input fixed, this decoder, unknown initial field and no other state information at the controller. The general [injectivity argument](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L223-L227) gives the same count by permutation. Changing the code, retaining history externally, using fresh workspace or adding a return wire changes the premises.
