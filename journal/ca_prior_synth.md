# Can memory change a decision without changing the evidence?

**Yes. Place the reader upstream of memory and let the observation travel to the stored expectation.** In this grid, influence travels up or right. A memory downstream can change the response to an observation. It has no path back to the arrival being measured.

That is the part of [Tripp Josserand-Austin’s article](https://entropywalker.substack.com/p/the-prior-should-be-a-voice-not-a) that transfers most directly. The Reflex zeros hidden-state contributions to a classification score. Its published transition test also uses packet labels to construct the histories being compared. Those are different claims about information flow. [Source review and limits](ca_prior_reflect.md#what-transfers-from-the-reflex)

## What the twelve sites do

Two launch times encode two raw bits. A particular site changes on tick 3 exactly when **both** bits are one. Call that observation `E`. Enrollment stores the first observation as `q`. Two further switches store a counter `M`. Before each new pair, a fixed query forecasts `P = q XOR low(M)`.

The reader gave **2,048 correct readings in 2,048 trials** across all settings of the nine switches outside its strict predecessors. Lean proves the stronger [independence result](../research/ca_routing/Prior.lean#L138-L171): if the upstream switches, pending arrivals and relevant launches match, the whole arrival history at the reader matches. Even the reader’s own switch can vary. The clock and the choice of inputs still matter.

Two downstream signals answer different questions:

* `q XOR E`: **Has the input departed from what I originally saw?**
* `P XOR E`: **Was my latest forecast wrong?**

They differed in **16 of 32** input and memory combinations. Acting on the first signal produced eight unnecessary writes and missed eight needed ones.

## A failure you can follow by hand

Enroll on `11`, then keep sending `00`. The reference stays one. The observation stays zero. The first forecast is wrong. Once the forecast becomes zero, the input still conflicts with the reference.

| What triggers the write? | Counter, starting at enrollment | Forecasts |
|---|---|---|
| Disagreement with the original reference | `0 → 3 → 2 → 1 → 0` | `1 → 0 → 1 → 0 → 1` |
| Error in the current forecast | `0 → 3 → 3 → 3 → 3` | `1 → 0 → 0 → 0 → 0` |

The first circuit keeps correcting a prediction it has already fixed. The second computes the error inside the grid, restores every switch, then uses the error to decide whether to decrement. A host holds one bit and selects one of two launch schedules. With faithful input replay, the settled field changes **if and only if the forecast was wrong**. [Construction](ca_prior_reflect.md#L69-L89) · [Proof](../research/ca_routing/Prior.lean#L201-L244)

For this eight-state code, the feedback requirement is exact. For any fixed input, a common drive that legally returns all starts to the code can set the desired next forecast in **four of eight** starts. One returned bit suffices for **eight of eight**. This bound assumes an unknown start, a fixed decoder and no other state information at the controller. [Proof](ca_prior_reflect.md#why-the-returned-bit-matters)

## Where the guarantee ends

The short protocol returns the previous low bit and takes 58 ticks. The 86-tick version returns the actual error and preserves the entire field on a correct prediction. It needs the original input a second time to undo the comparison. In **48 of 128** substitutions the replay changed the predicate. Every original sample remained correct, but the next forecast followed the substituted predicate. Protecting the reader leaves a separate obligation to protect the update.

Both policies predict the last reading, exactly matching a one-bit register on every finite stream. They correct after one observation of a sustained change and fail on all six immediate reversals. Across all 256 four-pair histories they made 96 final forecast errors; constant zero made 64 because only `11` gives a positive reading. After the same prefix `11,00`, either `00` or `11` can come next. Distinguishing a lasting change from a momentary exception requires some additional information or assumption about the source.

The result is a way to **test where a stored expectation can exert influence**. It gives no evidence of general learning or hallucination resistance. The offline MediaTek AIE arithmetic model matched all **367,027,200 map bytes** in the feedback replay. The host provided the return path. No cellular experiment ran on a handset.

[Measurements and reproduction](ca_prior_turbo.md) · [Construction and source review](ca_prior_reflect.md) · [Dependencies](ca_prior_nodes.md) · [Experiment brief](ca_prior_raw.md) · [Underlying local rule](ca_changes_synth.md) · [Research report](../reports/Computing%20with%20cellular%20routing.md)
