# Tests of the protected reader and two feedback policies

19 December 2026 · CPU only · Python 3.9.6 and Lean 4.23.0. [Findings](ca_prior_synth.md) · [Signal path, schedules and source review](ca_prior_reflect.md)

## Reproduction

From the repository root, with Lean 4.23.0 on `PATH`:

```sh
python3 -B -S research/ca_routing/test_prior.py -v
python3 -B -S -m unittest discover -s research/ca_routing -v
lean research/ca_routing/Prior.lean
lean research/ca_routing/Changes.lean
lean research/ca_routing/Routing.lean
python3 -B -S research/ca_routing/prior_replay.py
```

**7/7** new tests and **26/26** total passed. Lean accepted [21 new results](../research/ca_routing/Prior.lean#L290-L310) and the previous [seven](../research/ca_routing/Changes.lean#L97-L103) and [eighteen](../research/ca_routing/Routing.lean#L288-L305). The new proofs use at most `propext` and `Quot.sound`. All 28 [audited source digests](../research_notes/Computing%20with%20cellular%20routing/reproduction.md#L225-L258) matched. The prior hardware captures and simulator are unchanged.

The [trace check](../research/ca_routing/test_prior.py#L92-L105) compares the [pulse engine](../research/ca_routing/fabric.py#L112-L148) against [two switch pictures and ordered arrival sets](../research/ca_routing/test_changes.py#L18-L70). It probes every site on every tick, including idle ticks, checks merger times and locations, and requires the exact final field and drain. Removing the probes leaves the same state and mergers **for the same launches**. A replay of a chosen feedback schedule still contains its conditional launches. Separate tests change which signal chooses them.

## 1. Can the expectation bias the evidence?

Site 7 at tick 3 reads `E=A AND B`. Keep switches 0, 1 and 6 at zero and vary **all nine other switches**, including the reader's own switch. [Isolation and interventions](../research/ca_routing/test_prior.py#L107-L135)

| Intervention | Result |
|---|---|
| Hold, 512 fields × four input pairs | 2,048/2,048 correct, balanced and restored |
| Record, same fields and pairs | 1,536/1,536 legal readings correct; 512 schedules rejected |
| Copy the reference into upstream switch 0 as well | 8/16 paired readings changed |
| Move only the detector from tick 3 to 4, using the eight prepared fields | 8/32 wrong |

The 512 rejected starts have both switches 2 and 3 pointing right. The launch at site 2 on tick 4 reaches site 4 on tick 6, conflicting with the external record launch. This is a failure of the schedule after the sample. All eight intended fields exclude it. [The isolation proof](../research/ca_routing/Prior.lean#L138-L171) covers any finite prefix with the specified upstream matches, regardless of the programmed task. A timing error can give an invariant but incorrect result.

## 2. What causes a lasting change?

Ten isolated activations at site 6 take the blank field to word 640. The enrollment drive from `q=0` sets `q=E` and preserves all four possible counter values in all 16 cases. Reusing enrollment from `q=1,M=0` on `11` takes word 896 to 1152, outside the eight allowed fields. Both read schedules independently restored all eight fields. [Initialization and reads](../research/ca_routing/test_prior.py#L137-L150)

For all 32 combinations of `q,M,A,B`, the record and hold frames gave the same evidence and reference disagreement `D=q XOR E`. The record frame produced 16 writes. Every write had one merger at site 10 on tick 7. Moving one launch at site 4 from tick 6 to 13 removed all 16 writes. No external comparison selected these launches. [Paired intervention](../research/ca_routing/test_prior.py#L152-L183)

When the forecast `P=q XOR low(M)` differs from `q`, disagreement with `q` reverses the answer to “was the forecast wrong?” The four cells in this table are counts over the 32 cases.

| | Correct forecast | Wrong forecast |
|---|---:|---:|
| Reading agrees with `q` | 8 | 8 missed errors if using `D` |
| Reading disagrees with `q` | 8 unnecessary changes if using `D` | 8 |

Changing only the returned bit from `P XOR E` to `D` after an identical assessment reproduced the record-only endpoint in all 32 cases. The [error bit](../research/ca_routing/Prior.lean#L96-L102) is measured at a single site in a subsequent read of the counter.

## 3. Can the original field be restored before acting?

The [restricted search](../research/ca_routing/test_prior.py#L185-L227) checked all `4¹+4²+4³+4⁴+4⁵=1,364` positive-length schedules of up to five ticks using only sites 4 and 5. Each tick can launch at neither, either or both sites. Require legal injection, complete drain and `M→−M mod 4`, with every other bit preserved on all eight fields. The sole witness was masks `(48,16,16,48,0)`. The five ticks include drain. This minimum concerns that restricted negation task.

The [86-tick protocol](ca_prior_reflect.md#L69-L89) uses the negation twice. The [58-tick protocol](ca_prior_reflect.md#L55-L67) uses the old counter bit, without replaying the data. A change below means a different settled word after the entire example. Temporary visits during the assessment still occur.

| Policy | Next forecast equals current reading /32 | Changed on a correct forecast /16 | Changed on an error /16 |
|---|---:|---:|---:|
| Hold | 16 | 0 | 0 |
| Record reference disagreement | 16 | 8 | 8 |
| Return old low bit | 32 | 8 | 16 |
| Return actual forecast error | 32 | 0 | 16 |

The extra eight changes in the third row flip only the high bit, whose exits leave the grid. The fourth row buys exact restoration on a correct prediction, with the same forecast accuracy. [Lean checks the full state and error](../research/ca_routing/Prior.lean#L201-L244).

**Replay fault.** Crossed every initial field, original pair and replay pair, `8×4×4=128`. In all 128 the forecast, reading, disagreement and error samples were identical to those with faithful replay. In **48/128** the replay changed the predicate and the next forecast followed it. In the other 80 the predicate was the same and restoration succeeded. [Fault injection](../research/ca_routing/test_prior.py#L247-L261) · [General replay result](../research/ca_routing/Prior.lean#L183-L215)

## 4. What does it predict?

The [policy comparison](../research/ca_routing/test_prior.py#L263-L300) scores the forecast made **before** the target. Three tests use different denominators:

* **Repeat:** choose all 16 enrollment and subsequent pair combinations. Score against the subsequent pair after zero through four exposures to it.
* **Cross:** enumerate all 256 sequences of four raw pairs. Enroll on the first, process the next two, predict the fourth.
* **Reverse:** use the six enrollment and subsequent pairs with different predicates. After one exposure to the second, switch back to the first.

| Policy | Repeat errors /16 at 0, 1, 2, 3, 4 | Cross errors /256 | Reverse errors /6 |
|---|---|---:|---:|
| Hold enrollment | 6, 6, 6, 6, 6 | 96 | 0 |
| Record reference disagreement | 6, 0, 6, 0, 6 | 120 | 6 |
| Return old low bit | 6, 0, 0, 0, 0 | 96 | 6 |
| Return actual forecast error | 6, 0, 0, 0, 0 | 96 | 6 |
| Invert old low bit | 6, 16, 16, 16, 16 | 160 | 0 |
| One-bit register: last reading | 6, 0, 0, 0, 0 | 96 | 6 |
| Always predict zero | 4, 4, 4, 4, 4 | 64 | 3 |

The two feedback policies match the last-reading baseline on **every finite stream**, by [induction for the old bit](../research/ca_routing/Prior.lean#L125-L136) and [induction for the error bit](../research/ca_routing/Prior.lean#L232-L244). AND has one positive input pair out of four. That imbalance benefits constant zero in the crossed test. Repeating the crossed test with inputs restricted to `00` and `11` gives all 16 binary histories and **8/16 errors for every policy**. Every three-pair prefix occurs with both target values.

## 5. Continuous execution and the arithmetic model

The [continuous CPU test](../research/ca_routing/test_prior.py#L229-L245) starts at blank, uses 60 setup ticks, 18 enrollment ticks, three examples and a final 18-tick read. Both policies pass all 256 histories, respectively 270 and 354 ticks apiece. The checker records the observed branch bits and replays each concatenated schedule without resets.

The separate [AIE arithmetic replay](../research/ca_routing/prior_replay.py#L10-L85) runs **256 error-feedback histories and 16 matched repeated-pair controls** concurrently in one `120×90` plane pair. All start blank. Two channels of each modeled final map supply the entire next state. The host absorbs pulses leaving each rectangle and injects the next launches. The returned bit comes from the modeled activity channel. Only the control tiles substitute `D` for the forecast error. The simulator checks the taps and endpoints. An independent binary calculation checks all three complete maps on every tick, including inactive positions and duplicate channels. [Arithmetic](../research/aie_file_input/network_test.py#L101-L140) · [Binary calculation](../research/ca_routing/model_replay.py#L12-L38)

```text
256 live histories, 16 controls; writes [288, 18]
Repeated-pair errors /16 (error vs reference): [[6, 0, 0, 0], [6, 0, 6, 0]]
354 full-plane ticks; 367027200 bytes; SHA-256 16dbcac2432cada8f0ea7673d87f69acbfc4ad026704de8fc4ee4c6196011bdf
```

Two runs gave the same digest. There were 288 enabled tails in 768 live updates and 18 in 48 controls. For the 16 paired histories the final output column scores the next forecast against one more repetition. No phone, ESP32, new kernel capture, hardware timing or power measurement was involved.

## Proof checks

I submitted eight altered copies of `Prior.lean` separately to `lean --stdin`. All eight failed: sample record a tick late, remove the old-bit return, replace the forecast by `q`, permit eastward wrap from site 5, use reference disagreement as forecast error, omit the second negation, invert the correction bit, or demand the original forecast target under arbitrary mismatched replay. The tests exercise implementation agreement; Lean checks the explicit tick and drive definitions. The comparison across the Python, Lean and AIE descriptions is experimental.

| Source | SHA-256 |
|---|---|
| [Prior.lean](../research/ca_routing/Prior.lean) | `322ba160a061e9860be6921687531e5dbeee4205af0be2c616e0c143d4adb802` |
| [test_prior.py](../research/ca_routing/test_prior.py) | `5ba99ef617edff34b9f36da0a33ea452da2ddca171146a4d67ce44b0446650e2` |
| [prior_replay.py](../research/ca_routing/prior_replay.py) | `dff5607dcf3a541461f14b8e1473d698b4a25cde7d750337a9f398fa42357627` |
| [test_changes.py](../research/ca_routing/test_changes.py) | `d1c6b473734c4ffc9f4e0ac8d0ceb4562c28c751aec8b2904acef19406011907` |
