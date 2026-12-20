# Red-team verdict: what the cellular learner established

**20 December 2026 · [Original study](../reports/Learning%20and%20computational%20activity.md) · [Evidence](ca_redteam_turbo.md) · [Reproduce](../research/ca_redteam/README.md)**

**The layout effect survived. The proposed explanation was incomplete.** Grouping the remaining pins won all 48 shuffled comparisons on the Moto CPU. It also won **96 of 96** comparisons with exactly equal visit and fired-copy totals, after taking teaching completely outside the timer. The totals are useful for predicting logical activity. They cannot by themselves account for elapsed time.

## What changes the design

1. **Charge for learning over the actual service lifetime.** After two lessons the learner can answer all 16 specially selected inputs correctly. Two more lessons identify the pin but change none of those answers. Including all teaching, the extra lessons won 96/96 elapsed comparisons at 1,024 requests per calibration and lost 96/96 at 16. Both workloads returned the same number of correct zeroes and ones per panel. [Matched service](ca_redteam_turbo.md#extra-lessons-can-cost-more-than-they-save)
2. **Keep a compiled fixed scan in the comparison.** It beat event execution in all 384 matched elapsed comparisons, including all 96 after calibration. The old crossover still occurs against a generic table interpreter. A conventional byte mask beat the specialized scan in all 384 comparisons. The current evidence gives no performance reason to ship a cellular simulator for this eight-pin task. [Executor comparison](ca_redteam_turbo.md#can-a-faster-fixed-method-remove-the-executor-crossover)
3. **Treat the frozen record as a separate audit requirement.** A simulation rerouted every record input to the working switch one tick later. The records stayed blank. The 64 original matched sessions and all 4,096 recovery transcripts produced the same tested answers and votes. The record supplied a permanent exclusion history in the original design; the working switches and delayed copies carried the computation. Removing the separate record loses that evidence. [Ablation](ca_redteam_turbo.md#remove-the-record-writes-throughout-learning)
4. **Verify immobility while the machine runs.** One missing delivery rewrote a protected record on ticks 91 and 130, after its original write on tick 25. Both votes and all 356 final bits were identical to the clean execution. Of 15,680 single deletions, 768 caused a repeat visit and 48 hid it from both the final state and votes. These faults occurred before retirement. Every retired bank stayed still. [Witness](ca_redteam_turbo.md#does-a-correct-final-field-certify-immobility)
5. **Separate provisional answers from authorization.** Inverting one majority in a round caused 4,224 wrong definite answers across 32 interleaved sessions. All 368 valid one-fault recovery cases still finished correctly. A final correction cannot recall a premature answer. Until the machine has trustworthy evidence, only the all-zero and all-one bytes force a response for every possible pin. [Fault model](ca_redteam_turbo.md#can-the-instrument-answer-safely-before-recovery)

## A correction to the original analysis

Two different valid reports can each be the bad one. If one report rules out every pin, that report has already identified itself as faulty under the one-bad-round premise. Of 240 checkpoint holds, 128 had a uniquely determined identity given the two reports. The existing intersection tap discards the distinction. The other 112 genuinely require more evidence. [Proofs](../research/ca_redteam/Audit.lean)

## Decision

Keep the exact cost law for the stated reader, the observed layout effect on this CPU and the final one-bad-round guarantee under reliable wiring. Withdraw any recommendation to select an executor by learning stage alone. Require the existing per-tick protection audit and compare the vote with the installed working field before trusting recovery. Neither protection check is a measured hardware interlock.

Both new handset programs ran as unprivileged, bounded CPU jobs. All fault injections and record substitutions were simulations. The two runs cover one handset, with no new AIE or GPU submissions, energy measurements or claims of scientific priority.

**Research record:** [RAW](ca_redteam_raw.md) · [NODES](ca_redteam_nodes.md) · [REFLECT](ca_redteam_reflect.md) · [TURBOCHARGER](ca_redteam_turbo.md)
