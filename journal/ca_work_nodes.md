# Work, evidence and hardware: dependencies

**[Questions](ca_work_raw.md) · [Model](ca_work_reflect.md)**

## Observations

1. Every occupied cell changes once that tick. Terminal orientations can change without affecting downstream logic.
2. A protected record cannot be visited after its write. A working copy in the previous learner can be visited repeatedly. **Tension with 1:** protecting the record does not eliminate the cost of a lookup.
3. The output has four possible meanings: yes, no, unresolved, inconsistent. **Dependency:** work comparisons require the complete response, including the two kinds of non-answer.
4. The earlier order experiment changed both the arrangement and the evidence seen by each physical pin. Equal survivor counts give no per-question guarantee.
5. The tree combines adjacent leaves. Any sender may be quiet, share a parent with another sender, or cause a previously quiet parent to fire.
6. Teaching consumes visits, memory and clock slots. **Tension with 5:** a shorter working path may never repay the activity needed to learn it.
7. An accelerator returning a whole field has a transfer cost even when most of that field is unchanged. A conventional mask already fits in one byte.
8. A conflicting second calibration proves a discrepancy. Without a fault bound it cannot identify the reliable source. **Tension with 2:** correction has to go somewhere new.

## Testable directions

9. Permute the physical pin labels and all incoming wires together. Score both layouts against a common logical transcript (3, 4).
10. Compare a per-event scheduler with a fixed scan and word operations. Charge for the input driver, include complete sessions and preserve the raw times (5–7).
11. Count the previously captured hardware transitions, including the readout interval and activity carried in from teaching (1, 2, 7).
12. Give a spare bank a decision derived from three completed calibrations, using delayed copies of observations. Audit all earlier banks through the final read (2, 3, 8).

The four questions require different tests: the cost law, the usable output, hardware execution and recovery can each succeed while another fails.
