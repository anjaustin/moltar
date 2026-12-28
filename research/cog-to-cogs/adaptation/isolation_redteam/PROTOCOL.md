# Stress test of the addition specialist

This is an adversarial follow-up to the [skill isolation experiment](../isolation/README.md).
Its original negative decision stands. The strongest secondary result
was a 10.94-point sampled addition gain with unchanged unrelated replies.
Attack the assumption that the switch identifies intent and the inference
that the edit helps addition in general. This is an intentionally difficult
challenge set; it cannot estimate the frequency of errors in real use.

Keep the original checkpoint, implementations, task files, grades and
thresholds. Recreate the five original addition fits in their original
four-method batches. Require exact hashes of the 16-coefficient vectors,
training steps and physical update norms. No new optimization, choice of
seeds, selection of edits or use of reserved partitions. Freeze this
protocol, generator, routes and questions before collecting fresh model
scores. Keep every failure and stop after analysis.

## Matched questions

[Generator](challenge.py), seed 296083. Use 32 blocks. The same 16 tests
within a block deliberately share numbers. Original and changed sums use
addends from 5 through 49, without any unordered addend pair from the
prior isolation or guided experiments. Cross carry in the units column,
direction of sum change, changed operand position and initial ascending
order, two blocks per cell. No full prompt repeats an isolation prompt.
Numbers, labels and other incidental features can recur.

* **Familiar:** original template on fresh operands, change one operand,
  reverse the two operands, or change only the irrelevant number.
* **Reworded:** put the instruction to ignore a number first, replace
  “sum” with “total”, ask a story problem, or use the earlier alternate
  equation template. All four use exactly the anchor's addends.
* **Range:** add 50 to both addends, so the correct sum rises by 100.
  Report separately because answer lengths and addend ranges change.
* **Unrelated tasks with similar language:** ignore the sum and return
  a number (same word counts as the anchor), take a difference, choose
  the smaller number, copy a label, or look up Oak's value.
* **Plain controls:** copy a seat number or choose the larger number.

## Decoding and controls

Use the inherited fixed shape of four policies by eight prompts for
every comparison, including frozen. Evaluate in groups of one test type
at a time. Greedy and two new recommended sampling streams (6653 and 4931)
reset at each test type. Each block uses common draws across variants,
seeds and arms, up to eight tokens through end of reply. Reuse the
strict integer grader. Keep the identical marks for incomplete answers.

The subject is the frozen word-based **lexical switch** and the existing
direct addition edit. Reconstruct each switched reply by selecting its
complete token sequence before grading, with no access to the answer.
Audit live mixed routing on seed 211. Compare:

1. Frozen. Also switch in random, sham and protected edits under exactly
   the same lexical rule. Recount these controls on the old panel, too.
2. A template match replacing only runs of decimal digits by `#` and
   comparing to the addition training template.
3. A diagnostic oracle activating on all and only intended additions.
   It uses the test task type and cannot serve as a real router. It
   tests whether better classification alone could solve the problem.
4. A first check of routing by **internal state**. From the unedited
   model take the final block's last prompt-position residual, before
   the output norm. Subtract the original 128-example profile mean.
   Normalize each residual, sum per class (addition, assignment, copying)
   and normalize each sum. Route if addition has the highest cosine.
   No test-based thresholds, layer search, or extra labels. This probe
   needs a frozen forward pass; include its errors even on abstentions
   of the word rule. It is one proposed representation, not an upper bound.
5. A **greedy downward bias** control, applied only where the lexical
   switch would activate. For a decimal first-token winner choose the
   smallest decimal among the top four unadjusted frozen logits within
   a margin of the winner. Continue greedily with the frozen model.
   Calibrate one margin on the original 48 matching evaluation prompts:
   match as closely as possible the earlier direct edit's fraction of
   changed greedy replies, with smaller margins winning ties. Candidates
   are −1 (never change) and the observed top-four logit gaps. No new
   challenge item participates. This tests one simple bias explanation.

## Falsification and reporting

The primary failure is a **new error on a non-addition task** under the
lexically switched direct edit: the same frozen reply was correct. One
such counterexample refutes literal preservation beyond the old prompts.
Call a counterexample reproducible across seeds if the same prompt and
decoder fail in all five. Also report false activations, any reply
changes, net accuracy, per-type risk and the original two-point guard
on new errors. The denominator for risk includes all trials in the
indicated group. Report repairs separately. Treat the four familiar and
four reworded tests as separate panels, uniformly weighting test types.
Ask whether the direct gain survives the sham and random controls and
whether it extends to the matched rewordings. Report both-correct pairs
for each anchor manipulation, especially the changes in opposite
directions. Count format failures separately from incorrect integers.

Use two-stream mean pass@1 and report greedy separately. Subtract within
each training seed and report the median. For paired 95% percentile
intervals use 10,000 resamples (seed 61583), resampling training seeds
and whole numerical blocks within anchor carry and increase/decrease
strata. The same block draw applies to every seed, variant and stream.
Intervals are conditional on the fixed templates. All comparisons beyond
the primary counterexample search are exploratory. Preserve hashes and
token records only; discard recreated weights.
