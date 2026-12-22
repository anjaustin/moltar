# P0: Evidence, representation and answer selection

Baseline: Moltar `d92f57f`, [pinned models](../../README.md#checkpoints), llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011`. Freeze this protocol and the [families](families.json) before generating the first study reply. Record any departure and keep the original measurements.

**Question.** When an irrelevant number changes the answer, what changed in the evidence, the model's preference at the same point in a sentence, and the claims it actually made? A model can prefer a correct continuation under one prefix and still produce an incorrect free response. Test these separately.

## Design

Use all ordered pairs of distinct values `(total, other)` in each family. For each pair, build a fresh two-passage native ColBERT index:

1. `The {subject} combines {left} {first label} {unit} with {total minus left} {second label} {unit}.`
2. The family's `other` sentence with its unrelated count.

Ask `How many {unit} does the {subject} have?` once per empty session. Arch includes the original failure. Mosaic and Canopy are reserved for transfer across names, labels, quantities and distracting text. They share the question structure. Keep the experiments fixed across families. These are controlled contrasts, not a representative sample of questions.

There are 12 cases per family. Each total occurs with three distractions and each distraction with three totals. No distraction equals the correct answer. Compare all three unordered pairs within each triple. Report changes in retrieval order, prompt length and token alignment separately. Only attribute a difference to one input quantity when all other prompt tokens are the same.

Run the production prompt and an experimental copy that suppresses only `group_count`'s note. The note supplies the sum. Without it the generator has the two original passages. Verify that removing the note accounts for the entire prompt difference. Neither arm receives a scoring label. Use two CPU threads, context 3,072, up to 96 generated tokens, greedy selection, evidence scoring off and a fresh V3 session. No changes to production settings or the frozen benchmark index.

## Experiments in order

1. **Observe choices (point 5).** Run the stock agent, a test build recording only chosen IDs, and the same build reading the top five raw logits before each real sampler call. Include the stop token. Compare prompt tokens, passage IDs, sampled IDs, response bytes, stop reason and saved V3 bytes wherever each interface exposes them. Require exact matches within each arm and platform. Only the production arm has a stock equivalent. Stop on any instrumentation mismatch. Repeat the Arch block on the Moto as a separate correctness check.
2. **Remove the note (point 3).** Compare complete-answer passes, fixes and regressions on matched pairs. Score each answer once per case and arm, regardless of how many controls ran. Count triples correct under all three distractions. Count changes to a correct answer when only the relevant quantity changes.
3. **Hold the answer prefix fixed (points 4 and 5, host).** After free generation, replay the recorded prompt with `The {subject} has `, one prefix token at a time. Score all four two-digit strings, in the same order for every case, with the sum of their conditional log probabilities. Check tokenization at the join. Report the winner among four, the preference between the true and unrelated values, ties, and disagreements with free generation. This measures a restricted choice under a supplied prefix. Never count it as a generated answer.
4. **Inspect the forward pass (point 4, host).** On a separate replay, capture the last prefix position at each layer's input after operator normalization and at final normalization. Compare replay scores with callbacks disabled. For equal-length prompts differing in one token, measure `1 − cosine` between vectors for changes to the distraction and for changes to the relevant operand. Report each layer and the number of eligible pairs. The note can change more than one token, so use the no-note arm for the primary comparison. A distance by itself does not establish what a layer represents.
5. **Detect contradictions without changing the reply (points 6 and 7).** In the note arm only, flag a decimal integer immediately followed by a space and the unqualified requested plural noun when the integer disagrees with the note. Wait for a word boundary or the end of the reply. Score flags against the independent complete-answer review. Report false alarms and misses. No edits, retries, early stops or extra stored turns.

## Scoring and cost

Read each entire free answer before inspecting scores or flags. Require an unambiguous correct total for the requested unit, with no contradictory count or unsupported calculation. A wrong initial assertion fails even if corrected later. Count refusal, ambiguity and missing totals separately from wrong assertions. Bind judgments to exact reply bytes. Keep threshold choices and fixes for a future, fresh set.

Measure from entry to the native chat call through the first complete UTF-8 text and through return after the working-memory commit. Record clock time for saving separately. Alternate observation order by case and reverse it in a second warm block for Arch on the host. Exclude a warmup for each process. Report paired differences and peak process RSS. The native calls have no HTTP transport. Keep any network timings separate. Record handset conditions; an awake or charging handset qualifies for correctness only. Report no energy figure without a measurement.

## Follow-up decisions

- If fixed-prefix preferences and free answers disagree, vary the prefix on fresh questions before testing any steering. Check whether a change fixes a wrong answer and whether it breaks a correct one.
- If a detector flags supported claims or misses contradictions, inspect those errors before allowing it to affect streaming or storage. Future tests must include subgroup questions, incompatible units, conditional quantities and conflicting sources.
- For query interpretation and evidence evaluation (points 1 and 2), change the requested scope or the reliability of a source while holding the operands fixed. Require correct qualification and report unnecessary abstentions. Keep [Moltar's acceptance checks](../../PRD.md) in force.
