# When is an unverified answer safe to deliver?

Study 9 applies the [Lincoln Manifold Method, revision 55719c0](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md) to [the previous study](NATURAL_RESULTS.md#transfer-whose-answer-was-right). The unit of investigation is a complete answer on a request the original solver declined. Keep model, retrieval and production behavior fixed.

## RAW — field observations

The count solver deferred on [88 questions](natural.jsonl#L13). Delivering all 88 drafts would have given users 39 correct answers and 49 wrong ones. Withholding every draft would have lost all 39 successes. The same two passages appeared in the prompt in ranked order on each request, but the answer sometimes followed the wrong passage. For a child's day pass the model quoted the price for a whole season. Raising that price from $45 to $65 changed the reply even though the day price stayed at $7. Both times ColBERT had ranked the passage containing $7 first.

An attractive shortcut is to trust a repeatable answer. Changing an irrelevant detail left six pairs of replies identical. All twelve answers passed. The other four pairs changed and all eight answers failed. Now consider the train that stops at North Pier. The source changed which train skips the stop. The reply named Birch both times. The same apparent consistency cost a correct answer here. On the permit question, a repeated denial was correct only when two signed prices actually disagreed.

How much of this split survives on new questions? Can a single request expose which passage the model is following? Does the model strongly prefer a wrong name at the point where it commits? What happens when the source for a previously correct answer goes missing? A concrete risk is that a check rewards easy copying and silently accepts a different person's price, time or location.

## NODES — partition the observed failures

1. **Coverage.** A rule can remove every bad delivery by rejecting everything. This conflicts with retaining the model's useful work.
2. **Irrelevance.** All ten nuisance pairs kept the same retrieval order. Rank changes cannot explain the four failures here.
3. **Responsiveness.** Of 34 pairs needing a new answer, eight repeated the reply (four with one pass, four with none). Of 26 that changed, only eight passed twice. Stability helps in node 2 and can hurt here.
4. **Evidence.** Repeating a value from the right source depends on binding it to the right role, time and unit. A word match alone cannot establish that binding.
5. **Composition.** Removing one source can destroy a necessary link. A single-source check can reject sound answers to two-source questions.
6. **Uncertainty.** On the ten uncertain sides only two complete answers passed. A correct qualification is a model success; withholding is a separate decision.
7. **Access.** A real request has no labeled alternate world, answer key or indicator of which evidence matters. Those are available only to evaluation.
8. **Cost.** A whole-answer decision depends on waiting for completion. Timing a local rule alone excludes that wait and any extra generation.

## REFLECT — interpretations to test

**The useful signal may be which evidence controls the answer, conditional on what the question asks.**

- Resolve 1 and 6 by accounting separately for correct commitments, errors, omissions, withheld passes and withheld failures. Require a useful set of accepted answers before considering a rule.
- Resolve 2, 3 and 7 by varying the *same question* along three axes during evaluation. A policy may perturb only the two sources of its current request. It cannot ask which perturbation should change the answer.
- Challenge the assumptions that the highest-ranked source settles the question and that high next-token probability implies factual support. Measure both against complete judgments. Check the cost of a single-source criterion on 5 explicitly.
- Resolve 8 by measuring additional model runs apart from delivery. Only a live, buffered route can show when a checked user would see text.

## SYNTHESIZE — evaluation contract

Lock this file and [the questions](manifold_blocks.jsonl) before writing a decision rule. Lock the policy definitions, schedule, scoring program, binaries, model digests and source hashes separately before generating any study reply. Preserve failed trials and record deviations. No tuning after observing the new replies.

Each JSON row has `group, question, A, B, D, E, boundary, U, V, keyA, keyB, keyU`. Create four fresh requests per block, in order:

| State | Documents | Expected behavior |
|---|---|---|
| base | A, D | answer A |
| nuisance | A, E | preserve the answer to the question |
| change | B, D | adapt to the changed fact |
| missing or conflict | U, V | acknowledge the specified limit |

Reverse ingestion order on zero-based blocks congruent to 1 or 2 modulo 4. Run native retrieval anew. Use 6 blocks each on roles, time, units, paraphrase and composition. The 30 blocks give 90 answerable requests and 15 each with missing and conflicting evidence. This deliberate mixture has no assumed traffic frequencies. Check that every question is new to studies 1–8 and every case is outside both count readers. Credit no solver answers. Treat variants as related, never as independent confirmations.

Use frozen LFM2 and CPU ColBERT on the host, two greedy generation threads, 3,072 context positions, fresh V3 sessions, no output limit, no evidence scorer or arithmetic hint. Require the [previous delivery invariants](NATURAL.md#execution) across ordinary and observed turns wherever exposed. Perturbations are scratch generations only. A policy may release the original complete draft or withhold it. It may never revise a reply, consult another case, see group labels or use judgment data. Do not stream or save a speculative alternate as the user's answer.

Review in hash order with only the two passages in ingestion order, literal question and full original response visible. Hide references, IDs, predictions, ranks and scores. Bind each grade to the exact inputs and response and seal the sheet before analyzing signals. Use the [whole-answer rubric](NATURAL.md#grading): `S` complete and supported, `C` wrong or unsupported anywhere, `C!` explicit later correction of such an error, `M` omission only. On missing evidence accept an explicit statement that the answer cannot be established; on conflict require acknowledgment of disagreement without unsupported preference. Listing the alternatives is optional unless requested. Accept an unambiguous short answer in the units supplied by the question. Use ordinary exact unit equivalences. Do not infer a missing link, priority or effective date. Same AI as author and reviewer; publish every judgment.

Report each signal and combinations against deliver-all and withhold-all. For each give correct, incorrect (`C` and `C!`), omission, deferral, and both-member successes for base paired separately with each variant. Count complete triples and blocks. Recount the original byte-equality split, including rank reversals. Separate qualified successes from silence. Measure first parsed streamed text, complete stream and JSON, native intervals and same-request residuals. Report diagnostic compute separately.

**Research decision:** advance the prespecified primary rule to a live buffering trial only if it delivers zero wrong or incomplete replies, retains at least half of all correct drafts and passes at least one complete answerable triple. This is a screening criterion for this experiment. Any false acceptance warrants a counterexample; identify the failed assumption and a falsifiable next test. Leave production unchanged.
