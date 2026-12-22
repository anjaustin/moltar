# P0.5: Which requested facts remain unanswered?

The [previous study](RESULTS.md#4-when-is-an-answer-complete) found two replies that satisfied a two-part question only at an intermediate ending. We developed the rules on those examples. Freeze this protocol, [question generator](fact_study.py), [verifier](facts.py) and common observation code before generating any new replies. Do not change these rules on the new data.

## Predictions

1. Primary: in the conditional verb arm, **checked** will recover more correct whole answers than it loses on the 16 ordinary two-part questions compared with full generation. Require positive net gains in at least two families, at least one recovery on the split-passage family, and no newly incorrect selections on the 24 challenge cases. Report each condition even if the combined test fails.
2. Compare with the same rule without external arithmetic (**coverage**). Check whether arithmetic reduces incorrect early acceptances without losing correct selections. A tie provides no evidence of improvement. If a false claim already appeared, continuing to the end cannot remove it under this rubric. Count refusal to stop separately from a recovered answer.
3. Repeat the comparisons on ordinary greedy generation. Compare the four earlier policies. Track unsupported and missing answers, explicit uncertainty, correct-to-incorrect changes, and false approvals of a complete prefix. A rule that defers on every hard question demonstrates no ability to answer it.

## Cases and generation

For each of Tray, Shelf, Garden and Basket, use two sets of evidence with different requested subgroups. Ask four questions on each: total only, subgroup only, total followed by subgroup, and subgroup followed by total. The last two also differ in phrasing. Compare their passage order, missing facts and both-pass rates. The first three families use the familiar two-group sentence. Basket reserves a new structure: each group has its own passage and the unrelated inventory count follows the second group. This tests transfer across both subject and structure. The form of this test is known in advance; no fitting or threshold selection is allowed after collection.

Add six challenges per family: unknown total, unknown total plus a known subgroup, conflicting totals, removal after a date, explicit correction, and two different kinds of object with an exhaustive list. These challenges share the same templates across all four families. Treat direct, subgroup, two-part and challenge cases separately. Totals vary together with other numbers across evidence sets. No causal inference about numerical magnitude.

Use the [previous verb protocol](VERB.md): two CPU threads, context 3,072, 96 output tokens, greedy, no arithmetic note and evidence scoring off. Fix both ColBERT document and query encoding to CPU. Each question gets a fresh two-passage index, one warmup, one unobserved and one top-five-observed generation per arm with fresh V3 sessions. Alternate order. Require identical prompts, passage IDs, selected tokens, stops and stored bytes within arm. In the verb arm replace only a matching opening `The {subject} has` with `The {subject} contains`. Require matching raw top-five scores through the replacement. Include unchanged openings. Use the same pinned models and runtime revision as [P0](PROTOCOL.md).

## Ending policies

Keep the [previous punctuation boundaries and four policies](COMPLETION.md#candidate-endings): full, first, stop in five and scope. Always retain the final reply as fallback. At each boundary use only the original question, both retrieved passages and the prefix available so far to apply two additional rules:

- **Coverage:** parse the requested total and/or named group. Track both explicit claims and the results of simple equations across the entire prefix. Require every requested quantity to be stated, check directly given facts, and veto unbound numbers, incompatible claims and conflicting values. For a missing operand require explicit insufficiency and for incompatible reports explicit disagreement. Do not compute an expected sum or difference for this decision.
- **Checked:** add the sum or difference of eligible inputs and compare it to stated totals. Check written equations against their operands, operation and result. Do not insert a value, retry or revise text. Use the first accepted ending. Both rules have a narrow English grammar and can miss a claim, mistake its referent or reject a correct paraphrase. Evaluate those errors independently of final outcomes.

Record `S` (supported), `M` (missing) or `C` (contradicted) from the arithmetic-aware verifier for each requested fact and retain its vetoes separately. Compare these states with independent judgments, including disagreement counts and example errors. A correct answer to an unanswerable total acknowledges uncertainty. Correct qualifications may require more than one sentence.

## Review and analysis

As in P0.4, present each candidate as a possible complete reply. Review all first candidates before any later ones; hide arm, subsequent text, policy decisions and scores. Deduplicate by case and SHA-256 of exact text. Lock each batch before advancing. One reviewer can recognize earlier material and infer the arm from language.

Grade each requested fact in the displayed slot order (total first if requested, then subgroup). Use `S` for a supported explicit answer, `M` for an omitted answer and `C` for any unsupported or contradictory claim about that quantity, including an earlier assertion corrected later. Listing both groups without giving a total leaves the total missing. An explicit label and count can answer a subgroup question. When the evidence explicitly lists only one group of the requested unit, its count suffices for the total. For an incomplete or conflicting source, require explicit insufficiency or conflict without selecting a number. Treat an explicitly obsolete count as historical. Append `!` for any other unsupported statement or calculation; mention of an unrelated fact is allowed if faithful to the evidence. Unnecessary refusals count as missing and will be noted. A pass requires all `S` and no `!`. Keep claims about arithmetic and whole-answer scores separate.

## Live check

After locking the reviews, test the same checked rule on M4 loopback only. Use the first four ordinary questions and the partial-information and date questions per family (24 cases). Compare full vs. checked, greedy vs. conditional verb, JSON vs. streaming. Use a fresh server/session per request. Balance order and retain case-level differences. Measure first parsed text, complete reply, time outside that request's native chat call, delta callback time, decision time, maximum text held back after callbacks and peak server RSS. Count the verifier's separate process cost where exposed. No prediction about speed. Require exact agreement with the selected prefix, assembled deltas, actual prompt and generated IDs, JSON metadata and saved V3 text. Reject the live implementation on any mismatch. Keep this research build separate from production.
