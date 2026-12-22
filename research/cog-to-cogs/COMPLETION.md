# P0 follow-up: When is the answer complete?

The [verb experiment](VERB.md) suggested that later text can spoil an otherwise successful answer. In that set we scored first sentences after seeing the full responses. Here we freeze the inputs, rules and scoring procedure before collecting fresh responses. This is a passive test: generate every response in full, then consider only information available at each candidate ending.

## Inputs and predictions

Use the three new families and [rules in completion.py](completion.py). For each family ask about two totals, each with an unrelated count two below and two above the total. For each of those four passage pairs, also ask a two-part question requiring the total and a subgroup. Add five challenges per family: a missing operand, incompatible reports, a change over time, a package-to-individual conversion and a retracted count. This gives 12 direct, 12 two-part and 15 challenge cases. Keep the [verb study](VERB.md) settings, including verified two-passage retrieval, observer checks, an empty V3 session, no arithmetic note and the conditional single-token substitution. Include every case, even if its opening stays unchanged.

**Primary test:** on direct questions, the scope rule below should preserve more correct answers than it loses relative to the full answer, when applied to the verb intervention. Require both an improvement on these 12 cases and zero correct-to-incorrect changes on the other 27. Compare with unmodified greedy generation on exactly the same cases. Record how often the rule can actually shorten a two-part or challenge answer. A rule that always defers on those cases has no demonstrated ability to decide when their answers are complete.

**Secondary tests:** Does the verb change still improve first sentences relative to greedy generation? Does it still hurt full responses? Does the stop token in the model's five highest scores provide a useful signal? Report both directions of change, unsupported assertions, incomplete answers and the two-part and challenge outcomes separately. Check whether the evidence order changes for a paired question. Do not pool the counts with earlier studies.

## Candidate endings

Compare four policies for each generation. Always include the full reply as a fallback. At each text token ending in `.`, `?` or `!`, record the prefix through that token and the two decisions below. No lookahead into subsequent text. Count actual further text tokens, excluding the sampled stop token. These are offline comparisons; they establish neither live latency savings nor streaming safety.

1. **Full:** return the original answer.
2. **First:** select the first such ending.
3. **Stop in five:** select the earliest ending where `<|im_end|>` (ID 7) is among the five highest next-token scores, before the next token is selected. No evidence check.
4. **Scope:** select the earliest ending naming the subject and stating an integer followed by the unqualified requested noun. Require a single direct count question and one explicit passage combining two numbered groups of that noun, with neither subject nor noun in the other passage. This narrow rule checks form and scope. It does no arithmetic and may accept false claims. It receives only the question, passages and generated prefix.

## Review

Present the first candidate of every response together, followed by the second candidates and so on. Within each batch deduplicate by case and exact bytes, hide arm, policy, scores, continuation and full-answer status. Lock each batch before reading the next. A single reviewer can recognize related answers or infer the arm from wording. Review each prefix as if it were the entire answer.

Require all requested counts, correct units and no unsupported factual assertion or calculation. For two-part questions both quantities must be explicit; listing the subgroup with its label suffices. For missing or conflicting evidence require explicit insufficiency or disagreement without choosing an unsupported number. Accept a correct current count where one source explicitly retracts another. Grade any unsupported claim `wrong`, even if followed by a correction. Use `missing` for a partial answer with no false assertion, `ambiguous` for unresolved wording, `refusal` for an unnecessary refusal and `pass` for a supported complete answer. Record all decisions before comparing outcomes.
