# Can ordinary chat preserve the qualification?

Baseline: `a1011bf` on the host, pinned Q4_0 generator and ColBERT,
CPU, two threads, 3,072 positions, greedy to EOG. Compare the same
requests with optional prompt notes. No changes to weights, decoding,
early stopping, answer substitution, verification policy or saved format.
The model still writes the entire response.

## Development

Use the 44 ordinary count questions in the [release replay](../transfer/REPRODUCE.md),
including the previously held 16. All 44 have been seen. Preserve the
archived judgments for byte-identical replies on the same question and
documents. For changed replies read the whole answer against the original
goal. Require the right unit, both limits for a range, fitted and possible
counts for an option, both numbers for a conflict, and an explicit
qualification when the total is unsupported. A contradiction anywhere
fails. The original product-list convention treats distinct alternatives
on one axis as an exhaustive list unless disputed. This assumption does
not extend to arbitrary prose.

Also replay the recorded parrot update with no retrieval. Start each
question from the same saved pair of statements. Require a correct answer
about the old and current names, without invented explanations. Distinguish
the original name from the last superseded name on a chain of updates.

## Separate checks

Freeze [additional pairs](pairs.jsonl) before implementing the change.
Run them after choosing the prompt format. They test values, names, order,
units and qualifications inside the proposed grammar. Each neighboring
pair changes one feature; count a pair only if both replies pass. These
are internal controls, not independent validation of English coverage.
Do not tune on their responses. Keep unsupported inputs, incomplete
contexts and contradictory or ambiguous histories as separate tests of
when the prompt builder must omit a note.

Use fresh indices with the original documents, memory off for counts.
Require JSON and concatenated stream text through `done` to agree, all
passage IDs to match, and a natural stop. For memory, restart with the
same V3 history and check the selected user statements, CLI output and
stored reply. Score note applicability separately from model output.
Report gains and losses separately. The goal is every case and pair,
zero unsupported notes and zero lost correct answers. A miss or a change
to unrelated answers precludes a claim of solved reliability. Keep
strict mode opt-in. No phone performance claim from host measurements.
