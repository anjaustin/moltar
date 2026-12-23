# Can changing a quoted answer establish support?

**RAW.** The independent reader returned no answers on the SQuAD 2.0
development set. The [sentence experiment](clauses.py) lost relevant
parts of some answers. Test a different hypothesis on that **exposed**
split: can the pinned generator propose an answer outside the grammar
and demonstrate that it depends on the cited text?

**NODES.** Take the 50 distinct paragraphs with lowest SHA-256 among
those containing at least one answerable and one unanswerable question.
Within each group take the lowest digest of question text, breaking
ties by question ID. Use both questions on the very same paragraph. The
two questions need not be paraphrases. Supply the entire paragraph to the
host CPU; no retrieval, history, answer key or task label in the prompt.
Use the same model, chat framing, greedy decoding and natural completion.
Request an exact quote or `UNKNOWN`. Freeze all selected IDs, source
and question hashes, code and binaries before inference.

**REFLECT.** An explicit `UNKNOWN` is a qualification. Other text is
eligible as a proposed span only when it occurs exactly once, verbatim
at word boundaries within a single sentence, contains a letter or digit, and
does not already occur in the question (case insensitive). Run three
new isolated requests on every eligible span. Replace it by `Velorin`
and `Neraval` separately. Then delete the sentence containing it, with
sentence boundaries defined by `.`, `!` or `?` followed by whitespace
or end of text. Keep all other sentences. Require the corresponding
literal replacement on both edits and `UNKNOWN` on deletion. Do not
retry, trim punctuation or fix the answers. Preserve every sample.
Repeat the first two original cases with sanitizers.

**SYNTHESIZE.** Score original answers, the verbatim-span test, both
substitutions together, and all three controls. Only an original
`UNKNOWN` on an unanswerable question or a complete exact reference on
an answerable one earns credit. Report normalized matches separately.
Count wrong approvals on impossible questions, withheld correct quotes
and joint successes by paragraph. Require all 100 and all 50 pairs,
zero unsupported approvals and zero lost correct answers. These are
string tests with human reference answers; record misses even if a
human might accept a paraphrase. The controls measure dependence and
can fail if another sentence also answers the question. They never
certify meaning by themselves. Keep the experiment outside chat.
