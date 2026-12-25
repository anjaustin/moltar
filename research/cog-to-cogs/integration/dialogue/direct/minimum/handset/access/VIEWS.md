# Follow-up: distinguish the current question from accumulated evidence

This is a new diagnostic after the [first intervention](results.json).
It improved the library reader from 68 to 77, but reading both copies
of a vote from the accumulated evidence still missed “favorite.” On
that question the lexical selector gave sentence 20 seven points from
prior questions and zero from the new one. Sentence 23 had five new
points. The lexical pair alone scored 85 in the preceding run.

## RAW

Keep the same inputs, training rule, compact checkpoint format and
scorer. Repeat the library lesson as a known example. For a separate
comparison, take the next five eligible training stories per source,
skipping the first five used in the preceding run. As before, use
each story's first one-unit pointer lesson alone. Include all 25,
including cases with no change. These are different training stories;
the 500 evaluation conversations are still familiar.

## NODES

Let `now` be the sentence features for the current question alone and
`live` those for the same question after the ordinary history update.
For a feature with two copies of learned contrast `w`, the previous
intervention scored `2w[live]`. Test `w[live] + w[now]`. If the
lexical selectors disagree, the positive and negative votes of a
binary contrast cancel on both nominated sentences. If they agree,
the votes reinforce each other. No past question or reply is deleted
from the live path. Only its generated answer enters private history.

## REFLECT

Train from blank on the Moto. Run the original compact reader, the
lexical-only intervention, all four pairs reading live evidence, and
all four pairs reading the first-turn copy from `now`. Position and
overlap are identical on both paths. For the original lesson also
switch the question-evidence and lexical fields separately. Keep
distance to the actual turn and all word choices under the same rule.
Commit every output before scoring, with natural completion.

Recheck the signed lexical contrast from all 24,681 isolated one-unit
pointer lessons. It is `1[lexical selected target] − 1[lexical selected
initial winner]`. A negative contrast favors ignoring the selector.
Do not use the sign to select lessons or choose a response.

## SYNTHESIZE

Check the primary pair and aggregate gains and losses against both
the original and the doubled live evidence. Verify all first turns,
the previous readouts and the new attention and opening decisions.
Distinguish repeated questions from independent observations.
