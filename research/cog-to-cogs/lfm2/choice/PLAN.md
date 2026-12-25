# Can feedback teach a preference between completed answers?

## RAW

This is a new switch trained from blank. Preserve both existing CoQA
readers, the validation inputs, the full drafts, and the earlier
[supplied selector](../archive/whole.py). The 500 validation first
turns and their earlier results are already known. Treat them as
development data. Use only first turns throughout. No optimizer sees
validation results. Never alter a prompt or limit response length.

Use the two readers' commitments **before disclosure** on the first turn
of each of the 7,199 training conversations, in file order. Both readers
were still learning at the time. At validation use their final frozen
states. This train/validation difference can matter. Each side receives
one bit of external feedback for its complete normalized exact match.
A cycle is a failure and is ineligible for selection. Keep every failure.

The previous training logs contain 411 left-only and 341 right-only
successes, 389 joint hits and 6,058 joint misses. One or both paths
cycled on 127 first turns, including six with unequal rewards. Only 746
turns can train a preference between *two completed* alternatives.
Request ordinary frozen LFM2 drafts for precisely these training turns.
The reward difference is zero otherwise, or no decision exists. The
switch checks the feedback and completion bits to request training
observations. Nothing derived from an answer enters a prompt. This
shortcut is valid only for the difference objective. No training
accuracy or confidence estimate is inferred from the selected sample.

## NODES

Stream LFM2's complete draft into the previous word and punctuation
matcher. Inputs to the primary decision are just two bits: whether
the entire left and right candidates occur. Supply a bank of four
pairs of counters. Increment the winning side at the observed address
only on an eligible training comparison. After freezing, select the
side with the higher count, left on ties. Do not supply which kind of
match, if any, should win. Left is the span-trained reader. Right is
the answer-only reader.

Also train a single global preference, a length-only preference and
the joint rule with both match bits and the three possible relative
candidate lengths. These comprise 1, 3, 4 and 12 addresses. Use the
same exact-match updates in all four. The observation gate, matcher,
relative length, addressed learning, comparison and selection are
switch circuits. The driver presents token equality, candidate lengths,
end flags, grades and saved state. GEN never writes into source memory.

## REFLECT

For each address, let `L` and `R` count successes exclusive to each
side. Choosing right instead of left changes total exact matches by
`R − L`. The addresses are disjoint. Taking the larger count for each
address maximizes training exact matches in this finite rule family.
Enumerate all 16 match-only and 4,096 joint rules independently. Verify
the switch state, matched words, action and optimum. Check the request
circuit on all input patterns and use the literal switch simulator on
the arithmetic primitives. Replay generated controls against the
original validation record, without grading them during training.

Compare against each reader, both prior tie priorities, always taking
the shorter candidate (left on ties), reversed feedback, and every
nonidentity cyclic shift of the eligible **training rewards**. Separately
rotate the **validation drafts** through all 499 wrong pairings while
keeping the trained table fixed. Keep the comparison descriptive.

## SYNTHESIZE

Freeze the learned tables and all validation choices before reading the
validation answer column. Reuse the original single-reference normalized
exact and word F1 definitions, counting gains and losses and checking
the 465 stories absent verbatim from training separately. Report the
best possible validation count for each observation family in hindsight
and for either candidate. No selection can form a third answer or
establish that either candidate is supported by the passage.
