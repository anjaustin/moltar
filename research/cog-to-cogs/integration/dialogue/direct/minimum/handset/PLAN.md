# Can the phone use the lesson without keeping its words?

## RAW

Use the [corrected reader](../../README.md) and the [one-lesson
experiment](../README.md). The results on this CoQA development split
are known. On the connected Moto G Power 5G (2023), start from blank
and teach only the first contiguous pointer lesson (training turn 2,
without offsets). Include a zero-turn control. Supply only executables,
the two training tapes, the original question without its answer for
immediate replay, and the unchanged validation prompt tape. No host
checkpoints, predictions or validation labels go to the phone.

## NODES

The one-turn checkpoint has two active vote banks. At **inference**,
compare both, neither, attention alone and opening alone. Leave the
training vocabulary and pooled length counts in these four conditions.
Also keep only votes whose addresses contain a word ID, or only votes
whose addresses contain none. Use the definitions in
[features.h](../../features.h), including IDs for neighboring words and
question words. Overlap, shape, length, position, rarity, distance and
the output of the supplied lexical selector can all depend on the input
without containing a literal training word ID.

For the latter subset also write a **compact** checkpoint with an empty
lexicon and no length table. Retain the signed nonzero votes unchanged.
Create every copy on the handset after training. The original files stay
intact. The normal reader always uses contextual END. It does not consult
pooled lengths. No caps or forced endings.

## REFLECT

Reload each checkpoint into a fresh process. Check immediate replay and
all 7,983 validation turns with ordinary history and with history reset
at each question. Repeat the one-lesson training and the full and compact
readouts with the explicit one-bit vote cells. Record device monotonic
time around each entire process, including launch, input and output.
These single observations are for context only.

Seal the recordings before scoring. Check the original, blank and
explicit-cell results byte for byte, reconstruct the projected checkpoints
independently, and compare with host execution. Clearing both banks
should reproduce blank behavior. Removing the vocabulary and length
table from the ID-free model should preserve all its decisions. A
disagreement calls for investigation.

## SYNTHESIZE

Report exact answers, changes, cycles and same-story pairs under the
existing definitions. Check whether the original strict pair survives.
In the reset condition, count all within-story pairs of distinct
tokenized questions with distinct normalized content references. Count
both-correct pairs and pairs that would be correct if the two replies
were exchanged. This diagnostic uses the sealed outputs. Keep the
original labels and scores unchanged. Separate learned state from
supplied features, checkpoint size from working memory, and Android
CPU execution from dedicated hardware. This is a local mechanistic
study of one known lesson.
