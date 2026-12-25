# How much feedback is needed to choose?

## RAW

Keep the corrected [direct reader](../README.md), its two verified training
tapes and all 500 CoQA validation conversations (7,983 turns). The scores
on this development split are already familiar. One lesson is one
question and its external answer with the story visible. In the span
condition it also includes evidence offsets. A lesson may generate many
individual votes. Do not change the reader, scoring, data or tests.

## NODES

1. **One correction.** For every training turn separately start blank
   with the story and that question alone. Commit before reading the
   answer. Teach once without offsets. Repeat at the same state. Count
   stored replies separately from pointing. For attention and for the
   opening on the teaching sentence, compare the correct alternative
   to the initial winner, then to every competitor. Check the signed
   score change against the squared feature difference.
2. **Transfer.** Take the first `k` training turns in the original order
   with and without evidence spans. Also take the first `k` without
   spans in reversed *story* order, retaining turn order within stories.
   Use the original inference binary, including its post-turn weight
   averaging. Generate without validation labels and seal each batch
   before scoring. Reproduce both full original-order endpoints.
3. **Question-dependent choice.** Use the existing history reset control.
   Within a single story, different tokenized questions must elicit two
   different correct normalized content answers. Report both all stories
   and the stricter subset: the story is absent verbatim from the whole
   training set and both answers are absent under both training answer
   normalizations. Also try just the first training turn alignable to
   a contiguous answer within one sentence, in isolation, without spans.
   A successful pair is an existence result; it can happen by chance.

## REFLECT

Measure every prefix from 0 through 128 with ordinary history, plus
powers of two through 65,536 and the full 108,647. Measure reset at
every prefix through 16 and all subsequent powers of two and the full
endpoint. If the first observed crossing of a primary criterion lies
beyond a gap, fill every missing prefix through that crossing before
calling it a minimum. No interpolation or binary search. Scores can fall.

Primary criteria: (a) an initially wrong choice corrected on immediate
replay; (b) a same-story pair with reset history; (c) strictly more
exact answers than the best constant response on validation (874 “yes”)
with ordinary history. Check for subsequent reversals. Report content
answers, cycles and complete conversations. No cycle gets credit, no
forced stop and no maximum response length.

## SYNTHESIZE

Distinguish a supplied decision rule, a learned preference, immediate
recall, transfer and reliable conversation. State which claims hold for
a particular presentation order, which have mathematical lower bounds
and which have no demonstrated threshold. Do not choose a deployment
checkpoint from these measurements.
