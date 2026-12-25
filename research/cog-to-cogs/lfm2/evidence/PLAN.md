# A passage answer that survives a change of draft

## RAW

Keep the original [host system and challenges](../redteam/README.md) at
`d7771abcf5bc6a26f41b8ac3ba1bd19c51d41627`. Both validation panels are
exposed. The 64 losses without a correct reader or shared interval
motivated the design. Their indices, pairing, answers and passage
extension boundaries are forbidden as model inputs. No production
changes. No test split. No answer generation limit.

Use the official Stanford CoQA train stream in file order. Reserve the
last 1,439 conversations for learning arbitration. Train a new passage
scorer on the first 5,760 first turns, regardless of either reader's
performance. Keep these weights frozen through arbitration and evaluation.
For arbitration, replicate the old readers, preferences and interval
bank using only the prefix. Train the readers on all prefix turns. Reuse
the old prefix training commitments and their corresponding completed
drafts for the old preference and interval training rules. Check prefix
reader commitments against the original run.

Collect ordinary, unmodified LFM2 drafts for every last-block first
question independent of reader success, except the previously recorded
context failure 6734; leave its separate recovery untouched. Verify
overlapping completed drafts. No partial answers. Record any failures.
Reproduce the old installed combination on validation with its exact
original checkpoints, always using a single question and its own passage.

## NODES

Let each nonempty contiguous passage interval have a signed potential.
Use trainable endpoint scores from local words, case/character classes,
question positions and overlap, sentence structure and location; add
terms for span length, question overlap, endpoint shapes and crossing
sentence boundaries. No externally chosen answer length, document
truncation, token blacklist or hand-selected answer types. Resolve ties
by earliest start then shortest interval. Keep the complete score field
independent of GEN, the readers and their learned states. Teach with the
literal training answer after prediction, preferring a matching occurrence
in the supplied training rationale. No update where no literal occurrence
exists. Use a single pass of signed mistake pulses and sum the post-turn
snapshots. Save the unmodified independent answer before arbitration.

On a literal disagreement, let switches learn whether to accept the MEM
answer or the incumbent. Give one counter pair to each combination of:
incumbent came from the phrase bank, MEM occurs in the draft, MEM lead
over the second interval above the training median, and MEM lead over
the best occurrence of the incumbent above the training median (absent
counts as far). Use upper medians of disagreement rows, excluding absent
incumbents from the second median. No validation-derived thresholds.
Count only unequal whole-answer training rewards. Strictly more MEM
wins are required to switch. Agreements keep the incumbent.

## REFLECT

Verify the entire score field under draft exchange for all 787 pairs
in both directions, fixing the passage and question. Require identical
scores, membership and winner. Test that the downstream choice can
still depend on the draft. Check circuit decisions against scalar
arithmetic. Preserve all conditions: incumbent, independent MEM, learned
decision, global preference, reversed credit, MEM only on omission by
GEN and a disconnected question at MEM. Test correct-answer rank as a
diagnostic. Hindsight bounds never choose a delivered answer.

## SYNTHESIZE

Seal predictions before grading. Count exact and F1 on all 500 CoQA
first turns and all 1,787 AddOneSent rows. Compare exact on **both**
sides of each of the 787 pairs. Track all 189 incumbent paired successes,
113 broken answers and especially the 64 previously unreachable ones.
Separate retaining a candidate, proposing it, emitting it and getting
both sides right. The strict goal is at least one newly correct pair
from those 64 with zero prior paired successes lost. Any loss defeats
preservation. Report the net change and compare with the earlier
197-pair passage filter independently. Keep originals, failures, labels,
models and raw text local. Release compact evidence and offline checks.
