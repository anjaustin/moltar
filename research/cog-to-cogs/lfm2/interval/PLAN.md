# Can the fabric learn to make a missing answer?

## RAW

Keep the earlier [choice study](../choice/PLAN.md), both CoQA readers
and LFM2 frozen. Use the complete, ordinary drafts already generated
for CoQA (revision `0d9e9952f1ef6e5415492d3d84b5873259137e3c`). Use
the 745 completed training drafts from that study in training order.
Keep the excluded context failure at index 6734 on file. No more model
calls, prompt edits, reply trimming or new questions. This sample is
biased: the previous readers had to have disagreed in exact reward.
This condition is **not** imposed on the 500 validation first turns.
Those questions, references and previous results have all been exposed
in development. No test split.

The previous availability diagnostic counted 212/358 double misses with
an exact phrase in common. Among the 745 training drafts, 496 have a
shared interval matching the literal tokenized answer; 530 have one
after scoring normalization. Train on literal token equality only.

## NODES

MEM presents one posting mask per word, marking its positions in the
unchanged passage. Scan GEN's complete draft, including punctuation.
From each starting position, shift the active mask by one and intersect
it with the next word's postings. The live bits are exactly the ends of
occurrences of the growing interval. Once empty, every extension is
empty. Score every nonempty interval that survives, including intervals
strictly inside a longer shared phrase. No vocabulary of answer types,
maximum phrase length or list of acceptable words.

Use the dialogue reader's signed, time-averaged mistake update in a
new bank, initially zero. Each candidate presents categorical features:
question opening words, boundary words, neighboring words, character
classes, position, length, question overlap, and whether the interval
can extend. Supply the feature wiring. Learn the vote of each feature.
The highest sum wins. Ties go to earlier draft start, then shorter
length. After choosing, disclose the training answer. If an exact
sequence was available and the winner was wrong, add the first exact
candidate's features and subtract the winner's. Otherwise do nothing.
Save the sum of the post-update snapshots. No validation updates.

**Primary output:** if either complete reader answer occurs in GEN,
keep the [joint preference](../choice/bounds/observed.json). Otherwise
emit the learned shared interval if one exists, keeping the earlier
preference when the pool is empty. This fallback rule is supplied.
Report the shared interval alone as well. It receives no reader answer
or reader grade. Commit all outputs before opening validation labels.

## REFLECT

Use the original switch cells for posts, decision, addition and updates,
and independently replay the entire stream with scalar arithmetic and
literal substring membership. Check training choices, update counts,
frozen weights and every validation interval. Check that the earlier
joint output still scores 133. Compare blank votes, longest shared
phrase, reversed updates, masking source membership (all draft
intervals), maximal shared runs only, and substituting the next complete
draft cyclically, including its reader match bits. Withhold each whole
CoQA source from interval learning in turn, keeping the previous
two readers and choice model fixed.

## SYNTHESIZE

Use the unchanged single-reference exact and word F1 grades. Report
gains and losses against the previous joint output, new exact matches
where neither reader was correct, and results on stories absent
verbatim from training. Compare the 142/500 perfect-choice ceiling for
the two fixed readers. Count availability and actual selection separately.
Keep all raw drafts, texts, models and ungraded actions local. Publish
the plan, source hashes and compact outcomes for a portable recount.
