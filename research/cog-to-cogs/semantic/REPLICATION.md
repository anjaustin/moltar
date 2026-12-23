# Which kick wins?

**RAW.** Keep the [first experiment](PLAN.md) intact, including incorrect
labels, faulty edits and missed readings. Reserve 100 more reports before
revising extraction. Use the same DROP archive and question and mention
scope. Start after the 300 training records available for development.
Exclude both earlier panels and all development paragraphs. Require
distinct paragraphs and a word-set Jaccard similarity below 0.4 against
earlier reports and other selected paragraphs. Take one eligible question
per report and the first 100 reports by new digest, irrespective of
answers, status, predictions and whether the existing reader accepts
them. Split sequentially into two 50-report panels. These are additional
training-split examples, held out locally, from the same corpus.

**NODES.** Freeze the revised implementation before viewing these passages.
Before obtaining any predictions for them, read the kick contexts and
transcribe the signed distances as in [the first audit](EVENTS.md).
Bind the readings to original source offsets; record annotation ambiguities.
Keep external grades and our own source judgments separate. Generate a
new counterfactual **after** transcription. Replace one made kick with
a distance one yard beyond the winning extreme. Prefer the last
nonwinner; if the made kicks tie, use the last one. Leave other values
unchanged. If no made kick is identified count a failed pair, never
substitute a question. The changed value must now determine the answer.

**REFLECT.** A source success requires the exact answer and correct
event citations. Report complete inventories and all seven calculations
separately. Repeat with the original panels, their original edits and
the wider questions. Test negation, coordination, timeout, unrelated
clauses, removal of eligibility and contested quantities. No post hoc
fixes to this revision. Include every original DROP label disagreement.
The accuracy and support requirements remain in force on each panel.

**SYNTHESIZE.** Retain private physical-device testing, natural model
completion, source and binary locks, separate startup and request timing,
restarts, sanitizer and exact storage comparisons. No production changes.
These two tests share authorship, corpus and selection rules. Neither
is an independent replication by a different research group.
