# Can one request supply its own contrast?

This prospective follow-up starts after [study 10](DISTINCTION.md). In the first experiment the evaluator supplied a pair and a relation. All 40 responses within their respective families were identical. Merely flagging every required change would have given the same result. Test the missing capability: take one request and construct different kinds of changes automatically. Include cases where two changed answers might both be correct.

## Construction

The observer accepts just a question and two texts. Recognize only three exact, affirmative forms. Reject extra text, ties, repeated options, a selector outside the stated alternatives or an invalid field. This is a bounded grammar with distinct opaque names. It assumes the two named choices are distinct and exhaustive. No unrestricted interpretation of arbitrary English.

| Form | Switch the condition | Swap the assignments |
|---|---|---|
| Even/odd June tour | Advance one calendar day (10–29 June inputs) | Exchange the two languages |
| First of two buses | Exchange their different departure times in the same hour | Exchange the destinations |
| Courier with one of two badges | Substitute the other badge | Exchange the two owners |

Each individual transformation must change the answer. Doing both must preserve it. Construct the square before generation, preserving the original document positions. Do not compute parity, sort times, select the requested owner, rank a candidate answer or look up a reference. Order the two possible response names alphabetically for the extractor. Unsupported requests must defer without a probe.

## Evaluation

Use the 12 new anchor requests and two historical controls in [the input file](switch.jsonl), four views each: original, condition, assignment, both. Keep the historical originals out of the fresh summary. Alternate document order across the four new anchors of each type as supplied. Test both question and sources for novelty against the study 10 controls. The observer sees no group, index or grade. Before generating anything freeze the source, inputs, transformations and compiled tools. As in study 10, use fixed texts and the ordinary chat loop, no fresh retrieval. Never release an alternate answer. Run both inspection settings on every view with private disposable V3 files. Compare historical originals against the previous selections, prompts, stops, passage IDs, drafts and V3 bytes. Each answer must finish naturally.

Use the existing final-sentence reader and [relation comparator](relation.py). Flag a contradiction if at least one of the three comparisons with the original violates its expected relation. Otherwise defer if any comparison lacks a unique decision. Otherwise report consistency. A flag can indict the set without identifying any member. In particular, **do not** turn disagreement into a vote to replace the original. Compare the two individual switches and the double switch separately. Report unreadable answers, pair flags against the number of independently graded passes, false flags, complete correct squares, consistent wrong squares and flags with a correct original. Contrast literal answer comparison as a control.

Seal every observer decision and the raw hashes before opening a new whole-answer sheet. Grade the full replies in hash order with original and transformed views mixed, using only their actual passages and questions. No targets, signals or roles in the sheet. Apply the study 9 rubric. Time the three extra ordinary calls per square separately from constructing and comparing the texts. Record clock intervals with the model loaded, excluding process start, retrieval, session save and transport. All probes stay outside serving. A positive result for this follow-up requires a detected failure and an unflagged fully correct square among new anchors, no false flags on two correct replies, and explicit deferral on every malformed input control. Report misses even if these conditions hold.
