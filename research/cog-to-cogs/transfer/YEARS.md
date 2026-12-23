# Does a matching event identify the correct year?

**RAW.** The source reader covered no answerable SQuAD 2.0 development
questions. In the [quotation experiment](COPY.md) substitution and
deletion discarded five exact answers. Try an independently computed
answer of a well defined type. Use the same host model and complete
paragraphs. No chat changes.

**NODES.** Before examining new responses or references, retain all
questions beginning with “what year”, “which year”, “in what year” or
“in which year”, ignoring case. The two exposed 2.0 splits have 268 and
4,055. The initial preflight expected 4,053 and stopped before freezing:
two training questions start with uppercase `IN`. Keep both. In
SQuAD 1.1 development, exclude any question **or** paragraph
appearing anywhere in either 2.0 split. Of the 4,580 remaining records,
138 have these openings. Preserve all of them. SQuAD 1.1 training has
no remaining records under this exclusion. Sort by SHA-256 of question,
NUL, paragraph, breaking ties by ID. Report the first 100 and all 138.
These are human-written answerable questions, new to the experiment;
the checkpoint's training history is unknown.

For a separate test with impossible questions, group the exposed 2.0
year questions by identical paragraph. From groups with both labels
take the first 50 by paragraph digest, one answerable and one impossible
question per group in that order, taking the lowest input digest with
each label. Exclude paragraphs from the prior quote test. This use of
labels is confined to balancing the pair panel and scoring results.

**REFLECT.** Freeze all three dataset identities used in scoring, selected
IDs and hashes, source and binary identities before extraction or model
inference. For each question compare:

1. A single distinct three- or four-digit candidate anywhere in the text.
2. The year in the sentence with most distinct question content words,
   discarding ties between years and zero overlap. Compare lower-case
   words with a small set of inflections removed.
3. A conservative check: all retained words in one sentence, at least
   two distinct content words, one year there and no overt negation,
   approximation or conditional marker. Disagreeing sentences veto.
4. The frozen model's entire greedy quote or `UNKNOWN` through EOG.
5. Agreement of the model with the second or third proposal. No answer
   from the model alone on disagreement. Retain explicit `UNKNOWN`.

Run the first three methods on **all** year questions in each split.
Run the model on the 138 and the 50 pairs. Use two CPU threads and the
same question-independent quote instruction as before. Repeat the first
two per panel under sanitizers. Reconstruct all prompt and answer bytes.

**SYNTHESIZE.** Require an exact reference, separately report normalized
matches, count proposals on impossible questions and correct answers lost
to agreement. Only explicit `UNKNOWN` earns credit for impossibility.
Retain every omission, ambiguous year and alternate spelling. Require
100/100, both members of 50/50 pairs and zero unsupported approvals or
lost exact answers for adoption. Even a pass would cover only this form.
