# Red team of the frozen interval result at b39cc7e

## RAW — separate development evidence from a new challenge

Preserve all earlier code, grades, weights and prompts. Treat the entire
500-question CoQA result as exposed. Probe the same decisions under
interventions on internal signals. Separately transfer the frozen system
to the **entire** [Stanford SQuAD Adversarial AddOneSent validation set](https://huggingface.co/datasets/stanfordnlp/squad_adversarial).
Use the Parquet conversion `0eb158aad5fd6cf738033016948d2fd7d30bed8a`
of `878c103ae1e50c1874f51df47321c70624713161`. Only the four non-answer
columns were inspected to count and verify pairs. There are 1,000
originals, of which 787 have a supplied extension with the same question
and the original passage as a prefix. Keep all records in file order.
No question writing, passage editing, answer-dependent sampling or
model selection. This is a transfer check on public data; model
pretraining exposure is unknown.

Use the recorded one-passage prompt, CPU greedy selection, both final
CoQA readers independently reset on each question, the observed
joint preference and the 5,072 nonzero interval votes. End only at
the model's end signal. On exhausting the diagnostic context, replay
through that boundary under the model's own capacity, checking every
overlapping token. Keep decode failures and cycles. Count failure of a
required path as a miss, report its count, and do not substitute a
partial reply. Use identical inputs for all alternatives. Seal actions
before loading the new answer column.

## NODES — what could explain the result more simply?

1. Bypass the published grades. Rebuild the main CoQA decisions from
   native drafts and reader commitments, including membership, selection
   and the score. Check all training updates and the frozen vote table
   with a separate scalar implementation. Compare normalized and literal
   token exactness. Inspect question and passage overlap with CoQA train.
2. Keep the ordinary draft fixed. Send the next question cyclically
   to the interval ranker alone. Disconnect the passage at the ranker
   by admitting all draft intervals. Test admission alone by retaining
   just the real shared candidates with their draft-only feature values.
   This separates candidate filtering from the passage-extension bits.
3. Compare a supplied shortcut: longest contiguous shared phrase of
   alphanumeric tokens absent from the question, earliest tie, first
   available interval if none. Also train two restricted banks from
   blank on the identical 745 lessons, using the same mistake update:
   one with no word identities (allow question overlap and character
   classes); one with no question inputs (retain draft word identities).
   No hyperparameter search or tuning. Compare proposals alone and
   delivered through the original fixed route on both datasets.
4. For paired external inputs, cross the original and extended versions
   of **three** observations separately: full LFM2 draft, passage used
   for interval membership, and reader pair. Run all eight combinations
   with the same question. Only the two aligned corners are deployment
   results. Mixed states diagnose which changes are sufficient to lose
   a previously correct reply. Count answers that occur literally in
   the added text and nowhere in the original passage.

## REFLECT — failure criteria

Report all 1,000 originals and both sides of the 787 pairs separately.
The primary transfer comparison is the number correct **on both sides
of each pair**. Compare the installed route to the prior joint selector,
the interval bank alone, and the better available reader per row with
hindsight. A tie fails a claim of improvement. Any correct-to-wrong
transition refutes distractor invariance. A simpler bank tying or beating
the full bank undermines the need for the removed observations on that
measure. Any failed reproduction of published decisions invalidates the
corresponding check. Retain all failures and controls. Do not promote
an alternative after looking at results.

## SYNTHESIZE — grading

Use the existing whole-reply normalized exact and token F1 definitions.
On SQuAD report the maximum for each metric over supplied references
and separately exact against the first reference. Verify that pair
references agree. Report paired gains, losses, answer changes, and how
often the exact reference is available as a shared phrase. Distinguish
answer availability from selecting it, and any exactness from semantic
support. No recalibration on validation. Keep data, models and raw
generations local. Publish numeric evidence and a portable recount.
