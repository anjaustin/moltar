# Audit the saved WikiText-2 checkpoint

## RAW

The recorded 31,293 hits on 213,886 nonblank validation units, the
zero order witnesses and the first three cycles were known at design
time. This is a post-training audit. Use the exact published archive,
original Hugging Face train and validation files and existing prompt
rule. Do not access the test split, alter any grades, fit an alternative
model or select a checkpoint. No response-length cutoff.

## NODES

1. Run the archived predictor on every validation transition and its
   existing eight-word continuation task on **every** eligible row
   (more than eight whitespace-delimited words). Preserve all results,
   failures and original row numbers. Confirm the published scores and
   three examples. Use the actual generate path, including its cycle check.
2. Independently decode the saved model. From the training rows verify
   the separator, ordered vocabulary, counts, tie choices, direct
   associations, transfer eligibility, and the opportunities for order
   feedback. Check whether the absence of updates is forced by the
   training procedure. Distinguish new target, missing previous unit,
   unseen adjacency and an available but missed choice. Count the
   contribution of raw formatting, punctuation and duplicate records.
3. On identical true validation prefixes compare the saved reader with
   (a) its most-frequent successor only, (b) direct cues only, (c) the
   pre-order Speaker with direct precedence, and (d) Order with transferred
   inputs cut. Record pairwise gains and losses, conflicts, silent middle
   disagreements, and the availability of correct first/last suggestions.
   Do not update on validation. Count a missing prediction or a conflict
   as a miss. Report the original metric first.
4. Reconstruct generation independently. Check natural ends, exact
   continuations, repeats of training records, contiguous training
   matches for generated text, common cycles and the route to them.
   Compare the frequency-only path with the current checkpoint. Analyze
   whether a sequence is forced for all histories or depends on retained
   information. Use unchanged validation text; no handcrafted questions.

## REFLECT AND SYNTHESIZE

Freeze the capture and the separate arithmetic before their respective
runs. Keep the raw checkpoint and data read-only. Run independent parts
concurrently. Check every predicted address against the archived code,
including errors, and every free response and termination status. Preserve
failed attempts separately. Report any defects, evidence limitations
and design decisions. No adjustment of the original predictor, no
remediation or retuning on these observations. Same-investigator
reconstruction is not external replication.
