# Can a learner tell when two identical answers will diverge?

Local calibration, separate from the public benchmark sequence and application.
[Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md).

## RAW

The [retention experiment](../../../research/cog-to-cogs/retention/README.md)
found 585 behaviors agreeing with the same 20 short lessons. Two histories
can give identical answers up to the present and require different answers
when exactly the same event happens next. A learner that remembers only the
current answer must fail at least one of those four judgments (two now, two
next). A learner could also keep every input and fail to use it.

## NODES

* Evidence: which teachers are still indistinguishable from their lessons?
* Feature: can outcomes alone separate histories sharing a current answer?
* Retention: does the distinction survive four identical subsequent events?
* Function: does it change the decision only when the next event warrants it?
* Fabric: which signals carry the decision? Is the host computing an answer?
* Scope: what happens outside the class for which the lessons suffice?

## REFLECT

Use the full fixed four-port alphabet, with no cue, role, teacher state,
transition or relevant event marked. Every teacher is deterministic, starts
with answer zero and has at most three reachable states. We supply that
capacity assumption, the order of questions, a truthful binary answer per
training word and the learning machinery. No inference on test labels.

All reachable states have representatives of length at most two. Among
three reachable states with two different outputs, at most two can share
an output. If these two agree on the output after every single event,
grouping by output is already stable under the transitions. Otherwise at
least one event reveals their difference. With a constant output there
is just one behavior. Thus the current answer plus a learned distinction
within it can suffice. To learn transitions as well, observe representatives
with one appended action and one further probe, up to length four. This
explains the proposed algorithm and supplies a falsifiable domain limit.

## SYNTHESIZE — freeze before comparisons

1. Enumerate the previous 2 × 3^12 labeled tables (start state 0, outputs
   0, 1, and either bit). Canonicalize by reachable behavior. This covers
   every at-most-three-state behavior with initial answer 0, including
   constant 0 by an unreachable positive state. The primary panel is every
   behavior matching the historical 20 lessons. Count distinct transcripts
   through lengths 2, 3 and 4; retain a collision through 3. The wider
   census tests the experimental learner on every distinct behavior.
2. From blank fit once on every word of lengths 1–4 in length then port
   order (340 final answers). The original one-bit switch learner receives
   words with reset and final feedback. The new fixed circuit receives
   one bit per word on fixed ordered input ports, calculates which event
   distinguishes histories, and writes a transition table. Freeze learning
   and disable feedback. Compare both on the primary panel. Also clamp the
   new hidden state to zero after every action, substitute the ordinary
   latest-color lessons, and compare a last-four lookup. Disclose the
   different learning rules, encodings, storage and clock costs.
3. Score all 4^5 unseen length-five answers on the primary panel. Check
   exact equality on **all finite words** by exhaustive traversal of
   reachable teacher/predictor state pairs, or record a shortest failure.
   Record the original learner and all controls even when wrong.
4. For each primary teacher use every unordered pair of six-event histories
   differing only at position two. Keep only those for which the teacher's
   entire answer traces match. Neither history nor its extension is a
   training word. Append each possible common seventh event. Score the two
   present and two next answers jointly. Separate divergent and unchanged
   outcomes, report contributing behavior counts. Cases share histories.
   Include the historical hidden-state example `111111` vs `121111`, then
   `3`. Port digits are opaque inputs.
5. Intervene after the sixth event only: exchange the hidden bit between
   runs, preserving each current output, learned table and upcoming input.
   Score exchange of the two future answers when they should diverge and
   any harm when they should agree. Count the latter separately when the
   exchanged bits actually differ. No misleading success based on changing
   a bit to itself. Require complete pairs, transfer on every divergent
   pair and zero harm on equal futures for a clean positive calibration.
6. As a boundary control, compare periodic teachers 001 and 0010 indexed
   by the count of port 0, starting at index zero. Test through length four
   and on `00000`. Retain the error. Do not silently assign an answer to
   an ambiguous case on the strength of the training record.
7. Execute Boolean tap batches for the fit, check literal connected training
   and recurrence against the archived switch simulator on fixed examples,
   verify address selection, reset, intervention and cut against individual
   table bits, and certify the historical frame logic. Host duties: fixed
   stimuli, clocking, packed simulation, interventions and grading. Lock
   sources, reference results and interpreter binaries before comparison.
   Preserve any failures. No tuning after scoring. A repeated run is a
   reproducibility check; independent authorship and replication remain open.

This calibration cannot establish general understanding, autonomous design
of the learning rule, adaptation to noise, language generation, or any
application reliability gate. Keep the model, handset, public sweeps and
tracked repository unchanged.
