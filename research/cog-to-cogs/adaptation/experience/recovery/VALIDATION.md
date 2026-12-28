# Follow-up: does the checked policy work on harder clock pairs?

This is a separately locked regression check. The [initial P1 test](PLAN.md)
has ended. It failed: 72 wrong times on one negation and 114 mismatched
activation signatures. Its results, cutoffs, lessons, evaluation and
measurements remain unchanged. The 24 forms and failures are now exposed.
The follow-up varies numbers and surrounding evidence within these forms.
It cannot establish transfer to unseen language.

## Changes made after the first test

* [Handle explicit withdrawals](withdrawal.py) inside the supported
  grammar. If exactly one of two single-clock predicates is prefixed
  by “no longer”, take the other one. Prior verified disagreement can
  veto this. This is a handwritten language rule.
* [Remember a verified role](verified.py) if at least six distinct
  other unordered clock pairs with the identical positional text
  signature have unanimous verified slots. Only the current request
  supplies the returned value. All 24 signatures are distinct. A recorded
  deferral or conflicting role on the same signature vetoes the answer.
  Otherwise use the unchanged P1 comparison and its seven probes.
* [Add twelve synthetic timetable changes](reviews.py) to P0's 128 lessons:
  six per replacement construction left unresolved by the withdrawal rule.
  The current time comes from the after column, never from Liquid's output.
  These are targeted, labeled examples. Their buses and times are disjoint
  from both tests, earlier schedule panels and probes. Store and use them
  with the same immutable P0 format. No feedback on graded inputs.

## Test fixed before inference

Freeze this file, the [code and generated inputs](validation.py), the
previous records' digests, both memory snapshots (via parent and new
snapshot), probe votes, and exact audit indices before new measurements.
Use Python Random 407137. Exclude all previous clocks and routes including
the twelve reviews. Construct 16 numerical blocks crossing:

* Three- or four-digit requested routes.
* Times one minute apart in one hour, or exactly one hour apart with
  identical minutes.
* An isolated sentence, or first, middle or last among three. One
  distractor shares the earlier clock, the other has its own time.

Each block uses all 24 phrases in both clock orders: 768 requests,
384 reversal pairs. Each of the three wording panels now has 256 cases.
Also generate 192 structural controls including conditions, contradictory
changes, cancellations, unfamiliar wording, literal, absent and disputed
routes. Require exact statuses or answers without model calls.

Record each revision's actual prefix state plus full, focused and
exchanged readings to permit matched comparisons even when a live request
would bypass the model. Run shared-syntax P0, focus, original P1, the
withdrawal fix, the verified-role path with 128 and with 140 lessons,
and a control using only withdrawal handling and the fixed probe votes.
The last control never checks an actual request's model scores. On this
limited grammar a lookup by phrasing can solve the entire task. This
control helps identify whether the extra inference is needed here.
Keep all outcomes. Count withheld answers as misses for requests and pairs.

Audit blocks 0, 5, 10 and 15 (192 requests) with the literal chat
prefix, direct output head and cross entropy. Capture the activation
signature in a separate one-prefix call matching the live shape. Retain
the signature from the longer two-candidate batch to track the known
shape sensitivity separately. Require all 5,184 audited log scores within
0.0001 and exact prefix masks, preferences and decisions. Require the
140-lesson policy to give no wrong times and reach 95% strict accuracy
overall, on pairs and in each wording panel. No reselection on a miss.
This is a software check on controlled templates only. Keep production
chat, model weights and historical grades unchanged.
