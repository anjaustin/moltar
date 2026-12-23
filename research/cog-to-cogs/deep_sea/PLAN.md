# Can one specialist improve a choice made by another?

[Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
· [Previous result](../memory_len/README.md)
· [DeepMind bsuite, deterministic Deep Sea](https://github.com/google-deepmind/bsuite/tree/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/deep_sea)

## RAW — what would count as cooperation?

The previous circuit changed one reply after one loss. The cue that
addressed that reply was still present in the circuit. In Deep Sea a
long string of choices by different specialists can precede a single
loss. A specialist at the start might have made the right choice. How
can another specialist tell it something useful without knowing what
action brought the agent there?

The public environment shows a single lit square. The two buttons have
different meanings at different squares. A move always advances one row.
The final transition ends the episode, and the successful outcome pays
a positive reward. The earlier rewards contain a shortcut. Trying the
button with a small cost always moves right. If we supply a preference
for paying that cost, specialists could solve this independently. Would
the score alone tell us which mechanism worked?

A specialist can learn something definitive from failure in this
deterministic task. Once both exits are known to fail, any earlier
choice that led here can be ruled out too. What stops the information
from reaching the wrong chooser? Would another cell's true report be
just as useful? Whole runs with different wiring can diverge, so a
performance difference might reflect thousands of changes. Can we
isolate one received pulse, observe the earlier chooser face precisely
the same situation again, and count the additional failure if it never
received that pulse?

## NODES — separate the claims

1. Identical mechanisms can acquire different local histories.
2. The sender can know both exits failed while knowing nothing of its parent.
3. Credit goes to the last chooser, even with a shared return wire.
4. The addressed specialist and the source of its evidence can differ.
5. An isolated policy may fail simply because it never explores.
6. Reward encoding can disclose direction if we supply the interpretation.
7. Scoring a successful route and establishing a causal effect need different tests.

## REFLECT — a report that can travel one choice at a time

**An exhausted successor rules out the particular choice that led to it.**
Give each square the same three functional switches: current button,
exhausted flag and pending choice. Start at button zero. Reject a choice
when it ends without positive reward or when the observed successor has
already ruled out both its own choices. On the first rejection try the
other button. On the second mark the square exhausted. An exhausted
square still emits button zero if it must act. Its report is permanent.

The one-hot input selects which square acts. A second copy probes an
exhaustion flag. A shared return line carries at most one report. Only
the specialist still holding the preceding choice can respond. This
provides a local address without observing transitions inside the host.
No coordinate comparisons, button meanings, future values, rewards from
later steps or successful path are supplied to the learner. The designer supplies
one specialist per pixel, two buttons, the update rule, clock, common
lines and a terminal nonpositive-reward input. The rule assumes stable,
deterministic outcomes and a finite acyclic task.

## SYNTHESIZE — locked comparison

Use the unchanged `deep_sea` experiment at revision
`028dede719da6a4872acf87ed13df5ade7dfd98f`. All 21 even sizes 10–50,
mapping seed 42, 10,000 episodes per size, fresh blank circuit per ID
and arm. Use the upstream environment, agent loop, CSV logger, loader
and scorer. Record first reward, exact successful episodes, last failure,
last 1,000 successes, costs, messages, changes, and the first logged
scoring threshold crossing. No early stopping, retuning or replacing
an unsuccessful panel. No other benchmark or stochastic variant.

* **Linked:** current square's report and nonpositive terminal outcomes.
* **Isolated:** cut the reports. Retain every terminal connection.
* **Swapped:** exchange the report probes in adjacent column pairs
  `(0,1), (2,3), ...` on every row. The original square still acts.
  These three arms differ only in communication.
* **Alternating:** isolated control with exploration. Toggle the button
  on every nonpositive immediate reward; disable permanent exhaustion.
* **Cost cue:** isolated, supplied the task-specific preference for
  nonzero reward over zero. Reject a button on immediate zero alone.
  Report this shortcut separately even if it wins.

All decisions and updates must be switching rectangles and fixed copies.
Budget six sites per specialist, three input pins, two binary OR trees
with `K` leaves each (`K` the next power of two covering all pixels and
one extra input), at most 50 ticks per frame. Allow packing independent
sites and contracting restoring OR cells after checking their truth
tables. Keep a literal circuit constructor. No runtime planner, reward
search, direction decoder or policy table outside the circuit.

**Single-message intervention, outside the public scores.** Per size,
take the earliest delivered nonterminal report that changed button zero
to one at a square on the first successful route. Record absences. From
blank replay to one episode beyond the original first reward, cutting
only that report in that frame. Require identical histories before it.
Compare the recipient's next input and choice, and the first reward
with and without the report. Preserve the first example and all failures.
Selection is retrospective and measures the effect of these specific
reports; it cannot estimate the benefit of an arbitrary message.

**Decision rule.** For collective success require the linked circuit
to pass every size, win all final 1,000 episodes per size, and beat both
matched controls in total successes. For direct causal evidence require
a matched recipient choice change and an earlier reward in at least one
pair. Report counts across all sizes, including nulls and reversals.
Measure false eliminations of actions on a winning route. Never infer
that communication is necessary from a comparison to the cut circuit.

**Audit.** Test local registers and ORs against the archived site clock,
compare consecutive literal networks with packed execution, exhaust
every reachable button mapping on sizes 2–4 separately, and reconstruct
the public histories and scores by a second calculation. Keep source
and grading checksums, complete traces locally and portable trace hashes.
Host research only. Preserve all previous studies, production and device.
