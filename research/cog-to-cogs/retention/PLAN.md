# What does a generator need to keep, replace and learn?

This [Lincoln Manifold pass](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
tests the [previous conclusion](../generation/README.md): the augmented
switch fabric can express bounded digital generation; the open question
is how it could acquire useful relationships across time. The present
comparison concerns **one conditional choice** inside generation.

## RAW — observations and questions

`red lights sometimes` and `blue lights sometimes` required different
verbs. In the last experiment every learner failed after the intervening
word. The words were still present on disk. The predictor had access
only to the latest word and one bit from its immediate predecessor.
Which part actually ran out: space, access to the right evidence, or
the lifetime of the distinction?

Suppose the first word flips a switch and the other words leave it alone.
That could last indefinitely between reads. But what if the text now
says `red blue blue lights sometimes`? Should two blues cancel, or
should the latest one stand? Both rules can explain examples containing
one color. Neither the examples nor a long delay tells us which rule a
future correction should obey. Which new observations would?

The [open rectangle](../../../archive/research/ca_routing/Persistence.lean)
has a stringent restriction under a repeated drive. A field can change
and later return to its starting configuration. Can a sufficiently clever
readout hide that return? Can a small change to the communication paths
let a new fact supersede an old one? Where is the decision to change
the memory actually being made?

A wrong final word can implicate an earlier event, the current transition,
or an inadequate description of the task. What happens if the learner
always blames the last transition? Would it help to repeat the same
correction? Could a different order of identical examples make that
update valid? Finally, how much of any success depends on stipulating
in advance how many internal states the source has?

## NODES — independent choices

| # | Distinction | Tension or dependency |
|---|---|---|
| 1 | Which future answers count? | Keeping the latest fact can destroy the history needed for an audit. |
| 2 | Does a new cue replace or combine? | A latch and a parity counter agree on one cue. |
| 3 | How does evidence reach the choice? | Retaining a bit, rereading the source and asking a new question have different costs. |
| 4 | What can the bare grid forget? | A many-to-one readout might hide reversible internal dynamics temporarily. |
| 5 | What extra communication is allowed? | A timed return can make a different computation possible; a host deciding the next state could supply the answer. |
| 6 | Which state changes last? | A working value should reset between examples. A learned transition must survive that reset. |
| 7 | Which computation receives the error? | A correct discrepancy can be applied to the wrong entry. |
| 8 | Was the previous state correct? | A perfectly addressed update can still blame an innocent transition. |
| 9 | Which examples can the learner request? | Passive repetition, a fixed curriculum and adaptive experiments reveal different information. |
| 10 | Has the objective changed? | Useful training can become a source of lost answers under a new rule. |
| 11 | Is the class identifiable? | Different internal settings can have identical effects for every possible prompt. |
| 12 | Who chose the class? | A guarantee over two states may break with just one additional hidden state. |

## REFLECT — distinctions to test

**The target determines which histories may become equivalent, and the
wiring and the evidence determine whether the learner can achieve that
equivalence.** There are three competing explanations for a wrong verb:

* **Storage versus replacement (2, 4, 5).** A switch can carry parity
  through any number of irrelevant words. A later authoritative cue
  requires a different transition: make both previous values agree.
  Check a fixed readout after any number of identical drives using the
  existing period theorem. Then add one fixed return, holding the local
  rule and readout fixed. This separates the ability to keep a bit from
  the ability to supersede it.
* **Feedback versus credit (6–10).** The previous state selects a table
  entry. A discrepancy arrives after the state has changed. Preserve the
  selected address, and vary whether earlier transitions have already
  been established. Swap the address while keeping the label truthful.
  Compare identical evidence in two orders. Distinguish an inability to
  use evidence from absence of sufficient evidence.
* **Fit versus identification (1, 3, 11, 12).** Check all continuations
  under a stated bound on the teacher's state. Then enlarge that bound.
  A disagreeing teacher that fits every lesson refutes an unconditional
  claim of discovery. External source access, the ability to ask and the
  authority of answers must be explicit.

## SYNTHESIZE — comparison contract

This is a host-side, finite, designed experiment. Keep the old generator,
scores, device, model, verification gates and evidence unchanged. Pin the
protocol, source, simulator, proof and old measurements before comparison.
Retain controls and failures. No tuning against outcomes. Require exact
counts and counterexamples. No extrapolation to prose, device costs or
reliability on the application panels.

### Task and controls

* Four input ports represent `red blue lights sometimes` in that order.
  A fresh prefix starts at 0. After reading it, answer `flash` (0) or
  `glow` (1). The required bit is the entire prediction at this choice.
  The earlier full language generator and its end rule are outside the
  comparison. Test the two actual old gap assignments separately. For
  new prefixes make the **additional** stipulation that a color replaces
  any earlier color; the other tokens leave it alone. The default
  answer before any color is 0 for both assignments.
* Enlarge the investigation to **all** four-letter deterministic
  one-bit transition tables. Table bit `4s + x` determines the next
  state from state `s` and port `x`. The output is that state. No teacher
  entry, role, internal state or intermediate answer is an input to the
  learner. Count behaviors from a blank start, collapsing identical
  responses on all strings. Use breadth-first search of paired states
  to certify equivalence or report a shortest distinguishing word.
* For the bare rectangle assume each token always launches the same
  legal frame, with all pending traffic drained at each boundary. The
  decision is a fixed read of the settled field. Use the archived period
  result, a direct parity construction, and the two-site comparison
  with and without one timed return. Count representable behaviors.

### Learning

* Build a fixed pulse program with one working bit and eight separately
  writable prediction bits. On a token, select the entry for the current
  state and symbol, replace the working value, and emit the prediction.
  On a terminal lesson supply a binary label **after** the prediction.
  If wrong, toggle only the selected entry. A silent input clears the
  working value. The same program handles all inputs and lessons.
  Use the original site simulator. Verify the step relation for every
  table, working state, input and permitted feedback. Account for every
  auxiliary site, clock and timed copy.
* From blank train on all single letters then all ordered pairs in
  port order, resetting before each example. Compare the exact reversed
  order, no update, a correction routed to the opposite predecessor,
  and removal of the working-bit clear return. Keep reset functional
  for that last intervention. Cut this return both after normal
  training and in a separate run throughout training and testing:
  the latter permits compensation. Score the learned predictor from a fresh
  prefix with labels disabled. Record full behavior, agreement on the
  twenty lessons and a failure witness where applicable. Check both
  orders across all ordered pairs of old and new **tables**, beginning
  at the exact old table. Count losses as well as gains.
* Separately repeat the two old gap lessons in source order until the
  table repeats. Compare the surviving explanations of that evidence
  with observations after appending one input to a labeled prefix.
  For the full class compare the twenty fixed questions with asking
  each singleton, then appending each letter to one known positive
  singleton if it exists. Report the worst-case minimum for fixed
  questions of length at most two and for adaptive binary answers.
  Any adaptive choice of lesson is external.

### Stress the class boundary

For the ordinary latest-color assignment (`red → flash`), enumerate
every labeled three-state transition table with start state 0, outputs
0, 1 and either value on the extra state. Retain all agreements on
the twenty short questions. Count distinct behaviors, shortest
counterexamples, and disagreements on the two old gap prompts. Check
whether adding the sixteen triples starting with `blue` resolves the
ambiguity, and whether any can be omitted if restricted to additions
of length three. Keep the expanded-class test separate from learner
training. Count named implementations separately from behaviors.
