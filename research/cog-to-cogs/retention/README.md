# When should a generator keep, replace or revise a memory?

`blue lights sometimes` is a useful test of distance. `blue blue` asks
a different question: **does the second blue confirm the first, or
cancel it?** A switch that flips on blue answers the first test correctly
for any number of intervening neutral words. It gets the second test
wrong if the latest color governs the verb.

We built a circuit that learns both kinds of rule. We also found two
ways for learning to fail with perfectly truthful feedback. The learner
can correct the wrong transition, and the teacher can have a distinction
that none of the lessons reveals.

[Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
· [RAW, NODES, initial reflection and frozen design](PLAN.md)
· [Results](results.json) · [Reproduction and circuit audit](AUDIT.md)

## RAW — put the previous failure back on the table

The [earlier word model](../generation/README.md) could use one bit
from the preceding word. By the time it needed the verb, both prefixes
ended in `lights sometimes`. It failed to reproduce the gap language
under all 1,440 fits. We preserved that experiment.

Here we isolate the conditional choice of verb. The alphabet has four
ports, `red`, `blue`, `lights`, `sometimes`. A response is one bit:
`flash` (0) or `glow` (1). For the ordinary assignment:

| Prompt | Required continuation | Source of requirement |
|---|---|---|
| red lights sometimes | flash | Earlier experiment |
| blue lights sometimes | glow | Earlier experiment |
| blue blue | glow | New assumption: latest color wins |
| blue red | flash | Same new assumption |
| lights | flash | New default before any color |

We also exchanged the color assignments. These are artificial token
streams. The new assumptions add information absent from the old data.
This study measures a conditional prediction at a supplied boundary.
It makes no new measurement of full sentences, end tokens or LFM2.

## NODES — where can the distinction live?

The following choices have different consequences even when the current
word is the same. Only the explicitly marked constructions ran here.

| Mechanism | What can it preserve? | A test that separates it from the others |
|---|---|---|
| Fixed recent window (earlier study) | Nearby terms | Move the decisive cue outside the window. |
| A switch that toggles (tested) | Parity of an event across arbitrary gaps | Repeat a cue with the same authority. |
| A writable state (tested) | The current consequence of a correction | Ask for the superseded value or its source. |
| A source log with rereading | Old and current records, if correctly identified and retained | Retract the latest report. Does the justification change? |
| A set of possible rules (enumerated) | Disagreements hidden by a successful fit | Ask a question on which two surviving rules disagree. |
| A new observation from outside | A distinction missing from every retained record | Withhold or invalidate the only authoritative source. |

### Which histories may share a state?

For this deterministic problem, histories `h` and `k` can share a
predictive state precisely when every allowed continuation `u`,
including the empty one, requires the same response after `hu` and `ku`.
Necessity follows by running the same future inputs from the same state.
For sufficiency, assign one state to each such group of histories.
Appending a letter keeps equivalent histories equivalent, so the next
state is well defined. A finite implementation requires finitely many
groups. The [comparison](behaviors.py#L39) explores reachable state pairs
until it finds a counterexample or exhausts them.

This criterion changes with the contract. A latest-color prediction can
discard a prior color. A request to undo the latest correction, identify
its source, or learn from a delayed error may still depend on that prior
event. A single bit sufficient for the next verb can be insufficient for
the update that follows it.

## REFLECT — four different limits

### 1. A bare rectangle can keep information it cannot replace

Let a token always launch the same legal pulse sequence on a finite
open rectangle. Require drain between tokens and a fixed read of the
settled switches. In this setting a repeated token eventually restores
the **entire** earlier switch field. The archived
[period and no-reset results](../../../archive/research/ca_routing/Persistence.lean#L277)
give a return after `2^(width + height − 1)` repetitions, possibly sooner.

Take a prefix whose current answer is `glow`. Follow it with repeated
`red` inputs, each required to replace the old answer with `flash`.
At the return the readout must say `glow` again. More cells can postpone
the conflict. Any fixed decoder, even one assigning many switch patterns
to the same answer, faces it. This argument depends on the boundaries
and decoder above. It does not cover an observer that stores the last
token separately, changes the drive or retains pending pulses.

For a precise comparison let each symbol define **any** function
`f(old bit, symbol) → new bit`. Four symbols each have two table entries,
giving 256 tables. In 16, state 1 is unreachable from 0, so all 16
produce the same constant behavior. Each of the other 240 can reach
both states and has its own behavior. That leaves **241**.

* The bare interface realizes **16 of 241** for arbitrary lengths.
  A nonconstant behavior with a symbol mapping both bits to the same
  value violates the return argument. All remaining behaviors can be
  executed by choosing keep or flip for each symbol. One switch suffices:
  send zero or one pulse to it and read its orientation. The all-keep
  case includes the constant behavior.
* Two sites with **one fixed timed copy** suffice for all **241** if
  the symbol operations are supplied. Two probes expose and restore
  the old bit. When replacing, return the exposed bit to its own input;
  exactly the old ones toggle to zero. Then supply the desired value.
  When keeping or flipping, omit the initial probes. The
  [measured truth tables](switches.py#L16) cover every initial orientation
  of both sites. Removing the return turns clear into keep and set into
  flip. This small construction executes a rule; it needs a separate
  mechanism to learn which symbol does what.

### 2. A correction needs a reliable address

The [learning circuit](switches.py#L49) uses 60 sites, 30 logical ticks
and 105 scheduled copies per ordinary frame. One working bit carries the
current prediction. Eight writable bits store what each of four ports
does in each of two states. The remaining sites and in-flight pulses
perform the computation. This is the same local switching rule with
external clocking and timed connections.

```text
old working bit + port → select one entry → new working bit → prediction
                               │                                  │
                               │                            compare with label
                               │                                  │
                               └── saved selection ──────→ toggle if wrong
```

The prediction is observable at tick 18. A teacher may supply the
correct final bit at tick 19. The circuit computes the discrepancy at
25 and makes any correction at 28. A blank frame clears the working
state while retaining the learned table. The same wiring serves every
symbol and teacher. The host supplies examples, labels, resets and timing.

We gave the circuit the four single symbols, then all sixteen ordered
pairs, **one pass**. Only the last prediction of each example received
a label. After training we froze the table, disabled teaching and checked
the response to every possible finite continuation by state equivalence.

| Condition from blank | Exact behaviors / 241 | Wrong answers on the 4,820 short questions after training |
|---|---:|---:|
| Singles, then pairs | **241** | **0** |
| Same 20 lessons in reverse | 190 | 227 |
| No correction reaches memory | 1 | 2,304 |
| Correction sent to the other predecessor's entry | 1 | 2,304 |
| Cut the working-bit clear signal after training | 1 | 2,048 |
| Train and run with that signal absent on word frames | **241** | **0** |
| Choose follow-up questions from earlier replies | **241** | **0** |

**Why does order matter?** Singles first establish the transition from
0 for every letter. In every subsequent pair the first letter therefore
puts the learner in the teacher's state. A final error identifies exactly
the entry to change. The correction sets it to its true value.

In reverse order, consider [table 24](test_retention.py#L58).
`sometimes` should move from 0 to 1, and `red` should keep 1.
When taught `sometimes red → 1`, the learner still reaches 0 after
`sometimes`. It corrects `red` from state **0**. Then `lights sometimes`
establishes the right transition for `sometimes`, and `lights red`
undoes the earlier change to `red`. The entry for `red` from state
**1** never received the correction. The final answer is wrong.
The circuit kept the address it actually used. Its earlier computation
made that address inappropriate for the teacher's lesson.

We also started from each of 256 existing tables and taught each of
256 targets. Singles first recovered the target behavior in all
**65,536** cases. Reverse order recovered **50,672**. Across 1,310,720
short choices it gained 596,320 correct replies and lost **41,168**
that already agreed with the new objective. These losses occurred in
13,052 table pairs. This test permits replacement of the old objective;
it makes no guarantee that an old skill remains available.

### 3. Learning can change what a stored bit means

Why did cutting the clear signal after training break 240 behaviors
while cutting it before training allowed every one?

| Working-state update | Meaning the entry must learn |
|---|---|
| Clear first: `new = entry` | The desired next value |
| Keep the old bit: `new = old XOR entry` | Whether the old value should change |

With state 0 these encodings coincide. With state 1 they are opposites.
Direct continuous simulations over all 256 teacher tables found exactly
the four state-1 entries inverted for every one of the 240 teachers
that can reach 1. The other sixteen never needed those entries. Both
versions kept the previous state in the address and used the same
error-driven update. Both retained the return used during resets.

**A component can be essential to a trained representation while another
representation works without it.** A cut after training tests dependence
of an existing solution. Repeating the learning comparison with the
path unavailable tests whether the remaining architecture admits another
solution. This result gives no evidence of spontaneous rewiring.

### 4. Identical observations can support different futures

Using only the two old gap examples, the terminal-error learner keeps
correcting the same `sometimes` entry. After each complete pass it
predicts `glow` for both prompts, or `flash` for both when the assignment
is exchanged. Further identical passes return to the same table.

Even an exhaustive learner considering **every** table would still
have **16 distinct explanations** for each assignment. Four correctly
handle a single initial color followed by any sequence of the two
fillers. One implements the stipulated latest-color rule on all inputs.
For example, toggling on blue alone makes `blue red` predict `glow`.

There is a way to distinguish all 16 explanations. Take the old prefix
whose answer is 1 and ask what happens when each of the four ports is
appended in turn. The four replies form 16 different patterns across
the candidates. Four binary replies are necessary and sufficient here.
This is an identification result. A learner that blames only the final
transition has no general rule for using that evidence to revise earlier
ones.

For the **whole 241-behavior class**, every one of the twenty fixed
questions of length one or two is indispensable if chosen before seeing
any answers. For each omitted question two different rules agree on
all nineteen others. An external scheduler can instead:

1. Ask the four singletons. If every answer is 0, state 1 is unreachable.
2. Otherwise take any singleton with answer 1 and append each symbol
   in turn. These four replies reveal the second row of the table.

This taught all 241 behaviors to the circuit in at most **eight** binary
lessons. Seven binary replies distinguish at most 128 behaviors. The
eight-question worst case is therefore optimal under this interface.
The scheduler and the availability of truthful answers are supplied.

#### Give the teacher one more state

Now allow two internal states that both currently predict `glow` or
two that both predict `flash`. Keep the same twenty short answers for
the ordinary latest-color rule. Among 1,062,882 labeled tables, 1,570
fit perfectly. They implement **585 distinct behaviors**. Of these,
**108** give the wrong verb on `blue lights sometimes` under the
stipulated rule. Each distinct behavior gets one vote in this count;
we have no distribution over teachers.

One [counterexample](results.json) agrees on every input of length at
most three except `blue lights sometimes`:

| State | Prediction | red | blue | lights | sometimes |
|---|---|---|---|---|---|
| 0 (start) | flash | 0 | 1 | 0 | 0 |
| 1 | glow | 0 | 1 | 2 | 1 |
| 2 | glow | 0 | 2 | 2 | 0 |

`blue` and `blue lights` both predict `glow`. Appending `sometimes`
leaves the first prediction alone and changes the second to `flash`.
The extra state hides behind an identical current prediction.

All 584 alternatives first disagree with the intended rule at length
three. Asking all sixteen triples starting with `blue` isolates the
intended behavior. Each of those sixteen is indispensable if additions
are restricted to triples: for each there exists a teacher differing
only there through length three. The sixteen tests produce just 121
answer patterns among all 585 behaviors. Certifying this particular
target is easier than identifying an arbitrary alternative.

With no bound on the number of states, no finite collection of such
lessons identifies behavior on all strings. Choose a word longer than
every lesson. Run the original teacher alongside a counter that tracks
whether the input still matches successive letters of that one word.
Reverse the answer only on an exact match. This second finite machine
passes the entire collection and disagrees on the chosen word. A claim
about unseen inputs needs a restriction on possible teachers, more
evidence, or an explicitly limited scope.

## SYNTHESIZE — what to require of the fabric

The earlier finite-circuit conclusion stands for **specified, bounded
digital calculations** with adequate clocks, connectivity and storage.
The experiment sharpens the learning question. A common switching rule
can carry working state, retain the address of a prior operation and
change persistent responses. What we supplied includes a state limit,
an input vocabulary, a teaching protocol, a credit rule, an objective
and the connections themselves. Discovery of those structures remains
open.

### From a binary answer back to a generative model

For a probabilistic generator the corresponding prediction is a
distribution over tokens, including end. To reuse a state exactly,
ask whether the **whole distribution** agrees after every allowed
continuation. Two states can agree on the greedy token while assigning
different probabilities to alternatives. They can even agree on the
entire distribution now and respond differently to the next input.
If learning is enabled, include the possible teaching events among
the continuations. Otherwise a cache sufficient for inference can
discard information needed for the next update.

The [frozen model's score replay](../generation/EVIDENCE.md) illustrates
a second boundary: even choosing the identical token from identical
scores can reproduce an incorrect factual claim. Predictive equivalence
and source support therefore need separate tests.

For Moltar, separate four obligations even if they share physical storage:

| Feature | Function | What the fabric must make available |
|---|---|---|
| Current consequence | Keep, combine or supersede | An active value and a way to read it at the decision |
| Evidence and authority | Check, challenge or undo | Identified sources, versions, order and access to displaced evidence |
| Prior computation | Assign credit | The selected address, its inputs and a way to check the predecessor or replay it |
| Unresolved alternatives | Direct attention | A question or intervention whose outcomes separate surviving explanations |

### Next discriminating trial

Use independently authored correction histories with a named source
and two entities. Include retries, superseding facts, retractions,
delayed corrections and reports that leave the current answer unchanged
while changing its justification. Ask for the current answer, its
witness and the result of applying one more update. Withhold which
messages are cues and which histories need distinct internal states.
Preserve the present failures as public controls.

1. Compare a recent window, a learned writable state, source replay,
   and a procedure that can request one distinguishing observation.
   Match evidence access and charge for requests and retained history.
   Test both the original task and a change of objective.
2. Freeze each learned version. Cut or delay the return; exchange
   addresses between cases. Separately train with those paths absent.
   Check both recovery and individual losses. Record whether the blamed
   predecessor was independently established.
3. Where compatible readings imply different answers, require a
   distinguishing source or deferral. Log ambiguous examples even
   when the favored interpretation happened to be correct. Check
   authority independently of the learner's prediction.
4. Freeze sources, graders, comparisons and binaries before inference.
   Keep the checkpoint and natural completion intact. Measure extraction,
   interpretation, reasoning, verification, answer quality, memory,
   first streamed text, completion time and transport separately on
   host and handset. Keep experiments outside production.
5. Retain the application gate per answerable panel: **100/100 complete
   supported answers, 50/50 pairs, zero unsupported approvals and zero
   previously correct answers lost**, then independent replication.
   Score mandatory deferrals separately. This synthetic study has no
   standing to clear that gate.

If two histories requiring different futures have already collapsed,
revisit representation. If they remain distinguishable but only upstream,
revisit access. If a correction reached the chosen operation, check that
the earlier path was valid. If several explanations still fit, seek
evidence on which they disagree before making a lasting change.
