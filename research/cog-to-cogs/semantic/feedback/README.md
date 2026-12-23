# Can computational feedback direct attention?

**Yes, in a finite test of evidence acquisition.** With four chances to
inspect eight hidden rulings, the best fixed choice settled 144 of 256
possible cases. A controller receiving one bit after each of the first
three inspections settled **192**. Exhaustive search found no better
strategy with the same observations. The useful bit was: **can the
component I just queried now answer its part of the question?**

The controller failed an important test when the groups changed size.
It lost 16 answers that a fixed selection had established. The result
supports a mechanism for steering. General learned attention, a working
Flynn observer and a safe change to Moltar remain open.

This [Lincoln Manifold pass](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
uses the earlier Motorola inventories and hypothetical rulings. Each
case is a possible resolution of a controlled record. All actions,
feedback and new proof decisions below were simulated on the host.

[RAW and NODES](PLAN.md) · [Measurements](results.json) ·
[Calculation and correction](AUDIT.md) · [Proposed Flynn experiment](#synthesize--where-flynn-could-help)

## REFLECT — stopping and steering

**A signal can steer attention when it separates situations in which
different next observations are useful.** To test that, hold the number
of observations fixed and break the link between the signal and the
current situation.

### Two lessons from the earlier question

The [previous analysis](../fidelity/README.md) preserved the identities
of unresolved events. The [recount](compare.py#L36) separates two uses:

* **When to stop.** Each of 100 logs had eight pending kicks before
  the first certain score. Over all 25,600 completions, reading them
  chronologically until one counted established the first scoring play
  using 51,000 disclosures. Reading all eight took 204,800. The order
  never needed to change. The exact count required all eight every time.
* **Where to look.** In the first game, 255 partial histories had exactly
  one pending ruling that could change the first score. The 13 current
  decisions, citations, deferral reasons and count interval distinguished
  only 128 groups. With one request for a named play, the best choice
  using that summary could find the decisive ruling in 128 cases.
  Knowing which play was pending located it in all 255.

Why can't a global “answer ready?” flag steer this search by itself?
Before the first proof, every reply to that flag is identical: *no*.
Given the same starting state, a controller seeing only that flag must
follow the same sequence until it stops. Internal randomness can mix
fixed sequences. It cannot beat the best one on the exhaustive total.
Local progress can differ while the overall answer is still unknown.

### Same observation, opposite directions

Use just the eight pending plays from `g0`, Game East. IDs, distances
and completeness of this list are given. Each play can independently
count or be void. One inspection of a named play reveals its ruling.
These are **new questions** about that subset of the game.

| Below 30 yards | At least 30 yards |
|---|---|
| 00: 21, 01: 28, 04: 27, 07: 26 | 02: 35, 03: 42, 05: 34, 06: 41 |

Start in the lower band. Suppose **Play 00 counted**. The entire question
is still unresolved in both tasks:

| Question | What happened inside the lower-band check? | Next inspection |
|---|---|---|
| Did **both** bands have at least one counted kick? | Yes for this band. Play 00 is a witness. | Switch to Play 02 in the upper band. |
| Did **either** band have all its kicks count? | Still open. One counted kick cannot establish all four. | Stay for Play 01 in the lower band. |

Suppose 01 and 02 are void and 03 counts. For **both**, the path
`00 → 02 → 03` proves yes with 00 and 03. For **either**, the path
`00 → 01 → 02` proves no with 01 and 02. The same switch chose both
paths. The component doing the local check knew the question.

The [observer](loop.py#L60) receives two ordered queues, remembers which
one it just used and receives a bit after each read. It sees no future
rulings, question, global verdict or answer key. The [local check](loop.py#L33)
emits `1` when its part is settled and `0` while open. Its output includes
no address. The observer knows which component it just queried. If
messages arrive late or concurrently, that assumption breaks.

### How the switch was chosen

On a separate six-item inventory, two groups of three, we tried all
four ways of responding to a bit. The score was the number of complete
answers to **both** after three reads over all 64 outcomes. We did this
once with the local bit and once with the raw ruling (`1` for counted).

| Response to 0 / response to 1 | Local bit | Raw ruling |
|---|---:|---:|
| Stay / stay | 8 | 8 |
| **Stay / switch** | **40** | **40** |
| Switch / stay | 0 | 8 |
| Switch / switch | 24 | 24 |

Both searches selected the same rule. We kept it for both questions.
The local bit already incorporates the meaning of the task. It is a
byproduct of a programmed proof procedure. We supplied the two queues,
the local tests, the action space and the scoring rule. The search chose
one of four policies. It did not discover event identity, the two
concepts of “any” and “all”, or a general way to read prose.

### Is the feedback doing useful work?

Here every procedure gets exactly four inspections, even if the proof
arrives early. The observer controls only the selection. The answer
engine always uses the actual rulings obtained in the target case.
Any sufficient proof earns credit. A missing proof requires deferral.

| What selects the next play? | Both: proved / 256 | Either: proved / 256 |
|---|---:|---:|
| Chronological order | 144 | 144 |
| Best fixed selection | 144 | 144 |
| Same schedules, assigned independently of the current case¹ | 116 | 116 |
| Local signal computed for the other question | 80 | 80 |
| Raw ruling, switch selected on the first question | 192 | 64 |
| **Local signal for the actual question** | **192** | **192** |
| Best adaptive decision tree | 192 | 192 |

¹ Each of the 256 complete schedules was applied to all 256 outcomes.
That gives exactly 29,696 proved decisions in 65,536 combinations per
question, equivalent to 116 per 256. The intervention preserves the
frequency and order of inspections while removing their dependence on
the current evidence. All 70 fixed subsets taken equally gave 8,800
proofs in 17,920 combinations. [Audit details](AUDIT.md) include what
happens if the unused tail after an early proof is filled differently.

**Accounting.** The local rule proved 192, withheld 64 and made zero
unsupported commitments on each question. For each tested eight-play
partition and goal, the checker compared all 6,561 partial assignments with their
possible completions. It also removed all evidence outside the cited
rows and checked the proof again, retaining the stipulated inventory
and task. Withholding a decision on currently insufficient evidence is
safe; those 64 cases remain unsolved at this budget.

For **both**, the best fixed selection inspects two from each band.
Each pair has three ways to contain a counted kick and one way to miss.
That proves yes in `3 × 3 × 16 = 144` cases. With feedback, the first
lower-band witness can arrive on read 1, 2 or 3 and leave enough reads
to find an upper-band witness in 112, 48 or 16 cases respectively.
Another 16 cases expose an entirely void lower band. Total:
`112 + 48 + 16 + 16 = 192`. Exchanging counted and void and reversing
the verdict gives the other question. These are symmetric tests.

**A limit on surprise.** Every unseen ruling halves the remaining
complete assignments. Under equal weighting, the predicted probability
of a counted kick is always one half. Absolute prediction error and
information gained about the entire hidden record are tied across
actions. After a lower-band witness, another lower-band ruling still
halves the possibilities but cannot change the answer to **both**.
The distinction is the effect of the observation on a particular claim.

### How much communication is enough?

Allow the observer to remember everything it has been told. Fix the
permitted times for messages before the run. Compute the **best**
controller separately for each goal and channel. These maxima answer
a different question from transfer of a single frozen switch above.

| Times one bit may be sent, after read… | Maximum proved after four reads |
|---|---:|
| None | 144 |
| 1, 2 or 3 alone | 160 |
| Any two of 1, 2 and 3 | 176 |
| All three | 192 |

The local bit, the raw ruling and the best possible one-bit encoding
of the past reached identical ceilings here. A controller designed for
the second goal can invert its reaction to the raw ruling. The frozen
raw switch did not. The local bit made the same policy usable across
the change of question by moving task-specific work into the sensor.
No new information about the world was created by computing it.

Timing matters too. Even if the observer sees the entire first two
replies after read 2, with no other messages, the maximum is **176**.
At that time a single bit can choose only two continuations and caps
coverage at **160**. The [tests](test_feedback.py#L101) check this
distinction directly. These are numbers of logical messages. We have
no measurement yet of their device cost or required transport bandwidth.

### Can the same guarantee be reached with less work?

| Reads allowed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Best fixed selection | 0 | 0 | 64 | 96 | 144 | 168 | 196 | 226 | 256 |
| Local feedback | 0 | 0 | 64 | 128 | 192 | 232 | 248 | 254 | 256 |
| Best adaptive selection | 0 | 0 | 64 | 128 | 192 | 232 | 248 | 254 | 256 |

Now let every method stop at its first proof. To settle all 256
outcomes of either goal, reading everything costs 2,048 disclosures.
The best single fixed order with stopping costs **1,154**. The local
switch costs **930**, matching the minimum over adaptive trees. The
worst case still takes eight. Of the savings from reading everything,
894 disclosures can be saved by stopping on a fixed order and another
224 by changing the order in response to feedback.

This gives a break-even condition for a device trial. If each inspection
has the same cost, the added expense of sensing and routing across 256
cases must be less than the cost of 224 inspections to save resources
relative to fixed order with stopping. If costs differ, measure them per
action. The observation counts alone establish no latency or energy saving.

### Where the rule fails

At four reads, 36 fixed selections tied for best on `g0`. Relative to
the prespecified tie break (00, 01, 02, 03), feedback gained 48 decisions
and lost zero. Relative to some equally good fixed selections it lost
**39**. A higher total can conceal a loss to a particular user.

At the same 30-yard boundary across all 100 inventories, the local rule
proved 20,416 of 25,600 decisions per goal. The best fixed subsets proved
15,424, and the adaptive ceiling was 20,608. The gap of 192 came from
the 12 inventories with five lower and three upper plays. The other
lower-band sizes were two (16 logs), three (44) and four (28).
The logs reuse structures. These totals describe the enumerated cases.

Move the split through the eight distinct distances of `g0`. The rule
still starts in the lower band. Each row uses four reads; both goals
gave these results. Gains and losses use the declared fixed tie break.

| Lower : upper | Best fixed | Local | Best adaptive | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| 1 : 7 | 240 | 240 | 240 | 0 | 0 |
| 2 : 6 | 208 | 224 | 224 | 16 | 0 |
| 3 : 5 | 144 | 208 | 208 | 64 | 0 |
| 4 : 4 | 144 | 192 | 192 | 48 | 0 |
| 5 : 3 | 144 | 192 | 208 | 48 | 0 |
| 6 : 2 | 208 | 208 | 224 | 16 | 16 |
| 7 : 1 | 240 | 224 | 240 | 0 | 16 |

At 7 : 1 only Play 03 is in the upper band. Suppose every play is
void. Reading 03 alone proves **both** false. The controller spends
four reads on the lower band (00, 01, 02, 04) and still cannot tell.
The first choice preceded every feedback message. A policy can need
information about the available actions **before** it sees the first
consequence. The failed starting rule remains in the comparison.

## SYNTHESIZE — where Flynn could help

### An operating principle

Separate three questions for every unresolved claim:

1. **What difference could still matter?** Exhibit two readings that
   require different commitments, proofs or responses to an update.
2. **Which observation could distinguish them?** Identify the source,
   operation, permitted scope, cost and what each possible result would
   change. A missing source may require new evidence. A dropped qualifier
   may require rereading the existing evidence.
3. **Did the observation have the effect it should?** Independently
   check what changed and what should have stayed fixed. If a source
   changes “counted” to “void” while the eligibility record stays
   identical, investigate even when the answer number stays the same.

For a finite task, group histories by what the observer can see. For
each history list the next actions that meet the desired guarantee.
If the lists have no common action, the observer needs a finer signal,
more observations, or a weaker guarantee. A common action solves that
decision only; repeat the check for subsequent decisions. This is a
way to design the observer's inputs starting from what it must do.

### The possibility space

| Feedback source | What it could regulate | What would invalidate the interpretation |
|---|---|---|
| Queue depth, memory pressure, latency, thermal state | Admission, scheduling and optional background work | Dropping difficult requests makes measured latency look better |
| Prediction residuals, model scores, changes in activations | Candidates for additional scrutiny | A familiar mistake stays predictable, or a harmless edit moves the scores |
| Unresolved local checks and their dependencies | Which source, clause or time interval to inspect next | An omitted clause generates no check |
| Expected changes that failed to occur | Reopen a reading, compare revisions or inspect an update gap | The prediction and the check share the same faulty extraction |
| Conflicting witnesses or incomplete delivery | Ask for identity, event time, authority or a missing revision | A repeated delivery is mistaken for corroboration |
| Outcomes after a chosen observation | Learn which interventions answer which questions | The observer sees only the consequences of its own selections |
| Independently sampled audits and external outcomes | Revise routing preferences and propose durable changes | A self-generated answer is counted as external confirmation |

The [red team](../redteam/README.md) found that all 400 unsupported
saved approvals through the legacy importer agreed with fresh answers.
That failure is decisive here. A controller that trusts only the
reader's own “settled” flag could direct resources away from every one
of those errors. A quieter signal can mean a blind spot.

### Three timescales and an independent check

* **Fast — regulate work.** Observe resource pressure and processing
  failures. Route, queue or suspend optional work. Preserve pending
  obligations and rejected publications. A resource limit supplies
  no evidence for a factual answer. Measure backlogs, starvation and
  oscillation as well as latency.
* **Intermediate — allocate attention.** Give Flynn the question,
  available actions and outstanding dependencies. Each observation
  carries a request ID, source revision, affected claim and the local
  state before and after. Require an independent receipt for the
  evidence. Reject stale replies, detect repeated unproductive actions
  and return the unresolved alternatives if no useful action remains.
  The one-bit demonstration assumes synchronized delivery and known
  queues. Real sources need this extra context.
* **Slow — adapt.** Record which interventions recovered support,
  uncovered an error, preserved a correct answer or wasted work.
  Test new policies in shadow mode against immutable baselines. Keep
  unverified associations provisional. Changes to routing, source
  evidence and durable beliefs require separate review and rollback.
* **Independent check.** Reserve observations outside Flynn's control,
  including quiet and repeatedly skipped cases. Log available actions
  and the selection mechanism. In controlled trials, collect the
  outcomes of the alternatives too, keeping them hidden from the
  controller. Require independent adjudication before crediting a
  discovery or a lasting update.

This gives the proposed observer authority to ask for another look.
The evidence and verifier retain authority over what can be asserted.

### First experiment beyond a designed signal

**Decision:** test whether a regulator can discover what to inspect
when no component hands it a trusted local completion bit.

1. Reserve independently authored records in two domains. Include
   game rulings and payment corrections, familiar wording with changed
   consequences, novel but irrelevant details, hidden scope changes,
   delivery failures and genuinely unavailable facts. Keep the earlier
   failures as public controls. Independently adjudicate the evidence,
   permitted actions, current claims and possible next outcomes.
2. Supply the same initial observation to every policy. Offer priced
   actions: reopen a source span, inspect the surrounding text, look up
   an event link, check publication status or request one authoritative
   clarification. Keep hidden evidence and scoring labels outside the
   observation stream. Separate information available before the first
   action from the traces generated afterwards.
3. Compare fixed order with stopping, matched random selection, raw
   observations plus the goal, prediction error, programmed local checks
   and a policy trained only on outcomes of earlier trials. Withhold
   task-specific completion flags from the last policy. Freeze it
   before the new domain. Change objectives without changing the record.
   Replay unrelated, delayed and wrong-goal feedback without corrupting
   the verifier. Check if any benefit survives the strongest equal-cost
   baseline and disappears when the causal link is broken.
4. Measure **coverage at equal cost** and **cost at equal coverage**.
   Separately report unsupported answers, lost correct answers, necessary
   deferrals, proof errors, unanswered but answerable cases and user
   interruptions. Count repeated reads, failed acquisitions and work
   inside the sensor. Measure extraction, interpretation, reasoning,
   observer, verification, memory, first streamed text, completion,
   transport and energy on the M4 and physical Motorola. Include the
   observer-off control and a sanitizer replay.
5. Freeze the protocol, sources, graders, order and binaries first.
   Keep the checkpoint fixed and let generation finish naturally.
   Isolate all trials from live retrieval, sessions, stored answers
   and production defaults. For each answerable panel retain the
   **100/100 supported, 50/50 pairs, zero unsupported approvals and zero
   lost correct answers** gate. Test required suspensions separately.
   Stop after the locked comparison and require independent replication.

**What would count as emergence?** Here the controller selected a
switch inside a structure we supplied. Stronger evidence would be a
policy that learns, from consequences, which computations deserve
another observation; redirects when the objective changes; transfers
to independently authored tasks; and loses that ability when the
informative feedback is disconnected. Even then the claim concerns
behavioral allocation of attention. This experiment makes no claim
about the origin of transformer attention or general intelligence.

**When to repeat the manifold.** If the needed distinction never reached
the observer, revisit intake. If the observer saw it but had no useful
action, revisit acquisition. If it selected the right action and still
approved a false claim, revisit interpretation and verification. If
benefits disappear after accounting for acquisition and monitoring
cost, revisit which computations should run locally.

[Reproduce the calculations and inspect the failure record](AUDIT.md)
