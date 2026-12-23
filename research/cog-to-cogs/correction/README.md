# Can a learning system direct its own corrections?

The original circuit **learns a rule by searching until the errors
stop**. Which rule it wants has no influence on the destination of its
next error pulse. We tested what changes when a controller can observe
the consequences of a pulse, remember them and choose the next port.

On all 8,192 combinations of starting grid and target, the original
counter needed **202,020 changes**. The new controller needed **34,900**
plus **4,232** for calibration. It also solved all 49,152 cases with
the command wiring hidden, covering all six assignments including the
original one. The new controller runs in Python on the host. The grid
still uses the original local rule.

The most important constraint showed up even with complete information.
**In 2,404 cases every successful path had to increase the error count
somewhere.** This matters for deciding which changes can safely be
made to a live system.

[Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
· [RAW, NODES and frozen protocol](PLAN.md) · [Results](results.json)
· [Reproduction, proofs and costs](AUDIT.md)

## RAW — what did the earlier experiment establish?

The [original program](original.py) has a three-by-three grid. Each site
sends an arriving pulse north or east according to its switch orientation,
then flips. A balanced query reads one response and restores the switches.
Four queries, one for each pair of input bits, reveal the operation the
grid currently performs. The four desired responses specify a target
such as AND, OR or XOR.

The program predicts before it receives the correct bit. On a mismatch
a four-stage counter routes one pulse into the grid. The pulse flips
every switch it visits. The operation can change or stay the same.
Correct predictions leave the grid alone. Under repeated coverage of all four
inputs, the selected wiring converged for every start and every target.
We reproduced the 196,608 runs, including all 24 input orders. The
longest took 240 mistakes; the largest number of presentations to
reach the target was 453.

Consider two teachers, one asking for OR and one for XOR, both starting
from a blank grid. The first eight changes are identical. At that point
the grid performs OR. With the OR teacher there is no further error.
With the XOR teacher the search ends after 58 changes. The teachers
can elicit errors on different inputs at different times. The sequence
of changes is indexed only by **how many mistakes have occurred**.

## NODES — separate the jobs

| Job | Signal or resource | Distinguishing test |
|---|---|---|
| Decide whether to change | An observed mismatch | Disconnect the return. Can an initially wrong rule change? |
| Make a solution accessible | Available entry sites | Allow every possible sequence through a restricted set of ports. |
| Choose a direction | Predicted effects of alternative changes | Beat a bound applying to every sequence that knows only when to stop. |
| Locate the current state | Consequences of previous actions | Hold all four current predictions fixed while changing hidden switches. |
| Learn the route | Persistent knowledge of command effects | Exchange wires without telling the controller. Give it a new task and a fresh grid. |
| Protect earlier work | Independent validation and a reversible trial | Check whether restricting each change to preserve correct answers can prevent success. |

## REFLECT — where does the direction come from?

### 1. A structural limit of the original search

Among all 3,125 assignments in the four-stage family, 312 reached
all sixteen targets from every starting grid. The first complete
assignment was the historical choice. Other assignments took fewer
changes. No one- or two-port subset can reach all sixteen from any
single field, even with arbitrary routing among those ports. Four
of the ten three-port subsets suffice from every field. The historical
assignment uses one of them, sites 0, 1 and 2 along the bottom.

There is a stronger comparison than finding a good counter. Fix one
starting grid. Suppose every unsolved target sends the same message,
“continue,” between changes. The first visits to the sixteen different
rules must occupy sixteen different positions on a common path.
Even a path with no repeats needs at least

```text
0 + 1 + 2 + … + 15 = 120 changes summed across targets
512 starts × 120   = 61,440 changes
```

This holds for any complete target-independent sequence with that
interface, including one specialized to the starting field. An observer
who receives the identity or timing of a missed input has a richer
interface. The earlier counter ignores both for routing.

| Strategy | Total changes / 8,192 tasks | Largest count on one task |
|---|---:|---:|
| Original four-stage wiring | 202,020 | 240 |
| Best total in that complete family | 179,670 | 151 |
| Best worst case in that complete family | 186,984 | 143 |
| Controller using measured consequences, known port names | **34,900** | **16** |
| Shortest paths if all hidden switches were visible | 27,938 | 13 |

All strategies in this table reach every target. The counter figures
start at phase zero. The controller uses only the original three ports.
It has all four desired answers by the time it chooses its first port
and probes all four grid responses after every change. One change means
one pulse through the grid, even if several predictions were wrong.

Calibration adds 4,232 pulses and 16,384 probes. Charging it once to
the known-port panel gives **39,132 changes**, below the 61,440 bound.
There were **188,752 probes** including calibration. Reading four
outputs per decision is extra information. The experiment establishes
an advantage in number of changes; CPU work, memory traffic, latency
and energy can change the practical comparison.

### 2. Today's operation hides the consequences of tomorrow's change

The [calibration](routing.py#L17) starts from blank, applies isolated
pulses and records the four responses at each observation. It has no
teacher and cannot inspect switch orientations. We supplied the ports,
the schedule and the fact that isolated pulse counts suffice to index
these observations. This particular sweep visits all 512 fields.

Group observations by identical present answers. Then split groups
whenever an action would take two members to different groups. Repeat.

| What has to agree? | Distinct groups |
|---|---:|
| All four responses now | 16 |
| Also after any one change | 169 |
| Also after any two changes | 247 |
| Also after any three changes | **256** |
| Every finite sequence of changes | **256** |

The last two rows agree because the partition stopped changing. Each
final group contains two physical fields. Only the northeast switch
differs: both of its exits leave the board and we observe the arrival
before departure. Four bits describe present behavior; eight bits are
necessary and sufficient to index every distinct future behavior for
these probes and actions. This is a capacity bound. It does not give
the observer those eight bits at the start of a task.

Take fields 5 and 10. Both answer zero on **every** input. The target
is NOR, which answers one only on `00`.

| Hidden field | First ports on a shortest path to NOR |
|---|---|
| 5 | 0 |
| 10 | 1 or 2 |

Every present answer, target and error is identical; the sets of
optimal first actions are disjoint. Of 240 distinct unequal pairs
of current and desired rules, **173** have no first action that is
shortest for every compatible field. Those groups contain 6,376
start/target cases. This is a limit on guaranteed optimality from a
snapshot. Longer routes can still succeed.

### 3. Sometimes all useful paths first make the answer worse

Start at switch word 13. The target is zero on every input. Just one
answer is wrong.

| Choice | Inputs answered incorrectly afterwards |
|---|---|
| Leave it unchanged | `01` |
| Pulse at port 0 | `00`, `10` |
| Pulse at port 1 | `10`, `11` |
| Pulse at port 2 | `10`, `01` |
| Pulse at port 2 **twice** | None |

The two changes follow fields `13 → 9 → 301`. All three first moves
double the number of errors. Rejecting every such move prevents the
repair. We checked all possible paths under four restrictions, including
the 512 cases already correct.

| Allowed changes | Tasks with a successful path / 8,192 |
|---|---:|
| Strictly reduce the number of errors each time | 2,382 |
| Keep every previously correct entry correct, allowing neutral steps | 3,144 |
| Allow exchanges of correct entries, never increase total errors | 5,788 |
| Allow temporary increases in errors | **8,192** |

Thus 5,048 cases required disturbing an already correct entry somewhere.
In 2,404 cases even the total number of errors had to rise. These are
properties of this action graph. For Moltar the practical implication
is to explore changes in an isolated copy, verify the complete result
against the protected answers, and retain the previous version until
the replacement passes.

### 4. A pulse can change the system and reveal which system it is

The [host controller](routing.py#L82) uses the measured transitions
to compute the shortest remaining distance to each target from each
possible state. At the start it keeps every state compatible with
the four answers. When command assignments are hidden it also keeps
all six ways that three commands could connect to three ports.

1. Choose a command that moves at least one of the closest surviving
   possibilities one step closer. Break ties by the sum of all remaining
   distances, then by command number.
2. Send one pulse. Observe the four resulting answers.
3. Advance the hypotheses and remove those that predicted a different
   result. Continue from the new set. Stop on exact agreement. Suspend
   if the observed response contradicts every hypothesis.

Why can this work even when the first guess is wrong? Each move either
eliminates possibilities or leaves their number unchanged and reduces
the smallest remaining distance. If the actual system is represented
in the set and observations are accurate, the true possibility survives.
This gives a finite termination argument. The tie rule is a design
choice; we make no claim that it minimizes expected cost.

Return to the blank grid. With known wiring, the controller now chooses
different commands for OR and XOR:

| Target | Ports used, in order | Changes |
|---|---|---:|
| OR | 0, 2, 0, 2 | 4 |
| XOR | 1, 2, 0, 0 | 4 |

Port 0 would have produced XOR immediately on this particular grid.
The controller only knew the starting operation was AND. Its choice
for XOR illustrates the cost of uncertainty about the hidden switches.

| Information retained | Exact tasks | Other outcomes |
|---|---:|---:|
| Correct port names, current answers alone | 6,484 / 8,192 | 1,708 cycles |
| Correct port names and history of effects | **8,192 / 8,192** | None |
| Trust the old names after a swap¹ | 6,658 / 40,960 | 34,302 contradictions before success |
| Hidden names, forget effects after every change | 17,280 / 49,152 | 31,872 cycles |
| Hidden names, retain effects | **49,152 / 49,152** | None |

¹ Five nonidentity permutations. In 148 of the 6,658 successes the
actual response reached the target and contradicted the stale map on
the same step. We credited the measured answer and flagged the surprise.
The two hidden-name rows include all six permutations.

With all six assignments possible, the current answers alone give
each command the same score. The forgetful policy always picks command
0. Remembering effects broke that symmetry. The controller used 266,580
changes across the six assignments, with at most 21 on one task. It
uniquely identified the wiring in **33,834** cases. The other **15,318**
ended with the right operation and multiple plausible wirings.

### 5. Does the acquired knowledge help a different task?

Keep the physical connections, replace the grid with an independent
starting field and independently choose the target again. Retain only
the possible command assignments. Compare against starting the second
task with all six assignments possible.

| Effect on the second task | Ordered task pairs |
|---|---:|
| Fewer changes | 140,820,932 |
| Same number | 222,536,628 |
| **More changes** | **39,295,624** |
| Unsolved | 0 |

Across `6 × 8,192² = 402,653,184` pairs, prior experience reduced total
second-task changes from 2,183,823,360 to 1,805,262,904. It saved
487,133,320 changes where helpful and cost an extra 108,572,864 where
harmful. These are exact counts over constructed cases. They imply no
traffic frequencies.

One [regression](test_correction.py#L110) starts with the identity
wiring. The first task correctly establishes it. On the next task,
field 21 with a constant-zero target, the fresh controller tries command
0 and succeeds immediately. The informed controller tries command 2
twice. Knowing the true wiring changed the preferred move while the
starting grid was still uncertain. The extra information was accurate;
the supplied policy used it in a way that cost a step on this case.

## SYNTHESIZE — what the fabric must carry

The earlier circuit supplies a **search and stop** mechanism. The new
controller directed changes using a model of how actions affect the
computation. The useful feature was a relationship: *given the present
observations, what would this particular intervention change?*

| Feature | Function | Fabric requirement |
|---|---|---|
| Discrepancy | Decide whether to change | A return signal linked to the prediction |
| Possible consequences | Compare directions | Memory of observed transitions and accessible actions |
| Unresolved alternatives | Update the interpretation of a result | Retain the command and its predicted effects until the reply |
| Stable connection information | Transfer across tasks | State that survives a reset of the current problem |
| Protected result | Explore and verify a replacement | Isolation, validation and rollback |

The original mismatch comparison and four-stage counter execute in the
cellular simulator. The new calibration schedule, grouping, planner,
hypothesis memory and comparison of alternatives are **host functions**.
The controller knows the form of the uncertainty: one of six fixed
permutations. These results demonstrate what observed consequences can
do for a controller. They leave autonomous discovery of a controller,
new physical connections and learning in an open environment unresolved.

### Next decisive experiment

Move the smallest useful choice into the fabric. Keep the grid,
the three destinations and the exhaustive panels. Give the selector
only pulse observations, the target and the previous command. Start
with a fixed declared memory allowance. Use the existing counter, the
host planner and the no-history condition as controls.

* Require the same program to select the next port and update its own
  routing memory. After launch the host may supply probes and clocks;
  it must never compute the next destination or prune hypotheses.
* Compare with a version that loses its command history and one that
  receives another run's outcome. Test hidden wire changes between
  tasks. Preserve failures to reach the target, earlier correct answers
  lost, increased costs and incorrect certainty about the wiring.
* Require all 8,192 known and 49,152 hidden cases to reach the exact
  target. To demonstrate direction, beat the stop-only bound under
  identical observation opportunities, accounting for calibration.
  Count sites, connections, probes, clocks and storage independently.
  Measure actual latency and energy before claiming a device advantage.

These binary tasks have complete labels and reproducible interventions.
They cannot certify factual answers, source interpretation or the
reliability of live chat. The existing supported-answer, counterfactual,
zero-loss and independent replication gates remain in force.
