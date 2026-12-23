# Can the switches learn where their commands go?

**Yes, within a fixed set of possible connections.** The circuit learned
which existing wire carried a command, retained that information across
a change of task and used it to choose a different first move. All three
functions ran through switches and timed copies of arriving pulses.

The clearest example is a pair of runs with **identical starting grids,
answers and targets**. On the new task the circuit tried six corrections
with fresh memory. With the wiring information from an earlier task it
tried one. The retained fact concerned the machine itself.

This is a simulated circuit. We supplied the physical paths, a calibration
schedule, the six possible assignments and a rule for comparing actions.
The circuit acquired its response records and narrowed the assignments
by observing what happened. No person or external planner picked the next
port during execution.

[Frozen Lincoln Manifold design](PLAN.md) · [Measured results](results.json)
· [Reproduce the experiment](AUDIT.md) · [Earlier host controller](../correction/README.md)

## RAW — what had to move into the fabric?

The [original counter](../correction/original.py) changes the grid on a
mistake. Its first eight changes from blank are identical whether the
target is OR or XOR. The [subsequent controller](../correction/routing.py)
learned which changes could help, but Python kept the alternatives,
planned routes and eliminated explanations. Here we replaced those
decisions with a fixed circuit.

The problem is still small enough to check completely. A three-by-three
grid has 512 starting switch patterns. Read its answer to each two-bit
input, in order `00, 10, 01, 11`. A balanced read restores the grid. The
desired four bits specify one of 16 operations. After seeing the four
initial predictions, a teacher supplies those bits once. From then on,
the circuit can read its own answers and send one pulse at a time.

Three commands, **A, B, C**, enter three physical sites **0, 1, 2** in
some order. With the wires hidden the circuit starts with all six orders
possible. An assignment stays fixed for the duration of a task. The
controller never reads the grid's switch orientations.

## NODES — what does a pulse teach?

| Function | What the switches do | What we supplied |
|---|---|---|
| Measure | Write four observed responses into each of 256 records. | A fixed sweep of pulse counts and their neighbor relationships. |
| Remember | Retain possible combinations of position and wiring. | Capacity for six assignments at every position. |
| Predict | Move each surviving possibility to the position that the chosen command would reach under that assignment. | The six possible command permutations. |
| Check | Suppress a possibility when its predicted responses disagree with the next observation. | Four restoring probes and equality tests. |
| Choose | Propagate reachability from the requested operation and take a command on a shortest remaining possibility. | Thirteen propagation stages and priority A, B, C for ties. |
| Transfer | At the next task, keep each surviving wire assignment and reopen all grid positions. | A new-task signal and a choice to retain or discard prior evidence. |

The same local rule runs in the data grid and the controller. A pulse
travels north or east according to the current switch, which then flips.
Two simultaneous arrivals merge. The connections that copy a pulse to
a later tick are explicit parts of the machine. An isolated rectangle
without those connections has different capabilities.

## REFLECT — the evidence

### 1. A specific piece of knowledge changed the next action

In this example the actual connections are A→0, B→1 and C→2. The
controller initially knows none of them. The first task starts from the
blank grid, which performs AND. The requested answer is zero on every
input. Here are the first three observations of the [recorded run](results.json).

| Observed operation | Wiring assignments still possible | Next command |
|---|---:|---|
| AND | 6 | A |
| XOR | 4 | B |
| XNOR | **1** | A |

After two changes the circuit had identified all three connections.
The requested operation still took five more changes to reach. Knowing
how the machine is wired and solving the current task have different
stopping points.

Now replace the grid with field 30. It answers one on `00` and `10`.
The new target is NOR, one only on `00`. Keep the same connections.
Start both versions with the same register file. Change just the pulse
that says whether to reuse the surviving assignments.

| Opening signal | Corrections chosen | Final operation |
|---|---|---|
| Start with all assignments | A, A, B, A, A, B | NOR |
| Carry the surviving assignment | **B** | NOR |

The [clock-by-clock test](test_pathways.py) checks both branches. It
also holds the first command and resulting grid fixed, then replaces
only the feedback. With the circuit's own XOR observation the next
command is B. With the other run's reply it is A. A prior consequence
has a physical path to a later choice.

### 2. Exhaustive controls

Each run counts as successful only if all four actual answers match
the target. The 512 initially correct cases per assignment are included.

| Condition | Exact tasks | Other outcomes |
|---|---:|---|
| Known connections | **8,192 / 8,192** | None |
| Known, discard history on every read | 6,604 / 8,192 | 1,588 cycles |
| Hidden connections | **49,152 / 49,152** | None |
| Hidden, discard history on every read | 17,280 / 49,152 | 31,872 cycles |
| Hidden, disconnect the calibration writes | 3,072 / 49,152 | 38,160 contradictions, 7,920 other silent failures |
| Hidden, receive another run's observations | 18,464 / 49,152 | 30,688 silent failures |

Disconnecting calibration left only the initially correct cases.
For the last control, the other run started at the same grid with the
same target but with the destinations 0 and 1 exchanged. Only its
observations entered the recipient's evidence path. The recipient's
own answers still determined success. It settled on **one wrong wiring
in 31,384 cases**. Even a genuine observation can teach a false
relationship when it belongs to a different action history.

With their own feedback the switches kept the true wiring in every
hidden trial. They identified it uniquely in **34,678**. The other
**14,474** trials ended with the correct answers and several possible
assignments. A successful task alone cannot certify the internal account
of which wire did what.

### 3. Which costs changed?

For a fixed starting grid, a search whose only target-dependent
instruction is “continue” or “stop” must first encounter 16 different
operations at 16 distinct positions. The sum of those positions is at
least `0 + … + 15 = 120`. Across 512 starts that is **61,440 changes**
for any complete search using that restricted interface. With six
assignments the bound is **368,640**. The new circuit sees the target
and the actual responses, so it can choose different directions.

| Condition | Task changes | Including one calibration | Most changes on one task |
|---|---:|---:|---:|
| Original four-stage counter, known wiring | 202,020 | 202,020 | 240 |
| Earlier host controller, known | 34,900 | 39,132 | 16 |
| **Switch circuit, known** | **37,404** | **37,698** | **19** |
| Earlier host controller, hidden | 266,580 | 270,812 | 21 |
| **Switch circuit, hidden** | **283,686** | **283,980** | **20** |

Both circuit totals clear the corresponding bound. Compared with the
earlier host planner, the circuit spent more changes during correction.
It used a simpler tie rule and a shorter calibration sweep. A change
is one isolated pulse into the grid. A four-answer observation costs
four additional probes. Including calibration, the circuit used 183,408
probes in the known panel and 1,332,376 in the hidden panel.

There is a substantial cost in machinery. The original counter used
27 sites. This construction uses **170,147 sites, 214,303 timed copies
and 274 ticks per decision**. The [audit](AUDIT.md) counts the storage,
clocking and external preparation separately. These experiments do not
establish an advantage in speed, energy or physical area.

### 4. What carries across tasks, and when does it become harmful?

Use the same first task, blank to constant zero, once under each of
the six assignments. Then give each resulting memory every one of
the 8,192 possible new tasks. The first task is fixed here. The
[earlier host experiment](../correction/README.md) varied both tasks.

| Second task | Exact | Fewer changes than fresh | Equal | More | Unsolved |
|---|---:|---:|---:|---:|---:|
| Connections retained | 49,152 | 12,470 | 33,442 | 3,240 | 0 |
| Sites 0 and 1 exchanged | 28,250 | 7,930 | 19,040 | 1,280 | 20,902 |

With stable wiring, retaining the assignments reduced second-task
changes from **283,686 to 250,666**. It saved 41,676 changes on some
tasks and cost 8,656 extra on others. One regression in the record
takes seven changes instead of six. The 33,020 net saving measures
reuse when the first task has already happened.

When the wires changed, the retained set excluded the new truth in
24,576 cases. In 20,902 the next observations exhausted the remaining
possibilities before success. In **1,840** the circuit reached the
requested operation with just one assignment left and that assignment
was wrong. The control deliberately never reopened a rejected possibility.
Starting with fresh wiring uncertainty succeeded on every one of the
same second tasks.

**Intermediate damage also matters.** With hidden connections and fresh
memory, 40,804 successful trials disturbed at least one currently
correct answer. In 36,146 the number of errors increased at some point.
That is compatible with perfect final answers on this isolated grid.
It would be unsafe to expose every intermediate state as a verified
replacement for a live system.

## SYNTHESIZE — where the boundary moved

The circuit learned two kinds of information:

1. **What a change can do.** The sweep wrote a map of observed responses
   at positions related by known pulse counts.
2. **Which path a command actually took.** Each action committed the
   circuit to predictions about its next observations. Transfers reused
   the surviving assignments after the particular grid and target changed.

The standalone [C clock](clock.c) received the drives and connections
before execution. Starting with blank switches, it reproduced the
observations, commands, surviving assignments and selected distances
for **all 57,344 intact cases**. It has no representation of a goal,
graph search or wiring hypothesis. Its only computational operations
on the simulated sites are propagation, merging, copying and switching.

This establishes that the **runtime corrective decisions** can reside
in this augmented fabric. The architecture embodies a design for how to
learn. We supplied the ports, timing, calibration procedure, count
geometry, possible assignments and decision rule. The experiment leaves
open how a machine could discover that organization, form a new physical
connection, handle noisy evidence or scale to an unfamiliar environment.

### Next discriminating test

The swap failures expose a specific missing function: recognizing when a
previously useful constraint has expired. Keep the successful circuit
frozen as a control. Give the next version no signal about whether a
connection changed. Preserve both the retained and the fresh alternatives
until an observation separates them. Test unchanged wires, actual swaps,
and a correct answer reached while the wiring account is wrong.
Count extra probes, unearned certainty, missed changes, recoveries and
losses from unnecessary resets. A contradiction alone would miss the
1,840 wrong singleton assignments above.

No checkpoint inference or device testing was part of this experiment.
These finite Boolean tasks do not clear the factual-answer, zero-loss or
independent replication requirements for Moltar.
