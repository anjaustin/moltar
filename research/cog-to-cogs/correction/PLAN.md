# Does the fabric learn where to send a correction?

This [Lincoln Manifold pass](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
starts with the nine-site circuit and four-stage return path. Preserve the
original executable as `original.py`. Its results and the choice of the
first complete wiring are already known. Freeze this design, the inputs
and the new comparison before executing the new panels.

## RAW — what could explain the result?

From the same blank grid, one target took eight mistakes and another
took 168. Did a mistake reveal where to send the next pulse? Would the
first seven changes have been exactly the same for both targets? The
four-stage circuit sees whether a prediction failed. Every failure
advances a counter. A long search could settle on the right answer
simply because changing stops there.

The grid can perform every one of the sixteen operations. Yet with one
fixed return port some of them never appear from blank. Is there a
physical limit on the available changes? If several changes are possible,
can a signal tell them apart? What if every useful path has to damage an
answer that is already correct?

Two switch fields can currently give the same answers. One pulse might
expose a difference. Can the system acquire a model of those consequences
by acting on itself and observing what happens? How much supervision,
memory and extra work does this cost? A controller reading the simulator's
internal state would evade a central part of the problem.

Suppose the connections are exchanged after calibration. An agent that
knows how each port works can still misunderstand which command reaches
it. Could it correct the gate and simultaneously discover something about
its own connections? Would that discovery help again after the working
state and target have both changed? Which parts of this organization would
still have to be supplied?

## NODES — separate the mechanisms

| # | Observation | Dependency or tension |
|---|---|---|
| 1 | The target stays fixed. | Stability needs truthful teaching and sufficiently varied observations. |
| 2 | The probe restores the nine switches. | Safe measurement permits repeated tests, at a cost. |
| 3 | One correction can change several answers. | Local improvement can conflict with eventual reachability. |
| 4 | Error can authorize a change. | The same event can leave its destination entirely predetermined. |
| 5 | Return ports have different consequences. | No decision procedure can choose a missing physical action. |
| 6 | Hidden configurations can agree on the current rule. | Current predictions and the effects of modifying them are distinct features. |
| 7 | An intervention can serve two purposes. | It moves the grid and reveals how the path works. |
| 8 | A complete map costs observations. | Savings after calibration must be separated from the cost of acquisition. |
| 9 | Command names can be misleading. | A previously correct map may become unusable when wires change. |
| 10 | A problem can be solved with uncertainty left over. | Reaching a target need not identify the wiring. |
| 11 | A fact about the connections may survive a reset. | Reuse can help one task while delaying another. |
| 12 | The planner itself needs computation. | Host planning, fixed switching dynamics and self-organization are different claims. |

## REFLECT — what would discriminate between explanations?

**An error gates change; directing that change requires distinctions
between the consequences of available actions.** Three tests follow.

* **Convergence versus direction (1, 4, 5).** If all unsolved targets
  produce the same move, their first encounters occur along one common
  sequence. Sixteen rules first appear at sixteen different positions.
  This gives a lower bound for *any* search receiving only a stop signal
  between changes, even one with a better sequence than the old counter.
* **Immediate repair versus useful exploration (2, 3, 6, 7).** Compute
  shortest paths with privileged information as a reference. Ask whether
  the same first move can be shortest for all hidden fields with identical
  outputs. Remove moves that disturb correct entries or increase total
  disagreement. Any unreachable cases then establish limits of those
  restrictions, independent of a particular training rule.
* **Learning the mechanism versus learning one answer (8–12).** Learn
  transition effects from probes with no target. Withhold field identities
  at deployment. Secretly permute commands and retain only wiring
  hypotheses across tasks. Compare with forgetting and an obsolete
  mapping. Gains on independent new starts would identify a reusable
  consequence of experience. Account explicitly for supplied structure.

## SYNTHESIZE — locked comparison

### Common problem

Use the [unchanged grid](../../../archive/research/ca_routing/fabric.py),
balanced reads in order `00, 10, 01, 11` and one isolated, fully drained
return pulse per change. The original complete example uses sites
0, 1 and 2. Give the new controllers exactly these three destinations.
Use all 512 starting fields and all 16 target rules. Count each equally.
The instructor supplies the four correct bits once, after the respective
predictions. Read the four current outputs before the first change and
after every subsequent change. Stop on exact agreement. Each visit
costs four probes; every move costs one return pulse. A repeated
complete controller/environment state means failure. No arbitrary
cutoff. This common observation schedule differs from the historical
online frame. Count the latter separately.

### A. What the counter accomplishes

Reproduce the original search, literal circuits, phase and presentation
checks. Confirm that every erroneous input from the same field and
phase leads to the same successor. Recount the first complete wiring
and all complete depth-four cascades from phase zero. Report total and
maximum changes and separate minima. Include an unrestricted lower
bound for any common sequence with only a stop signal. Enumerate all
sets of up to three boundary destinations for the reachability question,
allowing arbitrary routing among them.

### B. What the action graph permits

For every target, work backwards from all exact fields. Compare shortest
unrestricted corrections, strictly improving moves, moves allowing equal
but never larger error counts, and moves that preserve every already
correct bit, including neutral moves. Count solvable pairs and retain
a concrete failure path. Among groups with the same current outputs and
target count how often no common first action can be shortest. These
calculations may inspect the grid. They supply bounds and audits only.

### C. What a controller can learn from consequences

1. **Calibration.** Start once at blank. Index observations by cumulative
   counts of pulses into the three ports. For isolated pulses the actions
   commute; periods divide 32, 16 and 8 respectively by remaining path
   height. These facts are supplied. Sweep all `32 × 16 × 8` counts
   using nested loops, finishing every loop. Each location records only
   the four answers. No switch readings, target labels, arbitrary state
   writes or shortest paths enter calibration. Merge locations that agree
   on present outputs and every possible future sequence of actions by
   repeated partition refinement. Independently audit the learned model
   against all physical transitions.
2. **Choose.** Compute distances on the learned graph. Start with every
   model state consistent with the current rule. Each candidate also
   has a hypothesized permutation of the commands. Prefer the command
   with the smallest *minimum* successor distance across surviving
   candidates, then the smallest sum, then the lowest command number.
   Move every hypothesis forward and retain only those matching the
   measured successor rule. Stop and report any contradiction. This
   is a supplied host algorithm. It gets no hidden state, true wiring,
   future measurements or privileged distance table.
3. **Controls.** First give the correct port names. Then test every one
   of six fixed permutations. Compare trusting the old identity wiring,
   considering all six and tracking consequences, and forgetting the
   entire history after each move while still seeing the current rule.
   Test forgetting with both known and hidden wiring. Score agreement
   from actual probes even if it simultaneously contradicts a stale
   map; report these coincidences separately. Report contradictions,
   cycles, complete matches, change totals and
   maxima. Count how many assignments are still possible at success.
   Separate actual probe counts, changes and calibration cost. Never
   improve a total by dropping unresolved cases.
4. **Transfer.** Keep the wiring fixed between two independent tasks,
   each ranging over all 8,192 start/target pairs. Carry just the set
   of surviving permutations from the first task, discarding its grid,
   target, probes and other state. Compare second-task changes to a
   fresh six-way prior on the same second task. Count cheaper, equal,
   more expensive and unsolved cases. Weight the Cartesian product
   by exact first-task frequencies. Retain individual regressions.

The new measurements use standard-library Python on the host. Preserve
the original failure modes and any implementation corrections. No device
operations, checkpoint inference, production changes, independent
replication or claims about semantic reliability or hardware speed.
