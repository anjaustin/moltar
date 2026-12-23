# Can the switches learn which path a command takes?

[Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
· [Previous experiment and proposed test](../correction/README.md#next-decisive-experiment)

## RAW — separate what the last result left together

The last controller did three things outside the fabric. It used a known
schedule to measure a map, it worked out how far each possibility was
from the desired operation, and it discarded explanations contradicted
by new evidence. A program that merely sends its chosen command to a
switch would leave all three decisions where they were. Can the
information needed for the next command travel all the way from an
earlier pulse, through ordinary switches, to the return port?

There is an immediate problem. At first every command means the same
thing to an observer who has no idea where the wires go. Repeating the
current four answers cannot change that. Once a command acts, which
part of the preceding computation would a later reply have to reach?
If the reply came from a different trial, could the system acquire a
confident but wrong account of its own wiring?

The old panel has only three ports. We know that an isolated pulse
commutes with another after drain and that a single top corner bit
never matters to the observer. How much structure can we supply from
those facts without supplying the answers? If the cells acquire a map,
can they use it after the grid and target change? If a wire changes
instead, can an old conclusion prevent a new correction? A stopped
grid might be correct, out of explanations or stuck. Which one is it?

## NODES — what must be distinguishable?

| # | Function | Tension or dependency |
|---|---|---|
| 1 | Acquire effects | Clock an experiment without putting the measured map in the wiring. |
| 2 | Locate the grid | The same four answers can conceal different effects. |
| 3 | Locate a command | Current answers alone give no port names. |
| 4 | Assign a consequence | Keep the possible results of the chosen action until the next read. |
| 5 | Plan a correction | Some valid routes make an answer worse. Use eventual reachability. |
| 6 | Decide when to stop | Correctness and absence of useful activity are different. |
| 7 | Reuse an acquired fact | A reset can preserve useful wiring information or obsolete certainty. |
| 8 | Check the implementation | A host simulator could inadvertently perform a decision. Audit every tap. |
| 9 | Account for resources | A decrease in changes may cost many more sites and clocks. |

## REFLECT — design commitments

**An action predicts several possible replies. The reply can change
future routing by extinguishing the possibilities it contradicts.**

* For 1–3, index positions by counts of isolated pulses. Supply the
  geometry, a sweep and the six possible assignments. Initialize every
  learned response bit to zero. A pulse from the observed site is its
  only write source. Inspect no grid orientations inside the controller.
* For 4–6, propagate a pulse backwards from every position whose four
  learned responses agree with the target. Keep the first distance
  reached by any surviving position and take the lowest numbered
  command that can realize it. Use the previous study's bound of 13
  changes with full information. Drop the host's distance-sum tie
  break. No supplied distances, action table, training labels for
  wiring, per-trial program synthesis or external choice of port.
* For 7–9, give the same program a new task with or without its
  surviving wire assignments. Measure incorrect certainty as well
  as reached targets. Require a full clocked execution against a
  second evaluation of the same circuit and an arithmetic recount
  of the decisions. Freeze source and controls before comparison.

## SYNTHESIZE — locked test

Use the original nine switches, four restoring probes `00,10,01,11`,
three boundary sites 0,1,2, and one isolated corrective pulse per
change. Use only switching rectangles, predetermined drives and
delayed copies of pulse presence. The instructor supplies four target
bits once after the initial predictions. Subsequent clocks repeat the
same probes, logic and return links. No label or task-dependent wire
selection. Hidden wiring is a physical permutation of the last three
links, constant within each task. It is never a controller input.

**Budget before construction:** 1,024 persistent response bits, 1,536
bits for possible (assignment, position) pairs, four target bits, plus
the original grid. All other functionally relevant switches must
restore; taps whose departures leave the board can change. Allow up
to 300,000 total sites, 500,000 timed copies and 512 ticks per decision.
Count wires, clocks, auxiliary sites, delayed copies and calibration
separately. No claims of minimality, speed, energy or device performance.

**Acquisition.** Sweep coordinates `i=0..15, j=0..7, k=0..1`, fastest
index first. The supplied count identities on observable fields are
`16 e0 = 8 e1 = 0`, `2 e2 = 8 e0 + 4 e1`. Read each position, pulse
0 after every read, 1 after each row, 2 after each layer. Finish with
eight pulses at 0 and twelve at 1 to restore even the unobserved corner.
Use the measured memory for all trials. Verify all calibration writes,
coverage, return and edges. The independent task field is an external
initial condition. Charge calibration once per panel and show it apart.

**Decision.** Seed all positions for allowed assignments. Filter by
the measured answers. Choose the earliest positive reachable distance
and then the smallest command as above. Move each surviving possibility
through the port that assignment predicts. The next measured response
filters those predictions. When the actual goal is reached, or the
evidence is contradictory, withhold all return pulses. Never infer a
successful answer from silence. Use the actual four outputs for scoring.
Run to a terminal observation or a proven repeated state, with no time
cutoff. Track lost correct entries along the way, extra changes, failed
cases and mistaken unique assignments. Keep witnesses.

**Panels.** Use all 512 grid starts × 16 targets, counted equally.

1. Known connections (identity only) and hidden connections (all six
   assignments, including identity). Require 8,192 and 49,152 exact
   targets respectively. For direction require fewer changes including
   calibration than `512 × (0+…+15)` per assignment. Report the original
   counter and previous host results separately. Do not require the
   new tie break to improve on the host.
2. Remove action history by restarting the initial possibilities at
   every observation, with both known and hidden connections. Disable
   calibration writes in a separate hidden panel. In another hidden
   panel copy the four evidence bits from the intact run with the same
   grid start and target but with physical sites 0 and 1 exchanged.
   Keep the recipient's own exact-answer check. A completed donor
   continues to emit its resting answers. Its commands are never copied.
3. First use the blank grid with constant-zero target for each hidden
   assignment. Preserve the surviving possibilities in circuit memory.
   At a new-task strobe keep only their assignment projection and open
   all positions. Run all second tasks twice: with the same wiring and
   with physical sites 0 and 1 exchanged. Compare each with a fresh
   hidden start on the identical second task. Do not silently reopen
   eliminated assignments on contradiction. This is one fixed first
   task, not the earlier Cartesian product.

**Verification.** Test the primitive cells under the archived simulator.
Check a literal calibrated circuit through consecutive decisions and
a transfer, including all six physical assignments. Compare every
functional tap and register with the batched circuit. Recount intact
choices and surviving wiring sets independently using physical fields.
Preserve the first locked outcomes. Keep changes under standalone
research; no production, checkpoint, handset or previous study edits.
