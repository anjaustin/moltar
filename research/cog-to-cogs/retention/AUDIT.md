# Reproduce the retention comparison

From the repository root, using Python 3.9+ with assertions enabled:

```sh
R=research/cog-to-cogs/retention
python3 -IBS "$R/compare.py"
python3 -IBS -m unittest discover -s "$R" -v
python3 -BS archive/research/ca_routing/test_persistence.py -v
```

The [comparison](compare.py) verifies all inputs before computing. Its
only output is JSON on standard output. The [tests](test_retention.py)
verify the manifest, the expected export digest and equality with the
stored [results](results.json). The final command is an additional
check of the historical persistence examples. No neural checkpoint,
archive ZIP, third-party package, network or device is required.

| Object | SHA-256 |
|---|---|
| [Inputs](inputs.sha256) | `44e2d5071d2ef61f89234c02f28341865ce49bb67f308da1e56c005084d8cd28` |
| [Results](results.json) | `3222e3ed3cf4cd78c635b39781131a6f74580f6f6bbc8ee586706c9b52b4d1b5` |

The [design](PLAN.md), three executable files, previous generator,
its pulse module and export, original cellular sources and the Lean
theorem file are pinned. Both CPython 3.9.6 and 3.12.15 emitted the
same 6,054 bytes. A separate 3.12.15 reconstruction in an empty
directory containing just the ten pinned files and manifest produced
those bytes without access to `results.json` or `build/`.
In a second clean directory, adding the test file and the expected
export let Python 3.9.6 run all 11 local tests with `-IBS`. The
[20 research suites](../REPRODUCE.md#check-the-reported-decisions-without-a-model)
passed all 299 tests without skips on each interpreter.

## Two sites and one fixed copy

The [archived simulator](../../../archive/research/ca_routing/learn.py#L57)
observes activity before departure. A pulse at a switch leaves north
on zero and east on one, then toggles the switch. For a horizontal
pair the right site is active one tick after an east departure. Both
its exits leave the board.

* [Single return](switches.py#L16): the left drives are
  `[write, write, return, data, 1, 1, 0]`. The only copy takes right
  activity at 1 back to the left at 2. The first two drives restore the
  left bit `s` and generate `write AND s` for the return. The bit before
  the last probes is `s XOR (write AND s) XOR data`. The read at 5
  and the final left orientation agree. The four drive patterns were
  tested with and without the copy for all four initial switch fields.
  The two drive bits encode an already chosen operation for a symbol.
* [Bare bound](../../../archive/research/ca_routing/Persistence.lean#L227):
  order the switches by `x+y`. Under an identical drive, a site's
  incoming pulses depend only on earlier ranks and the common pending
  input. Its final orientation is its original bit XOR a function of
  earlier ranks. The first rank returns within two applications. If
  lower ranks return after `k`, the site's toggles in the next `k`
  repeat, restoring it after `2k`. Induction gives the stated bound.
  Reapplying the argument requires the same pending input at each
  boundary. We used the existing proof and ran its Python controls.
  No Lean executable was available for a new formal check.

## What actually runs in the learner?

The [program](switches.py#L49) contains 27 horizontal pairs and six
isolated input sites. It accepts a one-hot token or a blank reset. The
correct binary label and a separate enable pulse are allowed only after
the terminal prediction. No label means no correction. All neighbor
edges, copies and delays of the intact program are independent of the
symbol, target, contents of the table and outcome.

| Tick | Action |
|---:|---|
| 0–2 | Launch one token or none. Probe the old working switch twice. Right-site activity at 1 and 2 gives the old bit and its complement. |
| 3–6 | Return the old bit to clear it. For each entry compute the conjunction of its state flag with its token port. Save the selected address as delayed copies of the activity at 5. |
| 6–8 | Probe the selected table switch twice. Its value appears at 7. The second probe restores the entry. |
| 9–16 | Each entry has a unique arrival slot at the working switch. At most one value can arrive. A blank frame selects none. |
| 17–19 | Probe and restore the prediction. Read it at 18. The teaching ports can first fire at 19. |
| 19–25 | Compare label and prediction by XOR, then require teaching enabled. The discrepancy is visible at 25. |
| 25–29 | Combine the discrepancy with the saved address. Toggle any selected wrong entry at 28. Drain at 29. |

For the intact program, a left gate starting at zero receives `a,b,b,a`
for AND or `a,b,1,1,b,a` for XOR. The tap offsets are 2 and 3. Each
sequence has even parity, restoring the gate. The 27 right switches
and the six isolated ports can change orientation, but both exits at
each leave the board. Copies sample arrivals; the orientations of
these sites cannot influence the copied values. Those sites need no
external clearing. No pulses or copies cross a frame boundary.

The controls remove the eight write copies, exchange the write
destinations for the two predecessor states, or remove the working
clear on word frames. That last condition retains the clear on the
explicit reset frame and the state-dependent table lookup. It still
has 104 scheduled copies per word. No claim about a disconnected grid
follows from this control.

[Certification](switches.py#L119) evaluates four wiring conditions,
256 tables, two working values and 13 inputs (reset or four tokens
each unlabeled, labeled 0 or labeled 1): **26,624** literal frames.
Check the active address, answer, error, updated table, restoration and
drain. Save their measured transitions to compose the longer trials.
The intact fixed lessons also ran as one continuous pulse program per
distinct behavior, 13,496 frames in all. Compare every intermediate
table and working bit to composition. The [representation test](test_retention.py#L46)
repeats both learning encodings as continuous programs on all 256
named tables. The four entries in the upper row change in exactly 240
tables, giving 960 register differences.

| Teaching path | Labels | Token drives | Reset frames | Ticks | Scheduled copies |
|---|---:|---:|---:|---:|---:|
| Fixed singletons and pairs | 20 | 36 | 20 | 1,680 | 5,880 |
| Adaptive, a 1 is reachable | 8 | 12 | 8 | 600 | 2,100 |
| Adaptive, always 0 | 4 | 4 | 4 | 240 | 840 |

The adaptive scheduler reads the four singleton labels and chooses
the first positive singleton as a prefix. The host performs that
choice. These are counts of specified logical work. They exclude the
costs of obtaining a label, scheduling, storing in-flight copies and
transport. They establish no latency, throughput or energy result.

## How the counts were checked

* `class_check` groups the 256 rules by [reachable behavior](behaviors.py#L55).
  The start state and readout are fixed. If there is a positive
  singleton, appending each symbol to it exposes the full row for state 1.
  With none, state 1 can never be reached. Thus all words of length
  one and two suffice to decide equivalence here. Deleting each answer
  in turn collapses at least two of the 241 distinct response vectors.
* `from_blank` uses one representative per distinct behavior.
  `tables_exact` also counts its equivalent named implementations.
  Each `witness` gives the first failed teacher in table order and
  a shortest distinguishing prompt under port order. `learned` is
  the stored table; the physical update rule also matters. Short errors
  use the same 20 questions for every behavior, including the adaptive
  condition. Exhausting the product of the two machines checks all
  lengths without setting a generation limit.
* `changes` weights all **ordered table pairs** equally, including the
  16 equivalent constant implementations. Initially `240 + 16² = 496`
  pairs already agree. Gains and losses compare each answer with the
  **new** target immediately before and after one entire pass. The
  [recount](test_retention.py#L98) assigns a desired value directly
  to the entry selected by the current prefix, independently of the
  physical gate and error calculation.
* `gap` concerns the two earlier gap prompts, each with its expected
  next token. Terminal corrections are tracked at the end of a complete
  pass. The table can change during an otherwise repeating pass. The
  four additional probes test identification by their entire answer
  vector, independently of the terminal-only update.
* `third_state` tries `2 × 3^12` labeled tables. Start at state 0
  with output 0. Name one state with output 1 as state 1; any teacher
  fitting `blue` must have such a state. State 2 can give either
  output. Minimize, remove unreachable classes, and rename by first
  visit. Count the first difference from the intended two-state rule
  by breadth-first search. `gap_answers` gives the two answers in
  red-then-blue order. The [alternate enumeration](test_retention.py#L122)
  instead constructs only rows consistent at depths 1 and 2. It groups
  replies through depth 4 without minimization. Two three-state
  machines have at most six states in disjoint union; starting with
  two output classes permits at most four strict refinements. A
  stationary partition stays stationary. This independently gives
  1,570 named fits and 585 behaviors.

## Run notes

Both locked comparisons completed without changes to the inputs. Two
ancillary checks required corrections. The first attempt to run the
archived persistence tests with `-IBS` hid their sibling `fabric`
import. The documented `-BS` invocation passed all four. The initial
copy of the JSON into the checkout omitted `reset_copies` and `sites`.
A byte comparison with the original output identified those lines.
Restoring them reproduced the original digest; no calculation changed.

The same AI designed, implemented and checked the study. Alternative
counts, two Python versions and clean replay test reproducibility.
Independent replication and application-level validation remain open.
