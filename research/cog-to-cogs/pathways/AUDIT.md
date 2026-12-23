# Reproduce the cellular pathway experiment

The [plan](PLAN.md), circuit, two evaluators, scorer, earlier comparison
and archived cellular sources were [locked](inputs.sha256) before the
new panels. The [audit manifest](audit.sha256) also covers the subsequent
recount, native replay and tests. The native replay uses the measured
length of the completed trials.

Run from the repository root with assertions enabled on a little-endian
host. The Python commands use the standard library. Only the last one
also needs a C11 compiler called `cc`.

```sh
P=research/cog-to-cogs/pathways
python3 -IBS "$P/compare.py"
python3 -IBS "$P/recount.py"
python3 -IBS -m unittest discover -s "$P" -v
python3 -IBS "$P/replay_clock.py"
```

Check both manifests with `shasum -a 256 -c inputs.sha256 audit.sha256`
from this directory. The [comparison](compare.py) prints the result to
stdout. The [recount](recount.py) reconstructs the traces separately.
The tests include every numerical panel and the seven exported job
hashes. Native execution is a separate command.

| Artifact | SHA-256 |
|---|---|
| Input manifest | `c6a93584488b2ee8397f550e40775921b0081686a95c32f8816fca30e01b313e` |
| [Result](results.json), 20,567 bytes | `b579576d4d94ab504c3cfda9e63e49f4a5f7214df801d8ce2ed773fede9e8dd2` |
| Learned responses in coordinate order, one byte per rule | `e5b1eac471a6fff943eea56f02817d889eae3ea1ff5d2db815123db8b2c7682f` |
| Known-connection trace | `3d3b06d8b3e3bf1a119ed87726b84ea1e4b8115a40597df7e6f10c10013577e3` |
| Hidden-connection trace | `858add6e7e3ffa317e704824329140d9f84f50ce5a0dee115eb848d0b57cb338` |

CPython 3.9.6 in the checkout and 3.12.15 in a temporary directory
with only the ten pinned files and their manifest emitted identical
result bytes. On both versions all 322 tests in the [22 research
suites](../REPRODUCE.md#check-the-reported-decisions-without-a-model)
passed with no skips, including 12 tests here. The old result supplies
comparison numbers only. Neither
the previous controller nor the new stored result is needed to construct
or run the circuit.

## What goes into the circuit?

The [machine](circuit.py) consists of the archived `Grid`, `Program`
and `Wire` primitives. A wire samples the **presence of a pulse** at a
site and injects that bit at a boundary at a specified later tick.
These externally clocked connections allow delays and fan-out. They
cannot read the switches' orientations. All initial controller switch
bits are zero. The calibration schedule is independent of the results.
At deployment the only difference between the six physical assignments
is the destination of the final three timed copies.

### Why these 256 locations suffice

Number the original grid southwest first, site `x + 3y`. The output is
arrival at site 8 before its departure. Its two exits leave the grid.
The [earlier equivalence test](../correction/README.md) found 256
distinguishable behaviors, one for every setting of the lower eight
bits. The observer has no direct access to them.

Write `ep` for one isolated, drained pulse at port `p`. For a given
starting switch, its total visits determine how many go north and
east. Induction over the diagonals establishes that isolated additions
commute. This argument would not apply to simultaneous colliding pulses.

| Pulse counts `(0,1,2)` | XOR of starting and ending fields, all 512 starts |
|---|---:|
| `(16,0,0)` | 0 |
| `(0,8,0)` | 256 |
| `(8,4,2)` | 256 |
| `(264,28,2)` | 0 |

Ignoring the last switch gives `16e0 = 8e1 = 0` and
`2e2 = −8e0 − 4e1 = 8e0 + 4e1`. Use position
`q = i + 16j + 128k`, with `0 ≤ i < 16`, `0 ≤ j < 8`, `0 ≤ k < 2`.
An increment of `k` past one therefore wraps to zero and increments
`i,j` by `8,4` modulo `16,8`. The [fixed neighbor connections](circuit.py#L23)
embody these relations. The geometry is supplied. No entry of the
four-bit response map is built into those wires.

The [calibration prefix](circuit.py#L38) reads the four balanced
responses at each position. At ticks 6, 18, 30 and 42 of each read
block, a timed copy from site 8 writes the corresponding register
one tick later. Each register has exactly one opportunity to toggle.
No target bits occur during the sweep. A port-0 pulse follows every
block, a port-1 pulse every 16 blocks and a port-2 pulse every 128.
Eight further port-0 and twelve port-1 pulses restore the full grid.
This is `256 + 16 + 2 + 8 + 12 = 294` isolated pulses and 1,024 probes.
The prefix costs `256 × 48 + 294 × 5 = 13,758` ticks.

The original [site simulator](../../../archive/research/ca_routing/learn.py#L57)
executes this entire prefix. The [auditor](compare.py#L21) checks that
the count coordinates cover every low-eight-bit field exactly once,
all responses agree on both physical representatives, and all 1,536
physical edges agree with the supplied connections. The circuit wrote
384 ones. Removing exactly the 1,024 write links leaves every record
zero with the same drives.

### How a switch makes a decision

The [three gate schedules](circuit.py#L111) use only local departures
and timed copies. Times below are relative to the first drive.

* **AND:** on the left of a blank horizontal pair drive `a,b,b,a`.
  At the second drive the switch points east exactly when `a` was
  present. The right site at tick 2 therefore reports `a AND b`.
* **XOR:** drive `a,b,1,1,b,a`. The first constant sees the parity
  of `a,b`. Read the right site at tick 3. Each input and the constant
  occur twice, restoring the left.
* **OR:** in a two-by-two rectangle drive the northwest site at ticks
  0 and 1 with `a`, and the southeast site at 1 and 2 with `b`. The
  second eastward and first northward departures meet at the northeast
  corner at tick 2. Either arrival suffices. Both source switches restore.

Read a register with two pulses at ticks 0 and 1. The first east
arrival reports the old bit at tick 1. For writable registers return
that bit at tick 3, clearing the left switch, then copy in the new
bit at 269. The four-bit target arrives at tick 48 of the opening
frame, after all initial predictions. A strobe chooses fresh known,
fresh hidden or transfer. Thereafter all seven input sites are silent.
The clocks, probes and timed copies repeat. No elapsed time, input
order or external branch selects the next command.

The [decision network](circuit.py#L151) keeps a bit for each
`(assignment w, position q)`. An assignment maps the three commands
to three physical ports. On a fresh task enable all positions for the
allowed assignments. On transfer, OR the old bits separately for each
assignment and enable all positions only for those still present.
On an ordinary frame use the predictions from the preceding command.
In all cases intersect with positions whose stored response agrees
with the evidence. Call the result `live[w,q]`.

Let `next(q,p)` be the supplied neighbor. The following is a description
of the signals in the circuit. None of these calculations is made by
an external planner at runtime.

```text
wave[0,q]   = (response[q] == target)
wave[d+1,q] = OR over p of wave[d,next(q,p)]
hit[d]      = OR over w,q of (live[w,q] AND wave[d,q])
```

By induction `wave[d,q]` means that a path of exactly `d` commands
can reach the target. The first positive hit selects the preceding
wave. For that distance `d`, a command can fire if some live pair
predicts a successor in `wave[d−1]`. Use priority A, B, C, suppressing
later commands if an earlier one fires. Suppress all commands if the
actual answers or the evidence already equal the target. The latter
two tests differ only in the other-run control. If no pair survives
there is no hit. The selected pulse also moves the predictions through
each assignment's own neighbor. Silence keeps the filtered bits.

The maximum shortest distance of 13 on this graph was established
[before this construction](../correction/results.json) and checked
again from all physical starts. It bounds a **single planning step**.
There is no 13-change limit on a trial. Before the next measurement the
minimum distance has dropped by one. Filtering can increase it only
if some possibilities disappear. The moves are permutations and the
assignment is unchanged, so distinct surviving pairs stay distinct.
The pair `(number of live possibilities, minimum distance)` decreases
lexicographically. With truthful feedback the real pair survives. These
facts imply termination on an exact answer. On a stale map the set
can become empty. On restarts the argument fails and cycles are possible.

### Resource accounting

| Resource | Measured count |
|---|---:|
| Rectangles / sites | 55,381 / 170,147 |
| Directed neighbor edges inside rectangles | 144,465 |
| Response / prediction / target registers | 1,024 / 1,536 / 4 |
| Original grid switches | 9 |
| Restoring AND / XOR / OR cells | 20,523 / 2,586 / 29,695 |
| Timed copies per decision / distinct directed site pairs | 214,303 / 108,695 |
| Longest delay / peak simultaneous scheduled copies | 257 ticks / 32,123 |
| Sum of delays if each wire has a private shift register | 5,092,775 bit positions |
| Command taps A, B, C / return tick | 232, 239, 249 / 269 |
| Frame length including drain | 274 ticks |

The 2,564 registers count the left switches carrying functional memory.
All 170,147 sites have an orientation and can receive a pulse. The
remaining sites include input pins, taps and temporary logic. Sink
orientations may change between frames because neither exit leads
anywhere. Timed storage is additional. The peak counts wire intervals
`[sample, delivery)` even for a zero sample. The sum of delays describes
one possible implementation; it is not a minimum or measured RAM use.

Each recorded decision, including the final check, costs four balanced
queries. The known and hidden panels take 45,596 and 332,838 decisions
respectively. Including one shared calibration gives 12,507,062 and
91,211,370 logical ticks summed over trials. These figures exclude
environment preparation and verification replays. The savings depend
on reusing a calibration. If every trial has to acquire its own map,
the pulse count becomes `37,404 + 294 × 8,192 = 2,445,852` for known
connections and `283,686 + 294 × 49,152 = 14,734,374` for hidden ones.

For transfer the first lesson costs 23 changes and 116 probes across
the six assignments. The reported second-task savings compare against
a fresh prior on the same problem. They assume that first experience
has already occurred. If the first task were repeated solely to help
each new one, it would add `23 × 8,192 = 188,416` changes. That would
bring the two-task cost to 439,082 before calibration and remove the
saving relative to 283,686 for the second tasks alone.

## How execution was checked

1. **Full clocks.** The [clock interpreter](engines.py#L28) advances
   every switch with bit masks over packed sites. The archived
   simulator also checks the isolated gate schedules. In each of the
   six wiring configurations, start at blank, learn constant zero,
   then request XOR without resetting any switches. Keep two silent
   observations at each stop. Across 91 frames the clock interpreter
   and fast evaluator agreed on all **5,039,944** pulse taps, all
   register updates and every final grid. Check restoration and drain
   each frame.
2. **Exhaustive execution.** The [batched interpreter](engines.py#L118)
   packs independent trials into bits. It contracts the three restoring
   cells to their truth tables and represents each register by its
   functional bit. The data grid still runs its actual ticks. It applies
   the precompiled gate list and copies the resulting pulses. A batch
   continues until all lanes are quiet. Each lane is scored at its own
   first stop. No-history controls reissue the original opening strobe
   and identical label at every step. This erases the prior predictions.
   [Compose the measured opening transitions](panels.py#L124) for all
   fields until success or a repeated field. A repeated field certifies
   a cycle because the other functional inputs have been fixed.
3. **Separate arithmetic.** The [recount](recount.py#L19) uses ordered
   arrivals for observations and isolated counts for moves. It searches
   forward from every physical field and evaluates hypotheses on the
   full 512 fields. It shares no circuit, sweep, wave or execution code.
   It reproduced the trace digests for all 311,296 trials across the
   eight panels, **1,837,120 observations**, including the failures.
4. **Native replay.** The [C clock](clock.c) executes the two intact
   panels without using gate contractions. All switches start blank.
   A single input file supplies the complete schedule for 8,192 trials.
   The process reads the entire file before starting and writes results
   only after execution. It never asks the generator for another drive.
   All seven jobs reproduced the two intact trace digests with Apple
   Clang 21.0.0 on arm64, both optimized and with AddressSanitizer and
   UndefinedBehaviorSanitizer.

These are cross-checks of one investigation. Independent replication
by another investigator remains outstanding.

### Native schedule details

The [exporter](replay_clock.py#L41) expands the original rectangles
and links into a time-ordered list of possible site activations. It
includes both exits of every possible arrival and omits only sites with
no possible arrival that tick. The compiler never inspects the value
of an input plane. Each record names a site, its preceding west and
south events and a fixed drive or copy. The only data-dependent updates
in the clock core are:

```text
east   = pulse[west]  AND old_switch[west]
north  = pulse[south] AND NOT old_switch[south]
active = east OR north OR drive
switch[site] = switch[site] XOR active
```

The old switch and pulse at each event are available to its successors.
The engine rejects a drive coinciding with a neighbor arrival. All
events are evaluated in the same order for all 512 lanes in each of
16 groups. Input planes encode the prepared fields, four target bits
and the opening strobe. The calibration map is absent from the file.

After the sweep, 21 five-tick slots prepare an arbitrary initial field
through the west boundary using the archived `Grid.write_counts`.
These are external problem inputs. All 512 preparations are checked
against the requested grid. The preparation and calibration comprise
41,588 possible events. The 419,671-event decision frame repeats 22
times: the previously measured maximum of 20 changes plus two quiet
reads. This replay checks stability after convergence. The locked
comparison ran to observed termination without this replay length.

To separate export and execution completely, choose a new directory:

```sh
P=research/cog-to-cogs/pathways
D=$(mktemp -d)
python3 -IBS "$P/replay_clock.py" --export "$D/jobs"
cc -std=c11 -O3 -Wall -Wextra -Werror "$P/clock.c" -o "$D/clock"
"$D/clock" < "$D/jobs/hidden-0.bin" > "$D/observations.bin"
```

Each job is 7,408,964 bytes. [Job hashes](jobs.sha256) specify all
seven. Each output contains 16 groups × 22 frames × 26 taps × 64
bytes in little-endian order: four actual responses, three one-hot
commands, six possible assignments, thirteen first-hit flags. The
standalone `hidden-0` output above is 585,728 bytes with SHA-256
`807c8f77926855e7dc38ad7d56979fcee5e4b54deef7b3dd88e4637109ffcc75`.
`replay_clock.py` without arguments runs and verifies all seven jobs
in a temporary directory.

### Trace format, interventions and failures

Rule bit `a+2b` is the answer to input `ab`. Wiring indices 0–5
denote `012, 021, 102, 120, 201, 210`, listing the destinations of
A, B and C. Each observation contributes four bytes:

1. Actual rule.
2. Command `1,2,3` for A,B,C, `0` for silence, `4` for an auditor's
   repeated-state certificate.
3. Surviving assignment mask, low bit for `012`.
4. Selected distance, zero on a stop.

Hash each trial's byte length as a four-byte little-endian integer
followed by its observations. Iterate wiring, target and initial
field, field fastest. For exchanged wires the outer order is the
**old** assignment. Exchange physical destinations 0 and 1 using
the permutation of indices `2,3,0,1,5,4`. This is also the pairing for
the other-run control. The evidence wires alone get that donor's
answers; the recipient still checks its own goal. After donor completion
its resting answers persist.

The [scorer](panels.py#L153) credits an exact answer even if all
hypotheses were lost simultaneously. It records contradictions, cycles
and other silent failures separately. A wrong singleton means exactly
one surviving assignment and it is false. `lost_entries` counts
transitions of a correct bit to an incorrect one, including repeated
losses of that bit. Transfer comparisons keep failures in a separate
column and give them no savings credit. Witnesses include the first
regression and the first example of each observed failure category.

Two checking issues arose after the main result was frozen. The first
native export stopped at source `(48, 5147)` because a silent strobe
had no event record. The exporter now represents unused input pins
explicitly by zero. Test discovery also found the archive's `native.py`
under the initial name of the replay script. Renaming the local script
to `replay_clock.py` resolved the collision. Neither issue changed
the pinned comparison, the circuit or its result bytes.
