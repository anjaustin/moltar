# Reproduce the correction experiments

Run from the repository root with Python 3.9+ and assertions enabled:

```sh
C=research/cog-to-cogs/correction
python3 -IBS "$C/original.py"
python3 -IBS "$C/compare.py"
python3 -IBS "$C/recount.py"
python3 -IBS -m unittest discover -s "$C" -v
```

The [historical executable](original.py) is a byte-for-byte copy of the
temporary `check.py` from the preceding experiment. The path in its
docstring refers to that original invocation. It resolves cellular
sources from the repository root. The other executables resolve paths
from their own locations. The [main comparison](compare.py) verifies
its manifest, calculates the result without opening the stored answers
and prints JSON to standard output. The [recount](recount.py) checks
the stored result using a separate calculation. No model, archive
ZIP, phone, network request or third-party package is needed.

| Artifact | SHA-256 |
|---|---|
| Original `check.py`, preserved as `original.py` | `4d3eba8d147a60fc1f1f9bebd1609548c94e670ffe14d7acd8b4c6c18932be08` |
| Original report, standard output | `22bbcfe0e1bb1bf87463dce284505ba15457a4fbce7ce29dd33afa5ff14836f1` |
| [Input manifest](inputs.sha256) | `ad7bb69b49898608b9995921f2ab0c2ec5aa5f2c3d6b8c9de448bb6a3c6ecc7e` |
| [Result](results.json) | `67c93855ccb5cccc729a4a5bbd660295f0603d7f68ff430afe609393a6c738ae` |

The [plan](PLAN.md), old and new executables and cellular sources were
pinned before the new comparison. Check with `shasum -a 256 -c inputs.sha256`
from this directory. Both CPython 3.9.6 and 3.12.15 emitted the same
6,143 result bytes. A fresh 3.9.6 run containing only the eight pinned
files and the manifest reproduced them, and the original report, in an
empty directory without `results.json` or `build/`. The tests and
alternate calculation came after the locked comparison.

## Original search and stop

The grid is [numbered southwest first](../../../archive/research/ca_routing/README.md).
Site `x+3y` stores one orientation bit. For inputs `a,b` the readout
is bit `a+2b` in a four-bit rule. For example, AND is 8, XOR is 6 and
OR is 14. A balanced [query](../../../archive/research/ca_routing/fabric.py#L151)
injects six pulses at specified times, reads site 8 at tick 6 and
restores every switch by the end of tick 11. The two input edges at
site 0 give the same destination for an isolated corrective pulse,
so there are five distinct entry sites: 0, 1, 2, 3, 6.

The original [learning frame](original.py#L68) uses 27 sites, 26 ticks
and 12 timed copies. The next two sites compare prediction and label
by XOR. The label arrives at tick 8, the discrepancy at 10. A mismatch
launches one pulse at 13 into the first of four two-by-two rectangles.
An east departure carries to the next stage; a north departure
returns to the main grid. The last carry also returns. In the selected
wiring `(1,0,0,0,2)` the first zero bit of the old counter chooses the
entry in that tuple, with index 4 for overflow.

The [literal check](original.py#L85) runs all `512 × 16 × 4 × 2`
combinations of grid, phase, input and label through the archived
site simulator. From the same grid and phase every mismatch gives
the same successor and every match preserves both. This justifies
composing measured transitions. The four-stage counter visits the
following ports on successive errors, then repeats:

```text
1 0 1 0 1 0 1 0 1 0 1 0 1 0 1 2
```

Every grid and phase reaches every rule along that path: 131,072
start/phase/target cases. The 196,608 online runs separately start at
phase zero, repeat one of 24 orders of the four labeled inputs, and
count presentations until the first exact field. The auditor sees the
field to measure that time. The controller receives no termination
message. At an exact rule every future truthful label leaves it alone.
If some inputs never recur, an incorrect rule can persist indefinitely.
With the return disconnected, every probe restores the input field, so
only the 512 initially correct cases succeed.

Each isolated pulse permutes the settled fields. A full counter period
also permutes them. The [new costing pass](bounds.py#L34) follows each
orbit and scans it twice backwards to measure the next occurrence of
each rule, charging only starts at phase zero. We use change totals
only for complete wirings. [Direct stepping](test_correction.py#L64)
independently checks the original and both minimizing assignments.

| Selection | Destinations in counter order | Changes | Worst | Four-probe schedule¹ |
|---|---|---:|---:|---:|
| Historical first complete | 1,0,0,0,2 | 202,020 | 240 | 840,848 |
| Minimum total | 1,1,1,0,6 | 179,670 | 151 | 751,448 |
| Minimum worst case | 1,1,1,6,0 | 186,984 | 143 | 780,704 |
| Calibrated host, known names | 0,1,2 available | 34,900 | 16 | 172,368 |

¹ Initial and final observations included: four times the sum of
changes and 8,192 starts. This is a common accounting convention.
The historical online circuit instead reads one labeled example per
frame. It never uses the four-bit error pattern to select a destination.
The two minimum rows search the entire family, including the other
ports. The adaptive controller uses only the original three. The
calibration row excludes the separate one-time cost below.

The [access calculation](bounds.py#L8) floods the directed transition
graph for each subset of up to three sites. Because these are finite
permutations, every traversed edge can be reversed by repeating that
action. Reachable sets therefore partition the grid fields. Keys in
`ports` concatenate site numbers. Only `012`, `016`, `023` and `036`
among the triples cover all targets from every start. The cascade
search at depths 0–4 is a restriction to particular schedules; it
cannot establish a universal minimum circuit size.

## Calibration and audit boundary

For isolated pulses, the total visits at a site fix how many go north
and how many east, given its starting bit. Those counts determine the
incoming counts at the next diagonal. Induction over diagonals gives
commutation, also checked directly on all starting fields. Simultaneous
mergers are excluded. Repeating the same isolated pulse an even number
of times restores its first switch and divides the traffic equally
between exits. With `h` diagonals remaining, `2^h` pulses restore every
affected switch. For sites 0, 1 and 2 use the bounds 32, 16 and 8.
They need not be the least periods.

The [sweep](routing.py#L17) visits every coordinate in this product:

```text
repeat 8 times:
    repeat 16 times:
        repeat 32 times:
            read the current four answers; pulse port 0
        pulse port 1
    pulse port 2
```

This costs 4,096 four-bit observations (16,384 queries), 4,096
port-0 changes, 128 port-1 changes and 8 port-2 changes. The known
commutation and return properties supply successor coordinates. The
learner receives neither desired answers nor orientation words during
this stage. Partition refinement merges coordinates by equal current
response and then equal successor classes. The final 256 classes
have 768 labeled action edges. This is an exhaustive map of this
small system. It does not measure extrapolation to unobserved dynamics.

Only **after** building the map does the [auditor](compare.py#L40)
compare it with the separately retained field log. Verify the final
return to blank, all 512 visited fields, consistent group membership,
outputs and all 1,536 physical edges. The planner receives the learned
graph alone. In the evaluation panels the environment reuses previously
checked responses and transitions. The [trial loop](compare.py#L75)
represents the four teacher replies as a single target integer. The
initial predictions are independent of that target, and the controller
makes no choice until all four are available. This implements the
decision boundary in the plan without simulating the timing of each
label. Only the original circuit runs the timed comparator. Counts of
logical queries and pulses do not represent interpreter calls or
physical hardware activity.

## Direction, memory and transfer

The [privileged comparison](bounds.py#L92) starts a reverse breadth-first
search at every physical field giving the target. Each edge costs one
pulse. Repeat after removing inadmissible edges according to the
before/after error masks. For a nonterminal state, a shortest first
move decreases its distance by one. Intersect the available shortest
moves across all physical fields with the same current output and target.
An empty intersection certifies that the snapshot alone is insufficient
to choose optimally for every such field.

The [policy](routing.py#L82) runs its own distance calculation on the
measured graph. It sees only the target rule, current responses and
its previous choices and observations. Command `c` in wiring `w` goes
to site `WIRES[w][c]`. `WIRES` lists the six permutations of `(0,1,2)`
in lexicographic order. The host supplies the hypothesis family and
the rule for comparing commands. The distance table, alternatives
and computations to update them are external to the cellular circuit.

For each surviving candidate and command, compute the successor
distance. Rank commands lexicographically by minimum distance, sum of
distances, command number. A true hypothesis survives the observation
whenever the map and wiring assumption are correct. The minimum
distance attainable before filtering is exactly one less than the
old minimum. Either the set shrinks or that improvement survives.
Thus `(candidate count, minimum distance)` decreases lexicographically
on each unsolved step with memory. No cap is needed. The no-history
controls repeat a deterministic decision on each visit to the same
field. The auditor stops them on a repeated field. This is a cycle
certificate, unavailable as an input to the controller.

`routing` includes the changes and probes spent even on failed runs.
The `tracking` condition charges 1,262,928 probes and 266,580 changes
over the six permutations before the one-time calibration. On fresh
tasks with no known command mapping, there are at most `6 × 256`
state/wiring hypotheses before observing the current rule. The Python
implementation memoizes repeated pure decisions across runs. Those
caches convey no evidence from one task to another.

For [transfer](compare.py#L120), group the 8,192 first tasks for each
actual wiring by the permutation set still viable at the end. A new
task gets only that set. Its grid and goal vary independently, so all
first tasks in a group give identical second-task decisions for the
same new problem. Multiply each second-task result by the group's exact
size. This computes every ordered combination without materializing
402,653,184 records. `loss.first` and `loss.second` are `[target, field]`.
The comparison holds wiring fixed; carrying an eliminated assignment
across a later physical reconfiguration is outside that guarantee.

## Cross-checks

The [recount](recount.py#L18) builds responses from ordered arrival
sets and successors from pulse counts. It verifies the northeast
switch is immaterial and directly uses the low eight physical bits.
To measure shortest paths it enumerates unordered multisets of pulses
in increasing size. For constrained paths it expands the admissible
set to closure. For routing it [groups trials by history](recount.py#L73)
and splits whole groups on the next observation. For transfer, each
pair of low-eight-bit tasks has four full-field representatives. This
reproduced the change totals, uncertainty counts, gains and losses.

All 310 tests in the [21 research suites](../REPRODUCE.md#check-the-reported-decisions-without-a-model)
passed on each Python version, including the eleven correction tests.
There were no skips. The same AI designed and checked the experiment.
Independent replication remains outstanding. The reported resource
counts exclude the cost of the Python controller and the source of the
labels. No production path, checkpoint or handset was changed.
