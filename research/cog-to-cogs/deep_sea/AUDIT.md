# Deterministic Deep Sea: why the reports work

[Question and results](README.md) · [Pre-run lock](PLAN.md) · [All measurements](results.json)

## How does a report find the right specialist?

The host converts the public one-hot observation to a one-hot pulse
plane. A terminal observation is all zeros. It also encodes three
reward predicates: terminal and nonpositive, nonpositive, zero. All
three pins are silent at reset. Each circuit has a connection to just
one of them. The linked, disconnected and swapped circuits use the
first. A nonterminal cost cannot drive a learning update in those arms.
The linked circuit has no test for coordinates or direction.

For each pixel there are three 2×1 boards. Each stores a functional bit
at its left switch. The right switch provides an arrival tap and has no
internal successor. We use the [archived rule](../../../archive/research/ca_routing/learn.py#L57-L88):
on arrival, send north for an old zero or east for an old one, then
toggle. Two drives read and restore a bit. An east arrival on the first
probe identifies a one, an east arrival on the second a zero.

| Left switch | Meaning | How long it matters |
|---|---|---|
| A | Current button, initially 0 | Until evidence rules it out |
| D | Both buttons rejected, initially 0 | Once set, the rest of this run |
| P | I made the preceding choice | One transition |

The [static layout](shoal.py#L37) connects the A taps to one OR tree
and the D taps plus the selected external pin to a second tree. Each
OR uses a 2×2 board. For source tick `s`, a left input drives the
northwest switch at `s+1, s+2`; a right input drives the southeast
switch at `s+2, s+3`. Both routes reach the northeast corner at `s+3`.
Simultaneous arrivals merge. Both active input switches return to zero
and the corner has no internal successor.

Let `d` be the depth of the trees and `w = 2 + 3d`. Ticks start at zero.

1. At ticks 0 and 1, the observation probes A and D twice. The swapped
   circuit moves the D probe to the adjacent paired column. The reward
   pins arrive at tick 1. The first east arrivals reach the tree roots
   at `w−1`. The A root is the action. The second root is the reply.
2. The reply probes **all** P switches at `w, w+1`. Only the preceding
   chooser has P set. Its first east arrival probes D at `w+2, w+3`.
   The second east arrival from D reaches the tap at `w+4` only if
   this chooser still has an open exit.
3. That arrival drives A at `w+5`. If A was 0, it becomes 1. If it
   was 1, it becomes 0 and its east arrival sets D at `w+7`. This
   last connection is absent in the alternating control.
4. In parallel, all P switches get two fixed drives at `w+3, w+4`.
   Copying each first east arrival back at `w+6` clears the old P.
   At `w+8` the observation sets P for the new chooser. On terminal
   input P stays clear. The last possible arrival drains at `w+9`.

Thus the action and report come from the current square, while the
update belongs to the previous square. A broadcast can toggle inactive
tap sites, but those sites' orientations cannot influence later outputs.
Nonparticipants have no eligible choice to update. “Never experienced”
means that the recipient did not perform the sender's trials or receive
their outcomes as feedback for its own choices. The line is shared;
this is no claim of electrical isolation.

The [packed clock](shoal.py#L113) evaluates independent pairs as bit
planes and contracts the OR trees to existence tests. A blocked frame
omits only the report's contribution to the second root. The host
reads the action pulse. It uses neither the other taps nor the
environment's counters to decide what action to take.

## Why exactly 19,044 failures?

This is a post-run derivation for the linked circuit. It uses the public
geometry to explain the records. The circuit runs without this calculation.

**Soundness.** An exit can be rejected if it finishes without a positive
reward, or if its successor has rejected both exits. The final row gives
the base case. By induction toward the start, every closed square has
no path to positive terminal reward. Only diagonal squares can win:
after a left action the column can never catch up with the row. A
winning exit is therefore never rejected. This argument requires fixed
transitions and truthful evidence.

**Progress.** The start always has a winning path. If an episode first
enters a closed square, its open predecessor rejects the exit just used.
All subsequent squares in that episode are closed: both exits of every
closed square lead to another closed square or to a losing termination.
If the episode never enters a closed square, only a losing terminal
outcome can change a choice. Hence each failure eliminates **exactly
one** exit. A win eliminates none, so it repeats. The [audit](transfer.py)
checked the update count in every linked episode.

**Bound.** There are `n(n+1)/2` reachable squares on an `n×n` board.
At least `n` exits on the successful route survive. Each exit can be
rejected at most once, giving at most `n²` failures before the first
win. The bound is attained when button zero is wrong along the whole
diagonal: the first wrong move then exposes every off-diagonal reachable
square. In particular a 50×50 board needs at most 2,501 episodes through
the first win under this rule. Each episode still takes 50 decisions.

**Exact count.** Let `M` be the set of diagonal squares where button 0
is wrong. Let `D` contain all nonterminal squares reachable after those
wrong exits, counting each square once even when paths merge.

* Winning requires correcting each member of `M` once. No other
  diagonal exit changes.
* Each of those corrections requires either a terminal failure or a
  closed successor. Closing that successor requires eliminating both
  its exits, recursively. Thus every member of `D` must close.
* Every off-diagonal visit begins with a mistake at a member of `M`.
  No other off-diagonal square can change.

The exact failure count is **`|M| + 2|D|`**. For the 21 sizes together
the [geometry calculation](transfer.py#L16) gave `304 + 2 × 9,370 =
19,044`. The measured closed sets matched the calculated sets at every
size. A total of 10,000 specialists acted: 630 on the winning routes
and 9,370 off them, across 21,980 allocated locations. The movement-cost
control corrects a wrong diagonal button immediately, so its first loss
of the winning route in each failed episode resolves one member of `M`.
It paid just the 304 failures.

**Reuse.** The 9,370 closed squares produced `827 + 2 × 8,543 = 17,913`
changes at predecessors. Each second recipient had never acted when
the sender closed. Another 1,131 changes came directly from terminal
outcomes. These two counts give the same 19,044. Across all 224,031
nonterminal reports, 206,118 reached a chooser already closed.

**One missing report.** When the selected report is blocked, the
predecessor stays open on its old button. The rest of that episode
traverses closed squares. No other choice changes. Because P clears
at termination, the next episode retraces the same decisions and
delivers the omitted correction then. This accounts for the one-episode
delay observed in the 21 replays. The 274 first-visit corrections were
identified by reading those same public runs. The [later red team](../bsuite_redteam/README.md)
tested each of them separately and repeated the original 21 interventions.

## Cost of the circuit

For `m = n²` specialists choose `K = 2^d`, the smallest power of two
at least `m+1`. The linked layout uses `6m + 3 + 8(K−1)` switching
sites and `11m + 4K − 6` timed copies. The sites include all six per
specialist, three input sites and two full trees of `K−1` OR cells
each. The fixed schedule costs `12 + 3d` ticks per observation or terminal
frame. A wire's delay is the destination tick less the source tick.

| Linked layout | 10×10 | 50×50 |
|---|---:|---:|
| Specialists | 100 | 2,500 |
| Switching sites | 1,619 | 47,763 |
| Timed copies | 1,606 | 43,878 |
| Sum of copy delays | 2,811 | 77,755 |
| Peak overlapping scheduled copy intervals | 402 | 10,002 |
| Longest copy delay | 3 | 3 |
| Action tick, zero-based | 22 | 37 |
| Ticks per frame | 33 | 48 |

The peak counts all intervals `[source tick, destination tick)`, even
when the source is silent. A fixed broadcast and a clock are supplied
resources. Growth of the schedule includes the cost of addressing
inactive locations. These counts describe the logical design; they
give no measurement of physical energy or hardware throughput.

Each of five public sweeps executed 6,300,000 actions and 210,000 terminal
frames, or **285,360,000 logical ticks**. The 21 extra blocked runs used
19,086 episodes, 744,138 actions and 34,910,643 ticks. The unblocked
histories for the pairs are prefixes of the public runs. The first run
and isolated rerun took **251.270580667 s** and **223.472717209 s**,
respectively. The measured intervals include process startup, five
parallel arms, interventions, logging, compression and scoring. The
runs overlapped in time; these are end-to-end host timings.

## Reconstruction and evidence

* The [input manifest](inputs.sha256) was frozen before public execution:
  `fd7de6a628b74ac25a6f20fdfdef6bf694a7ec658c75f01d82bc4204732c6eb7`.
  The runner checked it, the [upstream hashes](upstream.sha256), Git
  revision, clean `bsuite/` package and [dependencies](requirements.txt)
  before and after execution. The [audit manifest](audit.sha256)
  separately identifies the results and subsequent checks.
* [Literal checks](certify.py) compared eight OR cases and 2,040 frames
  to the archived site interpreter. They include all 64 orientations
  of one six-site specialist with three observation choices and two
  reward patterns per arm, and consecutive frames preserving the field.
  On sizes 2, 3 and 4 we also ran the linked circuit on all 8, 64 and
  1,024 reachable button assignments respectively. The latest first wins
  were episodes 5, 10 and 17. The exact count above matched all 1,096
  cases. Each won again on the next episode. These constructed cases
  are separate from the public scores.
* For the [separate calculation](recount.py), [mapping.txt](mapping.txt)
  records `numpy.random.RandomState(42).binomial(1, 0.5, (50, 50))`
  after collection. We checked each width's generator against the first
  `n²` entries read in row-major order. The live runner never reads the
  file. The recount stores a three-valued status at each pixel, computes
  the next coordinates arithmetically and repeats the bytes of a stationary
  episode only after checking for pending interventions. It imports no
  circuit, benchmark or runner code. It matched all 5,145 CSV rows and
  366,445,464 uncompressed trace bytes, including all 21 blocked runs.
* The [C11 arrival clock](arrival.c) receives [exported site geometry](replay.py),
  timed copies, drives, tap addresses and the single omitted source event
  where applicable. It receives no expected actions or learning rule.
  Ordinary and ASan/UBSan builds each matched 7,632,240 tap values over
  1,526,448 frames on both sides of all 21 pairs. This checks open-loop
  execution of recorded inputs through each pair's horizon. The live
  comparison used the packed clock interacting with the environment.
* An isolated copy of the eight frozen input files plus their manifest,
  a second checkout of the pinned upstream revision and a fresh Python
  environment reproduced the results JSON, 105 CSVs and 126 compressed
  traces byte for byte. This is a repeat on the same host. Replication
  by an independent investigator remains open.

Local evidence: `build/cog-to-cogs/deep_sea/initial/`. From that directory,
`shasum -a 256 -c SHA256SUMS` checks the 232 evidence files. The manifest
digest is `ce776b247d8676140cc56193010bc60b67c4af68bc687e65d896ac13dd8b928f`.
Each `arm/n.zlib` decompresses to `n+1` frames per episode. A frame
is 11 bytes: little-endian uint16 row-major pixel (65535 at termination),
float64 reward from the preceding action (zero at reset) and one byte
with bits 0–4 for action, local exhaustion probe, reply, change and
closure. The separate `linked/n-block.zlib` files end one episode after
the corresponding original first win. Raw trace digests in
[results.json](results.json) cover the uncompressed bytes.
