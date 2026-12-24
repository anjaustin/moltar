# Deep Sea: can one specialist use another's discovery?

**Yes, in this deterministic task.** A specialist learned that both
buttons at its square led to failure. Sending that conclusion to the
previous chooser changed what the chooser did the next time it faced
the same input. Blocking one selected report on each grid delayed the
first win by exactly one episode in **21 of 21 paired replays**.

In [DeepMind's public `deep_sea` experiment](https://github.com/google-deepmind/bsuite/tree/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/deep_sea),
the linked circuit won **190,956 of 210,000 episodes (90.93%)**,
passed **21/21 sizes** and scored **1.0**. Every loss counts. The
circuit won every episode after its first win at each size.

[Frozen comparison](PLAN.md) · [Switches](shoal.py) · [Results by size](results.json)
· [Proof and resource counts](AUDIT.md) · [Reproduction](#reproduction)

## One discovery, two recipients

In Deep Sea a lit square starts at the top left. Each action takes the
agent down one row. At each square one button moves right and the other
moves left, with a wall at column zero. Button meanings vary by square.
Winning requires moving right every time, including the final choice.

We assigned an identical blank specialist to each square. Each starts
with button 0. On learning that an exit cannot lead to a win, it rejects
that exit. After two rejections it can report **“both exits here fail.”**
Only the specialist holding the last choice can act on that report.

Here is what the [trace audit](transfer.py) found on the 10×10 grid.
Coordinates are zero-based `(row, column)`.

| Episode | What happened |
|---:|---|
| 61 | At (9,7), button 0 ended the episode without a win. |
| 62 | At (9,7), button 1 also failed. The specialist retained that both exits failed. |
| 63 | (8,6) chose button 1 and reached (9,7). The report ruled out its second exit. |
| 76 | **(8,8) acted for the first time.** Its button 0 also led to (9,7). The same retained conclusion now ruled out button 0 at (8,8). |
| 77 | (8,8) chose button 1, reached (9,9), and the group won for the first time. |

The second recipient had never acted when the sender tried its buttons.
It still had to try its own button once to reach the sender. It learned
which of **its own** choices to reject without receiving the sender's
button assignments, trial history or coordinates.

Across all grids, **8,543** specialists changed decisions at two distinct
predecessors each. Another **827** changed decisions at one predecessor
each. On the winning routes, 295 corrections came from reports and nine
from terminal feedback. In **274 of those 295**, the sender had already
ruled out both exits before the recipient ever acted. All 274 recipients
moved right on their next visit. These are **post-run observations** from
the original histories. The planned interventions below tested the other
21 route reports. A [later experiment](../bsuite_redteam/README.md)
blocked each of the 295 reports in its own run.

## What did one message cause?

The [selection rule](PLAN.md#synthesize--locked-comparison) fixed in
advance uses the eventual winning route retrospectively. On each size,
select the earliest report that switched a chooser on that route from
0 to 1. Replay from blank with just that report blocked, then restore
normal communication. Run through one episode past the original first
win. These extra episodes are separate from the public scores.

On the 10×10 grid, (2,0) ruled out its exits in episodes 57 and 72.
It reported to (1,1) in episode 73. Both runs had identical histories
before the report, and identical actions, observations and rewards from
that point up to the recipient's next decision.

| Outcome | Delivered | Blocked once |
|---|---:|---:|
| Button at (1,1) in episode 74 | 1 | 0 |
| Next square | (2,2) | (2,0) |
| First win | 77 | 78 |
| Wins through episode 78 | 2 | 1 |

All 21 pairs had matched inputs at the next decision and the same
1-versus-0 choice difference. There were no missing pairs, ties or
reversals. The reports were selected for having changed a switch on
the winning route. The experiment measures the consequences of those
particular changes. Of **224,031** nonterminal reports overall, only
**17,913** changed a choice. The others reached already exhausted
predecessors.

## Public results and controls

The [runner](run.py) used the unchanged loader, environment, agent loop,
CSV logger, CSV loader and scorer. Each row below includes 10,000 episodes
on each of the 21 even sizes 10–50. Each started with a fresh circuit.
The [sweep](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/deep_sea/sweep.py)
uses mapping seed 42 throughout. All sizes reuse prefixes of the same
sequence of button meanings, reshaped to different widths.

| Circuit | Wins / 210,000 | Last 1,000 per size / 21,000 | Sizes passed | Official score | Paid moves |
|---|---:|---:|---:|---:|---:|
| **Linked** | **190,956** | **21,000** | **21/21** | **1.0** | 6,022,864 |
| Reports disconnected | 0 | 0 | 0/21 | 0.0 | 3,250,007 |
| Neighbor's report probed instead | 0 | 0 | 0/21 | 0.0 | 3,250,007 |
| Isolated, alternate on nonpositive reward | 25 | 2 | 0/21 | 0.0 | 3,149,979 |
| Isolated, **given the movement-cost clue** | 209,696 | 21,000 | 21/21 | 1.0 | 6,298,172 |

The [scorer](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/deep_sea/analysis.py#L37-L91)
finds the earliest logged episode with cumulative failures below 90%.
It counts that size if the crossing occurs before `2^size + 100`.
The score is the fraction of sizes passing. On the 50×50 grid the linked
circuit first won at episode 2,378, crossed the logged threshold at 3,000
and won 7,623 episodes. For a grid of width `n`, total return is
`wins − paid_moves / (100 × n)`. The per-size `return_units` in
[results.json](results.json) give the exact numerator over `100 × n`.

**What the controls tell us:**

* The first three designs share the same rule and terminal feedback.
  With reports disconnected, only one final-row specialist per size
  changed its choices. Swapping the probes of adjacent column pairs
  delivered **zero** reports: the visited square closed, and its neighbor
  stayed open. Both controls produced identical public logs. A separate
  [follow-up](../bsuite_redteam/README.md) delivered a real report about
  the wrong square. In all 295 cases the group finished the current
  episode successfully and lost the next 11.
* Alternating explored extensively. It changed 6,299,975 choices, including
  209,972 changes away from a correct action on the winning route. The
  linked group made **zero** such changes.
* The [environment](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/environments/deep_sea.py#L116-L144)
  charges a small cost on every right move. Every left move returns zero.
  Giving isolated specialists the rule “reject immediate zero” cut the
  losses from **19,044 to 304**. The linked rule gets only terminal
  failure as external feedback. Communication helped that rule;
  task-specific knowledge made a faster local solution possible.

## What was supplied and what was learned?

The designer supplied one specialist per observation pixel, a clock,
two possible actions, wiring, a test for terminal failure and a rule for
eliminating exits. The host presented observations and rewards, executed
actions and recorded the results. The [switching fabric](shoal.py)
selected actions, remembered the last chooser, accumulated evidence and
updated subsequent choices. It received no winning path or action map.

The specialization here is by **location and experience**. The rules
and communication paths were built in. A shared line broadcasts a bit;
eligibility to change a choice is local. These results leave open how
specialists could form their own roles and connections, or revise an
earlier conclusion when a move changes or feedback becomes unreliable.
The proof in [AUDIT.md](AUDIT.md) depends on deterministic outcomes and
the absence of cycles. This was a simulation on the host. It involved
no language model, production changes or handset operations.

## Reproduction

From the repository root, offline with Python 3.9 or later, assertions on:

```sh
P=research/cog-to-cogs/deep_sea
(cd "$P" && shasum -a 256 -c inputs.sha256 audit.sha256)
python3 -IBS -m unittest discover -s "$P" -v
python3 -IBS "$P/certify.py"
python3 -IBS "$P/recount.py"
python3 -IBS "$P/transfer.py"
```

For a live run use Git, `uv`, a little-endian host and a fresh output
directory. We used CPython 3.11.18 on macOS arm64. The upstream analysis
calls `Series.append`, which emits a deprecation warning in the pinned
pandas 1.5.3. The command suppresses that warning without editing upstream.

```sh
P=research/cog-to-cogs/deep_sea
D=$(mktemp -d)
git clone -q https://github.com/google-deepmind/bsuite.git "$D/bsuite"
git -C "$D/bsuite" checkout --detach 028dede719da6a4872acf87ed13df5ade7dfd98f
uv venv --python 3.11 --no-project "$D/env"
uv pip install --python "$D/env/bin/python" -r "$P/requirements.txt"
"$D/env/bin/python" -IB -W ignore::FutureWarning "$P/run.py" "$D/bsuite" "$D/output"
cmp "$P/results.json" "$D/output/results.json"
python3 -IBS "$P/recount.py" "$D/output"
python3 -IBS "$P/transfer.py" "$D/output"
python3 -IBS "$P/replay.py" "$D/output"
python3 -IBS "$P/replay.py" "$D/output" --sanitize
```

The last two commands use a C11 compiler named `cc`; the last also
requires AddressSanitizer and UndefinedBehaviorSanitizer. See the
[evidence checks](AUDIT.md#reconstruction-and-evidence) for the raw
record format, hashes and repeatability limits.
