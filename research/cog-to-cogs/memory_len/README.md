# DeepMind Memory Chain: how long can the switches keep a cue?

**An eight-site circuit passed all 23 lengths in `bsuite`'s `memory_len`
experiment.** Starting blank at each length, it answered **229,977 of
230,000 episodes correctly (99.99%)**. The official score was **1.0**.
It missed the first episode at each length, then got the next 9,999 right.

This was a local run of [DeepMind's public benchmark](https://github.com/google-deepmind/bsuite/tree/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/memory_len).
The new circuit uses the [same switching rule and timed copies](../pathways/README.md)
as the earlier routing experiment. We designed it specifically for this
one-bit task. The language model and handset were outside the experiment.

[Frozen design](PLAN.md) · [Circuit](chain_switches.py) · [Results by length](results.json)
· [Recorded cues](cues.txt) · [Reproduction](#reproduction)

## What changed after one mistake?

At length 100 the circuit made 101 choices per episode. The first two
observations showed a sign. The next 99, including the one that determined
the reward, had an empty cue field. The first four episodes were:

| Episode | Earlier cue | Cue at scored choice | Action | Reward |
|---:|:---:|:---:|---:|---:|
| 1 | + | empty | 0 | −1 |
| 2 | + | empty | 1 | +1 |
| 3 | + | empty | 1 | +1 |
| 4 | − | empty | 0 | +1 |

The first two episodes had identical observation sequences. The response
changed because the first loss flipped **one reply switch**, the one
addressed by the earlier positive sign. The other reply already returned
zero. In episodes 3 and 4 the scored observations were identical again.
This time the response changed because the circuit remembered a different
sign. That separates a learned association across episodes from a working
memory within each episode.

## Scores and controls

Each row used new instances of the public environment at every length.
All initial mistakes count. Every arm took 6,860,000 actions.

| Circuit | Episodes correct / 230,000 | Lengths passed | Official score | Total return |
|---|---:|---:|---:|---:|
| Blank, learns from reward | **229,977** | **23/23** | **1** | 229,954 |
| Blank, two correction wires cut | 116,472 | 0/23 | 0 | 2,944 |
| Correct mapping supplied, updates off | 230,000 | 23/23 | 1 | 230,000 |
| Same supplied mapping, clear cue after each action | 121,408 | 1/23 | 1/23 | 12,816 |

The [official scorer](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/memory_len/analysis.py#L31-L51)
counts the fraction of lengths at which `2 × errors / episodes < 0.75`.
It takes at least 6,251 correct episodes out of 10,000 to pass a length.
The last control passed only length 1: the cue is still visible at the
scored choice. On lengths 2 through 100 this control and the circuit with
cut correction wires each got 111,408/220,000 correct (50.64%).

Two details matter for interpretation:

* The [environment](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/environments/memory_chain.py#L60-L97)
  produces the time-zero observation at reset and again on the first
  step. It scores the action before returning the observation with time
  zero remaining. Earlier actions have no effect on the outcome.
* The [loader](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/experiments/memory_len/memory_len.py#L31-L39)
  defaults to seed 0. All 92 runs gave the same sequence of 5,064 negative
  and 4,936 positive signs. This tests 23 delays on **one shared history**.
  The blank circuit without feedback always answered zero.

## Inside the circuit

The [adapter](run.py#L38) connects each sign to its own input. Zero sends
no cue pulse. The circuit emits an action at every choice. A terminal
signal and a negative reward, if present, arrive only after the final
action. The host supplies no answer, remembered cue, step count, length
or training example. We supplied the location and encoding of the cue,
two possible replies, clock, wiring and rule for changing a wrong reply.

```
negative cue    positive cue     reply board
   0 → 1           2 → 3           6 → 7   ← action tap
                                       ↑
                                   4   5
```

Each arrival toggles one switch. Its old orientation sends a pulse north
for zero or east for one. Sites 1, 3 and 7 have no internal exits. Site 4
is unused. Two sites store the current cue and two store the learned
replies. The [same schedule](chain_switches.py#L16) runs for all lengths:

1. At tick 0 a sign drives site 0 or 2. If already set, the switch sends
   a pulse east. A timed copy returns it at tick 2 to restore the one.
   Repeated evidence therefore leaves the cue set.
2. At ticks 3 and 4, two pulses read each cue and restore its orientation.
   The east arrival at tick 4 probes the corresponding reply twice. Site 6
   is probed at 6 and 7; site 5 at 5 and 6. From the west a one goes east
   on the first probe. From the south a one goes north on the second.
   **Arrival at site 7 on tick 7 is the action.**
3. In the feedback frame a loss drives both cue sites at ticks 7 and 8.
   The east arrival at tick 8 toggles the selected reply at tick 9.
   The terminal signal probes both cues at ticks 10 and 11. Returning
   the old ones at tick 13 clears them before the next episode.

Each frame drains in 15 ticks. The learner has ten timed copies, with
up to four scheduled simultaneously and a maximum delay of three ticks.
The whole sweep took `15 × (6,860,000 + 230,000) = 106,350,000` logical
ticks for the learner. The two primed controls each use another 46 ticks
to set site 5 once per length. These counts describe a simulation with
externally timed copying. They give no measure of physical energy use.

The binary feedback rule has a narrow guarantee. If each sign always
rewards the same one of two actions, a loss identifies the other action
as correct. Future repetitions preserve that reply. A separate
[diagnostic](test_memory_len.py#L65) tried all four mappings, both orders
of first exposure and all 23 lengths. It got 184/368 first exposures and
368/368 repeats right. These constructed episodes are excluded from the
public score. The experiment leaves open how a circuit could discover
which feature to remember or how to handle multiple simultaneous cues.
A [separate feedback test](../bsuite_redteam/README.md) inverted one
success per run. Each inversion caused one extra error. An experimental
circuit requiring confirmation avoided that error and took one extra
episode to learn the correct mapping.

## Reproduction

From the repository root, **offline**, with Python 3.9 or later:

```sh
P=research/cog-to-cogs/memory_len
(cd "$P" && shasum -a 256 -c inputs.sha256 audit.sha256)
python3 -IBS -m unittest discover -s "$P" -v
python3 -IBS "$P/recount.py"
```

For a **live run**, use Git, `uv` and Python 3.12 on a little-endian
host. The measured host ran CPython 3.12.15 on macOS arm64. Use a fresh
output path. The runner checks the [frozen sources](inputs.sha256),
[packages](requirements.txt), upstream Git revision, clean upstream
package directory and [upstream source hashes](upstream.sha256).

```sh
P=research/cog-to-cogs/memory_len
D=$(mktemp -d)
git clone -q https://github.com/google-deepmind/bsuite.git "$D/bsuite"
git -C "$D/bsuite" checkout --detach 028dede719da6a4872acf87ed13df5ade7dfd98f
uv venv --python 3.12 --no-project "$D/env"
uv pip install --python "$D/env/bin/python" -r "$P/requirements.txt"
"$D/env/bin/python" -IB "$P/run.py" "$D/bsuite" "$D/output"
cmp "$P/results.json" "$D/output/results.json"
cmp "$P/cues.txt" "$D/output/cues.txt"
python3 -IBS "$P/recount.py" "$D/output"
```

The [runner](run.py#L83) executes four arms in parallel. Each uses
`bsuite.load_and_record_to_csv`, the upstream `experiment.run` loop,
`csv_load.load_bsuite` and `memory_len.analysis.score`. The original
CSV files and compressed traces are local under
`build/cog-to-cogs/memory_len/initial/`. From that directory,
`shasum -a 256 -c SHA256SUMS` checks the 186 local evidence files. The
manifest digest is `66fc4df73e75729cafda30ec9fb192da16afd235541fdd6159b6add292708c08`.

Each `.zlib` file decompresses
to consecutive 14-byte frames: three little-endian float32 observations,
one byte for action 0/1 or terminal loss/win 2/3, and the eight switch
orientations packed into one byte. Each episode occupies `length + 2`
frames. [Results](results.json) record each uncompressed trace digest.

### Checks

* All 5,120 combinations of arm, input event and initial field agreed
  with the [archived site interpreter](../../../archive/research/ca_routing/learn.py#L57)
  on the output pulse and the final field.
* The [recount](recount.py#L19) uses visit counts, the public observation
  and reward rules and the recorded signs. It imports no simulator or
  benchmark code. It matched all 4,508 CSV rows and 397,040,000 trace
  bytes, including the controls and mistakes.
* A fresh environment, another checkout of the pinned upstream revision
  and an isolated copy of just the seven input files and their manifest
  produced identical results, cues, 92 CSV logs and 92 compressed traces.
  Independent replication by another investigator remains open.

The first run and isolated rerun took 35.431610917 and 32.141956667
seconds, respectively, including process startup, the four parallel arms,
logging, compression and scoring. These are end-to-end host measurements.
