# Freeze tests and controls

19 December 2026 · CPU only · Python 3.9.6, Lean 4.23.0

```sh
python3 -B -S research/ca_routing/test_frozen.py -v
python3 -B -S -m unittest discover -s research/ca_routing
lean research/ca_routing/Frozen.lean
python3 -B -S research/ca_routing/frozen_replay.py
```

All five new tests and all 31 routing tests passed. Lean accepted [eight additional results](../research/ca_routing/Frozen.lean#L125-L132), using at most `propext` and `Quot.sound`. Separate altered copies failed when disabling reader toggles, omitting permission, always repairing when granted, adding a launch into the protected area, or sampling one tick late.

| Test | Measured result |
|---|---|
| [Previous 86-tick protocol](../research/ca_routing/test_frozen.py#L127-L137), all 16 correct forecasts | Restored every field but visited all 12 sites. Eight cases had 118 switch changes, eight had 120. |
| [Locked read](../research/ca_routing/test_frozen.py#L39-L53), 4,096 protected words × two upper reader bits × four pairs | 32,768 correct readings. Zero protected changes, six reader changes per check. |
| [Transition table](../research/ca_routing/test_frozen.py#L55-L89), eight prepared fields × two upper reader bits × four pairs × two permissions | 96 untouched, 32 repaired. Every repair issued the expected forecast and the next check was locked. |
| [Continuous from blank](../research/ca_routing/test_frozen.py#L91-L125) | All 256 four-pair histories × eight permission sequences passed. Every sensing interval left the protected sites idle. |
| [Global freeze](../research/ca_routing/test_frozen.py#L139-L163) | 16/64 readings wrong even with an extra drain tick. Without alternation the reader returns `B` instead of `A AND B`. |
| [Invert the cached bit](../research/ca_routing/test_frozen.py#L139-L163) with permission active | 32/64 genuine mismatches missed; in the other 32 the post-repair verification rejected the result. The lock assumes a valid copy. |

The CPU checks use the [unchanged simulator](../research/ca_routing/fabric.py#L112-L148), paired switch snapshots and ordered arrival sets. The [transition checker](../research/ca_routing/test_frozen.py#L29-L37) samples every site at every tick. No ordinary execution uses the simulator's global freeze flag.

## Offline AIE arithmetic replay

The [replay](../research/ca_routing/frozen_replay.py) batches 288 histories: all 256 with permission for the first check only, then 16 alternating histories with no permission and the same 16 with permission on every check. Skipped repairs receive 22 idle ticks for alignment. Each history takes `96 + 3×(8+22) = 186` ticks. The launch schedules are recorded in advance; the model's actual outputs are checked against every recorded decision. The [scalar model](../research/ca_routing/model_replay.py#L54-L95) supplies each next state. The audit checks the twelve protected switch outputs after every tick.

```text
288 histories; repairs [96, 0, 18]; 23412 locked tile-ticks with 0 core flips
3426 core flips during repairs; 186 full-plane ticks; 192844800 bytes
SHA-256 e031b0bdf072cb03243203b178ba3a60bc386595cdfee02cac5da0b23b0c4b0b
```

The 23,412 count is the sum of protected intervals across rectangles: `288×90 − 114×22`. The byte comparison includes all three maps. The model evaluates the full planes even where values stay fixed. There was no hardware run or energy measurement.
