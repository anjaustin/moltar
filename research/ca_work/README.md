# Learning and computational activity

[Synthesis](../../journal/ca_work_synth.md) · [Report](../../reports/Learning%20and%20computational%20activity.md) · [Counts and proofs](../../journal/ca_work_reflect.md) · [Full experimental record](../../journal/ca_work_turbo.md)

The experiment uses the existing [cellular switches and delayed connections](../ca_routing/README.md) and [eight-pin fixture](../ca_applications/README.md). All commands below run from the repository root. Replay is offline and requires no connected device, binary weights or Python packages. Python 3.9.6 and Lean 4.23.0 were used.

## Verify the results

```sh
python3 -B -S -m unittest discover -s research/ca_work -v
python3 -B -S research/ca_work/verify.py
python3 -B -I -S research/ca_work/check_lean.py
```

`verify.py` checks eight previous source digests, runs all three deterministic studies below, compares their outputs against frozen SHA-256 values, regenerates the two clock headers and independently checks the two Android captures. The expected digests cover UTF-8 JSON stdout with a final LF. It verifies the stored timings and panel order. Repeating a timing experiment will generate new measurements.

`check_lean.py` accepts `--lean /path/to/lean`. It checks the 18 named theorems in [Work.lean](Work.lean) with axiom queries, then rejects seven in-memory mutations: reverse a snapshot rail, omit a join input, change a path cost, drop the complement, undercount copies, lower the recovery threshold and invert the protection criterion.

## Inspect individual experiments

```sh
python3 -B -S research/ca_work/evidence.py
python3 -B -S research/ca_work/costs.py
python3 -B -S research/ca_work/recovery.py
python3 -B -I -S research/ca_work/read_times.py
python3 -B -S research/ca_work/bench.py
python3 -B -S research/ca_work/bench.py --backward
```

* `evidence.py` rechecks both historical manifests and reads the actual PowerVR and AIE maps. `raw` includes late training arrivals. `query_only` charges them to teaching.
* `costs.py` checks the count law for all subsets, tests larger trees and runs both placements under both lesson orders. `scale` rows are all, even, lower half, pin zero and empty. Columns are zero, all ones, bit zero, its complement, even pins and odd pins. The 40,320 placement scores are for the first two query sweeps over all hidden pins, tree alone.
* `recovery.py` checks every raw history of a single bank, then every triple of majority histories. Terminal query tests use one representative per distinct final working field. Fault counts weighted by the true pin are separate from the number of executed circuits.
* `read_times.py` uses only the standard library. It verifies both captures, derives statuses by filtering a set of indices, checks transition differences and reports all wall and thread CPU medians. Each timing panel contains 8,192 paired requests. Positive deltas mean the reversed layout was faster.
* `bench.py` independently regenerates untimed traces, counts, checksums and answers against the recorded native runs. `--backward` selects `F0 CC AA 69`; the default is `AA CC F0 69`.

## Native CPU benchmark

To build and run a separate local measurement with Clang on a platform supporting `__uint128_t`, monotonic time and thread CPU time, use new output paths:

```sh
python3 -B -S research/ca_work/bench.py --build ./ca-local
./ca-local/bench > ./ca-local/capture.txt
python3 -B -S research/ca_work/bench.py --read ./ca-local/capture.txt
```

Add `--sanitize` to the build for AddressSanitizer and UndefinedBehaviorSanitizer. To test the other order add `--backward` to both Python commands and choose a new directory. No arguments or inputs are needed by the executable. The generated `schedule.h` holds circuit wiring, input encodings and the four sample triplets per session. It contains no predicted answers. Each timed panel is compared byte-for-byte with the conventional implementation immediately after timing.

### Captures

| Lesson order | Conditions and hashes | Raw data |
|---|---|---|
| `AA CC F0 69` | [moto/run.json](moto/run.json) | [moto/stdout.txt](moto/stdout.txt) |
| `F0 CC AA 69` | [crossover/run.json](crossover/run.json) | [crossover/stdout.txt](crossover/stdout.txt) |

`answers policy session digits` stores statuses `1` no, `2` yes, `3` defer (`0` would denote rejection). `trace policy layout method session checksum visits copies` records untimed checks. `ns block slot wall thread` is one timed panel. Policies in order: interleaved teaching, questions postponed, blank query-only, settled query-only. Methods in order: events, fixed scan, conventional mask. Layout zero is straight. In each block, group `(slot//2+(block+1)//2) mod 12` selects the policy and method by division by three. Layout is `(slot+block+1) mod 2`. The independent reader checks every combination at every position exactly once.

### Optional new handset run

`moto.py` is the only script that invokes ADB. Its live path requires a separately selected, authorized Moto with the exact recorded build, the pinned binary, a fresh output directory and a cool battery. It runs one bounded CPU process as Android shell. The two recorded directories cannot be reused. It never invokes an accelerator or root. Builds used NDK r27d with the `aarch64-linux-android34-clang` wrapper on macOS. If the binary digest differs, the launcher refuses the run. Keep the existing plans sealed.

```sh
python3 -B -S research/ca_work/bench.py --cc "$ANDROID_CC" --build ./ca-android
python3 -B -S research/ca_work/moto.py --serial "$ANDROID_SERIAL" --binary ./ca-android/bench --folder ./ca-new-run
python3 -B -S research/ca_work/bench.py --read ./ca-new-run/stdout.txt
```

For the crossover use `--backward` on all three commands with new directories. Firmware, affinity, elapsed time and temperature readings are scoped to each run. The benchmark makes no energy measurement.
