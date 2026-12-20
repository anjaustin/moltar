# Adversarial tests for the activity study

[Verdict](../../journal/ca_redteam_synth.md) · [Experimental record](../../journal/ca_redteam_turbo.md) · [Original study](../../reports/Learning%20and%20computational%20activity.md)

Run from the repository root. The normal path uses Python's standard library, the existing local studies and the archived captures. No device is required. The originals in `ca_work`, `ca_applications` and `ca_routing` must remain available together. The integrity check includes all files under those directories except `__pycache__`, plus the five original activity journals and report. Keep build outputs elsewhere.

## Offline reproduction

```sh
python3 -B -S -m unittest discover -s research/ca_redteam -v
python3 -B -S research/ca_redteam/verify_redteam.py
python3 -B -I -S research/ca_redteam/check_lean.py --lean /path/to/lean
```

Lean 4.23.0 with `Std` suffices. Omit `--lean` when `lean` is on the path. The [nine theorems](Audit.lean) describe what can be inferred with at most one bad round, loss of information at the early checkpoint and the behavior of the single-write relay. The checker reuses the prior axiom checks and rejects four in-memory changes. The first-round result quantifies over an abstract identity space; apply it to the eight allowed pins and their codebook here.

The [verifier](verify_redteam.py) checks the starting digest over 118 files, reruns both simulation scripts, checks their exact JSON stdout, regenerates the native headers and validates each capture. One reader reconstructs the trial schedule. Another uses the explicit group and side labels, checking block membership, adjacency and counterbalancing. Run the prior study's own `python3 -B -S research/ca_work/verify.py` to reproduce its original experiments.

For the individual outputs:

```sh
python3 -B -S research/ca_redteam/attack.py
python3 -B -S research/ca_redteam/ablation.py
python3 -B -S research/ca_redteam/trial.py
python3 -B -S research/ca_redteam/pairs.py
```

* [attack.py](attack.py) scores faulty streams against the true pin, enumerates feasible two-report prefixes, replaces stored fields, removes each single timed copy and transposes pairs of final destinations. `hidden_write()` reproduces link 360 with both simulators. Sites, pins, links and ticks are zero-based. An input word for a round is written with the first observation in its least significant bit. `8` means observations `0,0,0,1`.
* [ablation.py](ablation.py) retimes the copies into the mutable working switches and leaves the original record sites blank. It compares every non-record active and orientation bit and accounts for the changed pending plane. The variant preserves clock length and number of links. It does not preserve the archive of exclusions.
* [trial.py](trial.py) checks [trial.c](trial.c), including a generated eleven-tick fixed scan, against the [first capture](moto/stdout.txt) and [metadata](moto/run.json). `g = 8*workload + 4*order + method`. Workloads in order: ordered, shuffled, restricted, postponed. Methods: events, generic scan, conventional mask, specialized scan. Side 0 is straight, 1 reversed. Printed differences are spread minus grouped.
* [pairs.py](pairs.py) checks [pairs.c](pairs.c) against the [follow-up capture](isolation/stdout.txt) and [metadata](isolation/run.json). `g = 2*test + order`. The eight tests in order are one lesson, one with zero perturbation, two lessons, two with zero perturbation, long straight, long reversed, short straight, short reversed. For tests 0–3 the sides are spread and grouped, with untimed prior learning. For tests 4–7 they are two and four lessons, all timed. The printed visit and copy columns include all repetitions in a panel.

### Raw format

`check` lines contain the condition, pin, ordered trace checksum, visits, fired copies, full final field and all response digits for a representative session. The first program identifies the condition by workload, lesson order and layout; the second uses `2*g + side`. The first program's preflight uses the block-zero permutations. The second's short conditions repeat each checked 16-byte session 64 times per timed panel. The status digits are `0` reject, `1` no, `2` yes, `3` defer.

`ns block slot group side elapsed thread` follows the preflight. The last two fields are nanoseconds. Each timing interval includes the solver, state setup and output writes. Output comparisons occur after the timers. The timing rows contain durations; complete per-tick native traces are not saved. Every cellular timing panel also compares the final fields with preflight. The ordinary mask implements only the logical service. Its two layout labels are identical controls.

## Separate native builds

The C programs require Clang with `__uint128_t` and POSIX monotonic and thread CPU clocks. Choose unused directories. The Python builds refuse an existing path.

```sh
python3 -B -S research/ca_redteam/trial.py --build ./audit-trial
./audit-trial/trial > ./audit-trial/local.txt
python3 -B -S research/ca_redteam/trial.py --read ./audit-trial/local.txt
python3 -B -S research/ca_redteam/pairs.py --build ./audit-pairs
./audit-pairs/pairs > ./audit-pairs/local.txt
python3 -B -S research/ca_redteam/pairs.py --read ./audit-pairs/local.txt
```

Add `--sanitize` to the build commands in fresh directories for AddressSanitizer and UndefinedBehaviorSanitizer. A fresh run produces new durations. `--read` checks the preflight and panel order; it does not certify the provenance of an arbitrary input file.

The optional [launcher](handset.py) is the sole live Android path. It requires an explicit serial, a new folder and the matching pinned executable built with NDK r27d `aarch64-linux-android34-clang` using `--cc`. Use `--isolation` only for the second executable. It checks the firmware, shell UID, enforcing SELinux, battery temperature, ability to pin the process to CPU 6 and the uploaded bytes. It sets a 20-second process timeout and removes its temporary file and directory. The two captured directories must never be reused. No root, system tuning, charging changes or accelerator jobs are needed.
