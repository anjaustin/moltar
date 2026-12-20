# Cellular applications

[What worked and what failed](../../journal/ca_applications_synth.md) · [Derivations](../../journal/ca_applications_reflect.md) · [Reproduction and measurements](../../journal/ca_applications_turbo.md) · [Listen to the two timing histories](one_tick.wav)

These are offline experiments using the unchanged [routing models](../ca_routing/README.md). All scripts run from the repository root with standard-library Python 3.9.6. `check_lean.py` also needs Lean 4.23.0. No script launches hardware.

```sh
python3 -B -S -m unittest discover -s research/ca_applications -v
python3 -B -S research/ca_applications/events.py
python3 -B -S research/ca_applications/fixture.py
python3 -B -S research/ca_applications/activity.py
python3 -B -S research/ca_applications/inspection.py
python3 -B -S research/ca_applications/music.py
python3 -B -S research/ca_applications/imaging.py --exhaustive
python3 -B -I -S research/ca_applications/check_lean.py
```

For real binary masks add `--semeion /path/to/semeion.zip` to `imaging.py`. The [dataset and checksums](../../journal/ca_applications_turbo.md#4-a-two-tick-application-on-real-masks) are documented separately. `music.py --wav new.wav` renders the exit streams to a new 12-second audio file.

## A five-input example

From `research/ca_applications/`:

```python
from events import sample, snapshot, vote

values = (7, 2, 7, 4, 2)
print(sample(values, 5, tagged=False).labels(5))  # (2, 4, 7)
labels = sample(values, 5, tagged=True).labels(5)
print([v // 5 for v in labels])                  # [2, 2, 4, 7, 7]

ports, result = snapshot(vote((1, 0, 1, 1, 0), 3), 0)
print(ports, result.answer, result.state)         # (3, 2, 0) 1 0
```

The one-shot collection requires a fresh field. The voting frame gives a reusable address list and threshold bit. Its final state is restored; its switches change during the computation. The calibration and activity scripts additionally use timed copies between rectangles. The image script checks a historical capture and evaluates new inputs in the CPU arithmetic model.
