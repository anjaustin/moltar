# Run the departure recovery experiment

Run from the checkout root with assertions enabled. The offline commands
use Python 3.9+ and the standard library. They require no network, model
weights or private memory files.

## Try a decision

```sh
S=research/cog-to-cogs/adaptation/experience/recovery
python3 -IBS "$S/explain.py"
python3 -IBS "$S/explain.py" 418 419
python3 -IBS "$S/p1.py" demo
python3 -IBS "$S/p1.py" show 91
python3 -IBS "$S/p1.py" show 597
python3 -IBS "$S/p1.py" show 1164
python3 -IBS "$S/p1.py" ask 671 'Bus 671 had 01:07 replaced by 20:10.'
python3 -IBS "$S/p1.py" ask 671 'Bus 671 departs at 01:07 and no longer leaves at 20:10.'
python3 -IBS "$S/p1.py" ask 671 'Bus 671 leaves at 01:07. Bus 671 leaves at 20:10.'
python3 -IBS "$S/p1.py" ask 671 'Bus 671 had 01:07 replaced by 20:10. Cancelled.'
```

`explain.py` reads the separate follow-up (rows 0–767). It defaults
to examples of a withdrawal, a recovered reading, a verified role
and the sole remaining refusal. Run it with other row numbers to
inspect any case.

`show` takes a zero-based row of the first P1 experiment. Rows 0–575
use familiar phrasing, 576–1151 use the earlier rewrites, 1152–1727 use
the additional phrases. `p0` preserves the old syntax boundary.
`same_syntax` gives P0 the expanded vocabulary. `p1` is the locked
comparison, `checked` adds withdrawal handling and `with_feedback`
is the current decision. The evaluator appends `expected` after inference.
The demo includes exposed failures selected to explain the changes.

The four `ask` calls should give `20:10`, `01:07`, `CONFLICT` and
`ABSTAIN`. A revision without enough exact feedback or an explicit
withdrawal needs the model. Without it the prototype withholds.
Use a three- or four-digit bus number and one to five period-terminated
ASCII sentences separated by whitespace. The supported grammar comprises
literal reports and the [original sixteen](../engine.py) plus
[eight additional](recover.py) two-clock forms. For the eight additions
use only literal distractors. Unsupported evidence anywhere disqualifies
the document. Multiple reports about the same revision are ambiguous.

## Recompute both grades

```sh
python3 -IBS "$S/panels.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/evaluate.py" | diff - "$S/results.jsonl"
python3 -IBS "$S/development.py"
python3 -IBS "$S/shapes.py"
python3 -IBS "$S/checked.py" | diff - "$S/checked.jsonl"
python3 -IBS "$S/reviews.py"
python3 -IBS "$S/validation.py" manifest | diff - "$S/validation.jsonl"
python3 -IBS "$S/validation.py" retrospective | diff - "$S/retrospective.jsonl"
python3 -IBS "$S/validation.py" report | diff - "$S/validation/results.jsonl"
python3 -IBS -m unittest discover -s "$S"
```

Each `diff` should be empty. P1's original `passed: false` is part
of the expected output. The first ledger binds the signals, probes and
audit; the second binds the follow-up inputs' measurements. The manifests
also verify inherited files and generated assignments. `development.py`
uses exposed P0 observations. `retrospective` applies the later policy to
the exposed P1 panel. Only `report` evaluates the fresh follow-up.

## Live questions and feedback

Use the [P0 environment setup](../REPRODUCE.md#live-questions-and-explicit-feedback)
through the download loop, in a new temporary lab. This defines `D`
(lab), `P` (Python 3.12 with the pinned dependencies), `HF_HOME` and
`TMPDIR`. The model is the pinned BF16 LiquidAI/LFM2.5-350M on MPS.
Reset `S` below. Each example uses a new output path.

```sh
S="$PWD/research/cog-to-cogs/adaptation/experience/recovery"
python3 -IBS "$S/p1.py" seed --out "$D/expanded.json"
"$P" -IB "$S/p1.py" ask 278 'Bus 278 will use 13:46 in place of 13:03.' \
  --memory "$D/expanded.json" --model "$D/lfm"
"$P" -IB "$S/p1.py" ask 278 'Bus 278 will use 13:03 in place of 13:46.' \
  --memory "$D/expanded.json" --model "$D/lfm"
"$P" -IB "$S/p1.py" teach 278 'Bus 278 had 13:03 replaced by 13:46.' \
  --verified ABSTAIN --memory "$D/expanded.json" --model "$D/lfm" --out "$D/blocked.json"
python3 -IBS "$S/p1.py" ask 671 'Bus 671 had 01:07 replaced by 20:10.' --memory "$D/blocked.json"
python3 -IBS "$S/p1.py" ask 671 'Bus 671 had 01:07 replaced by 20:10.' --memory "$D/expanded.json"
```

In the live test the two answers were `13:46` and `13:03`. The artificial
veto creates a 141st lesson and blocks that phrasing for the new bus.
The unmodified 140-lesson file still answers `20:10`. This illustrates
how far one verified deferral reaches. Use a disposable bank for testing.
In real use `teach` requires an independently checked local clock or an
explicit `ABSTAIN`. An `ask` never writes feedback. Retain prior snapshots
to undo changes. Treat snapshots as private, trusted inputs. Do not add
evaluation examples to them.

Omitting `--memory` recreates the 140 lessons from the research checkout.
Use a saved bank for repeated calls. A saved bank is compatible with P0;
it contains up to 2,048 examples. Live model decisions reuse the fixed
synthetic [probe observations](records/probes.jsonl), independent of
the graded requests. The activation signature always uses a separate
one-prompt call. Keep this input shape when integrating the reader.

## Collect an independent copy

Use fresh folders outside the checkout with the same `P`, `S` and `D`.
The collectors check local checkpoint files and frozen parameter hashes.
They refuse existing destinations. Never overwrite the original ledgers.

```sh
mkdir "$D/first" "$D/validation"
for job in signals probes audit; do
  "$P" -IB "$S/measure.py" "$D/lfm" "$D/first/$job.jsonl" "$job"
done
"$P" -IB "$S/shapes.py" --checkpoint "$D/lfm" --file "$D/shapes.jsonl"
"$P" -IB "$S/reviews.py" --checkpoint "$D/lfm" --file "$D/reviews.jsonl"
diff "$S/shapes.jsonl" "$D/shapes.jsonl"
diff "$S/reviews.jsonl" "$D/reviews.jsonl"
for job in requests repeat; do
  "$P" -IB "$S/validation.py" "$job" --checkpoint "$D/lfm" --folder "$D/validation"
done
python3 -IBS - "$S" "$D" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import evaluate, validation
for subfolder, module in (("first", evaluate), ("validation", validation)):
    folder = Path(sys.argv[2])/subfolder
    with (folder/"records.sha256").open("x") as out:
        out.write(module.ledger(folder))
PY
python3 -IBS "$S/evaluate.py" "$D/first" | diff - "$S/results.jsonl"
python3 -IBS "$S/validation.py" report --folder "$D/validation" | diff - "$S/validation/results.jsonl"
```

`shapes.py` compares its fresh measurements against the archived first
panel. The follow-up always uses the predeclared bank and probe votes.
The first panel headers include elapsed seconds; those bytes can differ
without changing grades. Report differences in outputs or numerical
checks separately. Keep any private snapshots outside the lab before
removing the temporary files.
