# Reproduce evidence selection

## Offline

From the repository root with Python 3.9+ and assertions enabled:

```sh
S=research/cog-to-cogs/adaptation/selection
python3 -IBS "$S/boards.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/recount.py"
python3 -IBS "$S/selection_tables.py" | diff - "$S/RESULTS.md"
python3 -IBS -m unittest discover -s "$S"
```

No model, phone, packages or network required. The [manifest](freeze.jsonl)
binds the questions, supervision, [protocol](PROTOCOL.md), training code
and inherited sources. The [ledger](records/records.sha256) covers
observations. Each `.jsonl` contains one object.

### Inspect the examples

This prints the [worked examples](README.md). Each line shows the raw
reply, the independent selection and the joint assignment. The latter
two use complete candidate scores. `None` means a tie.

```sh
python3 -IBS - "$S" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from recount import load
panels, runs = load()
for name, indices in [("familiar", [78, 81, 42, 43, 44]), ("rewrite", [78, 81, 72, 73, 74])]:
    for i in indices:
        row = panels[name][i]
        print(name, i, row["prompt"], "\nExpected:", row["gold"])
        for arm in ("frozen", "reference", "select", "shuffled", "protected"):
            result = runs[arm, 307][name]
            choices = [result[k][i] for k in ("choice", "matching")]
            print(arm, repr(result["replies"][i]["text"]),
                  [row["candidates"][j] if j is not None else None for j in choices],
                  [round(x, 2) for x in result["scores"][i]])

# Count picks of a listed :00 or :30 time, distinguishing incorrect picks.
for name in ("familiar", "rewrite"):
    for arm in ("frozen", "select"):
        for seed in (307, 311, 313, 317, 331):
            v = runs[arm, seed][name]
            picks = [i for i, (row, j) in enumerate(zip(panels[name], v["choice"]))
                     if j is not None and row["candidates"][j].endswith((":00", ":30"))]
            print(name, arm, seed, len(picks), sum(not v["rank"][i] for i in picks))
PY
```

### Record layout

`boards.panels()` generates all rows. For train, familiar and rewrite,
the first three rows of each six-row block ask about all three IDs on
one display. The next three ask about those IDs in the same query order,
with every ID moved to another time. Compare rows `i` and `i+3` within
the block. The reorder panel uses three rows per block; compare to the
first three rewrite rows. The joint matcher operates on **one** 3×3
matrix at a time, before any access to the expected assignment.

* `fit-SEED` contains 32 steps in order with targets, randomized control
  targets, per-query objectives, gradient norms and hashes, coefficient
  norms, final coefficient hash and physical update norms. Fit arm order
  is reference, select, shuffled, protected. `replay-SEED` binds the
  independent replay to all fields of that fit except wall time.
* `baseline` holds one copy after checking five identical unedited
  policies. Each `eval-SEED` records all five policies in one batch:
  frozen zero edit followed by the four fit arms. Rows in `labels`
  contain the three printed times tokenized through EOS. A run's
  `scores[panel][row][choice][token]` stores log probabilities under
  the original full vocabulary. Sum the four values for each option;
  applying a softmax over the three sums gives the training distribution
  for the selection arms. `ids[panel][row]` stores a separate greedy
  reply. Decode via `pieces`, dropping only a final EOS (7). Training
  rows have scores only, and the unrelated and fallback checks have
  replies only.
* `audit` independently scores every candidate against the frozen
  checkpoint without padding, caches or edit hooks. The checker uses
  literal chat text and cross entropy on the output head. Numerical
  differences are reported separately. Main grades always use the
  original five-policy batch.

`recount.counts` groups decisions by independent board. `paired` subtracts
counts within the same seed and board. The bootstrap resamples the five
paired seed indices and the 48 boards within the four strata. A single
draw of a board preserves its three questions and both versions. The
relative order of seeds, prompts or answer options never breaks a tie.

For the explanatory breakdowns, a reply is “listed” if it ended and
the trimmed text exactly matches one of the three times. A valid clock
time absent from the board goes in its own category. To reproduce the
probability of a listed answer and stop, exponentiate each of the three
complete log scores, sum them for that question, take the median over
questions, then take the median across fits. This uses the four tokens
in `labels` exactly. The count of correct greedy answers uses actual
output IDs and the original grader. The probability calculation cannot
predict the greedy count by itself.

## Live collection on the M4

Use Python 3.12.15 and Apple MPS. Review the pinned
[model license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE).
Use a fresh directory outside the checkout. The collector checks the
eight [checkpoint hashes](../checkpoint.sha256), [dependencies](../requirements.txt),
base parameters and structural frames. The fixed projection matrices
are reconstructed from [earlier measurements](../fields/records/maps.jsonl).

```sh
set -eu
S="$PWD/research/cog-to-cogs/adaptation/selection"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-selection.XXXXXXXX")
export TMPDIR="$D" HF_HOME="$D/hf"
mkdir "$D/lfm" "$D/records"
python3.12 -m venv "$D/env"
P="$D/env/bin/python"
"$P" -m pip install --no-cache-dir --only-binary=:all: -r "$S/../requirements.txt"
"$P" -m pip check
URL=https://huggingface.co/LiquidAI/LFM2.5-350M/resolve/9921cd4d82c0e3986887aa4b376f9446729ef8a3
while read -r hash name; do
  curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$URL/$name" -o "$D/lfm/$name"
done < "$S/../checkpoint.sha256"
"$P" -IB "$S/experiment.py" "$D" baseline &
base=$!
"$P" -IB "$S/experiment.py" "$D" train
wait "$base"
"$P" -IB "$S/experiment.py" "$D" evaluate &
evaluations=$!
"$P" -IB "$S/experiment.py" "$D" replay
"$P" -IB "$S/audit_selection.py" "$D"
wait "$evaluations"
python3 -IBS "$S/recount.py" "$D/records" --seal
python3 -IBS "$S/selection_tables.py" "$D/records" | diff - "$S/RESULTS.md"
```

Running these steps serially also works. For interrupted runs, pass
the outstanding seeds after `train`, `evaluate` or `replay`. Do not
overwrite completed records. The training jobs write only temporary
coefficient tensors in the lab. Timing fields and file digests that
include them vary. Seal the new folder once; omit `--seal` on later
recounts. Keep any replication separate from the archive, then remove
the disposable checkpoint, tensors and environment.
