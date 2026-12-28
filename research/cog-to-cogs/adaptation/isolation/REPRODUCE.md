# Reproduce the skill isolation experiment

## Verify the stored evidence

Run these commands at the repository root with Python 3.9 or newer,
assertions enabled. They require no model, network or external packages.

```bash
S=research/cog-to-cogs/adaptation/isolation
python3 -IBS "$S/design.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/verify.py"
python3 -IBS "$S/analyze.py" --detail
python3 -IBS "$S/tables.py" | diff - "$S/RESULTS.md"
python3 -IBS -m unittest discover -s "$S"
```

The [manifest](freeze.jsonl) covers the [protocol](PROTOCOL.md), task
generator, all template variants, inherited P2 implementation and
dependency pins. The [ledger](records/records.sha256) covers one JSON
object per file. Each stage records the hash of its source and the
preceding input record. `verify.py` regenerates the tasks and selection,
checks the routes, regrades the training and evaluation tokens, checks
the logged rewards and update norms, and reconstructs switched replies.
`analyze.py --detail` prints the estimates for individual seeds and
pooled counts by family, including both members of each prompt pair.
`tables.py` regenerates the [numerical appendix](RESULTS.md).

* `screen.jsonl`: all four variants, sampled groups and greedy replies,
  wording selection, hashes of selected panels and per-prompt routes.
  `meta.freeze` points to P2; `meta.plan` identifies this experiment.
* `maps.jsonl`: profile gradients in the two selected blocks. The 64
  coordinates concatenate four row-major 4×4 cores in order: block 2
  value, block 2 output, block 14 value, block 14 output. Each map projects
  16 coefficients into these coordinates, with zeros in the other blocks
  of P2's 192-coordinate representation. `capture` uses the unrounded
  basis. `leakage` is the largest absolute inner product with an excluded
  direction after rounding to FP32.
* In `train-*` and `eval-*`, `names[k]` identifies `steps[k]` and
  `ids[k]`, respectively. `baseline.jsonl` contains one frozen run.
  For each decoder the 288 replies are grouped in blocks of 48:
  assignments and sums with the training wording, then both reworded,
  then copying and comparison. Adjacent even/odd indices form a pair.
  `pieces` maps token IDs to text; `7` is the end token. A response that
  reaches the token cap without it always fails. `verify.load()` returns
  the indexed questions, decoded replies and training counts.
* `switches.jsonl` records the hash from applying the switches live at
  seed 211. Reconstruction chooses one entire reply by prompt, before
  grading. Common sampling streams reset at every batch and position.
  The two-specialist result combines the two direct policies using the
  same route; it is computed offline.

## Rebuild the projections

With the pinned Python environment below, these commands need the
stored gradients and no checkpoint. The first recomputes the 40 map
assignments, including hashes, overlaps and captured energies. The second
is a supplementary leave-one-pair-out check: refit on the rest of the
profile, project both omitted gradients, sum their squared lengths across
all omissions and divide by the total for that family. It changes no map
used in training.

```bash
"$P" -IB "$S/subspace.py" reconstruct
"$P" -IB "$S/geometry.py"
```

## Repeat live

Use the same Apple M4, MPS, Python 3.12.15 and pinned packages as
[P2](../guided/REPRODUCE.md). The collector checks platform metadata,
model hashes, versions and singular-vector fingerprints against that
run. Changing hardware or software can change BF16 rounding or the
orientation of singular vectors. The original results should stay
separate from any replication. Review the
[model license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE)
before downloading. Only setup needs network access.

```bash
set -eu
S="$PWD/research/cog-to-cogs/adaptation/isolation"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-isolate.XXXXXXXX")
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
(cd "$D/lfm" && shasum -a 256 -c "$S/../checkpoint.sha256")
"$P" -IB "$S/screen.py" "$D"
"$P" -IB "$S/subspace.py" measure "$D"
"$P" -IB "$S/subspace.py" reconstruct "$D/records"
"$P" -IB "$S/experiment.py" "$D" baseline
"$P" -IB "$S/experiment.py" "$D" bind &
assignments=$!
"$P" -IB "$S/experiment.py" "$D" sum &
addition=$!
wait "$assignments"
wait "$addition"
"$P" -IB "$S/experiment.py" "$D" switches
"$P" -IB "$S/replay.py" "$D"
"$P" -IB "$S/replay.py" "$D" 223
python3 -IBS "$S/verify.py" "$D/records" --seal
python3 -IBS "$S/analyze.py" "$D/records" --detail
python3 -IBS "$S/tables.py" "$D/records" | diff - "$S/RESULTS.md"
```

Each direction trains four policies per call to the model, in the order
direct, protected, sham, random. Keep this shape for the frozen run, too.
The two directions can run sequentially. To resume, repeat the relevant
`bind` or `sum` command in the same lab. Never start a second writer for
the same direction. Replay reloads the model and maps and repeats one
assignment group from zero coefficients. The default is seed 211. We
also check seed 223 because of its format failures. Replay checks the logged
steps, final vector hash, physical norms and evaluation replies. Timing
fields and hashes of files containing timings will differ between runs.
Keep the records and ledger after verification. The separate lab, model,
maps, fitted vectors and virtual environment are disposable once all
processes have exited.
