# Reproduce the addition stress test

## Offline verification

From the repository root, with Python 3.9+ and assertions enabled:

```bash
S=research/cog-to-cogs/adaptation/isolation_redteam
python3 -IBS "$S/challenge.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/evidence.py"
python3 -IBS "$S/scorecard.py"
python3 -IBS "$S/report.py" | diff - "$S/RESULTS.md"
python3 -IBS -m unittest discover -s "$S"
```

The [manifest](freeze.jsonl) binds the [protocol](PROTOCOL.md),
generator, original record ledger, model and scoring dependencies,
and the digest of every question, reference answer and text route.
The [new ledger](records/records.sha256) covers one JSON object per
file. The scorecard and tests use only the Python standard library.

* `replay`: hashes of the recovered vector groups and training steps,
  measured update norms and links to the original training logs.
  `rebuild.py` verifies the old ledger, reconstructs the maps from
  the old profile gradients, replays the original optimizer with its
  original inputs, and requires exact agreement before saving vectors
  in the temporary lab.
* `frozen` and `eval-*`: token IDs and text pieces for 512 prompts in
  each of three decoders. `challenge.KINDS` gives the order of the
  16 groups of 32. The same offset in each group refers to one numerical
  block. `arms` gives the order of fitted methods: direct, protected,
  sham and random. Methods in these files are always active; the offline
  checker applies each switch using only its pre-answer decision.
* `probe`: three frozen-model cosines per prompt (addition, assignment,
  copying), top-four frozen logits as token ID and score pairs, the
  historical calibration set's rankings, the chosen margin and the
  resulting greedy sequences. Greedy ties use the model's original
  argmax first. The checker recalibrates the margin and verifies every
  selected first token and every unchanged continuation. Computing
  the cosines from scratch requires the model.
* `live`: a digest of the replies generated with per-prompt switching
  on seed 211. The checker reconstructs these four policies from the
  saved frozen and edited responses and compares the complete token
  digest. The oracle has access to the intended task. The probe sees
  the original profile labels and only the text of each test prompt.

For individual examples, `evidence.load()` returns questions, responses
and route flags. `out["direct"][0]["greedy"][i]` is the **switched**
direct edit at seed 211. `out["always"]` is its unswitched counterpart.
`out["always-" + arm]` exposes the ungated replies for each method.
`out["bias"]` has only greedy replies. Frozen and bias entries reuse the
same baseline across seeds for pairing. An identical reply appearing
under several switches is one observation.

The tests pin the original stress-test ledger. For a fresh replication
use `evidence.py` and `report.py` on the temporary records as below.
To repeat the independent activation check, capture the input to
`model.model.embedding_norm` with a forward pre-hook on the unedited
model. Take the last position of each of the first eight rows in the
same four-copy batches, with profile and challenge batched separately.
In float64, subtract the mean of the 128 profile rows, normalize each
row to unit length, then average profile rows by class and normalize each
class mean. The matrix product of challenge vectors with the transposed
class matrix should match `probe.state` in the class order above.

## Live rerun

Use the same Apple M4, MPS, Python 3.12.15, BF16 checkpoint and pinned
packages as the [original experiment](../isolation/REPRODUCE.md). Follow
its **Repeat live** setup through the checkpoint hash check, leaving
`D`, `P`, `TMPDIR` and `HF_HOME` set in the same shell. The new lab
must contain an empty `records` directory. The script verifies the
platform and fingerprints; changing the numerical stack can alter
singular vectors and BF16 rounding. No models are needed in Git.

```bash
set -eu
S="$PWD/research/cog-to-cogs/adaptation/isolation_redteam"
"$P" -IB "$S/rebuild.py" "$D"
"$P" -IB "$S/collect.py" "$D" frozen 211 229 &
first=$!
"$P" -IB "$S/collect.py" "$D" 223 227 233 &
second=$!
"$P" -IB "$S/measure.py" "$D"
wait "$first"
wait "$second"
"$P" -IB "$S/collect.py" "$D" live
python3 -IBS "$S/evidence.py" "$D/records" --seal
python3 -IBS "$S/report.py" "$D/records" | diff - "$S/RESULTS.md"
```

The collection groups and probe may also run sequentially. Use a
single writer per output. Timing fields and hashes of records containing
timings vary across reruns. Keep replications separate from these
records. The lab, including recovered coefficients, is disposable
once every process has exited and verification has succeeded.
