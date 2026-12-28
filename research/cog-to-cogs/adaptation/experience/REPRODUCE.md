# Run P0

Run from the checkout root. The first section needs only Python 3.9+
with assertions enabled. It runs entirely offline. The records are small
activation signatures and four-token scores, without model weights.

```sh
S=research/cog-to-cogs/adaptation/experience
python3 -IBS "$S/design.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/grade_memory.py" | diff - "$S/results.jsonl"
python3 -IBS "$S/lookup.py"
python3 -IBS -m unittest discover -s "$S"
python3 -IBS "$S/p0.py" demo
python3 -IBS "$S/p0.py" show 128
python3 -IBS "$S/p0.py" show 131
python3 -IBS "$S/p0.py" show 904
python3 -IBS "$S/p0.py" show 1406
```

`show` takes a zero-based index. Rows 0–127 are the verified lessons,
128–895 the familiar panel and 896–1663 the rewrite panel. Each test
triple is base, changed departure, changed distractor. The next triple
reverses the role of the two departure times. `expected` is added by the
replay command after the decision. `preferences` shows the two restricted
model choices. A neighbor ID is the SHA-256 digest of the JSON array of
the two prompts; it corresponds to `key` in the raw file.

## Ask without a model

```sh
python3 -IBS "$S/p0.py" ask 278 'Bus 278 leaves at 13:46.'
python3 -IBS "$S/p0.py" ask 278 'Bus 549 leaves at 13:46.'
python3 -IBS "$S/p0.py" ask 278 'Bus 278 leaves at 13:03. Bus 278 leaves at 13:46.'
python3 -IBS "$S/p0.py" ask 278 'Bus 278 moved from 13:03 to 13:46.'
```

Expect `TIME`, `UNKNOWN`, `CONFLICT`, `ABSTAIN`. A complete document
contains one to five period-terminated sentences with `Bus`, a three-
or four-digit ID and `leaves at HH:MM` or one of the [sixteen recognized
revision forms](engine.py). Use ASCII, 24-hour clocks and separate
sentences with whitespace. Unsupported clauses anywhere invalidate the
document. A revision needs a measured signature and enough experience.

## Live questions and explicit feedback

Use the pinned BF16 checkpoint on a Mac with MPS and Python 3.12. See the
[model license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE).
Use a new lab outside the repository. Skip installation if you already
have this environment and these exact eight files.

```sh
set -eu
S="$PWD/research/cog-to-cogs/adaptation/experience"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-p0.XXXXXXXX")
export TMPDIR="$D" HF_HOME="$D/hf"
mkdir "$D/lfm"
python3.12 -m venv "$D/env"
P="$D/env/bin/python"
"$P" -m pip install --no-cache-dir --only-binary=:all: -r "$S/../requirements.txt"
"$P" -m pip check
URL=https://huggingface.co/LiquidAI/LFM2.5-350M/resolve/9921cd4d82c0e3986887aa4b376f9446729ef8a3
while read -r hash name; do
  curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$URL/$name" -o "$D/lfm/$name"
done < "$S/../checkpoint.sha256"
```

`seed` builds a new snapshot from the 128 verified teaching cases. Omit
`--memory` on `teach` to start with an empty bank. `teach` recomputes
signals for the supplied notice and requires an explicit verified current
time in that notice or `ABSTAIN`. Only trust independently checked
feedback. Do not teach on the evaluation panels.

```sh
python3 -IBS "$S/p0.py" seed --out "$D/lessons.json"
"$P" -IB "$S/p0.py" ask 278 'Bus 278 moved from 13:03 to 13:46.' \
  --model "$D/lfm" --memory "$D/lessons.json"
"$P" -IB "$S/p0.py" teach 278 'Bus 278 moved from 13:03 to 13:46.' \
  --model "$D/lfm" --memory "$D/lessons.json" --verified 13:46 --out "$D/updated.json"
"$P" -IB "$S/p0.py" ask 687 'Bus 687 moved to 16:15 from 18:03.' \
  --model "$D/lfm" --memory "$D/updated.json"
```

Every write requires a new filename. Select the older snapshot to undo
a lesson. The limit is 2,048 lessons. Repeated feedback on an identical
request is rejected. A known clock pair cannot vote on itself, even when
the candidate order changes. The engine never turns its own output into
training data. Snapshots store roles, hashes and derived features; treat
them as private data. Checksums detect accidental changes, not malicious
feedback. The two live examples illustrate the API and are outside the
graded panels.

## Collect a separate numerical replication

These commands create two new files in the temporary lab. Both jobs load
the checked local files and verify the weights before and after inference.
Use the original [`freeze.jsonl`](freeze.jsonl) as provided.

```sh
"$P" -IB "$S/acquire.py" "$D/lfm" "$D/signals.jsonl" &
scorer=$!
"$P" -IB "$S/acquire.py" "$D/lfm" "$D/audit.jsonl" --audit
wait "$scorer"
python3 -IBS - "$S" "$D" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import grade_memory as g
folder = Path(sys.argv[2])
with (folder/"records.sha256").open("x") as out:
    out.write(g.ledger(folder))
PY
python3 -IBS "$S/grade_memory.py" "$D" | diff - "$S/results.jsonl"
"$P" -IB "$S/drift.py" "$D/lfm" | diff - "$S/drift.jsonl"
```

The first line in each observation file records the design hash, model,
runtime and elapsed time. Subsequent lines contain `key`, `state` (two
1,024-bit planes in one hex string) and `scores` (whole notice, then
target sentence). Each option has log probabilities for hour, colon,
minute and EOS. Elapsed times are outside the grade. Do not replace the
archived observations on a numerical discrepancy. Retain any chosen
private snapshots outside the checkout before removing the temporary lab.
