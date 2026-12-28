# Reproduce the frozen access experiment

## Offline, from the repository root

Python 3.9+ with assertions enabled. No model, device or network needed.

```sh
S=research/cog-to-cogs/adaptation/access
python3 -IBS "$S/displays.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/evaluate_access.py"
python3 -IBS "$S/access_tables.py" | diff - "$S/RESULTS.md"
python3 -IBS "$S/replication.py" | diff - "$S/replication.jsonl"
python3 -IBS "$S/replication.py" --verify
python3 -IBS "$S/access_tables.py" --replication | diff - "$S/REPLICA_RESULTS.md"
python3 -IBS -m unittest discover -s "$S"
```

The [freeze](freeze.jsonl) binds the design, generator, scoring code,
reader and input panels. The [ledger](records/records.sha256) covers the
three raw observations. Each file holds one JSON object. The inherited
hashes lead back to the checkpoint and original transit studies.
The [replication freeze](replication.jsonl) binds the first freeze,
the new inputs, plan and evaluation code. The [second ledger](replication/records.sha256)
covers a separate set of observations. The analysis uses the same
reader in both runs. Run the live and offline commands in separate
processes as shown; their historical dependencies include different
modules named `verify`.

### Walk through one decision

The example includes both reports of the same departure and a real
conflict. Change the block, kind or style to inspect a different pair.
`None` means a withheld decision. `UNKNOWN` means the ID is absent.

```sh
python3 -IBS - "$S" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import evaluate_access as e
from evaluate_access import a, d, f
e.load()
boards, rows, _ = d.panels()
raw = f.read(e.RECORDS / "score.jsonl")
matrices = e.matrices(boards, rows, raw["scores"])
for i,z in enumerate(boards):
    if (z["block"], z["kind"], z["style"]) != (0, "repeat", "board"):
        continue
    print(d.render(z["facts"], z["style"])[0])
    print("Unpaired inventories:", z["ids"], z["times"])
    print("First-order scores:", matrices[i][0])
    result = a.recover(z["ids"], z["times"], matrices[i])
    for q, expected in sorted(z["gold"].items()):
        print(q, "expected", expected,
              {m:a.answer(result, m, q) for m in a.METHODS})
PY
```

`recover` takes only two three-element inventories and three matrices.
It never sees the `facts` or `gold` fields printed above. A matrix maps
each distinct present ID to a dictionary of candidate time → total log
probability. Each rotation moves whole reports, keeping every association
intact. The first matrix is the original display.

### What gets counted

* `displays.panels()` returns 1,152 displays, 9,216 scored prompts and
  7,440 generation prompts. The two evaluations share 288 prompts.
  Inputs are linked by `index`. The ID/time association stays hidden
  from the matching rule but is visible to the language model.
* `score.jsonl` stores four token log probabilities for each of 21,888
  candidate sequences. `labels` maps the printed time to its hour,
  colon, minute and end-token IDs. Sum the log probabilities without
  renormalizing over the candidates. On one order the cost per display
  is nine sequences for unique times, six for shared times or four
  for repeated IDs. Three orders triple those costs. Identical strings
  need scoring only once per query; their counts still matter in matching.
* `free.jsonl` stores independent greedy token sequences. The first 5,328
  are the 32 factorial cells and five extra variants on 144 questions;
  the remaining 2,112 ask for explicit handling of absence and conflict.
  Stop token 7 is excluded when decoding. Missing the end token within
  24 steps fails. A stopped, trimmed answer must equal the reference.
* `audit.jsonl` holds independent log scores and serial uncached replies
  for the first four blocks. For each replay, the model recomputes every
  token decision from the recorded prefix and continues afresh from the
  first disagreement. `evaluate_access.audit` checks the replays without
  replacing any original answer.
* `summarize` counts changed pairs, unchanged supported pairs, time
  answers, conflicts and absent requests separately. Unanswered cases
  stay in strict denominators. For intervals, each paired draw resamples
  whole blocks within the four strata. Code in `draws` and `estimate`
  implements the [frozen analysis](PROTOCOL.md). Intervals describe this
  particular synthetic panel. When all blocks give the same outcome,
  resampling cannot display uncertainty beyond those observations.
* `replication.panels()` builds a separate set of 48 blocks. The score
  panel has the same sizes and the generation panel has 8,496 rows.
  Rows 7,440–8,495 (zero-based) cover the extra bus-first requests with
  fallback instructions. Each maps by display index and query to a
  prose request with the same rules. The numerical replay covers 1,152
  free replies and 1,824 scored continuations. `access_tables.overlap`
  joins only the 144 unique-time questions common to the short prose
  request and the corresponding bus-first table. This descriptive
  comparison does not affect either decision rule.

## Live replication

Use an M4 with the original runtime (Python 3.12.15, MPS, BF16). See
the [pinned license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE).
Create a fresh lab outside the checkout. Each job verifies the pinned
files, versions and base parameter hashes before recording results.
Run the two main jobs concurrently or serially, then the audit.

```sh
set -eu
S="$PWD/research/cog-to-cogs/adaptation/access"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-access.XXXXXXXX")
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
"$P" -IB "$S/collect.py" "$D" score &
scorer=$!
"$P" -IB "$S/collect.py" "$D" free
wait "$scorer"
"$P" -IB "$S/collect.py" "$D" audit
python3 -IBS "$S/evaluate_access.py" "$D/records" --seal
python3 -IBS "$S/access_tables.py" "$D/records" | diff - "$S/RESULTS.md"
```

To repeat the second panel, use the same pinned lab and a separate
output directory. The jobs read no observations from the first panel.

```sh
mkdir "$D/replication"
"$P" -IB "$S/replication.py" "$D" score &
scorer=$!
"$P" -IB "$S/replication.py" "$D" free
wait "$scorer"
"$P" -IB "$S/replication.py" "$D" audit
python3 -IBS "$S/replication.py" --seal "$D/replication"
python3 -IBS "$S/access_tables.py" --replication "$D/replication" | diff - "$S/REPLICA_RESULTS.md"
```

The elapsed times and digests that include them can vary. Use `--seal`
only once per fresh directory. Keep it separate from the checked
archive. After verifying the new observations, discard the temporary
checkpoint and Python environment.
