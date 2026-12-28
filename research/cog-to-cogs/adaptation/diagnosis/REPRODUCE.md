# Recount the transit diagnosis

Run from the project root with Python 3.9 or newer, assertions enabled.
The offline checks need no checkpoint, phone, network or packages.

```sh
S=research/cog-to-cogs/adaptation/diagnosis
python3 -IBS "$S/cases_transit.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/recount.py" | diff - "$S/RESULTS.md"
python3 -IBS -m unittest discover -s "$S"
```

The [manifest](freeze.jsonl) binds the generator, protocol, input panels
and inherited training records. The [ledger](records/records.sha256)
hashes the observations. Each `.jsonl` contains a single object:

* `frozen`: `ids[condition][row]` holds every token of the reply,
  including any prefix supplied to the assistant. `pieces` decodes the
  tokens. Only a final token 7 counts as a stop. The preceding study's
  [grader](../fields/panel.py) scores the whole text, including unfinished
  outputs as failures.
* `restricted`: `scored[condition].ids[row][option]` and `logp` hold each
  candidate and its token log probabilities through EOS. Sum the latter.
  For departures the options are the three listed times, UNKNOWN and
  CONFLICT. For gates the two numbers and null are each inserted into a
  compact object containing the queried route. Intent uses TIME, FARE,
  STOP, OTHER. These options never enter the greedy prompt.
* `dose-SEED`: `ids[condition][arm][row]` uses the fixed arm order
  zero, quarter direct, direct and protected. `steps` and `vectors` are
  hashes of the entire four-way training log and coefficient tensor from
  the [earlier transit fits](../fields/records/records.sha256).
  The four `norms` refer to the **evaluation** arms. Every change is
  measured against the simultaneous zero arm.
* `starts`: a separate [post hoc check](FIRST_TOKEN.md). For each seed,
  condition and arm, `winner` is the greedy first token over the full
  vocabulary. `options` stores the IDs of the five candidate starts and
  `logp` their log probabilities under the full vocabulary. The
  verifier matches every winner to the corresponding recorded reply.
* `validation`: an uncached, unpadded BF16 check with no edit hooks. The
  checker independently builds the chat text and validates its tokens,
  compares every predicted token at the saved greedy prefixes and decodes
  from the first disagreement. `differences[condition][row]` stores the
  entire alternate reply for each disagreement. `errors` compares the
  candidate log probabilities to cross entropy computed from hidden states
  and the output head. These checks do not change the main grades.

`cases_transit.design()` rebuilds prompts and expected answers in order.
Supported panels have four successive rows per numerical block: two
members in wording A, then the same members in wording B. Row `i ^ 1`
is the other member and `i ^ 2` the other wording. The comparison control
has two rows per block. For unsupported cases inspect `state`; these
rows have no partner. The primary interval resamples whole four-row
blocks separately within the two types of change. `estimate` takes the
250th and 9,750th ordered draws out of 10,000.

To inspect the exact prompts and replies in the [worked examples](README.md),
run this after setting `S` as above. `verify()` regrades all observations
before returning the rows.

```sh
python3 -IBS - "$S" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import recount
rows, responses, scores, edits = recount.verify()
for task, variants, indices in [
    ("extract", ["full", "plain", "one-full", "one-plain"], [0]),
    ("json", ["gate", "full", "example"], [48, 49]),
]:
    for variant in variants:
        key = task + "/" + variant
        for i in indices:
            r = rows[key][i]
            print(key, i, r["prompt"])
            print("Expected:", r["gold"], "Received:", repr(responses[key][i]["text"]))
PY
```

## Live reproduction

Use the same M4, MPS, Python 3.12.15 and pinned environment as the
[earlier run](../fields/REPRODUCE.md#repeat-on-the-m4). Review the
[model license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE).
Run in a fresh directory outside the checkout. Every process checks
checkpoint files, pinned package versions and frozen parameter hashes.
The collectors also check runtime metadata and structural frames.
They reconstruct the projections from saved gradients and replay the
extraction fits from zero in memory. No need to redo the prior experiment.

```sh
set -eu
S="$PWD/research/cog-to-cogs/adaptation/diagnosis"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-cause.XXXXXXXX")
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
"$P" -IB "$S/live.py" "$D" frozen &
baseline=$!
"$P" -IB "$S/live.py" "$D" dose &
fits=$!
"$P" -IB "$S/live.py" "$D" restricted
wait "$baseline"
wait "$fits"
"$P" -IB "$S/starts.py" "$D"
"$P" -IB "$S/validate_live.py" "$D"
python3 -IBS "$S/recount.py" "$D/records" --seal > "$D/RESULTS.md"
diff "$S/RESULTS.md" "$D/RESULTS.md"
```

Run the jobs serially if necessary. Use `--seal` once on the new folder;
omit it for subsequent recounts. Timings and hashes of records containing
timings will vary. Keep new outputs separate from archived observations.
After checking the results, remove the disposable lab including checkpoint
and Python environment. No production or handset run is involved.
