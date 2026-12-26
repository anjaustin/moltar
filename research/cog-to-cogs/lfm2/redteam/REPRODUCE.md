# Recount the red team

## Offline, from a clean checkout

Use Python 3.10+ with assertions enabled. The check uses only the
standard library and makes no model, device or network calls. Keep the
repository's `archive/research/ca_routing/{learn,fabric}.py` files in
the checkout: the original switch simulator imports them.

```sh
python3 -IBS research/cog-to-cogs/lfm2/redteam/verify.py
```

The development host's default `python3` is 3.9.6, which lacks
`zip(strict=True)`. We used the pinned Python 3.12.15 interpreter for
this check and the [previous interval checks](../interval/README.md#reproduce).

The entry point verifies the record and source hashes, compares 3,712
complete sets of feature addresses on small inputs, exercises the
paired reporting code on all 256 possible eight-way correctness
patterns, and runs three reporting steps. For their full
output invoke `recount_red.py`, `compare.py` and `forensics.py` with
`-IBS` and no arguments. They recompute the numerical comparisons from
the released grades. Full verification of the text, input tapes,
votes and actual predictions requires the private recordings below.

### Reading the records

* `coqa/` and `external/` contain the main records in original dataset
  order. Row indices start at zero. `frozen.json` identifies the two
  restricted banks; its parent identifies the unchanged original bank.
  `committed.json` covers decisions, crossed actions and design before
  grading. `report.json` covers grades and totals.
* `decisions.jsonl`: index, `[left_match, right_match, left_length,
  right_length, joint_side]`, then `[route, pointer]` per control in
  `design.json` order. Readers 0 and 1 are span and answer-only.
  Route 2 uses the selected phrase. A pointer is `[start, end)` in
  the lowercased draft's words and punctuation, or null. Route −1
  denotes a missing input.
* `grades.jsonl`: index, reference count, any exact shared interval,
  then marks for both readers, the full native draft, and each phrase
  proposal. A mark is `[normalized_id, exact, first_exact, literal,
  word_f1, exclusive_to_addition]`. IDs compare normalized texts
  **within one question**, including both sides and crossed replies.
  ID 0 is a normalized empty string; −1 is an unavailable proposal.
  `literal` compares lowercased token lists before score normalization.
  The final flag checks the complete token list against the added
  portion and original passage separately.
* `cross.jsonl` and `mixed.jsonl`: original and extended indices followed
  by eight actions or eight marks. Bits 2, 1 and 0 select the extended
  draft, phrase bank's passage and reader pair respectively. The grades
  also record whether the native draft token IDs changed. The files are
  empty for CoQA. `factorial.single_changes_among_losses` uses the
  same bit order, with 1 indicating that changing just that component
  broke a correct answer.
* `overlaps.jsonl`: raw passage, tokenized passage, tokenized question
  and tokenized passage/question pair repeats anywhere in CoQA training;
  maximum count of distinct shared five-token sequences with any one
  training passage; total distinct five-token sequences in this passage.
* `supplement/` holds the [additional control](ADDITIONAL.md).
  Decisions are `[index, route, pointer]`, grades `[index, mark]`.
  The two readers come from the corresponding main panel.
* `replay.json` contains the independent CoQA training recount, selected
  branches and scores. `audit/` holds the native receipts, topic indices,
  indicators of whether the cyclic question really changed (1 in the
  file means **same**), and the independent checks. In `checks.json`,
  `offer` allows the joint winner or formed phrase, `proposals` allows
  either reader or formed phrase, `any` allows either reader or any
  shared phrase. Losses are counted at the first possible recovery.

## Local reconstruction

The pinned environment needs PyArrow and the [original recordings](../choice/REPRODUCE.md#original-local-recordings),
including `direct-02`, `lfm2-reader-01`, the two training captures and
`lfm2-interval-01`. The CPU executables and their binary and library
hashes are machine-specific. `LAB` refers to that original model
directory. Keep all source recordings read-only and choose fresh
destinations for every run. No text, weights or native executables
are distributed with these records. Raw CoQA questions, passages and
drafts, and external prompts and drafts, remain in the private local
recordings under `build/cog-to-cogs/` and are intentionally not tracked.

The input file is [AddOneSent validation](https://huggingface.co/datasets/stanfordnlp/squad_adversarial/resolve/0eb158aad5fd6cf738033016948d2fd7d30bed8a/AddOneSent/squad_adversarial-validation.parquet),
SHA-256 `017fd323d1fa0ceaf17899fcc019b14bd6cca88e28a7285cc664a2b21c3a9072`.
`challenge.py` fetches it only when missing, checks its hash and reads
only the four input columns. The two acquisition commands below are
needed only for **new** generation. `setup` packs the unchanged prompt,
records the two frozen readers and compiles the native recovery helper.
`drafts` uses three two-thread CPU workers. A diagnostic context
overflow triggers a replay at the model's own capacity with checks on
the common prefix. Only a model end signal counts as natural completion.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/lfm2/redteam
NEW="$B/lfm2-red-acquire-repeat"
"$P" -IB "$D/challenge.py" setup "$NEW" "$LAB"
"$P" -IB "$D/challenge.py" drafts "$NEW" "$LAB"
```

For the following replay use the sealed observations from
`lfm2-red-01`. With a fresh capture, log or binary hashes can differ.
Compare `input`, `drafts.jsonl`, `full.bin`, `answer.bin`, and
`pairs.jsonl` against the hashes in [sealed.json](audit/sealed.json).
The forensic capture deliberately requires the original seal.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/lfm2/redteam
S="$B/lfm2-red-01"
O="$B/lfm2-red-replay-new"
mkdir "$O"
"$P" -IB "$D/independent.py" "$O/replay.json"
"$P" -IB "$D/overlap.py" "$O/overlap.json"
"$P" -IB "$D/probes.py" train "$O/banks"
"$P" -IB "$D/matched.py" train "$O/matched"
"$P" -IB "$D/probes.py" predict "$O/banks" "$O/c"
"$P" -IB "$D/probes.py" predict "$O/banks" "$O/e" "$S"
"$P" -IB "$D/matched.py" predict "$O/matched" "$O/c" "$O/cm"
"$P" -IB "$D/matched.py" predict "$O/matched" "$O/e" "$O/em" "$S"
"$P" -IB "$D/grade_red.py" "$O/banks" "$O/c" "$O/overlap.json" "$O/coqa"
"$P" -IB "$D/grade_red.py" "$O/banks" "$O/e" "$O/overlap.json" "$O/external" "$S"
"$P" -IB "$D/compare.py" "$O/coqa" "$O/matched" "$O/cm" "$O/supplement/coqa"
"$P" -IB "$D/compare.py" "$O/external" "$O/matched" "$O/em" "$O/supplement/external" "$S"
"$P" -IB "$D/forensics.py" "$S" "$O/audit"
cmp "$D/replay.json" "$O/replay.json"
diff -r "$D/coqa" "$O/coqa"
diff -r "$D/external" "$O/external"
diff -r "$D/supplement" "$O/supplement"
diff -r "$D/audit" "$O/audit"
```

The two local runs from the same recording reproduced the restricted
and additional banks, decisions, grades and exported checks byte for
byte. We generated the external drafts once. The independent Python
path uses the recorded native IDs and reader replies, a separate
substring search and feature implementation, integer snapshot sums
and an independent whole-reply scorer. It does not rerun LFM2.
