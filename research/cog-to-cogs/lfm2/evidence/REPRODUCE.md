# Verify the independent passage reader

## Offline

From a clean checkout use Python 3.10+ with assertions. Keep the
original `archive/research/ca_routing` simulator in the checkout.

```sh
python3 -IBS research/cog-to-cogs/lfm2/evidence/verify.py
```

This runs the circuit checks, refits every arbitration counter, checks
the original commitments and receipts, replays the choices, recomputes
the grades' totals and enumerates the full table family. It uses the
published numerical records. Verifying text, native endings, individual
interval scores, exact ranks and training writes requires the local
recordings. A receipt alone cannot prove where a score came from.

The local default `python3` on the development host was 3.9.6. We used
Python 3.12.15, PyArrow 20.0.0 for Parquet and the original C++17 build
flags. Offline verification needs only the standard library. No command
below uses a phone or changes the production application.

## Reading the evidence

All indices are zero-based. A pointer is `[a,b)` in the same lowercased
word/punctuation sequence as the original readers. Files without a
`.json` suffix in `record/` are also JSON lines.

* `inputs.json`, `mem_training.json`, `mem.json`, `scalar_training.json`
  and `scalar.json` bind source and input hashes, training summaries,
  checkpoints, ordered choices and every score stream. Local `.field`
  files contain consecutive signed little-endian 64-bit scores, rows
  ordered first by start then length. Each `.trace` row is
  `<3IqIIq`: word count, winner start/end and score, runner start/end and
  score. During training append `3I`: target start/end or `0,0`, then
  literal correctness. A model file has an unsigned 64-bit count followed
  by `<Qq` address and signed snapshot sum. Feature addresses have an
  eight-bit field and two 28-bit values.
* `prefix.json` binds the rebuilt readers and phrase bank. `native_setup.json`
  and `native.json` bind calibration prompts, CPU setup, output streams
  and completion counts. Row 6734 remains in the calibration index space.
  Local worker positions address the ordered request list, which skips
  that row.
* `offers.jsonl`: training index, MEM pointer, incumbent action,
  observation. An action is `[route, draft_pointer]`. Routes 0 and 1
  give the evidence-trained and answer-only reader respectively;
  2 takes the indicated shared phrase. A null action means an unavailable
  comparison. `proposals.json` seals the offers.
* Observations: `[route, MEM_seen_in_draft, literal_agreement,
  lead_over_runner, lead_over_incumbent]`. The last field is null for a
  rival absent from the passage. `feedback.jsonl` contains the training
  index, observation and whole-answer rewards (incumbent, MEM). Only a
  complete comparison with unequal rewards earns a vote. `trained.json`
  lists the two upper medians, 16 counter pairs in address order and
  one global pair. Low to high address bits mean phrase route, MEM seen,
  runner gap above its threshold, incumbent gap absent or above its
  threshold. The corresponding policy bit authorizes a switch on
  disagreement.
* `coqa.jsonl` and `external.jsonl`: index, trace row, question-blind
  pointer, incumbent action, observation, decisions. `exchange.jsonl`:
  index, donor index, number of scores checked, crossed incumbent action,
  observation and decisions. Decision order is in `committed.json`;
  0 means the incumbent, 1 the MEM winner, 2 the question-blind winner.
  All three files were committed before grading. `committed.json` also
  identifies the private reordered inputs, score field and trace.
* `*.grades`: index, best exact rank (1-based, 0 if absent), three
  [marks](../redteam/REPRODUCE.md#reading-the-records) in decision-value
  order, then five flags. These indicate a literal reference in passage,
  a literal reference in draft, literal agreement among the two old
  readers and the old phrase, a normalized-exact interval in draft, and
  the presence of the prior original answer in the extended draft
  (null on originals).
  Normalized IDs are local to a question and shared by its two versions.
  Joining tokens can change punctuation spacing; literal and normalized
  exact are separate metrics. `results.json` binds grades and summaries.
* `audit.json` is a separate receipt for independent training and
  inference reconstruction, native-prefix checks and the hindsight
  calculation. Its `changes` rows are original and extended indices,
  number of original intervals whose scores changed, and the old
  winner's score in the extended passage. `capacity.py` records counts,
  never an answer key or a selected alternative table.

## Full local replay

Use the [earlier local inputs](../redteam/REPRODUCE.md#local-reconstruction),
including the sealed AddOneSent run `lfm2-red-01`, the original `direct-02`
cell reader, generated headers from `dialogue-02`, `wikitext2-sets` and
`wikitext2-probability`, and the same pinned Python environment. New
directories must not already exist. The researchers' calibration drafts
and unmodified validation generations are private.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/lfm2/evidence
O="$B/lfm2-evidence-repeat"
mkdir "$O"
S="$B/lfm2-evidence-drafts-01"
```

For *fresh* calibration generation only, set `LAB` to the same pinned
model directory and run the following in place of reusing `S`:

```sh
S="$O/drafts"
"$P" -IB "$D/acquire.py" "$S" "$LAB"
```

The collector uses three CPU workers, two threads each. An overflow
of the diagnostic context is sent to the original full-capacity helper.
The only successful termination is the model's end signal. Preserve
any failed runs. Native logs and compiler output hashes may differ
between builds. Compare `input` and `drafts.jsonl` hashes as well as
the end counts.

```sh
"$P" -IB "$D/prefix.py" "$O/prior"
"$P" -IB "$D/passage.py" prepare "$O/inputs"
"$P" -IB "$D/passage.py" switch "$O/inputs" "$O/mem"
"$P" -IB "$D/passage.py" scalar "$O/inputs" "$O/scalar"
"$P" -IB "$D/passage.py" compare "$O/mem" "$O/scalar"
"$P" -IB "$D/rail_study.py" train "$O/mem" "$O/scalar" "$O/prior" "$S" "$O/votes"
"$P" -IB "$D/rail_study.py" predict "$O/inputs" "$O/mem" "$O/votes" "$O/actions"
"$P" -IB "$D/grade_field.py" "$O/inputs" "$O/mem" "$O/scalar" "$O/prior" "$S" "$O/votes" "$O/actions" "$O/record"
"$P" -IB "$D/replay_mem.py" "$O/mem" "$O/independent.json"
"$P" -IB "$D/audit_rails.py" "$O/mem" "$O/prior" "$S" "$O/record" "$O/independent.json" "$O/audit.json"
"$P" -IBS "$D/verify.py" "$O/record" "$O/audit.json"
```

The C++ arithmetic variant shares feature construction with the switch
version. `replay_mem.py` builds its own feature tuples from the raw
examples, tracks elapsed time between writes, checks the entire sorted
checkpoint, and checks every saved score and the first two decisions.
`audit_rails.py` uses separate scalar code for the old offers, gaps,
exact ranks, marks and crossed observations. Its prefix intervention
also exercises the actual membership and routing switches. The public
checks repeat the scalar and circuit arbitration fits independently.
