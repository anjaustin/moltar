# Run the conclusion review experiment

Use the repository root, `make`, a C compiler, zlib and Python 3.9+
with assertions enabled. Use a new private directory. The standalone
binary has no dependency on the model or a running server.

## Try a saved conclusion

```sh
C=research/cog-to-cogs/semantic/context
B=$(mktemp -d)
make -C "$C" OUT="$B"
python3 -IB -m unittest discover -s "$C"
"$B/context" "$B/demo.db" <<'EOF'
{"op":"record","id":"log","base":"0","text":"Bridge Oak. The inspection passed."}
{"op":"remember","id":"log","base":"1","key":"result","text":"Bridge Oak: Did the last inspection pass?"}
{"op":"remember","id":"log","base":"1","key":"current","text":"Bridge Oak: Is there current clearance?"}
EOF
"$B/context" "$B/demo.db" <<'EOF'
{"op":"record","id":"log","base":"1","text":"Bridge Oak. An earthquake occurred."}
EOF
"$B/context" "$B/demo.db" <<'EOF'
{"op":"review","id":"result"}
{"op":"review","id":"current"}
{"op":"inspect","id":"current"}
{"op":"inspect","id":"log","base":"1"}
{"op":"record","id":"log","base":"2","text":"Bridge Oak. The inspection failed."}
{"op":"review","id":"current"}
EOF
```

The answers after restart are “The last inspection passed.” (`retained`)
and “Clearance needs a new inspection after the earthquake.” (`suspended`).
The last review says “The register denies clearance.” (`changed`).
These statements apply to the fictional register's policy.

Try the game example with the same executable:

```sh
"$B/context" "$B/games.db" <<'EOF'
{"op":"record","id":"games","base":"0","text":"Game East. Halftime. Sam Bell made a 20-yard field goal. Jo Park made a 40-yard field goal. Same play: Jo Park made a 40-yard field goal."}
{"op":"explain","id":"games","text":"Were at least 2 field goals made?"}
{"op":"explain","id":"games","text":"How many field goals were made?"}
{"op":"record","id":"games","base":"1","text":"Game East. Final. All attempts are listed. Sam Bell made a 20-yard field goal. Jo Park made a 40-yard field goal. Next play: Jo Park made a 40-yard field goal. The kick is void.\nGame West. Final. All attempts are listed. No field goals were attempted."}
{"op":"explain","id":"games","text":"How many field goals were made?"}
{"op":"explain","id":"games","text":"Game East: How many field goals were made?"}
{"op":"explain","id":"games","text":"Game West: How many field goals were made?"}
{"op":"inspect","id":"games"}
EOF
```

The first two replies confirm the lower bound and withhold the total.
On revision 2 the reader requests a game name; the named counts are 2
and 0. The [example ledger](examples.jsonl) also includes typed records,
questions, earlier conclusions and reviewed answers from the experiment.

## What the interface assumes

An opening frame reports entry count, native load time and peak process
bytes. Each input is one JSON object on its own line. Use string fields.
An invalid request returns one error frame and publishes nothing.

* `record`: `id` is the notebook; `base` is its current revision,
  starting at `"0"`. `text` holds one or more named sections separated
  by a newline, one per subject. Use `Game ID. ` or `Bridge ID. `.
  Identifiers use ASCII letters, digits, `_` and `-` and fit in 47
  bytes. Updates arrive in order. Trust in that order and in explicit
  coverage declarations is an external assumption.
* A game section replaces the previous report for that named game.
  A complete section starts with `Final. All attempts are listed. `.
  `Halftime. `, `Final. ` or no stage leaves the inventory open.
  Use `First Last made a 36-yard field goal.` or `missed` with a
  positive one- or two-digit distance. A section can instead state
  `No field goals were attempted.` Use either two-digit `Play 01: `
  labels throughout, or plain statements with `Same play: ` / `Next play: `
  where needed. Repeats must agree. Rulings `The kick counted.`,
  `The kick is void.` and `The kick is under review.` apply to the
  last mentioned made play. One ruling per play. First/last follow the
  first mention of each distinct event. A tie requires every winning
  row. Totals, counts and ranges cite all scores. As in the earlier
  reader, count can be zero; the other six numeric queries require a
  made kick. Thresholds are positive integers through 999.
* Bridge sections append one observation: `The inspection passed.`,
  `The inspection failed.`, `An earthquake occurred.` or
  `The bridge was repainted.` Historical inspection and current clearance
  have separate dependencies. There is no wall-clock expiry, verification
  of the source's authority or automatic discovery of unreported events.
* `game`: opt-in import of a single, exhaustive game using the [earlier
  reader](../identity/README.md). This is an explicit assertion by the
  caller. A notebook cannot switch between `game` and `record`.
  Unknown sections or unreadable replacements are stored as blockers.
  An unrecognized scope can make an implicit game reference unusable;
  supply a fresh named report and ask explicitly.
* `ask` and `explain`: `id` plus a question in `text`. Use the
  [measured wordings](oracle.py) and optionally prefix a game question
  with `Game ID: `. Bridge questions require `Bridge ID: `. The first
  frame holds the answer (`ask` uses digits for numeric results); a
  second gives the decision, reason, evidence and timing. No partial
  answer is sent while verification runs.
* `remember`: `id`, `base`, `text` as above and an unused `key`. Save
  only a supported conclusion. Keys share the notebook namespace.
  `review` takes the saved key as `id`. The prior proof is immutable.
  `through` is the last notebook revision considered. `basis` is
  `[notebook, revision, firstRow, endRow, selectedRows]`. Rows are
  zero-based, with the end excluded. The full section supplies context,
  exclusions and coverage; selected rows point to the numeric witnesses.
  A deferral may identify the blocking section. `prior` describes the
  saved claim even if the current decision defers.
* `inspect` takes `id` and optionally `base` for an earlier revision.
  It returns source text plus the saved claim or evidence rows. Each
  row is `[kind, begin, end, at, length, reference, value]`. Half-open
  UTF-8 byte ranges locate the clause and its scope name or digits.
  Echoes and rulings reference the primary row. In imported reports a
  repeat can have just a corroborating numeric span.

Limits: 512 entries including saved conclusions, 64 rows including
headers per report, eight pending kicks per game and 16,383 source
bytes. The private `MCT1` little-endian journal retains old revisions.
Opening it validates the stored fields and checks saved proofs against
the history available at save time. No sentence extraction runs on
reload or query. A cooperating process holds an exclusive lock. The
writer syncs a new file and renames it in place. Directory durability
under sudden power loss was not tested. CRC detects accidental damage.
The file assumes a trusted private directory and has no migration path
to or from any other format.

## Rebuild and replay the measurements

`DROP` is the absolute path to the untouched
[DROP ZIP](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip)
outside the repository. Expected SHA-256:
`39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6`.

```sh
C=research/cog-to-cogs/semantic/context
python3 -IB "$C/replay_context.py" "$DROP"
python3 -IB "$C/replay_context.py" "$DROP" --san
```

Each command rebuilds the binary, reconstructs all 36 phases, writes
to new databases, exits between publication and queries, and compares
every observation except timing, memory and device state. The
[frozen grader](evaluate.py) reconstructs complete snapshots from the
original texts and inspected fields, checks the CRC and digest, and
repeats the original scoring including failures. The Python reference
uses explicit event annotations and enumerates pending outcomes.
Historical grades use the prior DROP transcriptions. `examples.jsonl`
contains controlled examples only. The `--san` run uses ASan/UBSan.

## Check the actual device evidence

The local archive is `build/cog-to-cogs/semantic-context-evidence.zip`.
Check its neighboring `.sha256` before extraction to a new directory.
From the extracted `moltar-semantic-context/` directory:

```sh
C=research/cog-to-cogs/semantic/context
python3 -IB "$C/package_context.py" check
python3 -IB "$C/summary.py" check "$DROP"
python3 -IB "$C/replay_context.py" "$DROP"
```

The first check covers all file hashes and the exact inventory. The
second compares the input, source and build manifest, raw observations,
cross-build agreement, visit and cleanup receipts, timing summaries,
examples and grades. `package_context.py pack "$NEW_ZIP"` writes a
deterministic archive at a new path outside the extraction. It excludes
the corpus, binaries, private marker, databases and toolchain.

| Item | SHA-256 |
|---|---|
| Inputs, implementation, builds, grader | `0d40832b84d17a848b94d8a1b4215a4128cf7611fdc78e61919d2baca6d7a522` |
| Sealed observations | `2551c3ff93955943cc6112db93a0781ea1bb6151f004cc249df32287e7440645` |
| Optimized M4 binary | `5c04ef7a06302d0118c70f05f606562db03534875499f1f98b741060d5d9e265` |
| Motorola binary | `d3bcf9b9db72f891f4b1a5914af23bc7402f73f5842c043242d1f7a2af301d1b` |

M4: Apple clang 21.0.0. Android arm64: NDK r27c, clang 18.0.3, API
33 target on a Moto G Power 5G (`devonn`, Android 14/API 34). For the
cross-build set `TARGET=android ANDROID_NDK="$N"` with another `OUT`
directory. Both optimized binaries rebuilt byte-identically. Sanitizer
builds include local debug paths. The [collector](measure.py) records
one closed visit under ADB shell UID 2000 with `taskset c0` (CPUs
6–7), verified staging, no forwards and private cleanup. Replays run
offline and leave that collection untouched. Any future handset study
needs separate output roots, ownership and preflight checks.
