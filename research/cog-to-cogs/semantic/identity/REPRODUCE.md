# Reproduce the event identity study

Run from the repository root with Python 3.9 or newer, assertions on,
`make`, a C compiler and zlib. No checkpoint or device is needed for
the native replay. The frozen model replies in the historical comparison
come from the [earlier ledger](../ledger.jsonl). The new binaries do
no generation.

## Try two descriptions of one play

Use a new empty directory. Keep the same database for the two commands.

```sh
S=research/cog-to-cogs/semantic
I="$S/identity"
B=$(mktemp -d)
make -C "$S" -f Makefile -f checked.mk -f identity/identity.mk OUT="$B" identity
python3 -IB -m unittest discover -s "$I"
python3 -IB "$S/test_semantic.py" "$B/linked"
python3 -IB "$S/test_checked.py" "$B/linked"
"$B/linked" "$B/demo.db" <<'EOF'
{"op":"game","id":"match","base":"0","text":"Play 01: Sam Bell made a 20-yard field goal. Play 02: Jo Park made a 40-yard field goal. Play 02: Jo Park made a 40-yard field goal."}
EOF
"$B/linked" "$B/demo.db" <<'EOF'
{"op":"explain","id":"match","text":"How many field goals were made?"}
{"op":"explain","id":"match","text":"How many total yards of field goals were made in the game?"}
{"op":"inspect","id":"match"}
EOF
```

The answers after restart are “2 field goals were made.” and “The
made field goals totaled 60 yards.” The 40-yard fact is
`["made",40,45,87,69,113,2]`: sentence `[45,87)`, primary number
at 69 and corroborating digits `[113,115)`. Its source stays intact.
The last two positions are zero when no second mention exists. Fees
retain their original subject fields. This private version 4 snapshot
rejects a version 3 database and vice versa. All [earlier limitations](../USAGE.md)
on source size, single writer, durability and use of private paths
still apply. These are research binaries without a migration path.

## Rebuild and repeat from source

Set `DROP` to the absolute path of the untouched [DROP ZIP](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip)
outside the repository. The expected SHA-256 is
`39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6`.

```sh
I=research/cog-to-cogs/semantic/identity
python3 -IB "$I/replay_identity.py" "$DROP"
python3 -IB "$I/replay_identity.py" "$DROP" --san
```

Each run rebuilds both readers and `structured` in a new directory,
reselects the additional passages, recreates all variants, and checks
the full case digest. The writer exits between indexing and reading.
Every phase must reproduce its observation hash from [results.json](results.json):
revisions, saved and inspected facts, source digests, snapshot bytes,
replies, citations and decisions. The seven operation columns are
minimum, maximum, first, last, count, total, range. `primary` is also
asked as `explain`. The `--san` build enables ASan and UBSan. Timing
and process memory vary between runs. The replay checks the prior
failures just as strictly as the successes.

`examples.jsonl` contains the historical primary failures of reader 3,
the 24 diagnostic rewrites, all 28 new passages by reference, and the
first example from each other controlled phase. `events` and
`witnesses` are the reviewed quantities and links. `original` and
`linked` are measurements. A grade of `citation` means the number
matched but the selected spans failed. `unsafe` and `refused` apply
to cases requiring deferral. `inventory` requires the exact signed
positions, and `linked` inside a grade also requires the corroborating
positions. `all_pass` in the results requires seven supported answers;
correct refusals count separately.

## Recheck the actual handset and host observations

The local evidence package is `build/cog-to-cogs/semantic-identity-evidence.zip`.
Check it against the sibling `.sha256` before extraction into an empty
directory. From the extracted `moltar-semantic-identity/` directory:

```sh
I=research/cog-to-cogs/semantic/identity
python3 -IB "$I/archive_identity.py" check
python3 -IB "$I/analyze.py" check "$DROP"
python3 -IB "$I/trace.py" "$DROP"
python3 -IB "$I/sensitivity.py" "$DROP"
```

The verifier rechecks each stored digest, reconstructs every CRC and
snapshot from inspected positions and the external source text, tests
the collision bounds, compares both device runs to the sanitizer run,
and checks the visit receipts and compact exports. `trace.py` instruments
temporary copies of both readers and compares every inspected fact
and database hash on the historical third panels, diagnostic edits and
transfer set. `sensitivity.py` checks the alternate disputed-event and
table-order readings without changing the original judgments. Use
`archive_identity.py pack "$NEW_ZIP"` to create a deterministic copy
in a separate empty location. The archive excludes the checkpoint,
external corpus, binaries, toolchain, databases and private owner marker.

| Locked item | SHA-256 |
|---|---|
| Reservation | `e75ea3aed5fcc35344cae32da611713f0fd0d947bf0918668267600bc690caaa` |
| Implementation and builds | `f7b720069c95c91e48813b416a134a2f2d4868412326db3efcfbda8c68775d54` |
| Cases, requests and grading | `44be72a30b0376a3fd2f53f6397da75384a727449b582bac9cbc42b935aeff83` |
| Sealed records | `f50173f0e8190ca7519ff18a424b9af724976fbe41a268c9573ebe478672ceac` |

## Collection environment

The M4 used Apple clang 21.0.0. The Motorola used Android 14, `devonn`,
UID 2000, `taskset c0`, CPUs 6–7. Android builds used NDK r27c,
clang 18.0.3, arm64 API 33. The release build above with
`TARGET=android ANDROID_NDK="$N" OUT="$B_ANDROID"` targets the handset.
Both readers and the arithmetic control rebuilt byte-identically on
each release target. Debug paths can change sanitizer binaries.

This was a single locked visit. `reservation.py`, `lock_build.py` and
`collect.py` preserve the collection sequence. The collector uses
the earlier study's private-directory checks and two-frame transport.
It requires the matching historical source tree, phone preflight,
helper, hashes and separate unused output locations. It is **not** a
command to run against existing evidence. For a new experiment reserve
new data and output roots and create separate locks. The archive is
intended for offline verification.
