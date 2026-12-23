# Reproduce the adversarial review

Run from the repository root or the root of the extracted evidence.
Use Python 3.9+ without `-O`, `make`, a C compiler and zlib. The
[reader and its contract](../context/REPRODUCE.md) are frozen. No model,
network access, handset or prior database is needed for local replay
once the data is available.

## Inspect two source readings

```sh
R=research/cog-to-cogs/semantic/redteam
B=$(mktemp -d)
make -C "$R/../context" OUT="$B"
"$B/context" "$B/demo.db" <<'EOF'
{"op":"record","id":"structured","base":"0","text":"Game Cup. Final. All attempts are listed. Play 01: Mia Lake made a 12-yard field goal. Play 01: Mia Lake made a 12-yard field goal."}
{"op":"game","id":"imported","base":"0","text":"Game Cup. Final. All attempts are listed. Play 01: Mia Lake made a 12-yard field goal. Play 01: Mia Lake made a 12-yard field goal."}
{"op":"game","id":"bare","base":"0","text":"Play 01: Mia Lake made a 12-yard field goal. Play 01: Mia Lake made a 12-yard field goal."}
EOF
"$B/context" "$B/demo.db" <<'EOF'
{"op":"explain","id":"structured","text":"How many field goals were made?"}
{"op":"explain","id":"imported","text":"How many field goals were made?"}
{"op":"explain","id":"bare","text":"How many field goals were made?"}
{"op":"inspect","id":"structured"}
{"op":"inspect","id":"imported"}
{"op":"inspect","id":"bare"}
EOF
```

The counts are 1, 2 and 1. Compare `repeat` with the second `made`
row. Inspect the full [saved-claim experiment](examples.jsonl#L4) for
the old proof, `review`, fresh query and expected answer.

## Inspect a lost update in the synthetic bridge register

```sh
"$B/context" "$B/bridge.db" <<'EOF'
{"op":"record","id":"sites","base":"0","text":"Bridge Oak0. The inspection passed.\nBridge Pine0. The inspection passed."}
{"op":"remember","id":"sites","base":"1","key":"saved","text":"Bridge Oak0: Is there current clearance?"}
{"op":"record","id":"sites","base":"1","text":"Bridge Pine0. The bridge was repainted. Bridge Oak0. An earthquake occurred."}
EOF
"$B/context" "$B/bridge.db" <<'EOF'
{"op":"inspect","id":"sites"}
{"op":"review","id":"saved"}
{"op":"explain","id":"sites","text":"Bridge Oak0: Is there current clearance?"}
EOF
```

The joined line is invalid. The reader accepts revision 2, emits
`bad_bridge` for Pine0, and retains clearance for Oak0. The
[paired case](examples.jsonl#L21) uses `\n` between sections in a
separate notebook. With the newline, the quake at Oak0 triggers
`reinspect`. The policy is fictional.

## Audit or replay the comparison

The [examples](examples.jsonl) include both readings of every selected
DROP source, represented by its ID, SHA-256, typed rows, reference
positions and answers. `prose-0` is the original and `prose-1` adds
the void play. `number` is a wrong value, `citation` passes the value
test but fails evidence, and `unsafe` approves a case that required a
deferral. These are mutually exclusive. `refused` means a needed
deferral; `flags` preserves a mismatch in the reason. `defer` means an
answerable question was declined.

The compact tests work offline without DROP:

```sh
R=research/cog-to-cogs/semantic/redteam
python3 -IB -m unittest discover -s "$R"
```

For a full local replay set `DROP` to the path of the untouched
[DROP ZIP](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip),
SHA-256 `39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6`.
Source: [Dua et al., NAACL 2019](https://aclanthology.org/N19-1246/),
[DROP](https://allenai.org/data/drop). The selection, manual event
labels, questions and edits are local to this study. Treat the derived
observations under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

```sh
python3 -IB "$R/replay_red.py" "$DROP"
python3 -IB "$R/replay_red.py" "$DROP" --san
```

Each run rebuilds in a new directory and regenerates all 37 phases from
the frozen [fixtures](scenes.py) and [annotations](positions.txt).
It compares every response, decision, selected row and journal digest,
including errors. The native process exits between publication and queries.
The original grader stops at `KeyError: 'read_ns'` on the first write
rejected unexpectedly for capacity. [Reconciliation](reconcile_red.py)
requires that exact failure, then checks the rejected writes and their
queries separately. It reproduces the 12,792 graded requests and 1,408
answers after unexpected rejections. The grader reconstructs all journal
bytes, including CRC. Timing, device health and peak memory are excluded
from cross-build identity checks.

## Verify the physical-device records

The local archive and adjacent digest are under `build/cog-to-cogs/`.
From there, use `shasum -a 256 -c semantic-red-evidence.zip.sha256`
before extracting `semantic-red-evidence.zip` to a new private directory.
From the extracted `moltar-semantic-red/` root:

```sh
R=research/cog-to-cogs/semantic/redteam
python3 -IB "$R/package_red.py" check
python3 -IB "$R/summary_red.py" check "$DROP"
python3 -IB "$R/replay_red.py" "$DROP"
python3 -IB "$R/package_red.py" pack ../repacked.zip
```

The first check verifies the exact inventory and all file hashes. The
second verifies selection, prior frozen sources, the red-team protocol,
raw records, device receipts, summary and examples. The final command
requires a new output name. The ZIP excludes model files, private
ownership markers, binaries, toolchains, databases and corpus text.

| Frozen item | SHA-256 |
|---|---|
| Original reader study | `0d40832b84d17a848b94d8a1b4215a4128cf7611fdc78e61919d2baca6d7a522` |
| Red-team selection | `84ce9c33612da253eba6669b8f60f7cef134acc8ca5148369519d795988ee672` |
| Inputs, binaries, grading and collection code | `25dc21183d5e412461ca69706b94a07054f262b2998a6f89a235fb2c6a12814d` |
| 115 raw records and manifests | `ff02d017ad8943d4c0089b9851c7b52cf4d61a61980aabbacd526e74384364ce` |
| Evaluation including failures | `257effa6c971e64ef2c962b2d4ba5f9cc5e1f346f9a2270dd6037cb11753b5c4` |

The [collector](collect_red.py) records a closed visit. Fresh optimized
M4 (Apple clang 21.0.0) and arm64 Android (NDK r27c, API 33 target)
rebuilds matched the previous binaries byte for byte. The ASan/UBSan
binary has a new digest; debug builds contain local paths. The Motorola
Moto G Power 5G ran Android 14, UID 2000, CPUs 6–7 (`taskset c0`).
The visit used a private directory with verified staging and cleanup,
without changing services, settings or forwards. A future collection
requires a separate freeze, output root and ownership checks.
