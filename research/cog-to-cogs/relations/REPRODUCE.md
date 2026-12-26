# Reproduce the two-bus experiments

## Check the records without a model

Start in the Moltar checkout root. Use Python 3.9 or later, assertions enabled. The reader has no imports from the experiment. It parses the actual English schedules, reassembles sets of eight, recomputes score directions and enumerates the intervened subsets. It reuses the complete-answer judgments.

```bash
S=research/cog-to-cogs/relations
python3 -IB "$S/audit.py"
python3 -IB "$S/factors.py"
python3 -IB -m unittest discover -s "$S"
```

The [factor analysis](FACTORS.md) uses exact rational arithmetic on the stored first-position score differences before printing its numerical summary. The larger local recording is `build/cog-to-cogs/relations-evidence.zip`. Verify its neighboring SHA-256 file, extract to a new directory, enter `moltar-relations/` and run:

```bash
python3 -IB research/cog-to-cogs/relations/bundle.py check
```

The archive stands alone for offline checks. This verifies file hashes, prompt and reply bytes, observer agreement, V3 contents, score arrays and candidate products, activation records and masks, device receipts, timing arithmetic and the [information bound](COOPERATION.md#the-information-lost-at-the-interface). Re-executing model operations or rebuilding the scalar projection for all vocabulary entries requires the checkpoint. A local checkout with the original raw recordings can also use `bundle.py check build/cog-to-cogs/relations-evidence.zip`.

The original records were collected at pre-rewrite runtime `990d9723819106fffd63dc90da1aa972c6e0b17c`, whose rewritten counterpart is `58ff4ee09684cf487049abfe9b268a8e9b1f99a1` (byte-identical `research/` sources; see [HISTORY_REWRITE.md](../../../HISTORY_REWRITE.md)). The table gives SHA-256 of each original prospective lock. Fresh locks include time and executable identities, so fresh collections will have different digests.

| Study | Lock under `build/cog-to-cogs/relations/` | SHA-256 |
|---|---|---|
| 19 | `freeze.json` | `2d31f380af5638c03deded49f9ca2a7647311d2099b008c62b960e7385c5e4e3` |
| 19 and 20, supplement | `factor-plan.json` | `ea5529baa26e7e67fde979b8cf49d4ab6980cddda17a6c484b586e467e18cf0b` |
| 20 | `scores/freeze.json` | `5cb3318b0d4b467c550e476d7e08559627a0e40f213dede33741d8bc0f5495f0` |
| 21 | `splice/freeze.json` | `090233e2fbca42283d03753205730944b03b39b5cf5c6bd91a7e62d3cfdcec3a` |
| 22 | `device/freeze.json` | `9ea5055a1d3187babef4f213becd9369ba4392e7d3f042aca1496ac6be8556ba` |
| 23 | `transfer/freeze.json` | `4272d30eaed09b8f8c91b14a70efca238118895fcb92b0b4079735db0d338722` |

The two review locks are `50800404fca99213643aec7760206ccc7411d809022eff3a4fbe7cc2ed1bf018` and `fa7cb157882706bfe9016b0fe9fe514a0e9c0437974d88bd5a274ec90cd3d898`. Each binds its original exact response records and review sheet. The [rounding analysis](rounding.py), five-token window and label comparisons, grouping by departure clause and information bound were computed after collection. None selected a new generation.

To recheck the exact three-candidate arithmetic against the checkpoint, use `python3 -IB "$S/rounding.py" build/cog-to-cogs/relations --gguf "$MODEL"` with `MODEL` pointing to the verified generation GGUF. This regenerates the integer products in memory. The scalar reader during collection checks all 65,536 scores per position. Offline replay without weights checks saved score bytes, the winning ID, the stored scalar results and the arithmetic for the selected candidates.

The evidence bundle includes the compact ledgers and eight documentation snapshots. With the original recording tree and matching snapshots in place, `python3 -IB "$S/bundle.py" pack "$NEW_ZIP"` writes a new ZIP and companion checksum at unused paths. The archive uses fixed entry metadata and a sorted inventory. Its verification uses the archived documents, so later documentation edits in the working tree need not match the original snapshots.

## Fresh host collection

Use a clean checkout of the tracked Moltar runtime and unmodified `research/llama.cpp` at `2cce9fddb7064da34bf69a8539cebd8032713011`. Put the [generation checkpoint](../../../README.md#checkpoints) in `data/`. This protocol supplies the two source passages directly. It never invokes the encoder. The measurement host used Apple M4, CMake 4.5.1, Ninja 1.13.0, Apple clang 21, and Python 3.12. The scalar audit is intentionally tied to this CPU arithmetic. Keep any failed collection intact and investigate before attempting another.

```bash
set -eu
S="$PWD/research/cog-to-cogs/relations"
LAB=$(mktemp -d "${TMPDIR:-/tmp}/moltar-relations.XXXXXXXX")
R="$LAB/run"
B="$LAB/bin"
L="$LAB/host/bin"
ln -s "$PWD/data/LFM2-350M-Q4_0.gguf" "$LAB/LFM2-350M-Q4_0.gguf"
cmake -S research/llama.cpp -B "$LAB/host" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$LAB/host" --parallel 4 --target llama
make -C research/memory -f Makefile -f ../cog-to-cogs/distinction.mk \
  -f ../cog-to-cogs/relations/tools.mk -f ../cog-to-cogs/relations/join.mk \
  OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" \
  "$B/cog-distinction" "$B/splice" "$B/rel-join"
make -C research/memory -f Makefile -f ../cog-to-cogs/relations/tools.mk \
  OUT="$LAB/san" LLAMA_LIB_DIR="$L" "$LAB/san/splice" \
  CFLAGS="-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
make -C "$S/../bedrock" OUT="$B" "$B/projection"
make -C "$S/../orientation" OUT="$B" LLAMA_LIB_DIR="$L" "$B/first"
python3 -IB "$S/turns.py" freeze "$R" --lab "$LAB"
python3 -IB - "$S" "$R" <<'PY'
from pathlib import Path
import sys
src, root = map(Path, sys.argv[1:])
sys.path.insert(0, str(src))
import turns
p = turns.p
p.save(root / "factor-plan.json", dict(utc=p.now(),
       source=turns.sources([src/"FACTORS.md", src/"factors.py"]), parent=p.sha(root/"freeze.json")))
PY
python3 -IB "$S/turns.py" collect "$R" --lab "$LAB"
```

Review only `review.json` under the [whole-answer rubric](PROTOCOL.md). Leave the key order, passages, questions and answer bytes intact; fill only `mark` in each record. The collector automatically grades complete literal matches as specified in `design.literal`. A new reader may disagree with our judgments. Seal before reading summaries, scores or other tasks' records.

```bash
python3 -IB "$S/turns.py" seal "$R"
python3 -IB "$S/scores.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/splices.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/scores.py" collect "$R" --lab "$LAB"
python3 -IB "$S/splices.py" collect "$R" --lab "$LAB"
python3 -IB "$S/rounding.py" "$R" --record --gguf "$LAB/LFM2-350M-Q4_0.gguf"
mkdir "$LAB/tables"
cp "$R/turns.jsonl" "$R/scores/scores.jsonl" "$LAB/tables/"
python3 -IB "$S/factors.py" "$LAB/tables" > "$R/factors.json"
```

Study 20 uses each intact prompt as one batch. The files `scores/logits.f32` and `scores/final.f32` contain 384 little-endian rows of 65,536 and 1,024 binary32 numbers respectively in `scores.jsonl` order. Study 21 uses `splice/input.txt`: each line has length, zero-based edited position, low IDs, high IDs. The corresponding 38 records in `splice/replies.jsonl` are two unmodified runs, masks 0 through 31 on low, then masks 0, 1, 30 and 31 on high. Each record contains token IDs including EOG and hex text excluding it. `splice/spans.f32` holds two adjacent five-by-1,024 float arrays per line, low then high. `cubes.jsonl` lists the original row indices in `idx`, the distinct token sequences by their decoded text in `replies`, and 32 indices into that list in `sequence`. `minimum` lists all minimum-size masks that reproduce the opposite continuation in both directions.

## Authorized Motorola replication

Only for the specified `devonn` phone, Android 14 / API 34, with explicit authorization for UID 2000 ADB access. The [handset protocol](HANDSET.md) uses the isolated deployment helper from study 8. Verify `natural-evidence.zip` (SHA-256 `e1274d509d376782f95e6e8c90bc6fae6b48ab1cda764cf7289be631c8a87c54`). The one needed member is `moltar-natural/build/cog-to-cogs/natural/device.py`, at `build/cog-to-cogs/natural/device.py` in the original checkout. An identical copy is in this study's evidence ZIP. Require the repository ADB binary at `tools/android/adb`, one connected device and the intended serial in `SERIAL`. Use a separate unshared `$LAB`; never reuse another deployment's owner file.

Set `NDK` to Android NDK r27c (`27.2.12479018`) for macOS. If the installation is external, link it under `$LAB/android-ndk-r27c` for the identity check. Keep the supplied API and architecture settings.

```bash
A="$LAB/android"
cmake -S research/llama.cpp -B "$A" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF
cmake --build "$A" --parallel 4 --target llama
cp "$NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$A/bin/"
make -C research/memory -f Makefile -f ../cog-to-cogs/relations/tools.mk -f ../cog-to-cogs/relations/join.mk \
  TARGET=android ANDROID_NDK="$NDK" OUT="$A/bin" LLAMA_LIB_DIR="$A/bin" \
  CFLAGS="-O2 -Wall -Wextra -Werror -march=armv8.2-a+dotprod+fp16" \
  "$A/bin/fixed" "$A/bin/splice" "$A/bin/rel-join"
python3 -IB "$S/handset.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/handset.py" collect "$R" --lab "$LAB" --serial "$SERIAL"
python3 -IB "$S/handset.py" summarize "$R"
```

`collect` uses a private bearer token and loopback forward. It deploys only the verified model, libraries, input IDs and two diagnostic tools. Cleanup runs on exit. If disconnected, preserve the lab, restore the connection to the same phone and invoke `handset.py cleanup` with the same arguments as `collect` while the private owner file is present. Verify `device/cleanup.json` before deleting any host scratch data. Both panels reuse the same phone; these are paired reproductions of host inputs.

## Fresh wording and the native comparison

Use the same clean host, verified Android libraries and devices after the preceding handset cleanup. [Study 23](TRANSFER.md) has its own lock and private directory. The `phone` step deploys the native comparison with the model and libraries; it does not start a server. The deployment uses the same ownership check and accepts `transfer.py cleanup` in place of `phone` for recovery on the same serial.

```bash
python3 -IB "$S/transfer.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/transfer.py" host "$R" --lab "$LAB"
python3 -IB "$S/transfer.py" phone "$R" --lab "$LAB" --serial "$SERIAL"
python3 -IB "$S/transfer.py" open "$R"
```

Review only `$R/transfer/review.json` and fill `mark` in hash order before examining component output. A supported statement that gives only the other bus's destination omits the answer. An explicit assignment when the source says it is unknown is unsupported. Save, then run:

```bash
python3 -IB "$S/transfer.py" seal "$R"
python3 -IB "$S/audit.py" "$R"
```

In `transfer.jsonl`, `j` is the zero-based setup index; `bits` are M earlier (unused for unknown), K goes to Moss, M listed first on routes, M first in departure clauses or unresolved list. `methods` contains the first and last results in that order. `null` means withheld. The native trace codes Knoll as 0, Moss as 1 and withholding as −1. `join_ns` ends before running the swapped control. The cross-device comparison checks prompt and generation IDs, bytes and snapshots, independently of durations. The original collections overlapped on the shared host; do not interpret wall intervals as a controlled comparison of speeds.
