# Reproduce the verification trial

For exact reproduction use the archived version of the shared sources.
The [second trial](../coverage/REPRODUCE.md) changed the ranker, reader
and chat. Trial 1's local archive contains 1,964 entries, 2,517,855 bytes,
SHA-256 `72988ea3a3b0f29ae1a3a93ec4baa987da281b7199d802e692a0d19dccfbd7dc`.

## Offline

Use Python 3.9 or later with assertions enabled, from the repository root.
`audit.py` reads the compact cases and answers, reusing the sealed semantic
grades. No checkpoint or device is needed. The native tests require a host
compiler:

```bash
set -eu
S=research/cog-to-cogs/verification
python3 -IB "$S/audit.py"
python3 -B "$S/integrity.py"
T=$(mktemp -d "${TMPDIR:-/tmp}/moltar-verification-tests.XXXXXXXX")
cc -O2 -std=c11 -Wall -Wextra -Werror "$S/boundaries.c" research/memory/facts.c -o "$T/bounds"
"$T/bounds"
cc -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
  "$S/boundaries.c" research/memory/facts.c -o "$T/bounds-san"
UBSAN_OPTIONS=halt_on_error=1 "$T/bounds-san"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$T" "$T/fact-tool" "$T/test_facts"
"$T/test_facts"
MOLTAR_FACT_TOOL="$T/fact-tool" python3 -IB -m unittest discover -s "$S"
```

The [live reader test](test_reader.py) checks the current C reader on all
116 frozen cases. For the scored 100 it verifies the complete answer,
reason, draft decision and citation mask with the original prompt evidence
in both passage orders. It also checks the full history when recall
excluded earlier cabin assignments. For an end-to-end CLI replay with
both checkpoints, see [both scored panels](../coverage/REPRODUCE.md#current-host-with-both-models).
The historical [regression.py](regression.py) expectations
belong to the trial-1 reader sources; the current adapter is
[transfer/regression.py](../transfer/regression.py). Earlier evidence
archives use their own snapshots of shared source and documentation. Leave
them unchanged. For the new full local record, verify the SHA-256 companion
of `build/cog-to-cogs/verification-evidence.zip` before extracting into a
fresh directory. From `moltar-verification/` inside that extraction:

```bash
S=research/cog-to-cogs/verification
R=build/cog-to-cogs/verification
python3 -IB "$S/bundle.py" check
python3 -B "$S/score.py" "$R" score
python3 -IB "$S/audit.py" raw
python3 -B "$S/integrity.py" raw
python3 -B "$S/pieces.py"
python3 -B "$S/cabins.py"
```

The frozen scorer requires the exact version of every input source. The
second reader separately checks case keys, raw traces, EOG, full text, stream
events, V3 lengths and exchanges, release controls, times and compact rows.
`pieces.py` decodes every recorded prompt and draft using a vocabulary
excerpt. To regenerate that excerpt in an isolated copy, compile `pieces.c`
against the pinned host llama library, remove only that copy's `pieces.tsv`
and pass the resulting executable and generation checkpoint as the two
arguments to `pieces.py`. This loads vocabulary only. The bundle excludes
executables, checkpoints, credentials and personal files.

The index manifest SHA-256 is
`7e293ce8b1a6c8020ce4777042c95e37f8e64759398e7fc4898c734518feca0b`.
The review lock SHA-256 is
`00ea8e0fcfddc1132deebed1741c8ca8ec3dc2918d29d3a600683058a8fb53ce`.
It binds 117 distinct case/draft reviews and every collected JSON record.
The frozen score program, compact audit and integrity checks agreed.

## New measurements

Use an isolated copy of the trial's source tree over parent
`58ff4ee09684cf487049abfe9b268a8e9b1f99a1`, with the
[pinned submodule and both verified checkpoints](../../../README.md#checkpoints).
The original host used arm64 macOS, Apple clang, CMake 4.5.1, Ninja 1.13.0,
Python 3.12 and NDK r27c. For phone collection this checkout needs the
original study 8 `build/cog-to-cogs/natural/device.py` (its SHA-256 is
checked by `run.py`), its Python imports and local ADB. Use the same
submodule for the pre-change server. `ANDROID_NDK` below must point at the
verified r27c directory. All outputs go into a new laboratory.

The source exports below use rewritten commit `58ff4ee09684cf487049abfe9b268a8e9b1f99a1` (pre-rewrite `990d9723819106fffd63dc90da1aa972c6e0b17c`); its `research/` tree is byte-identical to the original baseline. Frozen `run.py` is pinned by `../bsuite_redteam/audit.sha256`, so `run.py freeze` still asserts the pre-rewrite `HEAD` SHA-1 `990d9723819106fffd63dc90da1aa972c6e0b17c` and must run from an external pre-rewrite checkout (see [HISTORY_REWRITE.md](../../../HISTORY_REWRITE.md)).

```bash
set -eu
S="$PWD/research/cog-to-cogs/verification"
LAB=$(mktemp -d "${TMPDIR:-/tmp}/moltar-ground.XXXXXXXX")
R="$LAB/run"
B="$LAB/bin"
A="$LAB/android/bin"
L="$LAB/host/bin"
ln -s "$ANDROID_NDK" "$LAB/android-ndk-r27c"
ln -s "$PWD/data/LFM2-350M-Q4_0.gguf" "$LAB/"
ln -s "$PWD/data/LFM2-ColBERT-350M-Q4_0.gguf" "$LAB/"
cmake -S research/llama.cpp -B "$LAB/host" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$LAB/host" --target llama --parallel 4
cmake -S research/llama.cpp -B "$LAB/android" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF
cmake --build "$LAB/android" --target llama --parallel 4
cp "$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$A/"
F="-O2 -Wall -Wextra -Werror"
make -C research/colbert native OUT="$B" LLAMA_LIB_DIR="$L"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="$F" agent server "$B/test_facts" "$B/verified-server" "$B/fact-tool"
make -C research/colbert native OUT="$A" LLAMA_LIB_DIR="$A" TARGET=android \
  ANDROID_NDK="$ANDROID_NDK" CFLAGS="$F -march=armv8.2-a+dotprod+fp16"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  TARGET=android ANDROID_NDK="$ANDROID_NDK" OUT="$A" LLAMA_LIB_DIR="$A" \
  CFLAGS="$F -march=armv8.2-a+dotprod+fp16" agent server "$A/test_facts" "$A/verified-server" "$A/fact-tool"
mkdir "$LAB/original"
git archive 58ff4ee09684cf487049abfe9b268a8e9b1f99a1 research/memory research/lcvdb \
  research/colbert research/evidence research/toolchain.mk | tar -x -C "$LAB/original"
ln -s "$PWD/research/llama.cpp" "$LAB/original/research/llama.cpp"
make -C "$LAB/original/research/memory" OUT="$LAB/original/bin" LLAMA_LIB_DIR="$L" CFLAGS="$F" server
python3 -B "$S/run.py" freeze "$LAB" "$R"
python3 -B "$S/run.py" prepare "$LAB" "$R"
python3 -B "$S/run.py" host "$LAB" "$R"
```

For authorized physical replication, connect only the specified `devonn`
handset. Set `SERIAL` to its device ID. The collector verifies shell UID,
API level, ownership, active services, thermal state, affinity and file hashes.
It uses a new directory and forward and checks the original state on cleanup.
If interrupted, retain the private owner file and receipts for recovery.

```bash
python3 -B "$S/phone.py" "$LAB" "$R" "$SERIAL"
python3 -B "$S/score.py" "$R" review
python3 -B - "$S" "$R" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import score
out = Path(sys.argv[2])
score.r.save(out/"reviews.json", score.review(score.checked(out, ("host", "phone"))))
PY
```

Use the [whole-answer rubric](PROTOCOL.md) to fill only blank `grade` fields
in the new `reviews.json`. Compare each draft to its own question, passages
and history in `freeze.json`. Review the original answers before computing
any aggregated draft scores.

```bash
python3 -B "$S/score.py" "$R" seal
python3 -B "$S/score.py" "$R" score
```

New records have their own timestamps, binaries, locks and grades. The
published audit pins the original freeze. Do not replace an earlier lock
or compact ledger with the new run.

The separate [cabin control](cabins.py) uses study 8's original
`natural/additional/memory.json` and `natural/history/stock.json` under
`build/cog-to-cogs`. Its no-argument command checks the archived experiment
without the original study 8 tree. Recollection is tied to the original
frozen binaries. It reuses the 16-turn snapshot, ranking inputs, three
generation threads and 2,048 context positions, once per question and mode
for each of two index sizes. Its own lock precedes ingestion.
