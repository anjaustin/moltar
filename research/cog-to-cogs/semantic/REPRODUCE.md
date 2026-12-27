# Reproduce the persistent reading experiments

## Quick checks from a checkout

Use Python 3.9 or newer with assertions enabled, a C compiler, make and
zlib. [Run a two-process example](USAGE.md) or run the checks below.
Neither needs a checkpoint, dataset or phone.
Set the C dialect for these frozen readers when using a compiler that
defaults to C23. The historical `events.c` temporarily replaces a comma
with a null byte via the pre-C23 `strchr` interface. `make check`
selects GNU C17 for these suites and retains `-Werror`.

```sh
S=research/cog-to-cogs/semantic
export CPPFLAGS="${CPPFLAGS:-} -std=gnu17"
python3 -IB "$S/audit.py"
python3 -IB -m unittest discover -s "$S"
```

`ledger.jsonl` has one line per primary request in run, panel, pair,
original/edit order. `panel` is the run that introduced the question.
Within each run `i=0..99` is panel A and `100..199` panel B. `events`
contains `[UTF-8 byte position, signed yards]`; a negative sign excludes
an event. `drafts` gives the complete replies in M4, Motorola order.
`readers` starts at the first reader to see these cases and includes
later regressions in order. Each entry gives the saved events, reported
answer, selected positions and source judgment. `targets` uses the fixed
numeric-label rule. Only the first run supplied a shifted label for
edits. [summary.json](summary.json) includes the primary recount, wider
and additional probes and raw timing summaries. The quick recount
checks the primary results against the embedded events. It cannot prove
those events match the original prose.

## Repeat the native runs from the checkout

Download [DROP](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip)
outside the checkout and set `DROP` to its absolute path. Leave it zipped.
The scripts verify its SHA-256:
`39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6`.
These commands need neither archived measurements nor llama.cpp:

```sh
S=research/cog-to-cogs/semantic
python3 -IB "$S/rerun.py" "$DROP"
python3 -IB "$S/rerun.py" "$DROP" --san
```

Each invocation builds all three readers and the calculation probe in
a temporary directory. It uses the first selection and the saved IDs
and edited event positions for the two later selections. Only source
text, IDs, revisions and questions reach the readers. Each publication
and query group runs in a separate process. The check compares the
requests, snapshot hashes, reloaded records, answers, citations and
calculation outputs to one SHA-256 per run. It excludes timing, peak
memory and device health. A match reproduces every recorded mistake.
`--san` enables AddressSanitizer and UndefinedBehaviorSanitizer.

Both optimized and instrumented builds reproduced the same 35 restarts,
1,757 revisions, 11,930 answers and 141,316 calculation checks. The
checkout-only check was also run from a fresh copy with no `build/`
directory. The 23 local tests include deliberately incorrect proposed
answers, stale revisions, modified citations, corrupt snapshots and
attempts to reuse a database across reader versions.

## Replay the collected evidence

The full records are local in `build/cog-to-cogs/semantic-evidence.zip`
with a sibling `.sha256`. Check its digest before extracting into an
empty directory. Work inside `moltar-semantic/`. Use the same external
DROP ZIP as above. The archive omits the dataset ZIP,
checkpoint, build products and owner secrets. Prompt token IDs and
the recorded vocabulary pieces allow reconstruction of selected
passages. Treat the observations as derived data under [CC BY-SA
4.0](https://creativecommons.org/licenses/by-sa/4.0/).

```sh
S=research/cog-to-cogs/semantic
python3 -IB "$S/archive.py" check
python3 -IB "$S/rerun.py" reference
python3 -IB "$S/audit.py" check "$DROP"
python3 -IB "$S/diagnose.py" "$DROP"
```

`rerun.py reference` derives the three native comparison hashes from
the M4, Motorola and sanitizer records and requires agreement.
The full audit reselects the panels and reconstructs every request,
prompt, decoded answer and binary database digest. It checks the
vocabulary union, model end tokens, sanitizer controls, citations,
revisions, device health, staged binaries, cleanup, all raw hashes and
the compact exports. It also reports wider-panel overlap and the result
of excluding the disputed play. `diagnose.py` builds temporary instrumented
copies of all three readers, checks all 572 distinct primary inventories
against their first-exposure sanitizer records and reports the first
rejection for each deferred report.
For complete per-run failure lists use these commands:

```sh
python3 -IB "$S/replay.py" "$DROP"
python3 -IB "$S/results.py" "$DROP"
python3 -IB "$S/check3.py" "$DROP"
```

The first frozen scorer indexes `dict.values()` when printing model
timing. Both tested Python versions raised `TypeError`. **Use `replay.py`**:
it converts timing inputs to a list for that call and restores the
original function afterward. All grades, predictions and the frozen
source stay unchanged. `results.py` includes the initial transcription
on the old questions. `audit.py` separately applies the two corrections
described in [THIRD.md](THIRD.md). The device-specific timings in the
archive are measurements, so recollection is not byte-reproducible.
The archive itself is deterministic: `python3 -IB "$S/archive.py" pack
"$NEW_ZIP"` writes a new ZIP and checksum using the original files.

### Frozen identities

| Run | `freeze.json` SHA-256 |
|---|---|
| `semantic` | `4ae4f1bba91baa06c7f8693a4bc0a793345ee536897840e9225a1c54ac2ff756` |
| `semantic-replication` | `72f8cb01c86f4680085f6d9cfccc56cac245343ba7cd3cd241023d8dc39d08d6` |
| `semantic-boundary` | `ea6adcb282947181c7aa45f30826aee79242fe8826c683c95e89d87d6da05334` |

Each run has a `reserve.json`, a request freeze and a final
`records.lock` in the corresponding `build/cog-to-cogs/` folder.
The last two have a separate `implementation.json` preceding the
source review. See `summary.json` for the three record digests. The
first event lock predates examination of the predictions. The additional
reviews precede inference on their own reports.

## New builds

Use a clean checkout with `research/llama.cpp` at
`2cce9fddb7064da34bf69a8539cebd8032713011`. Use a private empty `$LAB`
outside the tree, with `drop_dataset.zip`, `LFM2-350M-Q4_0.gguf` and
`android-ndk-r27c/` (27.2.12479018). The generation file must hash to
`8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`.
On the arm64 Mac these builds used CMake 4.5.1, Ninja 1.13.0 and
Apple clang 21.0.0. The NDK compiler reported clang 18.0.3.

```sh
S=research/cog-to-cogs/semantic
N="$LAB/android-ndk-r27c"
cmake -G Ninja -S research/llama.cpp -B "$LAB/host" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$LAB/host" --target llama
cmake -G Ninja -S research/llama.cpp -B "$LAB/android" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$N/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 -DANDROID_STL=c++_shared \
  -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$LAB/android" --target llama
cp "$N/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$LAB/android/bin/"
for target in host android; do
  B="$LAB/$target/bin"
  make -C "$S" -f Makefile -f revision.mk -f checked.mk TARGET="$target" \
    ANDROID_NDK="$N" OUT="$B" LLAMA_LIB_DIR="$B" all revision checked model
done
make -C "$S" -f Makefile -f revision.mk -f checked.mk OUT="$LAB/san" \
  LLAMA_LIB_DIR="$LAB/host/bin" \
  CFLAGS="-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all" \
  all revision checked model
python3 -IB "$S/test_semantic.py" "$LAB/san/semantic3"
python3 -IB "$S/test_checked.py" "$LAB/san/semantic3"
```

The frozen C frontends use versioned snapshots. [compose.py](compose.py)
generates the latest CLI from the first one with explicit substitutions
for format version, pre-output verification and sentence delivery. The
new reader shares the original fee and question grammar. The sanitizer
build instruments the probes; external llama.cpp libraries are release
builds. Host paths and toolchains can change binary identities.
With the same libraries and toolchains, rebuilding the three readers,
model frontend, calculation probe and vocabulary tool in new output
directories gave byte-identical binaries on both targets.

**Collection is separate from replay.** The frozen drivers are retained
as the programs that made these observations. They refuse to overwrite
records or accept another study's digests. To run a new experiment, use
a separate full checkout, new output roots and independently locked
manifests. Do not modify a historical lock to accept a new binary. The
host-only transport entry point is `trial.Machine`; `replicate.py` and
`run3.py` supply different sources and sessions. A physical run also
needs the pinned helper in `build/cog-to-cogs/natural/device.py`, the full
research imports, `tools/android/adb`, an authorized matching handset
and its expected preflight state. Each visit verifies the private
directory, UID, CPU set and file digests. After the writer exits it
checks removal, forward list, directory listing, services and settings.
Never reuse a private directory or its owner record for a new visit.
