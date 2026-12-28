# Reproduce the transit study

## Offline recount

From the repository root, Python 3.9+ with assertions enabled. No weights,
phone, downloads or Python packages needed. Files ending in `.jsonl` hold
one compact object apiece.

```sh
S=research/cog-to-cogs/adaptation/fields
python3 -IBS "$S/panel.py" | diff - "$S/freeze.jsonl"
python3 -IBS "$S/verify.py"
python3 -IBS "$S/analyze.py"
python3 -IBS "$S/tables.py" | diff - "$S/RESULTS.md"
python3 -IBS -m unittest discover -s "$S"
```

[Manifest](freeze.jsonl) · [Decision rules](PROTOCOL.md) ·
[Ledger](records/records.sha256). `panel.panels()` regenerates all three
partitions. `panel.evaluation()` concatenates the test rows in the order
extraction, intent, JSON, comparison. The first three tasks have four
consecutive entries per problem: two members in the original wording, then
the same members in the rewrite. Comparison has only the first two.

* `maps` contains the BF16 runtime metadata, active-block gradients and
  projection checks. `learn.reconstruct()` repeats the FP64 eigensystems
  and verifies all 60 FP32 map hashes. The 64 gradient coordinates are
  the flattened 4×4 cores for value and output, in order on blocks 2 and
  14. Profile gradients are observations, not trained coefficients.
* `train-TASK-SEED` logs the 16 batches in order, negative log likelihood
  per token averaged for each prompt, gradient norms and hashes, final
  vector hash and physical update norms. Arm order is direct, protected,
  sham, random. `eval-TASK-SEED` references its training record by hash.
  `calibration` holds the protected profile replies and `net` the resulting
  greedy differences by feature bucket. Only these 40 outputs per fit are
  used for switch calibration.
* `baseline` has one set of test and profile replies plus the zero-edit
  check. `ids[mode]` indexes test replies; the edited runs use
  `ids[arm_index][mode]`. Detokenize with `pieces`, dropping only a final
  `7`. A capped sequence without `7` always fails. The live mixed batch
  hash in `switches` covers the three individual benefit switches and
  combined contract switch. The latter routes each recognized task to its
  own protected edit. The two switches differ only on their own task.
* `uncached` and `serial` document a diagnostic prompted by the low frozen
  scores. For each original greedy prefix the former records the winning
  token under a full forward pass without padding, caching or hooks. The
  latter contains fresh uncached greedy answers for every case where the
  prefix check differed. Neither record is used for fitting or the decision.
* `handset` includes every prompt token, output ID and piece in hex, EOG
  flag, monotonic nanoseconds to first token and complete output, process
  peak RSS in KiB, health observations and staged hashes. No device serial
  or temporary owner data. Recount the original generation results using
  `verify.load()`; claims about more permissive parsing use `analyze.visible()`.

## Repeat on the M4

Use the same Apple M4, MPS, Python 3.12.15 and [pinned packages](../requirements.txt)
as the [preceding experiment](../isolation/REPRODUCE.md). Review the model
[license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE).
Use a fresh lab outside the checkout; timings and any hashes covering
timings will vary. The collector verifies the environment against P2 and
checks SHA-256 on all eight model files and the untouched model parameters.
Do not overwrite archived records.

```sh
set -eu
S="$PWD/research/cog-to-cogs/adaptation/fields"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-fields.XXXXXXXX")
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
"$P" -IB "$S/learn.py" "$D" &
fits=$!
"$P" -IB "$S/decode.py" "$D" baseline
wait "$fits"
"$P" -IB "$S/decode.py" "$D" extract &
extraction=$!
"$P" -IB "$S/decode.py" "$D" intent
"$P" -IB "$S/decode.py" "$D" json
wait "$extraction"
"$P" -IB "$S/decode.py" "$D" switches
"$P" -IB "$S/learn.py" "$D" --replay
"$P" -IB "$S/audit.py" "$D" uncached
"$P" -IB "$S/serial.py" "$D"
```

`learn.py --replay` repeats every fit from zero and checks steps, gradient
digests, coefficient hashes and norms. Separate task processes are optional;
`decode.py "$D" all` also runs all 15 evaluations. Never start two writers
on one task. Batch size is 16 test prompts per policy. Prefill once per
policy, expand the cache in policy/stream/prompt order and use the same
sampling uniforms for each policy. Draw CPU FP64 `[464,24]` uniforms per
stream using the corresponding seed. The inverse CDF uses increasing token
ID, retaining ties at the 50th largest adjusted logit. Stop at the first
EOS per reply. There is no grammar constraint.

## Original phone model

This independent control requires the authorized `devonn` test handset
(Moto G Power 5G 2023, API 34), the repository ADB client, a single
connected test device and the original study 8 isolation helper at
`build/cog-to-cogs/natural/device.py`. See [helper and artifact
hashes](../../relations/REPRODUCE.md); `handset.py` verifies its hash.
Use the pinned `research/llama.cpp` submodule at
`2cce9fddb7064da34bf69a8539cebd8032713011` and the same disposable
directory as above. Verify the Android NDK r27d archive against Google's
[repository metadata](https://dl.google.com/android/repository/repository2-3.xml)
before extracting. Only the build and file preparation require a network.

```sh
"$P" -m pip install --no-cache-dir --only-binary=:all: --target "$D/buildtools" cmake==3.31.6 ninja==1.11.1.4
curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 \
  https://dl.google.com/android/repository/android-ndk-r27d-darwin.zip -o "$D/ndk.zip"
echo "2970926d705988f79baa9b04c51b4f7914dd8c56  $D/ndk.zip" | shasum -a 1 -c -
unzip -q "$D/ndk.zip" -d "$D"
NDK="$D/android-ndk-r27d"
CMAKE="$D/buildtools/cmake/data/bin/cmake"
"$CMAKE" -G Ninja -DCMAKE_MAKE_PROGRAM="$D/buildtools/bin/ninja" \
  -S research/llama.cpp -B "$D/android" \
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-34 -DANDROID_STL=c++_shared \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
"$CMAKE" --build "$D/android" --target llama --parallel 5
cp "$NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$D/android/bin/"
GGUF=LFM2-350M-Q4_0.gguf
curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 \
  "https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/8fdc9d526b7ed346b19257551b05816c7912ecc2/$GGUF" \
  -o "$D/$GGUF"
python3 -IBS "$S/handset.py" "$D"
```

The runner checks the GGUF hash and inventory, uses CPU cores 6–7 in an
owned mode-0700 directory, checks battery and thermal state before each
16-turn chunk and clears memory between questions. It verifies removal
and compares directory listings, forwards and configuration. If interrupted
with an owner file, repeat the handset command for cleanup before discarding
the lab. The phone run can proceed independently of the M4 jobs.

After both runs, verify the tokenizer and counts:

```sh
"$P" -IB "$S/audit.py" "$D" tokens
python3 -IBS "$S/verify.py" "$D/records" --seal
python3 -IBS "$S/tables.py" "$D/records"
```

Keep verified observations separate from the original ledger. Once all
processes exit and device cleanup is verified, the disposable model,
vectors, build tools and environment can be removed.
