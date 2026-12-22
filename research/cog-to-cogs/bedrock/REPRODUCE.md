# Reproducing studies 11–14

## Read the evidence without running the model

The [published ledgers](observed/) and software live in this directory. The complete traces, including all vocabulary scores, live locally under `build/cog-to-cogs/bedrock`. The ZIP is `build/cog-to-cogs/bedrock-evidence.zip`; its neighboring `.sha256` records the digest. From the repository root:

```bash
S=research/cog-to-cogs/bedrock
R=build/cog-to-cogs/bedrock
python3 -IB -m unittest discover -s "$S"
python3 -IB "$S/recount.py" "$R"
python3 -IB "$S/evidence.py" verify build/cog-to-cogs/bedrock-evidence.zip
```

For a standalone check, verify the archive's digest against the saved value, extract it into a new directory and run this inside `moltar-bedrock/`:

```bash
python3 -IB research/cog-to-cogs/bedrock/evidence.py verify
```

`verify` checks the inventory, both natural ledgers and all five locked stages, then runs the separate recount and the model-free controls. Use Python 3.9 or later with assertions enabled. The recount reads saved float arrays, evaluates the two candidate scores from recorded integer products and scales, enumerates 720 orders of replacement, checks the residual arithmetic and later updates, and re-reads V3 and the complete answers. It can verify the saved score comparisons. Repeating the scalar computation on **every** vocabulary weight and testing callback neutrality again require the checkpoint and runtime.

| Lock, before its respective inference | SHA-256 |
|---|---|
| [Routes and projection](PROTOCOL.md) | `b73f436822b9cca525673884544a7fe5f24c8e6afff21fe9036abc2001d6fc0d` |
| [Natural turns and prefixes](BINDING.md) | `99743782b6fe33719ef497072b46f1a11127eb90a4fec97af625060379681e4d` |
| [Residual additions](RESIDUAL.md) | `7c3ea14f44ffd65d45cf16ee6794577f29125ac18c13b475f5ddf534bb913c43` |
| [Component questions](QUESTIONS.md) | `fc0b01f1d770da9cbdd1071194f47ef5de5bf70da909c139f7197c321c7d6e5c` |
| [Downstream updates](LATE.md) | `c9a7a7a2e63072516e6ca2ab4905ad10d345840cc5eb7f05da2e42c3b79dabf1` |

The review locks for the original and component questions respectively are `304fb1c5445f99c087edc3948200b98c52a119e13918425e6fcbec89ed43d1af` and `7b3c4a581771eb4e9ff9f8e42f9c39143fe9da6fbf2ad8e62d2f91886a4a3f94`. The byte-bound ledgers are `ac4430131a78b7f2598152fcb192b1fed8bc87db621ceb4ac14d8e77818a8046` and `4ec586566364f1d6a1a73ae4809d5fb4daedf759ef6139663a3f10b8cbc0d79f`. The second ledger includes timing fields.

## Repeat inference in a fresh lab

Start at the Moltar checkout root, with the unmodified `research/llama.cpp` submodule at `2cce9fddb7064da34bf69a8539cebd8032713011`, [the generation checkpoint](../../../README.md#checkpoints) under `data/` and `manifold-evidence.zip` from study 10 under `build/cog-to-cogs/`. The parent archive digest is `baf909306fb10c8f76cf9f7c79ca8d3755c085e3acc00197def830f0c0fc448d`. This is a host-only procedure. No device deployment or encoder is needed. These numerical checks are deliberately tied to the CPU arithmetic observed on the M4. A different runtime or CPU can fail exact equality. Preserve the failed output before investigating any mismatch.

The original build used CMake 4.5.1, Ninja 1.13.0, Apple clang 21.0.0 and Python 3.12.15. Use absolute paths for the library and executable directories. The runtime does not need to be installed system-wide.

```bash
S="$PWD/research/cog-to-cogs/bedrock"
LAB=$(mktemp -d "${TMPDIR:-/tmp}/moltar-foundations.XXXXXXXX")
R="$LAB/run"
B="$LAB/bin"
L="$LAB/host/bin"
ln -s "$PWD/data/LFM2-350M-Q4_0.gguf" "$LAB/LFM2-350M-Q4_0.gguf"
cmake -S research/llama.cpp -B "$LAB/host" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$LAB/host" --parallel 4 --target llama
make -C research/memory -f Makefile -f ../cog-to-cogs/distinction.mk \
  OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" \
  "$B/cog-distinction" "$B/cog-layers"
make -C "$S" -f Makefile -f residual.mk -f late.mk OUT="$B" LLAMA_LIB_DIR="$L" \
  all "$B/residual" "$B/late"
python3 -B "$S/pathstudy.py" freeze "$R" --lab "$LAB" \
  --archive build/cog-to-cogs/manifold-evidence.zip
python3 -B "$S/pathstudy.py" collect "$R" --lab "$LAB"
python3 -B "$S/binding.py" freeze "$R/binding" --lab "$LAB"
python3 -B "$S/binding.py" collect "$R/binding" --lab "$LAB"
```

Review only `$R/binding/review.json`, in its given order, assigning each `mark` under the [protocol](BINDING.md#natural-answers). `lock` verifies the exact texts before sealing the sheet and creating the analysis. Leave each previous lock and every input untouched.

```bash
python3 -B "$S/binding.py" lock "$R/binding"
python3 -B "$S/residual.py" freeze "$R/residual" --lab "$LAB"
python3 -B "$S/residual.py" collect "$R/residual" --lab "$LAB"
python3 -B "$S/questions.py" freeze "$R/questions" --lab "$LAB"
python3 -B "$S/questions.py" collect "$R/questions" --lab "$LAB"
```

Independently complete `$R/questions/review.json` under the [component rubric](QUESTIONS.md). Do not expose the ledgers or the post-hoc English reader to the reviewer. A fresh review may disagree; the separate reader checks the limited answer forms observed in this run.

```bash
python3 -B "$S/questions.py" lock "$R/questions"
python3 -B "$S/late.py" freeze "$R/late" --lab "$LAB"
python3 -B "$S/late.py" collect "$R/late" --lab "$LAB"
python3 -IB "$S/recount.py" "$R"
```

All five collectors support `replay` on their respective output paths without `--lab`. Every `freeze` needs a new directory. The initial freeze checks parent sources, checkpoint SHA-256 `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`, the GGUF tensor directory and the pinned runtime. Fresh lock hashes include timestamps and binary digests. Do not expect those or execution times to repeat.

To check the Moltar diagnostics with ASan and UBSan while using the same release inference libraries:

```bash
A="$LAB/san"
make -C "$S" -f Makefile -f residual.mk -f late.mk OUT="$A" LLAMA_LIB_DIR="$L" \
  CFLAGS="-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer" \
  all "$A/residual" "$A/late"
python3 -B "$S/controls.py" "$R" "$LAB" "$A"
```

The controls compare raw bytes for four full scalar projections, both starting prompts at 12 routing endpoints, two positions with 64 single omissions and all 16 downstream combinations for those two positions.

## Reading the ledgers

* [binding.jsonl](observed/binding.jsonl): one original answer per line. `bits` are condition, assignment, listing, passage order and (only for buses) schedule order. A null value means a domain-only cell. `listXY` exchanges the language slots when X=1 and parity slots when Y=1. `reached` means natural generation produced the entire prefix. `decision` reads a unique last-sentence name. `grade` covers every claim.
* [questions.jsonl](observed/questions.jsonl): the five questions and original per cell, with `index` the zero-based row of the first ledger. `applicable` comes from the evaluation reference. `native_ns` times the observer-off chat call; `scanned_ns` includes the observer and `scan_ns` times that scan alone.
* [routes.json](observed/routes.json): index the 64 winners and margins by a six-bit integer. Bits from least to most significant choose the right source for layers 2, 5, 8, 10, 12, 14. `alone` and `last` both use right minus left, changing just that site.
* [residual.json](observed/residual.json): `index` refers to the zero-based row among the 225 matched prefixes. `terms[0]` is the embedding. Entries `1+2i` and `2+2i` are the operator and feed-forward additions for layer `i`. `omit[2i]` and `omit[2i+1]` recompute downstream after skipping the corresponding addition at the final position only.
* [late.json](observed/late.json): same row indices. Masks 0–7 release feed-forward 14, convolution 15 and feed-forward 15 in low-to-high bit order. Every mask omits the final-position attention 14 addition.
