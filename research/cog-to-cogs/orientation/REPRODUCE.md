# Reproducing the bus comparison

## With the saved evidence

Use Python 3.9 or later with assertions enabled. Verify the SHA-256 file for each ZIP under `build/cog-to-cogs/`. Follow [the July instructions](../july/REPRODUCE.md) for `bedrock-evidence.zip`, `slots-evidence.zip`, `june-evidence.zip` and `july-evidence.zip`. Add `orientation-evidence.zip` to the same extraction. All five archives use disjoint paths in `moltar-bedrock/`. Inside that folder run:

```bash
python3 -IB research/cog-to-cogs/orientation/bundle.py check
```

In the checkout use `python3 -IB research/cog-to-cogs/orientation/bundle.py check build/cog-to-cogs/orientation-evidence.zip`. For raw evidence see `build/cog-to-cogs/orientation/`. Each of the 64 lines of `input.txt` contains the prompt length and all 115 IDs. Each corresponding row of `logits.f32` contains 65,536 little-endian binary32 values. `final.f32` contains the last normalized vector of width 1,024 from each batch. `projection.json` records the scalar checks against every score and the integer arithmetic for the two competing options.

`study.py replay` recomputes the summaries and [paired ledger](pairs.jsonl) from the observations. `lines` are one-based source lines in [questions.jsonl](../bedrock/observed/questions.jsonl), in order of M leaving at 09:05 then 09:25. For `key_ab` (K first) and `key_ba` (M first), `indices` point to zero-based rows of the new arrays, `edit` locates the changed prompt ID and `natural` records the two first tokens. The raw `margins` are K minus M; `change` is the 09:25 margin minus the 09:05 margin. `names` uses the external lookup. The final `runtime` and `dense` fields on each line indicate agreement of both wordings.

The [second reader](audit_bus.py) checks the original question records, parses sources directly, verifies every first choice, evaluates the two exact products using [recorded terms](terms.jsonl) and recomputes changes of direction. It also checks the cross-study inventory by comparing exact prompt IDs and prefixes, all duplicate score and vector bytes, and scalar results. The original and reverse-order native checks require the checkpoint to reconstruct **all** vocabulary scores.

| Record | SHA-256 |
|---|---|
| July archive | `45126149f041e702008775f62cefc268375fb5fe8917591dcf0653ae3c875f8d` |
| Frozen schedule, methods and runtime | `566bff05c8ce6623064c0d05a4d2dcb018c44566be010d57c3153780140732c9` |
| Input | `d3039ceb3fd067c0d35ba0a0c46f6da0e7fb144e9993ac3575bfe9dc9f6de0a4` |
| Observations | `a75f5e0420cec1df3573d243b669315c78095c7b44940c143ac8d186914f9f3c` |
| Results | `36f9ea5654565d5a0fb9547257a6cf66e0f1046d1ff99976e977dcbe5f10cf83` |
| Pairs | `8c228522f06ab23067d43fc615ce6dc1dcd00b2a5a876ce0d37d0fd4804e5ab3` |
| Exact products | `1326d937f728e060214d0cbc5943ba7023607fdf44d730b3034c31562487b178` |

## With the checkpoint

In the checkout, with the five data directories in place, use the [same private build procedure](../bedrock/REPRODUCE.md#repeat-inference-in-a-fresh-lab) through the two `make` commands. Keep the variable `LAB` set. The pinned revision is `2cce9fddb7064da34bf69a8539cebd8032713011`; the checkpoint is `LFM2-350M-Q4_0.gguf` with SHA-256 `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`. No encoder, index, phone or new grades are needed.

```bash
S=research/cog-to-cogs/orientation
R=build/cog-to-cogs/orientation
make -C "$S" OUT="$LAB/bin" LLAMA_LIB_DIR="$LAB/host/bin"
python3 -IB "$S/study.py" repeat "$R" --lab "$LAB"
python3 -IB "$S/audit_bus.py" "$R" --gguf "$LAB/LFM2-350M-Q4_0.gguf"
```

`repeat` reads the sealed inputs in reverse order and compares every raw result apart from timings. `audit_bus.py --gguf` regenerates the exact original dot products of the two candidate rows and verifies the integers from the Q8_K activation. These numerical comparisons concern the measured M4 configuration. Preserve discrepancies on any other build or CPU.

For the sanitized diagnostics still linked to the release runtime:

```bash
A="$LAB/san"
FLAGS="-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
make -C "$S" OUT="$A" LLAMA_LIB_DIR="$LAB/host/bin" CFLAGS="$FLAGS"
make -C research/cog-to-cogs/bedrock OUT="$A" CFLAGS="$FLAGS" "$A/projection"
python3 -IB "$S/study.py" repeat "$R" --lab "$LAB" --tools "$A"
```

## Original recording

The original procedure used a new target `R` beside the earlier recorded data, the exact study 11 binaries and the new `first` executable. Never overwrite an existing run. The original freeze and timings are specific to that run.

```bash
python3 -IB "$S/study.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/study.py" measure "$R" --lab "$LAB"
python3 -IB "$S/study.py" replay "$R"
```

The [first-position probe](first.c) has no sampler. It decodes the whole original prompt once per context, captures only the final normalized vector and compares the two complete vocabularies. It creates no assistant text or session.
