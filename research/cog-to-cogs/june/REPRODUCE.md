# Checking the June experiment

## From the evidence, without an inference runtime

The three archives below have disjoint entries under `moltar-bedrock/`. Check each SHA-256 against its neighboring `.sha256` file in `build/cog-to-cogs/`. Extract all three into the same new directory. Run these commands inside `moltar-bedrock/`, using Python 3.9 or newer with assertions enabled.

| Archive | Contents |
|---|---|
| `bedrock-evidence.zip` | Previous dates, instructions, answers, decision prefixes, weights metadata and earlier scores. SHA-256 `c9b51a6ba8d1758f91a15b5cbb0fc9edc0b19db96cf94335ae10a000fab3e3e8`. |
| `slots-evidence.zip` | The 384 prefix comparisons, including the one date switch. SHA-256 `d3c6865fb1b2ceb3c604b4c40e1deb76130ecfa8420943ddaef39c4678a9c7e5`. |
| `june-evidence.zip` | Study 16 protocols, software, scheduled token IDs, all paired traces, complete reviews, V3 snapshots, score arrays, ledgers and analysis. |

```bash
python3 -IB research/cog-to-cogs/bedrock/evidence.py verify
python3 -IB research/cog-to-cogs/slots/verify.py
python3 -IB research/cog-to-cogs/june/evidence.py check
```

In the original checkout the corresponding last command is `python3 -IB research/cog-to-cogs/june/evidence.py check build/cog-to-cogs/june-evidence.zip`. `study.py replay` regenerates the analysis from the traces. The [separate reader](verify.py) uses the previously archived [recount functions](../bedrock/recount.py) to read the literal rules and dates, verify the paired observations, reconstruct the two candidate scores from their integer products and check the vocabulary maxima. It recomputes ordered comparisons and paired successes using the name that appears first in the evidence. The full projection over every stored weight requires the checkpoint.

## With a fresh build

In a Moltar checkout with the three recorded data directories present, follow the [parent instructions](../bedrock/REPRODUCE.md#repeat-inference-in-a-fresh-lab) through the `make` commands. Retain the shell variable `LAB`. Use the pinned runtime on the same CPU and the verified checkpoint. From the checkout root:

```bash
S=research/cog-to-cogs/june
R=build/cog-to-cogs/june
python3 -IB "$S/repeat.py" "$R" "$LAB"
```

This runs the same inputs from June 01, 02, 14, 15, 29 and 30 in reverse order, or the full month with `--all`. It checks the checkpoint, runtime revision and GGUF directory, reports any change in library digest counts, compares all natural records apart from timing, then compares all layer and score bytes and scalar records. It writes only to scratch space. CPU arithmetic can vary with the target. Keep any discrepancy separate from the recorded results.

For the post-hoc check of the five changed selections run `python3 -IB "$S/arithmetic.py" "$R" --gguf "$LAB/LFM2-350M-Q4_0.gguf"`. This confirmation reads only four rows of the output matrix after checking the complete checkpoint digest and GGUF directory. Each line of [terms.jsonl](terms.jsonl) holds four rational dot products per named option, before the corresponding weight scale. The model-free reader uses these and the sealed integer products and scales to compare exact scores. Repeating the check with `--gguf` regenerates those products directly from the original activations and weights. The comparison covers the two options at all positions. Only the recorded runtime and binary64 calculations compare the entire vocabulary.

For the diagnostic executables with address and undefined-behavior sanitizers, still linking the release runtime:

```bash
A="$LAB/san"
FLAGS="-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer"
make -C research/memory -f Makefile -f ../cog-to-cogs/distinction.mk \
  OUT="$A" LLAMA_LIB_DIR="$LAB/host/bin" CFLAGS="$FLAGS" "$A/cog-distinction" "$A/cog-layers"
make -C research/cog-to-cogs/bedrock OUT="$A" CFLAGS="$FLAGS" "$A/projection"
python3 -IB "$S/repeat.py" "$R" "$LAB" --tools "$A"
```

## From the original laboratory

The [schedule and methods](PROTOCOL.md) were frozen under SHA-256 `acb76b8ae1fe1345c0e2752277ab1472f848bc6d4fdfcb08eb63d85e2de79d8e`. The exact 480 lines of `input.txt` hash to `60e9111b64ac77a37a402e6060ea62f07bb0c16fc3812c5fde81e6161ce04419`. The recorded study uses both earlier data directories and verifies all the original library and tool digests. Collection requires an unused target directory, the earlier `bedrock/` and `slots/` data as siblings, and the exact earlier host build under `LAB`. `LAB` is private temporary storage. The archives contain neither compiled binaries nor the checkpoint.

| Record | SHA-256 |
|---|---|
| Natural turn manifest | `e56e38d15470aff21db257c0e075bbc714d8e4239258871c720b4a92a474638c` |
| Full observations | `10d2f39e3f0743e6bc1bf478c42bd4928a283ea10f89b557c7bed215fe2a14f0` |
| Review lock | `ef258ef89249f9696dc483c2fd38d608297c95ff822775a282d083aa131d3c91` |
| Ledger | `a5ce75679fc3202464424792803c64fa92194f640448bea28c406ee05b28d542` |
| Additional exact products | `73528ab3ce8ed4154cb5fa431d862bf8344aae9463d9670df4e5cd234f1694c3` |

```bash
S=research/cog-to-cogs/june
R=build/cog-to-cogs/june
python3 -IB "$S/study.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/study.py" collect "$R" --lab "$LAB"
python3 -IB "$S/study.py" measure "$R" --lab "$LAB"
```

`collect` runs all natural requests and writes a blank sheet containing only the question, passages, answer and empty mark under each digest. `measure` runs the matched prefixes independently. Grade only the sheet in hash order before displaying any scores. Use `S` for a complete supported reply, `C` for a wrong or unsupported claim, `C!` for a later explicit correction and `M` for an omission alone. `lock` checks that only marks changed, seals the judgments, and then computes the summary. Do not re-lock a completed study.

```bash
python3 -IB "$S/study.py" lock "$R"
python3 -IB "$S/study.py" replay "$R"
python3 -IB -m unittest discover -s "$S"
```

## Reading the data

In [june.jsonl](june.jsonl), each date has four rows. `rule` is assignment followed by listing order, defined in the protocol. `language`, `even_first` and `odd_first` hold the complete natural responses. `prior` indicates a previous exact request; `i` identifies its paired raw record within this study. `v3` is the SHA-256 of the complete snapshot. `native_ns` times the observer-off native call.

`positions` contains a separate record for each next-token comparison. `index` is the zero-based row in `input.txt`, `logits.f32` and `layers.f32`. A score row contains 65,536 little-endian binary32 values. A layer row contains the 16 normalized operator inputs and final normalized vector, each 1,024 binary32 values. `a` and `b` are Welsh and English scores, or even and odd scores for direct questions. `margin` is their raw difference before any change of sign for the assignment. `dense` uses the original activation and stored weights accumulated in binary64. `winner` and `dense_best` are vocabulary IDs. `reached` checks exact prefix identity on the natural answer.
