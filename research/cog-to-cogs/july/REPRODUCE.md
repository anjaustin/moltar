# Reproducing the July test

## Check the recorded evidence

Use Python 3.9 or later with assertions enabled. The [June instructions](../june/REPRODUCE.md) describe the first three archives. Check each ZIP against its neighboring SHA-256 file in `build/cog-to-cogs/`. Extract `bedrock-evidence.zip`, `slots-evidence.zip`, `june-evidence.zip` and `july-evidence.zip` into the same new directory. They use disjoint paths under `moltar-bedrock/`. Inside that directory:

```bash
python3 -IB research/cog-to-cogs/bedrock/evidence.py verify
python3 -IB research/cog-to-cogs/slots/verify.py
python3 -IB research/cog-to-cogs/june/evidence.py check
python3 -IB research/cog-to-cogs/july/evidence.py check
```

In the checkout, use `python3 -IB research/cog-to-cogs/july/evidence.py check build/cog-to-cogs/july-evidence.zip` for the last command. It checks the inventory, regenerates the ledger and tables in memory, runs a [separate reader](verify.py), repeats the [arithmetic comparison](arithmetic_check.py) and executes the [controls](test_transfer.py). These checks use the recorded integer products and scales for the two named options. Recomputing the full vocabulary from every stored weight requires the model.

| Record | SHA-256 |
|---|---|
| June archive | `c1785ef3d33e92c0f9feaaf467295e74ac3523c450eff398f81b47180631f0a8` |
| Frozen July schedule, protocol and code hashes | `5499c86fc3da52890cfd6464c3d2e9f8bcfd1886a0f1a31665731007ef045bbc` |
| Natural turn manifest | `e8e61f65bc564803499cff9283dfd95d1689a4f89843c8fe96a4f76c89bc7580` |
| Matched inputs | `63224f6f35b9b4b3f65a726d1e76591de52a910402e82fd73c490adcae91beba` |
| Full observations | `0a63092b46cc28841efb46be44c7723eee387c1451ba99d0f7b82323ef8afefd` |
| Complete review sheet | `fb209ea3e19cd62cf09d6fe2f7e4be8954613a758aef889e008a8d3e4be0c7da` |
| Review lock | `b76a81ea9b1ff9bd26e2f510fa5e2e6102fd23085ce474e866d3d42ddf81464f` |
| Summary | `109d9c57f9a54f0cbbfd398b66fbb956cec7de5227e623b84d1b762f89526cf3` |
| Ledger | `b9665274a146ae625e03dedfe6e555d1c09322b2bd0a6c7435e6c971096bff84` |
| Exact products | `7d258c998e5679b2c2d0b53704190f168984961d81d00c1ed4342664260e3805` |

## With the checkpoint

Use the [same host build procedure](../bedrock/REPRODUCE.md#repeat-inference-in-a-fresh-lab) through both `make` commands with the four recorded directories present in a Moltar checkout. Use the pinned checkpoint and llama.cpp revision, two CPU threads, fixed evidence, greedy generation and 3,072 positions. Keep `LAB` set to the private directory containing the build, library directory and checkpoint link. From the checkout root:

```bash
S=research/cog-to-cogs/july
R=build/cog-to-cogs/july
python3 -IB "$S/repeat.py" "$R" "$LAB"
python3 -IB "$S/arithmetic_check.py" "$R" --gguf "$LAB/LFM2-350M-Q4_0.gguf"
```

The [reverse replay](repeat.py) runs all requests and all matched positions in reverse schedule order. It checks model identity, GGUF directory and runtime revision, reports the number of identical shared libraries, and compares both observer settings including V3 bytes. Timings can vary. Then it compares the full activation arrays, vocabulary scores and scalar records. For instrumented executables follow the [June sanitizer build](../june/REPRODUCE.md#with-a-fresh-build), then use `python3 -IB "$S/repeat.py" "$R" "$LAB" --tools "$LAB/san"`. Those executables still link the release inference libraries. Record any mismatch separately; these numerical tests concern the measured CPU implementation.

The arithmetic command with `--gguf` reconstructs the original and quantized candidate products from the saved vectors and the verified checkpoint. The intermediate sums use rational arithmetic. There is no new inference in this step.

## Original recording procedure

The [protocol](PROTOCOL.md), [`pairing.py`](pairing.py), [`transfer.py`](transfer.py) and shared inputs are frozen. Recording requires the exact original tool and library digests. The command below assumes a new `R` with the earlier `bedrock` and `june` evidence directories and `june-evidence.zip` as siblings. A fresh run has new timings and timestamps. Preserve the original study unchanged.

```bash
python3 -IB "$S/transfer.py" freeze "$R" --lab "$LAB"
python3 -IB "$S/transfer.py" collect "$R" --lab "$LAB"
python3 -IB "$S/transfer.py" measure "$R" --lab "$LAB"
```

Grade only `review.json` in its digest order. The sheet shows the question, two source passages and exact complete answer. Leave all fields except `mark` untouched. Mark a supported answer `S`, a wrong or unsupported assertion `C`, a later explicit correction `C!` and an omission alone `M`. Lock before reading any score or comparison. `replay` is read-only.

```bash
python3 -IB "$S/transfer.py" lock "$R"
python3 -IB "$S/transfer.py" replay "$R"
```

## Ledger

Each line in [july.jsonl](july.jsonl) describes one date and rule, with independent `language` and `key` questions. Each question has a raw file index `i`, complete text, selected IDs including EOG, whole-answer grade, review digest, V3 digest and observer-off `native_ns`. `position.index` is zero-based in the matched inputs, arrays and [rational products](terms.jsonl). Each row has 17 vectors of 1,024 little-endian binary32 values in `layers.f32` and 65,536 little-endian binary32 scores in `logits.f32`. The options are ` even` (1919) and ` odd` (17137). `margin` is null when the comparison cannot use the recorded prefix.

For days 1–8, `pair.next` identifies the following day's raw direct question. `single` uses the winner of the original direct question, `name` uses the comparison, and `reference` uses the literal day and rule. All three perform an external lookup. `both` and `same` refer to complete adjacent parity answers. `total_ns` adds their two observer-off calls. Day 9 has no `pair`.
