# Reproduce the red team

## Offline checks

From the checkout root, Python 3.9 or later with assertions enabled:

```bash
S=research/cog-to-cogs/challenge
python3 -IB "$S/recount_challenge.py"
python3 -IB -m unittest discover -s "$S"
```

The [independent reader](recount_challenge.py) imports no collectors. It parses the sentences, reads the four compact ledgers, checks response keys, reconstructs the required assignments and decisions, counts incompatible inputs, and enumerates all intervention subsets. It reuses semantic judgments. The [tests](test_challenge.py) cover the published examples, corruption and synthetic controls. Neither command runs a model or contacts a device.

The original recording is local at `build/cog-to-cogs/challenge-evidence.zip`. Check its companion SHA-256 before extracting into a fresh directory. Enter `moltar-challenge/` and run:

```bash
python3 -IB research/cog-to-cogs/challenge/bundle.py check
```

This checks the archived file inventory and documentation snapshots, the original four locks, three reviews, paired token/answer/V3 records, phone cleanup, scalar records, candidate arithmetic and activation data. It compares compact and raw independent counts. It requires neither the GGUF nor the previous ZIP. In the checkout with the exact recording and document versions, `bundle.py check build/cog-to-cogs/challenge-evidence.zip` verifies the ZIP against the working files. `bundle.py pack "$UNUSED_ZIP"` recreates the archive and companion hash. Historical archives include their own documentation; always verify those in their own extractions.

## Collection and judgment boundaries

Each freeze preceded that experiment's runs. These SHA-256s identify the original locks under `build/cog-to-cogs/challenge/`. The combined archive is tied to this recording.

| Study | File | SHA-256 |
|---|---|---|
| [24](PROTOCOL.md) | `freeze.json` | `e3e350f59b753eb23c4f605fea7468cc9fc4bc326951a5ba5d92e865b6e683f6` |
| [25](OPTIONS.md) | `options/freeze.json` | `bbf3d8462350871f8f8f586db4fc6aca8d5825bb3bab0c3c5e181ba7ca7ccd2f` |
| [26](ROWS.md) | `rows/freeze.json` | `b7f0e4518feeeda0a65f79d5c776e2e49bb8a84a1177b2278ff1c3ef80221c96` |
| [27](LABELS.md) | `labels/freeze.json` | `51b1b99910e029522bbc2540834eefe57b24ae553dd5b2427c9db92c7c3e1909` |

There were 1,456 distinct host prompts (576, 384 and 496), 160 handset repeats and two observer conditions per prompt per platform. All 3,232 natural generations stopped at EOG, with 29,892 text tokens in total. Within each pair, prompt, selections, complete answer and V3 bytes agreed. Two threads, 3,072 context positions, greedy to EOG, fresh private V3 per turn and fixed ranked passages. No retrieval or response-token cap. Times are uninspected native intervals; host collections overlapped. Only study 24 ran on the phone. The 256 additional first-position observations and the mixed states in study 26 are diagnostics.

Use [the whole-reply rubric](../relations/PROTOCOL.md). Full literal matches are graded by the frozen programs. For nonmatches view only the question, both sources and complete answer in key order. Each key hashes those exact strings with `mark` null. Fill only `mark` (`S`, `C`, `C!`, `M`), then seal before examining that study's aggregates. Study 24 had 44 unique nonmatches, 25 had 92 and 27 had three. Study 26 reuses study 24 grades. The same AI designed and graded these examples; hash binding cannot supply independent human review. This local record provides reproducible identities, without external timestamp attestation.

The original review lock hashes are `e5bc4b90e3efd1c4cf30fc94606eb21186de6dad6503fd093f99ef635d026551`, `535e2fb6781dfdedbb393eb75a0c74307817f373d89f94ad06d3a05a66a4d061` and `648fdcee2a1fd9a872d20f6ad2ca1c10b4cb80270840484451aba8971ffb946d` respectively. Study 27 retained an [initial validator failure](POSITION.md#a-failure-of-our-own-check). Its separate corrected reader is hashed with the original observations. The information bounds, agreement and fallback tests, closed grammar, permissive choice scoring, five-token window counts and exact numerical stage checks are retrospective.

## Fresh replication

This is a record of how to repeat the fixed experiment separately. Preserve earlier evidence. Use runtime `990d9723819106fffd63dc90da1aa972c6e0b17c` with a clean production tree and `research/llama.cpp` at `2cce9fddb7064da34bf69a8539cebd8032713011`. Use the [pinned generator](../../../README.md#checkpoints), SHA-256 `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`. The encoder is unused. Use Apple M4, Python 3.12, CMake and Ninja. Follow the [host build commands](../relations/REPRODUCE.md#fresh-host-collection) through building `first`, stopping before `turns.py freeze`. Use a fresh `$LAB` with `host`, `bin`, `san` and the model as in that recipe. Follow the [Android build](../relations/REPRODUCE.md#authorized-motorola-replication) through the `make` command only. Use NDK r27c, arm64 API 33. This study needs `rel-join`, the four shared inference libraries and `libc++_shared.so` on Android.

The earlier ZIP must be the original `relations-evidence.zip` (SHA-256 `4b0431991e9f701c5882b88326819a10a095908a883a9a7e2ac18ac81a32d58c`). Verify it before extracting. The following assumes that ZIP and the verified `natural/device.py` helper are in `build/cog-to-cogs/` in the checkout. Use only a dedicated authorized `devonn` phone on Android 14 with `SERIAL` pointing at the intended device and ADB shell UID 2000. The previous ownership rules apply.

```bash
S="$PWD/research/cog-to-cogs/challenge"
R="$LAB/run"
P="$PWD/build/cog-to-cogs/relations-evidence.zip"
ln -s "$P" "$LAB/relations-evidence.zip"
unzip -q "$P" 'moltar-relations/build/cog-to-cogs/relations/*' -d "$LAB/parent"
ln -s "$LAB/parent/moltar-relations/build/cog-to-cogs/relations" "$LAB/relations"
make -C research/memory -f Makefile -f ../cog-to-cogs/relations/tools.mk \
  -f ../cog-to-cogs/relations/join.mk OUT="$LAB/san" LLAMA_LIB_DIR="$LAB/host/bin" \
  CFLAGS="-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer" \
  "$LAB/san/rel-join"
for script in challenge options rows labels; do
    python3 -IB "$S/$script.py" freeze "$R" --lab "$LAB" || exit 1
done
python3 -IB "$S/challenge.py" host "$R" --lab "$LAB"
python3 -IB "$S/challenge.py" phone "$R" --lab "$LAB" --serial "$SERIAL"
python3 -IB "$S/challenge.py" open "$R"
python3 -IB "$S/options.py" collect "$R" --lab "$LAB"
python3 -IB "$S/rows.py" collect "$R" --lab "$LAB"
```

The phone uses an owned `mktemp` directory on CPUs 6–7 and no server or forward. Preserve the lab if interrupted; recover with `challenge.py cleanup` using the same root, lab and serial while its owner file is present. Verify `phone/cleanup.json`. The order above locks all four studies before collecting, which is also sufficient for each lock. The original fourth lock followed the study 24 review and preceded the study 27 collection.

For study 27 the unmodified `labels.py collect` stops after all recordings at the frozen assertion on line 137. The separate reader requires exactly that failure at the fixed system token in every pair. Do not retry a run or skip any other failure. This wrapper handles only the recorded assertion.

```bash
python3 -IB - "$S" "$R" "$LAB" <<'PY'
from pathlib import Path
import sys, traceback
s, root, lab = map(Path, sys.argv[1:])
sys.path.insert(0, str(s))
import labels, label_replay
try:
    labels.collect(root, lab)
except AssertionError as error:
    last = traceback.extract_tb(error.__traceback__)[-1]
    if Path(last.filename) != s / "labels.py" or last.lineno != 137:
        raise
    label_replay.replay(root, "open")
PY
```

Review `review.json`, `options/review.json` and `labels/review.json` separately as described above. Only after filling the judgments:

```bash
python3 -IB "$S/challenge.py" seal "$R"
python3 -IB "$S/options.py" seal "$R"
python3 -IB "$S/label_replay.py" seal "$R"
python3 -IB "$S/options.py" scores "$R" --lab "$LAB"
python3 -IB "$S/rows.py" summarize "$R"
python3 -IB - "$S" "$R" "$LAB" <<'PY'
from pathlib import Path
import sys, json
s, root, lab = map(Path, sys.argv[1:])
sys.path.insert(0, str(s))
import controls
folder = root / "options"
raw = controls.rounding.products(folder, lab / controls.p.GEN, controls.ledger(folder / "scalar.jsonl"))
with (folder / "products.jsonl").open("xb") as f:
    f.write(raw)
PY
python3 -IB "$S/controls.py" "$R" --lab "$LAB" --record
python3 -IB "$S/recount_challenge.py" "$R"
```

The replay commands for a fresh collection are `challenge.py replay`, `options.py replay`, `rows.py replay` and `label_replay.py replay`, each followed by `"$R"`. `controls.py "$R" --lab "$LAB"` repeats all scalar projections from the GGUF and the 184 saved plus 432 artificial input checks under both release and sanitizer builds, without generation. Without the lab it checks the arithmetic for K, M and Bus and the recorded control receipt. Different fresh tool and timestamp hashes are expected. Use the archive verifier and the compact ledger tests only on the published recording.

### Record layout

* `cases.jsonl` preserves each device separately. `j` is the setup index, `bits` are printed M earlier, K to Moss, M first in routes, M first in timetable. `methods` contains first and last destinations, `null` for withholding. Actual assignments come from the full text including suffixes.
* `options/options.jsonl` indexes `options/raw` by `i`. Rows with explicit options consume one row apiece in `logits.f32`, `final.f32`, `scalar.jsonl` and `products.jsonl` in that order. Each binary row has 65,536 or 1,024 little-endian float32 values respectively.
* `rows/input.txt` has prompt length, edited offset and both sets of input IDs. `rows/main.f32` has two adjacent five-by-1,024 float32 arrays per line. `main.jsonl` has 38 records per test: intact low and high, 32 masks on low, then 0, 1, 30 and 31 on high. In `rows.jsonl`, `idx` points to the `j` values in study 24. Each element of `sequence` selects the full continuation identity for the corresponding mask. Low is bit 0, high is bit 1; least significant bit selects the edited row.
* `labels/labels.jsonl` has the complete two- and three-bus records. `pos` is the zero-based timetable position. `flip` reverses the introductory list, `alpha` switches alphabets.
