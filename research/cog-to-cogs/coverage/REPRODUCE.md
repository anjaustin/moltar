# Reproduce the second verification trial

## No model or handset

From the checkout root with Python 3.9 or later and assertions enabled:

```bash
set -eu
S=research/cog-to-cogs/coverage
python3 -IB "$S/recount.py"
python3 -IB -m unittest discover -s "$S"
T=$(mktemp -d "${TMPDIR:-/tmp}/moltar-union.XXXXXXXX")
cc -std=c11 -O2 -Wall -Wextra -Werror "$S/inventory.c" research/memory/facts.c -o "$T/check"
"$T/check"
cc -std=c11 -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer \
  "$S/inventory.c" research/memory/facts.c -o "$T/check-san"
UBSAN_OPTIONS=halt_on_error=1 "$T/check-san"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$T" "$T/fact-tool"
python3 -IB "$S/reader.py" "$T/fact-tool"
MOLTAR_FACT_TOOL="$T/fact-tool" python3 -IB -m unittest discover -s "$S"
cc -std=c11 -O2 -Wall -Wextra -Werror "$S/partial.c" research/memory/facts.c -o "$T/partial"
"$T/partial" diagnose
```

The [second reader](recount.py) checks the compact panel, rankings, draft
keys, results, sources, selections and timings. It uses the original
semantic judgments. The [tests](test_coverage.py) include corrupt records.
With `MOLTAR_FACT_TOOL` set, they also compare answers, reasons, decisions
and citations on the 100 original prompts with the passages in both
orders. The full trace test skips when the local archive is absent.
The last command prints errors even when there are failures. The original
combined-question test found one missed contradiction and six missed
deductions in the trial-2 reader. The current enumeration adds separate
subgroup and total questions. Omit `diagnose` to require zero errors.

## Current host with both models

The [host replay](live_panels.py) runs the current strict CLI on the
100 scored questions from each of the first two trials. It uses the
[pinned checkpoints](../../../README.md#checkpoints) and the two original
`indexes.json` and `inputs/` trees under `build/cog-to-cogs/verification/`
and `build/cog-to-cogs/coverage/`. From the checkout root:

```bash
make host
python3 -IBS research/cog-to-cogs/coverage/live_panels.py
```

`--models DIR` overrides `MOLTAR_DATA_DIR` (default `data`); `--host DIR`
selects a separate built checkout. The replay checks the model and ledger
hashes, uses disposable copies of the indexed passages and session seeds,
and checks the copies against the manifests before and after the run.
Each answer, decision, reason, citation list and V3 snapshot must match
the original host record. This check excludes the separate challenges
and leaves the archived grades unchanged.

## Original records

Verify the companion SHA-256 of `build/cog-to-cogs/coverage-evidence.zip`
before extracting into a new directory. In `moltar-coverage/` run:

```bash
S=research/cog-to-cogs/coverage
R=build/cog-to-cogs/coverage
python3 -IB "$S/bundle.py" check
python3 -IB "$S/trial.py" score "$R"
python3 -IB "$S/recount.py" raw
python3 -B "$S/parity.py"
python3 -B "$S/compatibility.py"
python3 -IB -m unittest discover -s "$S"
```

Use the extracted trial 2 sources for `trial.py` and `compatibility.py`.
The current checkout includes the [later count fix](limits/README.md).
The first trial's archive is also separate. Use each trial's own source
snapshot for its frozen scorer.

**Original run.** Freeze SHA-256
`b5086448aedd76d3ed502b197c52143d08ffd91d183db159cda3ef5861fc40a3`.
The index manifest
`04eb7ed221d421b699b14e4f8f66cf01aa5538b133347ab61e95183c3410c297`
binds 1,580 files (1,349,220 bytes). The first host launch stopped at the
`samefile` assertion in `verification/run.py` before creating the host
output directory or a session. The worker symlink pointed to the parent
lab's encoder. Both copies matched the pinned SHA-256. Pointing that link
at the copy inside `next/` satisfied the file identity requirement. The
host launch then started from its first request. No model answer was retried.

Before aggregation, 119 distinct case-and-draft reviews were bound to the
original bytes. The seal `4993799e7d6fe83cc5edb14d68c2bcb3204fb61acb0c89f38cd238f251569beb`
covers the hashes of 565 JSON files, including all judgments. `recount.py`
pins it along with the freeze, index manifest and three compact files.
Scoring and replay use the preserved 83 source files. The final reader
changed `facts.c` and `test_facts.c` after the collection began; their
original bytes are in this archive.

Two host-only release regressions have their own locks and no influence
on grading. [Parity](parity.py) runs the second CLI once on every trial 1
case. Its freeze is `d21682daf7f5709ec70799bdae2d9160c84cc20376b492155107d58e87c70e40`;
the records lock is `42fa8a5536f950175ad58aefcc995ea454323c37cbb9643f7c813b9023651dae`.
[Compatibility](compatibility.py) tests ordinary chat and strict
`--rag-per-query` over HTTP on all second-trial cases. Both compare complete
text, metadata and saved bytes. The compatibility freeze is
`853cd2fff5a6beb5d941715bb17932e0077f3dbb7acfc6614b6cc272b3eb01a1`;
its records lock is `838e98ae0086514f86545ce866a90bc7119bfcd79385677b2107a77dc76dd334`.
To collect either, use a separate checkout
with the original frozen inputs and no output directory for that supplement.
Pass the second lab's absolute `next/` path as the only argument. Parity
also requires the original full trial 1 raw record.

## New measurements on an isolated checkout

Use the parent, pinned llama.cpp, checkpoints and NDK from the
[first build](../verification/REPRODUCE.md#new-measurements). Prepare the
host and Android llama libraries, previous unflagged server and first
ranker in `LAB` using those instructions with trial 1 source. Stop before
its freeze. Use the original study 8 handset helper and its dependencies.
Return to the checkout containing the trial 2 sources over that same
parent. Supply the original cabin control from the first archive as
`build/cog-to-cogs/verification-cabins/freeze.json`. It contains the
synthetic questions, kiln readings and exact 16-turn V3. The following
commands assume absolute `LAB` and `ANDROID_NDK` paths:

```bash
set -eu
S="$PWD/research/cog-to-cogs/coverage"
L="$LAB/next"
R="$LAB/coverage-run"
B="$L/bin"
A="$L/android/bin"
mkdir -p "$B" "$A"
for name in host original android-ndk-r27c; do ln -s "$LAB/$name" "$L/$name"; done
for name in LFM2-350M-Q4_0.gguf LFM2-ColBERT-350M-Q4_0.gguf; do cp "$LAB/$name" "$L/"; done
ln -s "$L/LFM2-ColBERT-350M-Q4_0.gguf" "$B/"
for name in libggml.so libggml-cpu.so libggml-base.so libllama.so libc++_shared.so; do
  cp -L "$LAB/android/bin/$name" "$A/"
done
F="-O2 -Wall -Wextra -Werror"
make -C research/colbert native OUT="$B" LLAMA_LIB_DIR="$L/host/bin" CFLAGS="$F"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$B" LLAMA_LIB_DIR="$L/host/bin" CFLAGS="$F" agent server \
  "$B/verified-server" "$B/fact-tool" "$B/test_facts"
make -C research/memory -f Makefile -f ../cog-to-cogs/coverage/checks.mk \
  OUT="$B" LLAMA_LIB_DIR="$L/host/bin" CFLAGS="$F" "$B/test_omissions"
"$B/test_omissions"
make -C research/colbert native TARGET=android OUT="$A" ANDROID_NDK="$ANDROID_NDK" \
  LLAMA_LIB_DIR="$LAB/android/bin" CFLAGS="$F -march=armv8.2-a+dotprod+fp16"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  TARGET=android OUT="$A" ANDROID_NDK="$ANDROID_NDK" LLAMA_LIB_DIR="$LAB/android/bin" \
  CFLAGS="$F -march=armv8.2-a+dotprod+fp16" agent server "$A/verified-server" "$A/fact-tool" "$A/test_facts"
python3 -IB "$S/trial.py" freeze "$R" "$L"
python3 -IB "$S/trial.py" prepare "$R" "$L"
python3 -IB "$S/trial.py" ranks "$R" "$L"
python3 -IB "$S/trial.py" host "$R" "$L"
```

Only on the authorized `devonn` handset, with `SERIAL` set to the exact
ADB serial and no other devices attached:

```bash
python3 -IB "$S/trial.py" phone "$R" "$L" "$SERIAL"
python3 -IB "$S/trial.py" review "$R"
python3 -IB - "$S" "$R" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import trial
p = Path(sys.argv[2])
trial.r.save(p/"reviews.json", trial.score.review(trial.records(p)))
PY
```

If interrupted, retain `owner.json` privately for recovery. Never reuse
another lab's directory or forward. Follow the [protocol](PROTOCOL.md) to
grade all blank fields against the complete question and evidence before
aggregation. Preserve all bytes and keys. Then run:

```bash
python3 -IB "$S/trial.py" seal "$R"
python3 -IB "$S/trial.py" score "$R"
```

The independent replay pins the original lock. Its `pieces` command accepts
the [vocabulary reader](../verification/pieces.c) and checkpoint and uses
exclusive creation. The `write` command creates the two compact ledgers
from the sealed original traces. Neither operation is needed to replay the
archive. Store new runs separately.
