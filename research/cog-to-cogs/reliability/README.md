# Does the model preserve a qualified answer?

**Qualified count notes are on by default in both frontends.** Across 56
product questions, the number of complete answers rose from 21 to 55.
All 21 previously correct answers stayed correct. One reply still missed
a conflict. Use `--no-answer-notes` to restore the earlier prompts, which
already included basic arithmetic hints.

`--answer-notes` adds experimental name history. This repaired eight
answers across the two panels, including the parrot example below, but
two previously correct replies dropped the current name.

```bash
printf '%s\n' 'Our parrot is named Juniper.' 'Update: Our parrot is named Rowan.' \
  'Was our parrot previously named Juniper?' quit |
  research/memory/moltar-agent data/LFM2-350M-Q4_0.gguf --no-rag --answer-notes
```

On the M4, baseline chat retrieved the original statement and said
“No, Juniper was not previously named Juniper.” With the flag it retrieved
the same turn and said `"Conclusion: Yes. The previous name on record was Juniper."`
For “What was our parrot previously called?” it also had to change the
selected turn, from the update to the original statement.

## Whole-answer review

The [protocol](PROTOCOL.md) and [additional controls](pairs.jsonl) were
fixed before implementation. All [44 archived questions](counts.jsonl)
were available for prompt development, including the 16 held out in the
earlier study. We chose the prompt before collecting the control replies
and did not tune on them. These are small, same-author tests inside a
limited English grammar.

| Panel | Baseline (`--no-answer-notes`) | Default (counts) | `--answer-notes` (counts and names) |
|---|---:|---:|---:|
| Development: product counts | 16/44 | 44/44 | 44/44 |
| Development: parrot history | 0/4 | 0/4 | 4/4 |
| Separate controls: counts | 5/12 | 11/12 | 11/12 |
| Separate controls: names | 4/8 | 4/8 | 6/8 |
| All separate controls | 9/20 | 15/20 | 17/20 |
| Both answers in a control pair | 3/10 | 7/10 | 7/10 |

The default was chosen **after** reviewing the controls. It repaired 28
development counts and six control answers. It preserved all three
previously correct pairs and repaired four more. With both kinds of notes,
six pairs improved and two regressed. Each pair consists of adjacent
requests. No answer was withheld. The [original judgments](results.jsonl)
are unchanged. The unflagged replay matched `after` for documents and
`before` for history. The three control misses with both kinds of notes were:

* [11](results.jsonl#L60): the white pins had two reported ratings. The
  note identified 1.3V and 3.7V and the disagreement. The model returned
  `"3.7V"` alone. The baseline ignored the disagreement too.
* [13](results.jsonl#L62): `"No."` omitted the turtle's current name, Flint.
* [15](results.jsonl#L64): `"Conclusion: No."` omitted the kitten's current
  name, Willow. Both negative replies had previously included the name.

The grades concern meaning through the end token. Quotation marks, a label
or a repeated correct conclusion do not fail an answer. Losing a required
name does. We credited the baseline Lynx replies for explicitly separating
the fitted and optional ports and giving the combined number. We also
credited the awkward “Yes, Hazel was previously named Hazel.” for its
affirmation and former name. Excluding those three borderline passes
would reduce the baseline to 6/20 and 1/10 pairs. The archived 16/44
judgments were reused unchanged, including the original conventions for
exhaustive product lists.

## What changed

The baseline was `a1011bf94f71113fd9b7ccbc081cda55d6b715f1`, including
its existing arithmetic hints. The [source manifest](sources.sha256)
identifies the current implementation and replay tools. The
[earlier manifest](experiment-sources.sha256) records the original
opt-in experiment.

The [count parser](../../memory/count_context.h) can derive a
qualification when a short total would discard evidence.
For instance, the two lists in `counts` case 13 imply 10 and 11 pins;
neither has priority. The [history lookup](../../memory/recall.c) tracks
distinct names across explicit revisions to one literal subject. Questions
and previous assistant text cannot supply a name. The selected turn changed
in development cases 46 and 47 and controls 16, 17 and 19.

The [record prompt](../../memory/chat.c#L113-L137) retains the source
text and the original request and asks the generator to quote a complete
conclusion. The parser supplies much of the answer. A better score here
does not demonstrate better arithmetic in the model itself. Even the
token boundary between the two newlines before `Conclusion:` mattered in
development. The option leaves the sampler, end condition, streaming,
verification policy and V3 encoding alone. It never copies the note
directly into the response.

* **Before generation:** `--answer-notes` supplied 28 development count
  notes, four development name notes and 17 control notes. All 49 contained the
  required information on review. The remaining 19 requests used 13 existing
  total hints and six ordinary prompts without a hint. The model-free test
  checks the short form of the existing hint even when an equation fits.
  It checks all 82 development and 16 control passage permutations and
  all 12 source selections for names.
* **After generation:** 46 of the 49 guided replies included the whole note.
  All 19 other replies stayed byte-identical. The 28 changed development
  count prompts grew by 26–41 tokens (median 29). All 56 count requests
  kept the same passage order between builds. The CLI reloaded a V3 history
  before each name question. With `--no-answer-notes`, the replay matched
  all 68 original responses, selected IDs and prompt lengths.
* **Outside the grammar:** [count tests](../../memory/test_prompt_builder.c)
  reject malformed amounts, other units, extra qualifications and unsupported
  groups. [Session tests](../../memory/test_session.c) cover deletions,
  unrelated subjects, ambiguous past names, corrections and missing values.
  [Live tests](../../memory/test_chat.py) cover an incomplete passage set,
  tight budgets, repeated questions and identical saved bytes. Passing
  these checks gives no guarantee on unfamiliar prose. An omitted note
  leaves generation free to give a wrong answer.

Additional input checks reject ambiguous histories and incomplete evidence;
a name record too long for the prompt restores ordinary ranking. Changing the
default left the prompt wording and grammar alone. The three-setting replay
checks all 68 responses, prompt lengths and selected IDs in each setting.
The default preserves all 12 baseline name replies, including the four
parrot failures. The full reliability target remains open. We used no
adapters or reserved adaptation cases.

## Delivery on the M4

The original [diagnostic](delivery.py) ran 15 cases twice, with notes off and on,
alternating which setting went first. Each branch started from an empty
session or its original V3 seed. For each of the 30 branches, CLI output,
JSON, streaming and `--verify shadow` agreed on the answer and produced
identical V3 bytes. On the ten document cases, `--evidence shadow` also
agreed and all 16 candidate IDs and margins stayed the same across settings.
The [observer](../verification/observer.c) compared prompt tokens and every
sampled ID through the sole end token across HTTP routes. The unchanged
sum, subgroup request and unrelated geography question kept identical tokens
and snapshots across settings. The [stored observations](delivery.jsonl)
include the per-branch digests and timing samples. The live diagnostic also
runs each case without a flag and checks its response, token and session
digests and any evidence margins against the corresponding off or on run.
The table below uses the original two runs per case.

The following medians cover the eight changed counts and four name
requests in that diagnostic. Times are milliseconds on loopback. Every
request used a new server. The stream and JSON columns come from separate
requests. Startup ends at the listening announcement. First text includes
parsing the first nonempty delta. Completion includes parsing the reply;
streaming also requires `done`. Native time covers the streaming chat call
including retrieval. The residual is stream completion minus native time
plus the time spent writing deltas. All timings exclude shutdown and saving
the final session on exit.

| Input | Notes | Stream startup | JSON | First text | Stream | Native | Retrieval | Residual | Generated tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Counts | Off | 126.331 | 316.740 | 279.562 | 317.072 | 316.676 | 163.503 | 0.528 | 8 |
| Counts | On | 126.304 | 358.940 | 312.730 | 363.493 | 363.098 | 164.457 | 0.605 | 14 |
| Names | Off | 120.909 | 173.172 | 135.461 | 174.427 | 174.025 | 0.000 | 0.568 | 11 |
| Names | On | 120.345 | 205.863 | 165.165 | 205.996 | 205.608 | 0.000 | 0.588 | 12.5 |

The median of the within-request changes in stream completion was +53.927 ms
for counts and +34.164 ms for names. The extra prompt tokens and differences
in answer length both contribute. There was one observation per branch
and route; these timings do not isolate the cost of parsing a note.

## Delivery on the Motorola

On a Moto G Power 5G (2023), **all 68 default replies matched the M4**.
The [phone records](handset.jsonl) matched the expected prompt lengths,
passage and history IDs, text, [prompt and sampled token digests and V3
digests](host-default.jsonl). The phone therefore also got 44/44 development
counts, 11/12 separate counts and 15/20 controls overall. Both devices
missed the voltage conflict. The phone used the same host-built indices
and initial V3 histories. Retrieval and generation ran on the phone.

The [collector](handset.py) used the single-request observer for streaming
with ordinary verification settings. It compared eight changed counts with
`--no-answer-notes` and the four parrot questions with `--answer-notes`,
alternating which setting came first. Those 12 replies also matched the
corresponding M4 tokens and snapshots. Eight default cases, including the
voltage and both current-name controls, ran again through the unmodified
JSON server and CLI. Both routes matched the stream and saved bytes on
all eight. There were 96 phone requests in total.

| Eight changed counts, medians in ms | First text | Stream complete | Native | Retrieval | Residual | Generated tokens |
|---|---:|---:|---:|---:|---:|---:|
| `--no-answer-notes` | 1,092.39 | 1,316.00 | 1,313.63 | 607.83 | 3.47 | 8 |
| Default | 1,242.37 | 1,519.44 | 1,517.10 | 609.75 | 4.35 | 14 |

The median **paired** change was +147 ms for first text and +246 ms for
completion. These changes are computed per question before taking the
median. On the eight cases repeated across routes, median JSON
completion was 1,348 ms and stream completion was 1,345 ms. The host timed
each POST over a reused ADB-forwarded loopback connection. Timing excludes
process startup, status and ticket requests, and shutdown. Each server
answered one question. These measurements include cold retrieval on
document requests and do not estimate steady-state throughput.

The [Android build record](android-build.json) identifies the binaries,
checkpoints, NDK r28c and pinned runtime. The input digest covers the
sorted, compact JSON map of relative input paths to SHA-256 values.
The prompt, session and fact tests passed on the phone. Cleanup removed
599 files plus the owner marker and verified the initial directory
listing, ADB forwards and configuration.

## Reproduce

Use Python 3.9+ with assertions enabled. From the repository root,
`make check` includes the C note and source checks. For just the archived
scores run `python3 -IBS research/cog-to-cogs/reliability/recount.py`.
Run `python3 -IBS research/cog-to-cogs/reliability/delivery.py` without
arguments to summarize the stored timings.
To check the measured sources from the repository root, run
`shasum -a 256 -c research/cog-to-cogs/reliability/sources.sha256`.
The original inputs come from `ordinary-release/` in the
[delivery archive](../transfer/REPRODUCE.md#verify-the-four-panel-replay).
The original audit files and adapter partitions are separate.

For a live run, use the [host build and pinned checkpoints](../../../README.md#checkpoints),
llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011`, CPU, greedy sampling,
two threads and 3,072 positions. `replay.py` verifies both model digests,
uses a fresh index per case and compares JSON with the stream through `done`.
The original timing samples in `results.jsonl` came from overlapping jobs;
use them only to check event order. A different answer requires a new
whole-answer review.

```bash
set -eu
make host
S=research/cog-to-cogs/reliability
DATA=${MOLTAR_DATA_DIR:-data}
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-notes.XXXXXXXX")
trap 'rm -rf "$D"' EXIT
mkdir "$D/off" "$D/default" "$D/on"
for panel in counts pairs; do
  python3 -IBS "$S/replay.py" "$panel" "$DATA" --no-answer-notes > "$D/off/$panel.jsonl"
  python3 -IBS "$S/replay.py" "$panel" "$DATA" > "$D/default/$panel.jsonl"
  python3 -IBS "$S/replay.py" "$panel" "$DATA" --answer-notes > "$D/on/$panel.jsonl"
done
python3 -IBS "$S/recount.py" --baseline "$D/off" --default "$D/default" --live "$D/on"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$D/bin" agent "$D/bin/verified-server"
python3 -IBS "$S/delivery.py" "$DATA" --bin "$D/bin" > "$D/delivery.jsonl"
```

### Physical replay

The [phone collector](handset.py) uses the [existing device checks](../verification/phone.py)
and the original `build/cog-to-cogs/natural/device.py` helper, whose digest is
checked before use. The helper is a local research input. Only live device
collection needs it. Use an authorized `devonn` test phone running Android
14 as the only connected device. Set `SERIAL` to its ADB serial and
`ANDROID_NDK` to the NDK installation. This run used r28c on macOS, API
33, CMake 3.31.6 and Ninja.

The following commands use a new directory. Keep it until the collector has
removed its test directory and forward and verified cleanup. The host builds
the indices and history seeds. Each phone process uses a fresh session and
the same inputs as the host.

```bash
set -eu
S=research/cog-to-cogs/reliability
DATA=${MOLTAR_DATA_DIR:-data}
LAB=$(mktemp -d "${TMPDIR:-/tmp}/moltar-handset.XXXXXXXX")
LAB=$(cd "$LAB" && pwd)
for model in LFM2-350M-Q4_0.gguf LFM2-ColBERT-350M-Q4_0.gguf; do
  ln -s "$(cd "$DATA" && pwd)/$model" "$LAB/$model"
done
make -C research/colbert OUT="$LAB/bin" native
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$LAB/bin" agent "$LAB/bin/verified-server"
cmake -S research/llama.cpp -B "$LAB/android" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-33 -DANDROID_STL=c++_shared \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
  -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build "$LAB/android" --target llama --parallel 6
A="$LAB/android/bin"
cp "$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$A/"
F="-O2 -Wall -Wextra -Werror -march=armv8.2-a+dotprod+fp16"
make -C research/colbert TARGET=android ANDROID_NDK="$ANDROID_NDK" \
  CFLAGS="$F" OUT="$A" LLAMA_LIB_DIR="$A" native
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  TARGET=android ANDROID_NDK="$ANDROID_NDK" CFLAGS="$F" OUT="$A" LLAMA_LIB_DIR="$A" \
  agent server "$A/verified-server" "$A/test_prompt_builder" "$A/test_session" "$A/test_facts"
python3 -IBS "$S/handset.py" "$LAB" "$SERIAL"
python3 -IBS "$S/recount.py" --handset "$LAB"
test -f "$LAB/cleanup.json" && test ! -e "$LAB/owner.json" && rm -rf "$LAB"
```
