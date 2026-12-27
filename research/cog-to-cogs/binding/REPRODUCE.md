# Replay the subject-binding experiments

Use Python 3.9 or later, with assertions enabled. From the project root:

```bash
set -eu
S=research/cog-to-cogs/binding
python3 -IB "$S/clock_trace.py"
python3 -IB "$S/order.py"
python3 -IB -m unittest discover -s "$S"
```

These commands check the [100 timetable questions](fresh.jsonl), [400
order questions and four controls](focus.jsonl), saved vocabulary pieces,
expected times, citations and complete sampled sequences. The tests
requiring the raw observations skip if they are absent. A transfer is a
match to the other run, even when that run was wrong.

When running the raw replay in a checkout with the revised reader, keep
`build/cog-to-cogs/binding-evidence.zip` beside the records. The focus and
repetition checks use the archived `facts.c` and `relations.h` if the
checkout versions differ. Both files must match the original locked hashes.

## Raw evidence

Verify `build/cog-to-cogs/binding-evidence.zip` against the adjacent
`.sha256` file before extracting into an empty directory. Run inside
`moltar-binding/`. The archive contains the inputs, answers, selected
operands, source snapshots, executable identities and handset receipts.
It excludes weights, executables, shared libraries and ownership secrets.
No network, model, compiler or device is needed for these commands.

```bash
set -eu
S=research/cog-to-cogs/binding
R=build/cog-to-cogs
python3 -IB research/cog-to-cogs/archives.py binding check
python3 -IB "$S/study.py" check "$R/binding"
python3 -IB "$S/decompose.py"
python3 -IB "$S/ordinal.py"
python3 -IB "$S/paths.py" check "$R/binding-paths"
python3 -IB "$S/origin_replay.py"
python3 -IB "$S/routes.py" check "$R/binding-routes"
for name in echo readout relay state mentions focus redirect writes boundary receivers interactions repetition one_key ribbon rounding tables exponents tail formation; do
    python3 -IB "$S/$name.py" check
done
python3 -IB "$S/numerics.py"
python3 -IB "$S/name_scores.py"
python3 -IB "$S/math_replay.py"
python3 -IB "$S/minutes.py"
python3 -IB "$S/clock_trace.py" raw
python3 -IB "$S/order.py" raw
python3 -IB "$S/replay.py"
python3 -IB -m unittest discover -s "$S"
```

The first new clock panel used the earlier reader. To replay its frozen
collector too, copy just that source tree and its three inputs into an
empty directory outside the extraction. Use the `S` and `R` above:

```bash
set -eu
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-fresh.XXXXXXXX")
cp -R "$R/transfer-source/research" "$D/"
mkdir -p "$D/$R/binding" "$D/$R/transfer"
cp "$R/binding/freeze.json" "$D/$R/binding/"
cp "$R/transfer/freeze.json" "$D/$R/transfer/"
cp -R "$R/binding-fresh" "$D/$R/"
python3 -IB "$D/$S/fresh.py" check
```

[replay.py](replay.py) pins the `records.lock` hashes, with earlier
locks imported from [clock_trace.py](clock_trace.py) and [order.py](order.py).
Each record lock includes its `freeze.json`. The replay compares source
bytes, original [study 24](../challenge/README.md) prompts, build
identities, primary and sanitizer records, emitted bytes, paired edits
and overlapping endpoints across experiments. It checks all 25, 25
and 50 host and handset groups in the three timetable experiments,
including their cleanup.

| Observation | Main records | Sanitizer records |
|---|---:|---:|
| [Decision](PROTOCOL.md) | 2,752 | 124 |
| [Numeral paths](PATHS.md) | 4,544 | 142 |
| [Early positions](ORIGIN.md) | 1,344 | 42 |
| [Route cache](ROUTES.md) | 2,560 | 80 |
| [Question and feedback](ECHO.md) | 1,472 | 46 |
| [Decoder reads](READOUT.md) | 6,144 | 192 |
| [Block 8](RELAY.md) | 5,376 | 160 |
| [Persistent state](STATE.md) | 5,504 | 172 |
| [Name mentions](MENTIONS.md) | 2,176 | 68 |
| [Forced read](REDIRECT.md) | 4,312 | 16 |
| [Timetable writes](WRITES.md) | 3,264 | 102 |
| [Route boundary](BOUNDARY.md) | 6,232 | 152 |
| [Shared keys](RECEIVERS.md) | 4,264 | 104 |
| [Combinations of reads](INTERACTIONS.md) | 1,804 | 44 |
| [Single route keys](ONE_KEY.md) | 3,200 | 16 |
| [Minute positions](FORMATION.md) | 2,668 | 116 |

The single-key study uses 55 vocabulary entries, all present among the
114 in the repetition experiment. Its 800 binary records each store six
64-element binary32 queries, two 64-element binary16 keys and 48 binary32
scores (1,984 bytes in all). The empty controls reproduced 515,571,712
vocabulary scores at collection. The first independent recount addressed
the opposite timetable's queries using the original four donor indices.
The corrected recount verifies identical earlier keys across the two
timetables and uses each set of four local indices. It reconstructs
all 38,400 scores. No collector or observation changed.

The minute study has 46 pairs of prompts. Its binary file stores the two
natural observations, both sets of inputs to the first attention and 28
interventions per direction, in that order. Each observation holds the
two minute outputs and two block 14 keys (8,448 bytes). Each input holds
the two residual and rotated query vectors plus the full prompt's keys
and values (247,808 bytes). [minutes.py](minutes.py) checks the earlier
samples, original keys, two sanitizer pairs and changed positions. It
also treats each direction of full write substitution as a control for
the opposite direction: change everything outside the chosen positions
while the information leaving them stays fixed.

An initial `formation.c` build used a type name that collided with the
`run` function in `read.c`. The compiler rejected it before collection.
The renamed type and both builds are bound to the freeze
`ebdc1867d74ef0f049e9d9c707881146769b3977ea8961c927f61db4ee4706e5`.
The [arithmetic replay](minute_math.c) uses the stored prefill inputs,
the pinned CPU half-precision dot product and 16-position softmax,
without a model or the collector. It checks the two separately recorded
sanitizer pairs with `--controls`. The complete file uses the default
46 pairs. The last loop of the build recipe runs both.

The handset timetable protocols use a different record layout. [Fresh](FRESH.md)
has 100 reader rows and 500 generations per device; [focus](FOCUS.md)
has 404 combined rows and [repetition](REPETITION.md) has 902 per device.
The latter includes two controls from focus and a 114-piece table.
The first group of each also ran on
the host under sanitizers. The handset runs were fixed-prompt tests with
two CPU threads, separate from [live retrieval and delivery](../transfer/REPRODUCE.md).

### Cross-device arithmetic

The [residual study](RIBBON.md) has 37 records per receiver. It stores
the prompt and three decoder traces and the four corresponding
distributions, plus the full generated IDs on each intervention.
The later [arithmetic study](ROUNDING.md) has 62 records per receiver.
The [offline check](numerics.py) reconstructs the decisive rotation and
rounded activations, checks the unequal coordinates, identifies the two
highest scoring words and checks all exchange results against the
original [transfer](../transfer/README.md) samples. Both visits removed
eight staged files plus the owner marker, with the listing, forwards
and configuration restored.

The [rotation table experiment](TABLES.md) saves ten natural and ten
crossed runs per CPU, with full distributions at each original split.
The [scalar exponential experiment](EXPONENTS.md) saves two per arm
and device, including the ordered argument and result pairs through
the designated sample. [math_replay.py](math_replay.py) checks the
earlier samples, all stored score arrays, the changes to the tables,
the argument maps, cleanup receipts and preserved nonmatches. The
565 entries in `tables.tsv` cover the earlier prompts and natural
answers. `continuation.tsv` and `exponents.tsv` add 54 and 30 entries
from the crossed science replies. The two experiments group the phone
runs into two files per condition. Host sanitizer output matched every
byte in both conditions.

The [complete science runs](TAIL.md) store three full score arrays
per run, the complete samples and the frequency of every distinct
scalar argument in order of first occurrence. Four runs, plus both
host sanitizer repeats, use this format. Across all three later visits
each cleanup removed eight staged files plus the owner marker. The
offline check reconstructs the staged data and verifies its digest.

| Under `build/cog-to-cogs/` | SHA-256 |
|---|---|
| `binding-boundary/records.lock` | `8ab9497fca7fe3924d1e80518cbc4bc994d565c5b7872dd85c3a84bd8eb53f98` |
| `binding-receivers/records.lock` | `1060e80946ffb2b4a9042e58cab44e0040c5723f7096a3d20a2b8f04de29705a` |
| `binding-interactions/records.lock` | `3710d63fedb57210f73084ca8bf8bc9194dca7ab7ebbadc261eda46622e9a161` |
| `binding-repetition/records.lock` | `13fc3ce2092b6e8d893cc083738a7a45f04d71c92552a625f8bc0e9e00e05cca` |
| `binding-one_key/records.lock` | `4f8ace816f3533cc5107b9b1db8b21474582303fb1be44071549bfa6e1f3daf7` |
| `binding-tables/records.lock` | `5226246982e6735ad0730be1b2c5e52f4be9a22e36b943bd58a63098a6be9a5d` |
| `binding-exponents/records.lock` | `77a348606a4f95dca1037ad6cbaaaf4c0f82a041278a4fc5bc29db2565ce38cd` |
| `binding-tail/records.lock` | `b945ae05f05d6193caf56ee46d8af927fea2f1e01c2656150681c652350446fa` |
| `binding-formation/records.lock` | `fe0d599017473045bb16c0f6c2eafd58e5333e90b948541460fad43fd9755c7e` |
| `binding-ribbon/records.lock` | `2858bb0af85f5bb5d9bedd39c9dc0b81c03a82823680c6119263b1577313934b` |
| `binding-phase/freeze.json` | `1e78bbe2b9856154e38e8533efe41ab1bdba5a0a43a4fd3fea20f07431e56625` |
| `binding-rounding/records.lock` | `6937c7504d8bd684ddb7575356b82b53e411f5da67b12967f7347fefca295138` |

The [first arithmetic run](PHASE.md) stopped before handset access.
Its separately computed sine and cosine table differed under sanitizers.
Its supposed pre-rotation tensors were captured after an in-place write.
The revised freeze pins all three original files. [rounding.py](rounding.py)
checks the old and new observations, generates the C source with two
specified changes and checks its digest. Comparing three multiplication
and rounding orders on all 344,064 query and key coordinates per device
found zero mismatches when the second product was rounded and the first
was fused with the addition. None of the other orders matched throughout.
An initial offline check assumed the phone's sine was nearer the exact
value. The rational interval excluded it. The revised check tests both
possibilities against the same stored floats.

**Limits of offline checks.** The native probes compare the full
65,536-element binary32 distributions in memory where specified, then
save equality flags and selected logits. Offline verification checks
the recorded flags, endpoint scores, interventions and samples. A fresh
native run is necessary to repeat the full-array comparisons.

The first [origin scorer](origin.py) passed two sanitizer descriptors
to a loader for a 64-case binary file. Its end-of-file assertion failed
after the records were sealed. [origin_replay.py](origin_replay.py)
reads the full file, checks each of the 42 sanitizer records against
the corresponding main record including both keys, and invokes the
original analysis. No samples were repeated. An initial type error in
the convolution buffer of `writes.c` stopped compilation before freezing.

## Rebuild the diagnostics

Use an Apple silicon host with the [pinned submodule](../../../README.md#checkpoints)
at `2cce9fddb7064da34bf69a8539cebd8032713011`. Create a separate
`LAB` with the [host library build](../verification/REPRODUCE.md#new-measurements)
and `L="$LAB/host/bin"`. Run from a checkout with the evidence available.
The collectors require the generation checkpoint `LFM2-350M-Q4_0.gguf`
at the root of `LAB`, SHA-256
`8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`.
Keep assertions on. The callbacks target the pinned CPU graph and
reject unexpected tensor layouts.

```bash
set -eu
S=research/cog-to-cogs/binding
R=build/cog-to-cogs
L="$LAB/host/bin"
host_probe() {
    out=$1
    shift
    cc -std=c11 -Wall -Wextra -Werror -UNDEBUG \
       -Iresearch/llama.cpp/include -Iresearch/llama.cpp/ggml/include "$@" \
       -L"$L" -Wl,-rpath,"$L" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$LAB/$out"
}
host_probe pieces -O2 "$S/../verification/pieces.c"
for name in read paths origin routes echo readout relay state mentions redirect writes boundary receivers one_key operands ribbon phase formation; do
    host_probe "$name" -O2 "$S/$name.c"
    san="$name-san"
    if test "$name" = read; then san=check; fi
    host_probe "$san" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all "$S/$name.c"
done
"$LAB/operands" "$R/binding/main.bin" > "$LAB/rebuilt.jsonl"
"$LAB/operands-san" "$R/binding/main.bin" > "$LAB/rebuilt-san.jsonl"
cmp "$S/operands.jsonl" "$LAB/rebuilt.jsonl"
cmp "$S/operands.jsonl" "$LAB/rebuilt-san.jsonl"
host_probe minute_math -O2 -ffp-contract=off "$S/minute_math.c"
host_probe minute_math-san -O1 -g -ffp-contract=off -fsanitize=address,undefined \
    -fno-sanitize-recover=all "$S/minute_math.c"
for name in minute_math minute_math-san; do
    "$LAB/$name" "$R/binding-formation/formation-san.bin" --controls
    "$LAB/$name" "$R/binding-formation/formation.bin"
done
```

`main.bin` (SHA-256
`6427ee14ed33ccf2f313bf4a05f4a3d6c89fb80b66818eb230a3465a6c97a943`)
has one 64-element binary32 rotated query per prompt, then 118 or
120 pairs of 64-element binary16 key and value vectors and one
64-element binary32 output. [operands.c](operands.c) reconstructs all
4,096 output coordinates with the host dot product and half-precision
accumulator. Its 256-line [result](operands.jsonl) has SHA-256
`c800f18e1162ea4301dc44381c90ccd62b64f7beec08a7e4df6ed78a325f54b3`.
The offline [ordinal contrast](ordinal.py) uses binary64 products.

With the original `pieces` binary and checkpoint, `python3 -IB "$S/replay.py" "$LAB"`
also regenerates all 65,536 rows of the tokenizer table (SHA-256
`a2e7aafa3d7577eb5467f45391b01dd52995aa3065ebe7e574d4f82de86abf26`)
and checks every stored piece. Only IDs 2 and 7 are EOG. All measured
completions end in 7. The fixed 3,072-position context and the
assertions about the length of known controls are independent of
stopping: the decoder samples to natural EOG.

## Collecting new observations

Use a new working copy and empty destination for each study. Historical
freezes include timestamps, hashes of host binaries, libraries and inputs;
new builds or locations can change these hashes. Later collectors pin
specific earlier runs. Keep these inputs and create a separate protocol
and manifest for a new chain of experiments. Never replace a historical
lock or relax a comparison to make a new build pass it.

For a new first study, retain the original `challenge/` inputs. Use
`study.py freeze "$LAB/decision" "$LAB"` followed by `study.py run`
with the same paths. `paths.py`, `origin.py` and `routes.py` take that
same argument pattern with their own output directories. The other host
probes take `freeze "$LAB"` then `run "$LAB"` and write to their own
`binding-*` directories under `build/cog-to-cogs/`. Their dependencies
are explicit in the `inputs` or `plan` functions. Preserve any failure
before starting a different experiment.

The combinations study uses the receiver binaries. Its first launch
failed before inference because the runner used the output basename
as the executable name. The two empty files and `launch.json` are
preserved in `binding-interactions/`. For the actual run we hard-linked
`receivers` to `interactions` and `receivers-san` to `interactions-san`
in the private lab and verified both digests against the original freeze.
All 656 repeated control records matched in every field.

For [fresh](fresh.py) use its earlier `facts.c` and headers. For
[focus](focus.py) use the revised reader and `prompt_builder.h`. Use
separate laboratories with the shared libraries and generation model
in each. Both collectors use the executable name `fresh`. Build the
host and Android libraries as above, including `libc++_shared.so` in
`$LAB/android/bin`. Set `probe` to `fresh` or `focus` in the matching
copy. The same `host_probe` function applies.

```bash
set -eu
host_probe fresh -O2 "$S/$probe.c" research/memory/facts.c
host_probe fresh-san -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
    "$S/$probe.c" research/memory/facts.c
A="$LAB/android/bin"
"$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android33-clang" \
    -std=c11 -O2 -UNDEBUG -march=armv8.2-a+dotprod+fp16 \
    -Iresearch/llama.cpp/include -Iresearch/llama.cpp/ggml/include \
    "$S/$probe.c" research/memory/facts.c -L"$A" -lllama -lggml -lggml-base -lm -o "$A/fresh"
python3 -IB "$S/$probe.py" freeze "$LAB"
python3 -IB "$S/$probe.py" host "$LAB"
```

Only with authorization for the matching handset, use the original
study 8 helper and its imports. The first `fresh.py phone` launch
stopped before opening ADB because both studies imported a module named
`study`. [phone_fresh.py](phone_fresh.py) preserves the probe's import
and releases that name for the handset helper. It pins the original
fresh freeze. Use its import procedure in a separately identified launcher
for a new freeze. `focus.py phone "$LAB" "$SERIAL"` already handles
this. Require UID 2000, `devonn`, API 34, the original directory listing,
no forwards and the specified thermal, battery and CPU checks. Keep the
owner file on any interruption. Confirm removal of the seven staged
files and owner marker and compare both snapshots before `seal`
and `check`. No production process or phone setting is changed.
`repetition.py` uses the same four actions and the exact `focus` binaries
in a clean laboratory with a verified `pieces` executable. Its `seal`
action takes the laboratory path to regenerate the complete token table
before saving the used rows.

### Rebuilding the arithmetic observer

Use the host helper above and the matching Android libraries. The
`prepare` step creates a private subdirectory with hard links to the
verified model and libraries and writes the revised `phase.c` there.
It requires the original `binding-phase` failure files, `binding-ribbon`
records and `transfer-final` inputs. Run it once in a fresh `LAB`.

```bash
set -eu
A="$LAB/android/bin"
android_probe() {
    out=$1
    shift
    "$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android33-clang" \
        -std=c11 -Wall -Wextra -Werror -O2 -UNDEBUG -march=armv8.2-a+dotprod+fp16 \
        -I"$S" -Iresearch/llama.cpp/include -Iresearch/llama.cpp/ggml/include "$@" \
        -L"$A" -lllama -lggml -lggml-base -lggml-cpu -lm -o "$out"
}
android_probe "$A/ribbon" "$S/ribbon.c"
android_probe "$A/phase" "$S/phase.c"
python3 -IB "$S/rounding.py" prepare "$LAB"
src="$LAB/rounding/phase.c"
host_probe rounding/phase -O2 -I"$S" "$src"
host_probe rounding/phase-san -O1 -g -fsanitize=address,undefined \
    -fno-sanitize-recover=all -I"$S" "$src"
android_probe "$LAB/rounding/android/bin/phase" "$src"
```

The arithmetic binary is named `ribbon` only in the isolated staging
directory to reuse the guarded handset runner. Its digest must match
the new `android/bin/phase`. For a new visit in a separate copy, each
collector takes `freeze "$LAB"` and `run "$LAB" "$SERIAL"`. A visit
requires the same explicit device authorization and the original helper
and imports. The replacement probe uses `rounding/phase-stage/owner.json`
for recovery. Never overwrite an existing freeze, run or ownership file.

### Rebuilding the longer comparisons

Use the previous `host_probe` and `android_probe` helpers. The two
scalar probes use private subdirectories. Their preparation steps
extract the frozen rotation observer and, for the last probe, the
short-cache attention routine. They also verify the original model
and library hashes. Use the same `LAB` argument for each preparation,
freeze and run. The collectors manage the private subdirectories.

```bash
set -eu
host_probe tables -O2 -ffp-contract=off "$S/tables.c"
host_probe tables-san -O1 -g -ffp-contract=off -fsanitize=address,undefined \
    -fno-sanitize-recover=all "$S/tables.c"
android_probe "$A/tables" -ffp-contract=off "$S/tables.c"
for probe in exponents tail; do
    python3 -IB "$S/$probe.py" prepare "$LAB"
    dir=$probe
    if test "$probe" = exponents; then dir=exponential; fi
    host_probe "$dir/tables" -O2 -I"$S" -I"$LAB/$dir" -ffp-contract=off "$S/$probe.c"
    host_probe "$dir/tables-san" -O1 -g -I"$S" -I"$LAB/$dir" -ffp-contract=off \
        -fsanitize=address,undefined -fno-sanitize-recover=all "$S/$probe.c"
    android_probe "$LAB/$dir/android/bin/tables" -I"$LAB/$dir" -ffp-contract=off "$S/$probe.c"
done
```

For an authorized new measurement use `tables.py`, `exponents.py` or
`tail.py` with `freeze "$LAB"` followed by `run "$LAB" "$SERIAL"`.
Each uses the `tables` executable name within its own lab. The first
stages the M4 rotation table as `angles.bin`; the other two use that
filename for the scalar lookup. No model states or samples are sent
in the lookup. Each later protocol requires the archived parent records.
