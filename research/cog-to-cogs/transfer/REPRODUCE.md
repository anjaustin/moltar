# Replay the expanded reader tests

Use Python 3.9 or later with assertions enabled. Run the compact checks
from the project root. They read [sealed replies](answers.jsonl), token
pieces and the case-specific grades. No inference, downloads or device
access are involved.

```bash
set -eu
S=research/cog-to-cogs/transfer
python3 -IB "$S/recount.py"
python3 -IB -m unittest discover -s "$S"
```

The unit tests check all 245 cases per device, including source IDs,
withheld drafts, the independent Portugal request and 16 mutations.
Tests requiring the raw observations skip without the local records.
`make check` also builds `fact-tool` and runs `test_repeat.py` on the
first 200 frozen inputs without the local records. It compares the first
answer with repeats both immediately and after `Thanks!` in both passage
orders, including the exact citation mask. The current reader
defers on case 86 because the affirmative bulletin omits the destination.
The archived reader approved it. A separate test names Vale or Oslo and
checks both matching and swapped destinations. The adapter below checks
the historical difference explicitly and requires exact agreement on
the other 244 cases.
On the separate 120-request diagnostic, cases 103, 111 and 119 still
defer with no citations. The reader now recognizes those questions and
reports `source` for the unmatched evidence. The diagnostic checks the
original and current explanations separately.

## External role and type controls

Run from the project root with Python 3.12. These optional inputs are
independent of `make check`. The [audit](role_audit.py) verifies all
three file digests before using them and compares the checked-in tool
dictionary with the WordNet noun hierarchy. The first two downloads
are data from [HANS](https://github.com/tommccoy1/hans) and
[Princeton WordNet 3.0](https://wordnet.princeton.edu/), distributed
by NLTK. The last is the category table from
[THINGS-data](https://github.com/ViCCo-Group/THINGS-data).

```bash
set -eu
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-roles.XXXXXXXX")
S=research/cog-to-cogs/transfer/role_audit.py
BASE=https://raw.githubusercontent.com
curl -fLsS "$BASE/tommccoy1/hans/7299f6f657089ce06a0f98e7e81f8d0f5b7741ce/heuristics_evaluation_set.txt" -o "$D/hans.tsv"
curl -fLsS "$BASE/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip" -o "$D/wordnet.zip"
curl -fLsS "$BASE/ViCCo-Group/THINGS-data/5e0eccac51eac78b57045f5b90b4f53814f56c32/MRI/data/Categories_final_20200131.tsv" -o "$D/categories.tsv"
make -C research/evidence OUT="$D/bin" all
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$D/bin" "$D/bin/fact-tool"
python3 -IBS "$S" "$D/hans.tsv" --bin "$D/bin" \
  --wordnet "$D/wordnet.zip" --things "$D/categories.tsv"
```

For the aligned replay, use the [pinned encoder](../../../README.md#checkpoints)
and native host build. The adapter checks both the ordered TSV and the
original M4 CPU vector digest to prevent pairing text with the wrong
features. Another runtime can give different vectors. The recorded
`vectors.tsv` is also in the local role evidence archive.

```bash
make host
make -C research/colbert pairs
python3 -IBS "$S" "$D/hans.tsv" --pairs > "$D/pairs.tsv"
LLAMA_ARG_N_GPU_LAYERS=0 research/colbert/build/evidence_pairs \
  "${MOLTAR_DATA_DIR:-data}/LFM2-ColBERT-350M-Q4_0.gguf" \
  < "$D/pairs.tsv" > "$D/vectors.tsv"
python3 -IBS "$S" "$D/hans.tsv" --bin "$D/bin" --aligned "$D/vectors.tsv" \
  --wordnet "$D/wordnet.zip" --things "$D/categories.tsv"
```

The last command reports the [counts](README.md#roles-and-tool-names)
and decision digest `36da1cdc4faa302e61e6899209ebaa0ef4539d136a7d5a432e676daea8e50aa6`.
`select` measures passage selection. `supported` measures the reader's
answer and citation. Check the supported and unsupported groups separately.

## Verify the role evidence offline

The local `role-evidence.zip` is separate from the earlier repeat archive.
It contains the source patch, build digests, CPU vectors, decision records,
live replies, saved V3 bytes, handset snapshots and test logs. The external
corpora, checkpoints, NDK and compiled binaries are omitted.

```bash
set -eu
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-role-check.XXXXXXXX")
(cd build/cog-to-cogs && shasum -a 256 -c role-evidence.zip.sha256)
unzip -q build/cog-to-cogs/role-evidence.zip -d "$D"
python3 -IBS "$D/recount_roles.py"
```

The recount checks the extracted inventory, compares the original,
first-pass and revised results, and verifies device agreement and cleanup.
`phone/cleanup.json` records the initial listing mismatch.
`phone/postcheck.json` and `phone/final-state.json` preserve the two
subsequent checks. `source/changes.diff` applies to the parent in
`builds.json` and includes the earlier remediation.

## Current host with both models

For an opt-in delivery check, use the [pinned checkpoints](../../../README.md#checkpoints)
and the original `build/cog-to-cogs/transfer/{indexes.json,inputs/}` from
the archive below. Run from the current checkout:

```bash
make host
python3 -IBS research/cog-to-cogs/transfer/live_repeat.py --cli
```

`--models DIR` overrides `MOLTAR_DATA_DIR` (default `data`); `--host DIR`
selects a separate built checkout. The replay verifies both model hashes,
the ledger and a disposable copy of the index files. It uses two CPU
threads and 3,072 context positions. For all 200 panel questions and
45 additional cases, it checks the strict JSON reply, saves and reloads
V3, then repeats over the streaming API. Both turns must finish, cite
the same evidence and save the same answer. The five cases with prior
history start from a copy of the original session. The draft may change
between turns, so a `keep` can become a `replace` or vice versa. `--cli`
adds two separate CLI processes per question and checks the decision,
citations and exact session bytes against HTTP. Omit it for the HTTP
checks alone.

The replay expects historical agreement on every case except 86, which
must defer without citations. It never changes the original grades.

## Verify the four-panel replay

The local `delivery-regression-evidence.zip` covers the
[current delivery checks](README.md#current-delivery-checks). Run from
the repository root with assertions enabled. This offline recount
requires no checkpoints, device, network or original index directories.
The ZIP has 1,207 entries, 1,610,444 bytes and SHA-256
`3f56b42d34da791a4dba9717aaeac047015a8ebe515514b4b4b2f36a02248793`.

```bash
set -eu
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-regression.XXXXXXXX")
(cd build/cog-to-cogs && shasum -a 256 -c delivery-regression-evidence.zip.sha256)
unzip -q build/cog-to-cogs/delivery-regression-evidence.zip -d "$D"
python3 -IBS "$D/recount_delivery.py"
python3 -IBS "$D/ledgers/draft_recount.py"
```

The archive contains both release captures and the original collectors.
Use `recount_delivery.py` for scoring. It checks the extracted inventory,
rebuilds the previous and current source manifests, maps the three
archived index manifests to the staged files and reads each saved V3
conversation. It checks the 22 new embeddings against the handset
cleanup receipt and each device against its own ledger. The second
script separately recounts the [archived drafts](../README.md#when-the-evidence-changes).
Cases 0–99 are verification, 100–199 coverage and 200–444 transfer. The only
expected historical difference is 286 (mixed 86). Controls 500–506
use strict verification; 507–510 use ordinary chat. The collector
mistakenly required both passages as citations for 505. The recount
requires just the named bulletin on each turn, including the CLI.

`release-repeat.json` is a summary of the separate host repeat test.
The host and phone directories contain the individual HTTP observations
from the four-panel replay. `ordinary-release/` holds a separate 44-case
host test with archived reply hashes and judgments. `ordinary-recall.json`
records selected turns and complete replies from a separate CLI session
test. The recount compares the default checkout and isolated host builds
using `check-model-current.log` and `models-release.log`. Their chat
results, ranked IDs and scores must match. The frontend executables
have different file hashes; their compiled code sections matched.

The before/after probes in `audit/` use fixed model outputs.
The optional `audit/check_threads.py` builds a server
with ThreadSanitizer. Run that script from a checkout with the pinned
llama.cpp headers and a compiler supporting `-fsanitize=thread`.
For fresh host inference use the
[first two panels](../coverage/REPRODUCE.md#current-host-with-both-models)
and [transfer replay](#current-host-with-both-models).

## Check the earlier repeat records offline

The earlier `remediation-evidence.zip` under `build/cog-to-cogs/` contains
the host and Motorola recordings, the source patch, test logs and a
standalone recount. Use a new directory, with Python assertions enabled:

```bash
set -eu
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-delivery.XXXXXXXX")
(cd build/cog-to-cogs && shasum -a 256 -c remediation-evidence.zip.sha256)
unzip -q build/cog-to-cogs/remediation-evidence.zip -d "$D"
python3 -IBS "$D/recount_delivery.py"
```

The recount verifies both inventories, reads the V3 turns, compares
replies and citations, and recomputes handset medians from request times.
`final/summary.json` separates strict delivery from guarded passage
selection. `motorola-and-host.zip` preserves the earlier partial run.
`source/builds.json` identifies the parent revision for `changes.diff`.
The two checkpoints and the original transfer indexes remain separate.

## Archived observations

Verify `build/cog-to-cogs/transfer-evidence.zip` against its `.sha256`
companion before extracting it into an empty directory. Run the following
inside `moltar-transfer/`. The top level holds the revised sources.
`transfer-source/` under `build/cog-to-cogs/` holds the first expansion
and `transfer-prior/` the source manifest and files from the previous
inventory study. The first collector must run from its own source path
with the records supplied as an argument. Its source check deliberately
rejects the revised reader.

```bash
set -eu
S=research/cog-to-cogs/transfer
R=build/cog-to-cogs
python3 -IB research/cog-to-cogs/archives.py transfer check
python3 -IB "$R/transfer-source/$S/trial.py" check "$R/transfer"
python3 -IB "$S/recount.py" raw
python3 -IB "$S/parity.py"
python3 -IB "$S/diagnostic.py"
python3 -IB "$S/delivery.py"
python3 -IB "$S/markers.py" check "$R/markers-before"
python3 -IB "$S/markers.py" check "$R/markers-after"
python3 -IB "$S/final.py" check
python3 -IB "$S/controls.py"
python3 -IB -m unittest discover -s "$S"
```

The initial trial contains 538 host and 293 Motorola requests. The
separate compatibility test adds 216 host CLI cases, two rankings per
indexed query and 245 unflagged requests. The revision contains 514
host and 269 Motorola requests. The checkers verify initial and revised
input manifests (1,438 and 1,486 files), raw timing boundaries, streamed
text, citations, saved V3 bytes and removal of 2,332 and 2,308 handset
files respectively plus the two owner markers. The original trial has
538 instrumented prompt/draft traces; the revision has 514. The frozen
reader sees only evidence and questions. Scorers read labels separately.

The [fallback audit](delivery.py) uses those sealed judgments and the
separate 120-question mixture. It groups the deferred requests by the
information visible to a decision rule. For each group the two choices
are to release every original draft in the group or none. It counts all
possible totals, checking the multiplicity against two raised to the
number of groups. A small exhaustive test compares this calculation
with the individual rules for every grading of four requests with
three distinct inputs. There is no fitted classifier in chat.

| File under `build/cog-to-cogs/` | SHA-256 |
|---|---|
| `reserved/reserve.lock` | `86fed45bb56979dfeef4f50477c366b5e4585d01af3d999466f5e14aa935c871` |
| `transfer/freeze.json` | `de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f` |
| `transfer/indexes.json` | `4364253299e8f034696e1582e71e8bba5a7658b1d1af3062885201146df72f1a` |
| `transfer/reviews.json` | `84e1ac6f862e61d7ec81c9be8c9a944f46b61612512c1e18bf88e523cbb2b2b2` |
| `transfer/records.lock` | `ca508ff657c765fd656bf2125b8eadb03fc7686d306b7cedd7dab34368157665` |
| `transfer-final/freeze.json` | `32a36bce3c7e0707e06223a25b1a2bbb4b0812d31348683e71664bc4c91c51a2` |
| `transfer-final/indexes.json` | `b505c1bfaf5647db9025deedb73aea18b40883e54f70f21973cffd2517d1b78c` |
| `transfer-final/records.lock` | `b8fef65f9bb93d1f2ed92de03fafced5cae999f113cce1495c7d5f31fe178749` |
| `transfer-checks/SHA256SUMS` | `d1837044c4ed67309f5218b16e49ec763b86f2429b2e0adaf32130a46e8cf2eb` |

[controls.py](controls.py) pins the other record locks and compares
release and sanitizer reports, excluding timing for retrieval. The
pre-expansion server and ranker were rebuilt in the same lab. Their
identities are in `transfer/freeze.json` and `transfer-parity/freeze.json`.
These were new compilations from the earlier sources.

## Rebuild the reader without either model

From the expanded archive or checkout with the local records, write
outputs outside the extraction. The original `verification/regression.py`
has expectations for the first grammar. The [current adapter](regression.py)
reuses the older bus, inventory and tour checks, then verifies the later
panels against their own saved results.

```bash
set -eu
S=research/cog-to-cogs/transfer
R=build/cog-to-cogs
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-reader.XXXXXXXX")
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
    OUT="$D" "$D/test_facts" "$D/fact-tool"
"$D/test_facts"
cc -std=c11 -Wall -Wextra -Werror -O2 "$S/stories.c" research/memory/facts.c -o "$D/stories"
"$D/stories" < "$R/transfer/inputs/stories.tsv" > "$D/test.tsv"
cmp "$D/test.tsv" "$R/transfer-final/phone.tsv"
python3 -IB "$S/regression.py" "$D/fact-tool"
```

The first adapter run passed five passages and all 16 saved user turns
to the 16-source tool for a trial 2 cabin question. Its size assertion
stopped the test. The corrected replay takes the actual `history_ids`
and `passage_ids` of that prompt. For the two oversized standalone
cases in the new trial (228 and 234), the collector explicitly retains
one copy of an identical passage. The live requests used the entire
index and tested the different omission policies. Neither issue required
rerunning a model response.

## Independent datasets

The reserved stories and 100-case sample are included. To regenerate
the selection from the original data, compare training overlap, score
all other tasks and check both exploratory extractors, use the following
downloads in a separate directory. Each program checks the original
dataset digest. The [results and attribution](README.md#testing-outside-those-panels)
distinguish exposed, held-out and synthesized cases.

```bash
set -eu
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-datasets.XXXXXXXX")
curl -fL https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz -o "$D/babi.tar.gz"
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o "$D/dev-v2.0.json"
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json -o "$D/train-v2.0.json"
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json -o "$D/dev-v1.1.json"
S=research/cog-to-cogs/transfer
R=build/cog-to-cogs
python3 -IB "$S/reserve.py" check "$D/babi.tar.gz" "$R/reserved"
python3 -IB "$S/recount.py" split "$D/babi.tar.gz"
python3 -IB "$S/extend.py" check "$R/extended" "$D/babi.tar.gz"
python3 -IB "$S/prose.py" check "$R/prose" "$D/dev-v2.0.json"
python3 -IB "$S/frames.py" check "$R/frames" "$D/dev-v2.0.json"
python3 -IB "$S/clauses.py" check "$D/dev-v2.0.json" "$D/train-v2.0.json"
python3 -IB "$S/copy_test.py" check "$D/dev-v2.0.json"
python3 -IB "$S/consistency.py" check "$D/dev-v2.0.json" "$D/train-v2.0.json"
python3 -IB "$S/years.py" check "$D"
python3 -IB "$S/year_audit.py" "$D"
```

The [label audit](consistency.py) verifies all duplicate groups, including
their IDs and question and paragraph digests. Its first pass tried the
C batch serializer on training and hit the 8,192-byte line check. One
training input exceeds that format. The audit now counts it and keeps its
full text. The Python extractors saw the whole training split. All
development inputs fit the batch format. Replacing tab and line separators
by spaces merges no distinct question/paragraph pairs in either split.
The audit output SHA-256 is
`e87f5a3596500dca79ca6f08255820962b91b009ba648ec9e1ea0ce3895cb32b`.

The [quote test](COPY.md) selected 50 of 1,204 eligible paragraphs.
The first input preflight found eight line breaks in one selected
paragraph. Length-prefixed transport preserved them. The archive
includes the 100 original prompts, 21 changes and two sanitizer
controls as token IDs, the associated 3,035 vocabulary pieces and
the original dataset digest. The freeze is
`835ccf2e038ed0fe630fa94fa9f7f3f034b1f49b3b9fe2fc6fbf928da5e47234`
and the records lock is
`361e6e93132713fe4b575a890f23b8e12cb10be9ac49a760bf8e54a59e504290`.
`copy_test.py check` reselects the cases, reconstructs every request,
checks the edits, UTF-8, completion and answers, and recomputes all four
sets of results. For a new run build [copy_probe.c](copy_probe.c) as
`copy-probe` and `copy-san` with the same options as the [host
diagnostics](../binding/REPRODUCE.md#rebuild-the-diagnostics).
In a separate copy without `build/cog-to-cogs/quotes`, use
`copy_test.py freeze "$D/dev-v2.0.json" "$LAB"` then `copy_test.py run`
with the same arguments. This comparison requires the original host
libraries, vocabulary reader and pinned generation checkpoint.

The [year comparison](YEARS.md) used the same binaries. SQuAD 1.1
development has SHA-256
`95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9`.
The year study's freeze is
`848aade9d3e4e1e538057ea06edeaa5b7f09fe27a5724f663e55d5a1ffedd1b6`;
its record lock is
`4dd653f9056c0584fe366df821f545232fbcbd230056d6f96955f9847d1b3784`.
Replay reconstructs the disjoint set, 50 same-paragraph pairs, date
proposals, 238 prompts and complete model answers using 6,331 vocabulary
pieces, and four sanitizer controls. `year_audit.py` counts the questions
that have a passing answer anywhere among those recorded proposals.
Use `years.py freeze "$D" "$LAB"` followed by `years.py run` with both
arguments only in a new copy without `build/cog-to-cogs/years`.

## New collection

Use a separate copy of the project at parent
`58ff4ee09684cf487049abfe9b268a8e9b1f99a1`, with the pinned submodule,
the two verified GGUFs and the original study 8 helper and imports. Overlay
the desired source snapshot, including its `reserved/` records. Restore
all native directories from that snapshot before building; the freeze
enumerates their C sources and headers. Follow the [native build
procedure](../verification/REPRODUCE.md#new-measurements) through both
host and Android builds. Use the `transfer-prior/` native sources for the
baseline server and ranker. Build `stories.c` with `facts.c` for both
platforms. `LAB`, `B`, `A` and `ANDROID_NDK` refer to that build. Use
a new output path, never a sealed directory.

```bash
set -eu
S=research/cog-to-cogs/transfer
R="$LAB/expanded"
cc -std=c11 -O2 "$S/stories.c" research/memory/facts.c -o "$B/stories"
"$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android33-clang" \
  -std=c11 -O2 -march=armv8.2-a+dotprod+fp16 "$S/stories.c" research/memory/facts.c -o "$A/stories"
python3 -IB "$S/trial.py" freeze "$R" "$LAB"
python3 -IB "$S/trial.py" prepare "$R" "$LAB"
python3 -IB "$S/trial.py" host "$R" "$LAB"
```

Only with authorization for the matching handset and `SERIAL` set, use
`trial.py phone "$R" "$LAB" "$SERIAL"`. Preserve owner and receipt files
on any interruption. Verify cleanup before starting another handset run.
Run `trial.py audit "$R"` then `trial.py review "$R"`. Review every blank
grade against the [rubric](../verification/PROTOCOL.md), then run
`trial.py seal "$R"` and `trial.py check "$R"`. A changed draft requires
its own judgment. The subsequent scripts pin these particular historical
locks. A new comparison needs separate protocols and input identities;
overwriting these locks would destroy the controls.
