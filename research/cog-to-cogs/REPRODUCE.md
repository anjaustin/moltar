# Reproduce the Cog to Cogs experiments

Start at the repository root. Use Python 3.9 or later without `-O`: the checks use assertions to reject mismatches. The [product overview](../../COG_TO_COGS.md) explains the examples, and [Performance](../../PERFORMANCE.md#cog-to-cogs) separates answer counts from timing measurements.

## Check the reported decisions without a model

The small ledgers in this directory contain the inputs, replies and decisions behind the [research log](README.md#research-log). For example, this recounts the errors that would reach a user on fallback and the outcome of requiring both bus comparisons to agree:

```bash
python3 -IB - <<'PY'
from collections import Counter
import json
from pathlib import Path

def rows(name):
    path = Path("research/cog-to-cogs") / name
    return [json.loads(line) for line in path.read_bytes().splitlines()]

fallback = [r for r in rows("natural.jsonl") if r["action"] == "defer"]
assert all(r["answers"]["model"] == r["answers"]["combined"] for r in fallback)
assert Counter(r["grades"]["combined"] for r in fallback) == {"S": 39, "C": 49}

def agreement(row):
    a, b = (row[k]["runtime"]["change"] for k in ("key_ab", "key_ba"))
    if a > 0 and b > 0:
        return "correct"
    if a < 0 and b < 0:
        return "reversed"
    return "withheld"

assert Counter(map(agreement, rows("orientation/pairs.jsonl"))) == {
    "correct": 1, "reversed": 4, "withheld": 11
}
print("PASS: 88 draft fallbacks and 16 schedule pairs")
PY
```

`S` and `C` are the [locked whole-answer grades](NATURAL.md#grading). In each [bus pair](orientation/README.md#all-16-comparisons-in-each-wording), M moves from earlier to later than K. A positive change in the K-minus-M margin gives the correct order. This check reuses saved judgments and scores. The [next series](relations/REPRODUCE.md) varies both times, checks transfers of internal states and tests the association of times with buses on the Motorola. Run the test directories separately to include the controls for each study:

```bash
S=research/cog-to-cogs
python3 -IB "$S/relations/audit.py"
python3 -IB "$S/challenge/recount_challenge.py"
for suite in "$S" "$S/bedrock" "$S/slots" "$S/june" "$S/july" "$S/language" "$S/orientation" "$S/relations" "$S/challenge" "$S/verification" "$S/coverage" "$S/transfer" "$S/binding" "$S/semantic" "$S/semantic/identity" "$S/semantic/context" "$S/semantic/redteam" "$S/semantic/fidelity" "$S/semantic/feedback" "$S/generation" "$S/retention" "$S/correction" "$S/pathways" "$S/memory_len" "$S/deep_sea" "$S/bsuite_redteam" "$S/predictive_audit"; do
    python3 -IB -m unittest discover -s "$suite" || exit 1
done
```

Use the full checkout for the tests: the transport checks import [the HTTP measurement client](../memory/bench_http.py). Without `build/cog-to-cogs/orientation/results.json`, the historical bus summary corruption test skips. Full-record checks also require the corresponding extracted observations. No command above runs inference or contacts the phone.

## Engineering after study 27

The [verification trial](verification/REPRODUCE.md) adds live retrieval, recalled user statements, an opt-in source check and paired HTTP measurements. The [coverage follow-up](coverage/REPRODUCE.md) tests the sixth document and inconsistent inventory reports. Each has separate source and review locks. The [partial-count regression](coverage/limits/README.md#reproduction) tests a later fix separately. Use the original archived sources to replay each older study after changes to shared chat.

The final host [real-model checks](../../README.md#real-model-tests) included browser and stress tests in both optimized and ASan/UBSan builds. Their JSON reports matched byte for byte. Each run handled 528 stress requests with 256 saved turns, 272 conflicts, 33 snapshots and a restart. The long replies reached the model's end token after 1,683 and 724 tokens. The retrieval regression recorded 17/20, 30/32 and 8/8 at rank one and all 60 in the top five. The local `build/cog-to-cogs/engineering-checks/` directory retains the reports, `make check` pass lines and a `SHA256SUMS` file tied to the final build freeze. Check those files from that directory with `shasum -a 256 -c SHA256SUMS`.

To verify the compact supplements from the checkout without the local archives:

```bash
python3 -IB research/cog-to-cogs/coverage/limits/trace.py
python3 -IB research/cog-to-cogs/coverage/threads/table.py
python3 -IB research/cog-to-cogs/transfer/recount.py
python3 -IBS research/cog-to-cogs/draft_recount.py
python3 -IB research/cog-to-cogs/binding/clock_trace.py
python3 -IB research/cog-to-cogs/binding/order.py
python3 -IB research/cog-to-cogs/semantic/audit.py
```

## Verify the archived evidence

The raw recordings and ZIPs are local under `build/cog-to-cogs/`, outside version control. Verify each ZIP against its neighboring `.sha256` before extraction. **Use the sources and documentation in the extraction for historical manifest checks.** Some manifests include the README and other branch documents as they were at collection time. Running an old manifest check against the evolving checkout can report a documentation mismatch.

| Studies | Archive names before `-evidence.zip` | Extraction and checks |
|---|---|---|
| 1–4 | `p0` | [Original measurements](#verify-the-original-measurements-offline) |
| 5–7 | `facts`, `redfacts`, `remedy` | Separate roots for [requested facts](#requested-facts-and-live-stopping), [red team](#red-team-checks) and [repair](#complete-answer-repair) |
| 8 | `natural` | [Natural completion, transfer, HTTP and handset records](#natural-completion) |
| 9–10 | `manifold` | [Evidence dependence and follow-ups](#evidence-dependence) |
| 11–14 | `bedrock` | [Base extraction for the computational studies](bedrock/REPRODUCE.md) |
| 15–18 | `slots`, `june`, `july`, `orientation` | Add to that same base, in order: [names](slots/REPRODUCE.md), [June](june/REPRODUCE.md), [July](july/REPRODUCE.md), [buses and cross-study counts](orientation/REPRODUCE.md) |
| 19–23 | `relations` | [Independent extraction](relations/REPRODUCE.md) under `moltar-relations/`: two times, first-position scores, activation exchanges, Motorola and new wording |
| 24–27 | `challenge` | [Red-team extraction](challenge/REPRODUCE.md) under `moltar-challenge/`: corrections, option order, hour and minute substitutions, three departures and Motorola |
| Engineering trial 1 | `verification` | [First reader and six-document control](verification/REPRODUCE.md) |
| Engineering trial 2 | `coverage` | [Larger checked snapshot and release comparisons](coverage/REPRODUCE.md) |
| Inventory regression | `coverage-limits` | [Partial reports, phone and host controls](coverage/limits/README.md#reproduction) |
| Phone timing control | `coverage-threads` | [Two and three threads on the same cabin requests](coverage/threads/README.md#reproduction) |
| Mixed questions and stories | `transfer` | [Original, expanded and hardened sources, delivery, external tests](transfer/REPRODUCE.md) |
| Repeated questions and unit checks | `remediation` | [Host and handset delivery records, V3 sessions and offline recount](transfer/REPRODUCE.md#check-the-earlier-repeat-records-offline) |
| Roles and tool categories | `role` | [CPU vectors, decisions, host and phone checks](transfer/REPRODUCE.md#verify-the-role-evidence-offline) |
| Four panels and new delivery controls | `delivery-regression` | [Release replies, source manifests, handset cleanup and ordinary count results](transfer/REPRODUCE.md#verify-the-four-panel-replay) |
| Subject binding | `binding` | [Decision, cache, feedback, order controls and cross-device arithmetic](binding/REPRODUCE.md) |
| Semantic memory | `semantic` | [Three frozen readers, event audits, device records and replay](semantic/REPRODUCE.md) |
| Event identity | `semantic-identity` | [Equal facts, changed meanings, table alignment and replay](semantic/identity/REPRODUCE.md) |
| Conclusion relevance | `semantic-context` | [Review saved conclusions against changed evidence](semantic/context/REPRODUCE.md) |
| Adversarial review | `semantic-red` | [Shared reading errors, scope boundaries, failed writes and prose](semantic/redteam/REPRODUCE.md) |

The subsequent [information bounds](semantic/fidelity/README.md#reproduce-the-analysis) use the sealed `semantic-red` archive from the current checkout. They also support local reconstruction without the archive.

The [feedback analysis](semantic/feedback/AUDIT.md) uses one controlled phase of that same archive. It compares fixed and adaptive observations, audits the feedback channel and reproduces the results locally without a phone.

The [generative model](generation/EVIDENCE.md) uses the archived cellular simulator in the repository. Its two score replay tests additionally require the original `bedrock-evidence.zip` and skip if it is absent. The word model runs without the ZIP.

The [retention and learning comparison](retention/AUDIT.md) uses the same simulator to test a fixed circuit, different orders of identical lessons and a larger class of teachers. It requires no model, archive or device.

The [correction experiment](correction/AUDIT.md) preserves the original four-stage counter, learns the consequences of pulses from probes, and checks routing and transfer under hidden wiring. The original executable runs from the repository root. All checks are offline.

The [cellular routing experiment](pathways/AUDIT.md) moves those decisions into switching rectangles. Its Python suite includes a separate trace calculation and checks the exported clock schedules. For the separate C11 replay of all 57,344 intact trials, run `python3 -IBS research/cog-to-cogs/pathways/replay_clock.py` with `cc` available.

The [public Memory Chain length experiment](memory_len/README.md#reproduction) uses a fresh eight-site circuit. The offline tests reproduce all 92 trace digests and scores from the recorded signs. A live rerun needs the pinned DeepMind bsuite checkout and a separate Python 3.12 environment.

The [deterministic Deep Sea experiment](deep_sea/README.md#reproduction) tests communication between location specialists. The offline tests reconstruct the five sweeps and 21 single-report interventions. The live runner uses a separate Python 3.11 environment to preserve compatibility with the upstream scorer. A C11 clock can replay both sides of every intervention from the raw recordings.

The [feedback red team](bsuite_redteam/README.md#reproduction) tests missing and misdirected feedback, checks a separate circuit that requires confirmation and corrupts disposable copies of the logs. Both public recounts now require the shared [integrity checks](bsuite_audit.py) in this directory.

The [hidden-consequence](hidden-consequence/README.md) and [state discovery](state-discovery/README.md) experiments preserved their original locks, outputs and two interpreter receipts. Run `python3.12 -IBS research/cog-to-cogs/replay_predictive.py` with a locked interpreter. It reconstructs the original paths in temporary storage, runs both comparisons, recounts and signal checks, and compares every output byte. No previous `build/` files are needed.

To check the [33 original inputs and records](predictive.sha256) without a locked executable, use `python3 -IBS research/cog-to-cogs/replay_predictive.py --check`. The [predictive audit](predictive_audit/README.md#reproduction) tests complete observation trees, counts alternative minimum machines and changes each lesson separately. It has its own results and reproduction commands.

The [application and device audit](predictive_audit/ENGINEERING.md#recheck-the-evidence) covers the separate host and handset regressions after `c10d500`. Its summaries are in Git. Recounting those measurements requires the local recordings.

**Correction to the [sealed engineering record](predictive_audit/ENGINEERING.md#L141):** 13 of the 16 additional decisions differed from trial 1. Eleven became supported replacements, one became a conflict qualification and one a missing-information qualification. Three retained the source deferral. See the [case-by-case regression](verification/test_reader.py#L35). The original record and its checksum are preserved together.

The [language and order experiments](language/AUDIT.md) use the archived switch simulator and five local text files. `python3 -IBS -m unittest discover -s research/cog-to-cogs/language -v` regenerates the complete recording and checks both studies in a fresh directory. No model, handset or previous build is needed.

[WikiText-2 training](wikitext/README.md#reproduce-training-in-a-new-directory) uses pinned Hugging Face data. The [checkpoint audit](wikitext/redteam/README.md#reproduction) requires the original local archive. The [nine-switch write controller](write-control/README.md) runs with the standard library alone.

The [controlled-write WikiText run](plasticity/README.md#reproduce) trains both learners from blank in a C++17 switch simulation. Python replays their decisions from the observed records and checks each frozen checkpoint. The original validation recordings are required for the paired comparison.

The [delayed responses](consequences/README.md#reproduce), [learned attention](consequences/attention/README.md#reproduce) and [row-end write schedule](consequences/attention/consolidation/README.md#reproduce) have separate training locks, paired results and verified archives. Their scoring commands require the referenced original runs, including validation receipts. Each uses the same raw WikiText prompts and preserves all cycle failures.

The [self-taught readout rule](meta-plasticity/README.md#reproduce) compiles its selection and credit circuits from the archived switch pairs, checks them on the tick simulator, trains seven arms from blank in a C++17 simulation and seals them before one validation pass. A separate Python rebuild must reproduce every committed answer and every stored record of the four full arms. Its scoring requires the controlled-write run's validation recording, because a fabric with every score at zero must repeat that reader decision for decision.

For the proposal counts referenced by the [sealed plan](meta-plasticity/PLAN.md), use [the published replay](meta-plasticity/proposals.json). The plan retains its original link to a local `counts.json`. The replay reproduces its measurements and example with the public script's path and hash.

The [carried document state](meta-plasticity/document/README.md#reproduce) adds pairs and challenges for the 16 most recent distinct document units to the same fabric. It trains ten arms, requires the earlier seven saved states to match byte for byte, scores six arms once, and independently rebuilds the 2,000-row document-prefix arm. Its topic measure and generative gap use the recorded validation prompts and responses; the script requires both the earlier meta and plasticity recording directories.

The [separate memory and generation paths](meta-plasticity/document/rails/README.md#reproduce) read the two sealed document checkpoints. Six wiring choices isolate the first forecast, the origin of later cues and the ability to replace emitted choices. A separate replay recounts pair support from the training tape and checks the free responses and interventions inside each cycle.

The [probabilistic generator](probability/README.md#reproduce) trains two checkpoints from blank on the same tape. It needs the class-only document reader and the separated recordings for the handoff comparison. The recorder retains proved periodic failures, runs the five free readers with four fixed seeds, then scores literal validation continuations through END. A separate Python replay verifies the training commitments, probabilities, sampled choices and periods. The standalone generator takes a prompt without reading the evaluation data.

The [coherence audit](coherence/README.md#reproduce) reads the frozen training commitments, MEM counts and probabilistic recordings. The [set reader](sets/README.md#reproduce) trains a separate circuit from blank, then compares growing and frozen row scores against disconnected GEN. It requires the original rails and probability runs under their archived names. The replay checks both the forecasts committed before each training input and the draws from private histories.

The [hierarchy calculation](hierarchy/README.md#reproduce) reads the original training text and sealed set proposals. It checks the probability identities, matched contexts and first-hit timing at four scales. The recount uses a separate calculation with exclusive outcomes and reversed updates inside each row.

The [formation calculation](hierarchy/formation/README.md#reproduce) uses those same training observations and commitments. It rebuilds partitions in chronological blocks, checks the learned thresholds and compares all orders of the four objectives. A separate recount uses ordinary word sets to verify conditional word losses and the comparison of timing and choice.

The [integration calculation](integration/README.md#reproduce) reuses the frozen formation rules. It connects, disconnects and reverses the change in probability sent from set timing to word selection. The recount normalizes the proposed words directly.

The [dialogue experiment](integration/dialogue/README.md#reproduce) fits the broad reader on the full WikiText training tape and separately trains a new generator on Stanford CoQA. Freeze the compiled circuits and scorer, record all four seeds without the answer column, then reveal the reference replies for conditional scoring. Keep the raw data and checkpoints local.

The [direct answer experiment](integration/dialogue/direct/README.md#reproduce) trains two readers on CoQA with and without annotated evidence. It preserves the original timing error and replays the corrected feedback against the same nine conditions. The checks rebuild the attention weights, reproduce all reply files with explicit switch cells and measure which reference answers the available words could express.

The [minimum training experiment](integration/dialogue/direct/minimum/README.md#reproduce) uses the corrected reader. It checks one correction at a time, measures which two-turn lessons teach completion and compares training prefixes with the story order held fixed or reversed.

The [handset follow-up](integration/dialogue/direct/minimum/handset/README.md#reproduce) trains a blank reader on the Moto, separates attention and word selection, then reloads a checkpoint with no training vocabulary. The offline recount and feature traces use the preserved phone recordings.

The [history experiments](integration/dialogue/direct/minimum/handset/access/README.md#reproduce) restore access to first-turn votes, compare the current question with accumulated evidence on the Moto, and replay both histories separately with one-bit switches on the host.

The [frozen LFM2 experiments](lfm2/README.md#reproduce) connect the CoQA readers to the generator and ColBERT. Run `python3 -IBS research/cog-to-cogs/lfm2/recount.py` with Python 3.11+ for the portable comparison of complete replies, timing and whole-answer selection. Full capture verification needs the local model and evidence archives.

The original local archives use repository-relative paths. Each is under `build/cog-to-cogs/<run>/verified/`. Verify against these SHA-256 digests before extracting into a fresh directory:

| Run | Archive | Entries | SHA-256 |
|---|---|---:|---|
| `wikitext2-rails` | `wikitext2-rails.zip` | 169 | `66ec32d057aa11881f9e37a1211d3e2d37f49216cbe1db941414ef64b2c6099b` |
| `wikitext2-probability` | `wikitext2-probability.zip` | 126 | `3800d013cc14d4c5efe579b29363fd64743b4636a07b29e201fc7f16463dc5e8` |
| `wikitext2-sets` | `wikitext2-sets.zip` | 85 | `dd8d9d764c9ede75c0b023fddc1163157b8652885e2f68a15cb044048ddc8f8a` |

For live reader regressions, pair the [current adapter](transfer/REPRODUCE.md) with a freshly built `fact-tool`. The first [verification regression](verification/REPRODUCE.md) expects the original grammar and belongs with the archived sources. The [application audit](bsuite_redteam/ENGINEERING.md) records the distinction and the paired Mac and Motorola checks.

The five archives for studies 11–18 have disjoint paths under `moltar-bedrock/`. The checks read stored vectors and scores, compare duplicate records and audit candidate arithmetic. Recomputing every vocabulary score from the weights requires the [pinned generation checkpoint and runtime](bedrock/REPRODUCE.md#repeat-inference-in-a-fresh-lab). Recollecting the earlier retrieval experiments requires [both checkpoints](../../README.md#checkpoints) in `data/` and the pinned submodule initialized. The original host build used CMake and Ninja.

## Evidence dependence

For [study 9](MANIFOLD.md), use the host build in [natural completion](#natural-completion) through the encoder symlink. Skip the `natural.py` invocations. Keep the same `S`, `R`, `B`, `D` and `L` variables. Use an idle inference host. The first lock fixes the evaluation and fixtures; the second also fixes the [rules](MANIFOLD_SIGNALS.md), schedule, sources, binaries, libraries and model digests.

```bash
make -C research/memory -f Makefile -f ../cog-to-cogs/manifold.mk \
  OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" "$B/cog-manifold"
F="$R/manifold"
python3 -B "$S/manifold.py" design "$F"
python3 -B "$S/manifold.py" freeze "$F" --bin "$B" --data "$D" --libs "$L"
python3 -B "$S/manifold.py" collect "$F" --bin "$B" --data "$D" --libs "$L"
```

Only read `$F/reviews/1.json` for grading. Fill each `marks` with `S`, `C`, `C!` or `M` as specified in the [contract](MANIFOLD.md#synthesize--evaluation-contract). Run `python3 -B "$S/manifold.py" lock "$F"` once to seal the sheet and create the ledger and scores. The same command with `replay` in place of `lock` checks the recordings without inference. Each collection requires an empty run directory. Preserve failed attempts separately.

To include the [secondary diagnostic](ISOLATION.md), run `python3 -B "$S/isolation.py" freeze "$F"` after the primary freeze and before reading any results. After collection, **before grading**, run `python3 -B "$S/isolation.py" open "$F"` to create `$F/isolation/reviews/1.json`. Grade both sheets separately. Run `python3 -B "$S/isolation.py" lock "$F"` **before** the primary `lock` command above. This seals both sheets before reporting either comparison. `isolation.py replay` checks the secondary results. This addendum needs no extra model calls.

The [ledger](manifold.jsonl) lists the original answer in `draft`, the reversed-passage answer in `reverse` and the two single-passage replies in **rank order** in `singles`. `passages` indexes `docs` from zero. `minimum` and `mean_log` use text tokens only. `grade` applies exclusively to `draft`. `signals` describes offline decisions; the original CLI and HTTP sessions deliver the full unmodified answer. Run `python3 -IB -m unittest discover -s research/cog-to-cogs` for the model-free controls.

For the local evidence archive, check `manifold-evidence.zip.sha256` in `build/cog-to-cogs/` and extract the ZIP into a new directory. From the extracted `moltar-manifold` directory:

```bash
python3 -IB build/cog-to-cogs/manifold/verify.py
python3 -IB build/cog-to-cogs/manifold/independent.py
python3 -IB build/cog-to-cogs/distinction/independent.py
python3 -IB -m unittest discover -s research/cog-to-cogs
```

The two independent programs import only Python's standard library. They read V3 bytes, token pieces, client events, raw vectors and sealed marks, reimplement the checks and recount outcomes and timings. The second reader also solves the constructed prompts *after grading* to check the required relations. Both use the original English judgments.

## Lost distinctions

To use the [observer](DISTINCTION_RESULTS.md) on recorded text without any model, run this example from the repository root:

```bash
python3 -IB - <<'PY'
import sys
sys.path.insert(0, "research/cog-to-cogs")
from switch import construct, monitor
from conflict import minimum_errors

q = "Who is the courier?"
docs = ["The red badge belongs to Alice and the blue badge belongs to Bob.",
        "The courier wears the red badge."]
plan = construct(q, docs)
if plan is None:
    raise SystemExit("Unsupported relation; defer")
names, views = plan
for view in views:
    print(*view)
# Recorded replies in original, condition, assignment, both order.
answers = ["The courier is Bob."] * 4
result = monitor(names, answers)
print(result["checks"])
print(minimum_errors(names, result["values"]))
PY
```

The recorded example returns a bound of two. `construct` accepts only the [specified forms](SWITCH.md); for any other input a caller must defer. `monitor` reads the unique name in the final sentence. It cannot reliably interpret arbitrary claims or negation. The bound assumes a correct reading and two mutually exclusive, exhaustive choices. No answers are chosen or rewritten.

### Recollect the controlled runs

Prepare the [host tools](#evidence-dependence) through `cog-manifold`, using a **new** `$R`. These runs hold the evidence texts and order fixed. The original transfer prediction was sealed before reading the study 9 grades. A replication reuses that exact recorded test set: `--other` must point to the extracted `moltar-manifold/build/cog-to-cogs/manifold` directory or the corresponding original local recording. A new study 9 run has a different timestamp and will fail the digest check. The historical one-token comparisons also require the study 8 evidence ZIP. Both archives are local, outside version control.

```bash
make -C research/memory -f Makefile -f ../cog-to-cogs/distinction.mk \
  OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" \
  "$B/cog-distinction" "$B/cog-layers"
H="$R/distinction"
M="$PWD/build/cog-to-cogs/manifold"
python3 -B "$S/distinction.py" freeze "$H" --bin "$B" --data "$D" --libs "$L" \
  --archive build/cog-to-cogs/natural-evidence.zip --other "$M"
python3 -B "$S/distinction.py" collect "$H" --bin "$B" --data "$D" --libs "$L"
```

Grade only `$H/reviews/1.json` in key order as in [study 9](MANIFOLD.md), then run `python3 -B "$S/distinction.py" lock "$H" --other "$M"` once. `input.txt` contains prompt and prefix lengths followed by token IDs. `layers.f32` has 40 rows of 17 vectors of width 1,024, `logits.f32` has 40 rows of 65,536 raw scores. Use the byte order in `freeze.json`. `previous.json` retains the historical comparisons. No prefix replay is graded as a new answer.

The [switch](SWITCH.md) and [courier](COURIER.md) experiments have separate locks in subdirectories of `$H`. Use the same binaries. Run this block once with `E=switch`. After reviewing and sealing it, repeat with `E=courier`.

```bash
E=switch
python3 -B "$S/${E}_study.py" freeze "$H/$E" --bin "$B" --data "$D" --libs "$L"
python3 -B "$S/${E}_study.py" collect "$H/$E" --bin "$B" --data "$D" --libs "$L"
```

Grade only `$H/$E/reviews/1.json`, then run `python3 -B "$S/${E}_study.py" lock "$H/$E"` once. As in the earlier runs, `replay` in place of `lock` verifies a sealed collection without model access. Each view contains its own actual evidence. The ledgers [switch_results.jsonl](switch_results.jsonl) and [courier_results.jsonl](courier_results.jsonl) give the original prompt order; the sheets list texts in source ID order. Outputs are always in original, condition, assignment, both order. The [single-edit ledger](distinction.jsonl) gives the two passages in source ID order, ranked `[1,0]`. The fixed control runs reject changes to the historical prompt, predictions or V3 bytes. Runtime, architecture or thread differences can invalidate that exact replay.

## Natural completion

The [eighth study](NATURAL.md) uses production chat without an output budget. The locked previous archive supplies the historical controls. It is local evidence outside version control. The fresh transfer inputs and judgments are in [natural_pairs.jsonl](natural_pairs.jsonl) and [natural.jsonl](natural.jsonl).

```bash
set -e
S=research/cog-to-cogs
mkdir -p build
R=$(mktemp -d "$PWD/build/natural.XXXXXXXX")
B="$R/bin"
D="$PWD/data"
L="$R/runtime/bin"
test "$(git -C research/llama.cpp rev-parse HEAD)" = 2cce9fddb7064da34bf69a8539cebd8032713011
cmake -G Ninja -S research/llama.cpp -B "$R/runtime" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$R/runtime" --parallel 4 --target llama
make -C research/colbert OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" native
make -C research/memory OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" \
  agent server "$B/cog-natural"
ln -s "$D/LFM2-ColBERT-350M-Q4_0.gguf" "$B/"
python3 -B "$S/natural.py" freeze "$R/study" --bin "$B" --data "$D" \
  --archive build/cog-to-cogs/remedy-evidence.zip
python3 -B "$S/natural.py" collect "$R/study" --bin "$B" --data "$D"
```

Grade just `marks` in `$R/study/reviews/1.json` using the [whole-answer rubric](NATURAL.md#grading). Run `python3 -B "$S/natural.py" lock "$R/study"` once. `replay` in place of `lock` verifies a completed run without inference. Use `python3 -B -m unittest discover -s "$S"` for the model-free ledger tests.

For offline verification of the [reported run](NATURAL_RESULTS.md), check `build/cog-to-cogs/natural-evidence.zip.sha256` in its own directory and extract the ZIP into a new directory. From the extracted `moltar-natural` root run:

```bash
python3 -IB build/cog-to-cogs/natural/verify.py
python3 -IB build/cog-to-cogs/natural/independent.py
python3 -IB -m unittest discover -s research/cog-to-cogs
```

These checks need only Python. The second program reads the stored bytes and review sheet directly and recomputes the scores, timing medians, thread comparisons and device agreement. See the archive's `build/cog-to-cogs/natural/README.md` for the separate handset, thread-count and regression records. The original series and the follow-up controls have separate input locks.

## Historical sources

The remaining instructions cover studies 1–7. Their observers rely on the historical generation loop and the earlier `-n` argument. The sealed evidence archives contain the sources used for offline verification. To **recollect** those experiments, first prepare a disposable historical tree from the same pinned revision. The following commands leave the current checkout intact. Use an absolute `D` pointing at the checkpoints in the next block.

```bash
set -e
ROOT=$PWD
mkdir -p build
H=$(mktemp -d "$PWD/build/historical.XXXXXXXX")
git archive 9c641177c669e2f55d4047028c8cfe3e1f84d0f1 research/memory research/colbert \
  research/lcvdb research/evidence research/checkpoints.sh research/toolchain.mk | tar -xf - -C "$H"
cp -R research/cog-to-cogs "$H/research/"
ln -s "$ROOT/research/llama.cpp" "$H/research/llama.cpp"
printf '\ninclude ../cog-to-cogs/historical.mk\n' >> "$H/research/memory/Makefile"
cd "$H"
```

## Isolated host build

```bash
set -e
S=research/cog-to-cogs
mkdir -p build
R=$(mktemp -d "$PWD/build/cogs.XXXXXXXX")
B="$R/bin"
D="$ROOT/data"
L="$R/runtime/bin"
test "$(git -C research/llama.cpp rev-parse HEAD)" = 2cce9fddb7064da34bf69a8539cebd8032713011
cmake -G Ninja -S research/llama.cpp -B "$R/runtime" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build "$R/runtime" --parallel 4 --target llama
make -C research/colbert OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" native
make -C research/memory OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" \
  agent server "$B/cog-trace" "$B/cog-probe" "$B/cog-server"
ln -s "$D/LFM2-ColBERT-350M-Q4_0.gguf" "$B/"
python3 -B -m unittest discover -s "$S"
```

The generation model uses two CPU threads and zero GPU layers. The native encoder uses its default backend with `LLAMA_ARG_N_GPU_LAYERS` unset. For a CPU-only encoder control, repeat the collection in a fresh directory with `export LLAMA_ARG_N_GPU_LAYERS=0` in place of `unset` below. Keep other inference jobs idle when measuring latency.

## Collect and review

```bash
unset LLAMA_ARG_N_GPU_LAYERS
python3 -B "$S/study.py" --bin "$B" --data "$D" --out "$R/host"
python3 -B "$S/report.py" --host "$R/host" > "$R/review.json"
python3 -B "$S/study.py" --neighbors --bin "$B" --data "$D" --out "$R/neighbors"
python3 -B "$S/report.py" --neighbors --host "$R/neighbors" > "$R/review-neighbors.json"
python3 -B "$S/verb.py" --bin "$B" --data "$D" --out "$R/verb"
python3 -B "$S/verb.py" --out "$R/verb" > "$R/review-verb.json"
```

Collection refuses to reuse an output directory. Each index contains two separately ingested passages. Every case file includes the packed input, token IDs, hex-encoded token pieces, V3 bytes, stop events and clocks. Only the arm with the arithmetic note has a stock CLI equivalent. The verb experiment suppresses that note throughout.

Before replay, inspect just the three review files, each alongside its corresponding protocol ([initial](PROTOCOL.md), [neighbors](NEIGHBORS.md), [verb](VERB.md)). Change only `grade`, using `pass`, `wrong`, `missing`, `ambiguous` or `refusal`. Keys combine a zero-based case number with the SHA-256 of the UTF-8 reply. Identical answers to the same question and evidence receive one judgment even if both arms produced them. Each arm retains its own observation. Save the review hashes before viewing diagnostics.

## Replay, compare and measure HTTP

```bash
shasum -a 256 "$R"/review*.json > "$R/reviews.sha256"
python3 -B "$S/replay.py" --host "$R/host" --bin "$B" --data "$D" \
  --out "$R/probe" > "$R/scores.json"
python3 -B "$S/replay.py" --neighbors --host "$R/neighbors" --bin "$B" --data "$D" \
  --out "$R/prefixes" > "$R/prefix-scores.json"
python3 -B "$S/report.py" --host "$R/host" --reviews "$R/review.json" \
  --probe "$R/probe" > "$R/results.json"
python3 -B "$S/report.py" --neighbors --host "$R/neighbors" --reviews "$R/review-neighbors.json" \
  --probe "$R/prefixes" > "$R/neighbor-results.json"
python3 -B "$S/verb.py" --out "$R/verb" --reviews "$R/review-verb.json"
python3 -B "$S/transport.py" --host "$R/host" --bin "$B" --data "$D" --out "$R/http"
shasum -a 256 -c "$R/reviews.sha256"
```

Omit `--bin` and `--data` from replay and transport commands to check existing data offline. `report.py` can additionally read `--moto DIR` with the 12 Arch `N/0.json` records and a joint review file. Phone replication used the host-built Arch indices, the same checkpoints, NDK r27c, API 33, arm64-v8a, `armv8.2-a+dotprod+fp16` and `taskset c0` for the agent and observer. The phone ran its own query encoder.

`cog-probe` reads each recorded prompt once per context. The last prefix token is decoded with and without tensor callbacks. The executable stops if the two score arrays differ or if a complete candidate fails the single-token boundary check. Each row of `shapes.jsonl` describes one row of `logits.f32` and 17 consecutive vectors in `layers.f32`; byte order is in `metadata.json`. Numeric alternatives are looked up after decoding the prefix. They never enter the prompt. The fifth number in the neighbor replay is the unrelated count, excluded from the four-way competition.

`transport.py` uses fresh loopback servers and private sessions. It times the first chat after status and ticket requests on a reused connection. Each route gets a new server, alternating which route runs first by case. It checks the parsed result and saved bytes against the original run and verifies the assembled stream. The separately built `cog-server` also brackets the native call and sums time in the real streaming callback. Never subtract a different request's native time from an HTTP measurement.

## Prospective completion test

The [fourth protocol](COMPLETION.md) uses the same no-note verb tracer with a new set of questions. Its inputs are defined in [completion.py](completion.py). The collector records the shared build dependencies in `metadata.json` and the completion-specific sources in `completion-inputs.json`.

```bash
mkdir "$R/reviews"
python3 -B "$S/completion.py" --bin "$B" --data "$D" --out "$R/completion" \
  --reviews "$R/reviews" > "$R/collection.log"
python3 -B "$S/completion.py" --out "$R/completion" --reviews "$R/reviews" > "$R/next.json"
```

The second command names the next review batch on stderr. Read only `next.json`. Set each `grade` using the fourth protocol, save it under the indicated name (`reviews/1.json` first), record its SHA-256 and rerun the second command. Each batch adds one candidate ending to the current replies. When all candidates have been graded the command emits `summary` and `records` in place of a review sheet. Each record contains the observed candidate text, cumulative text-token count, passive decisions and the zero-based candidate index each policy selected. These decisions never enter a prompt or a saved session.

## Verify the original measurements offline

The [reply pairs](replies.jsonl) and [candidate endings](endings.jsonl) ship with the model-free tests. Run `python3 -B -m unittest discover -s research/cog-to-cogs -v` from the repository root to recount the main outcomes. The larger local evidence archive is in `build/cog-to-cogs/p0-evidence.zip`, outside version control. To inspect it, extract into a new directory and run the following commands from the extracted `moltar-cogs` directory:

```bash
python3 -IB build/cog-to-cogs/p0/verify.py
python3 -IB build/cog-to-cogs/p0/independent.py
```

The first checks the file manifest and reconstructs the reports from the raw observations. The second uses a separate implementation to read the V3 answers and recompute pass counts, candidate selections, timing differences, next-token preferences and activation distances. Neither requires a checkpoint or a phone. These checks establish consistency with the recorded grades; the text still needs judgment.

## Requested facts and live stopping

For the [fifth study](FACTS.md), use the isolated host build above. The two new runners explicitly select CPU encoding. Use a new, empty output location, Python without `-O` and an idle inference host.

```bash
make -C research/memory OUT="$B" LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" "$B/cog-live"
python3 -B "$S/fact_study.py" --bin "$B" --data "$D" --out "$R/facts"
```

The first collection writes `freeze.json` before inference and opens `reviews/1.json` afterward. Read only the open sheet. In each `marks` field enter one letter per requested fact, in displayed order: `S` supported, `M` missing, `C` contradicted. Append `!` for another unsupported claim. Follow the [review rubric](FACTS.md#review-and-analysis). Seal that sheet to open the next one:

```bash
python3 -B "$S/fact_study.py" --out "$R/facts" --lock
```

Repeat after grading each new batch. The last invocation creates `facts.jsonl` and `results.json`. To replay those decisions without generating replies, omit `--lock`. The [published ledger](facts.jsonl) uses zero-based case, passage and candidate indices. `end` counts UTF-8 bytes and `tokens` counts text tokens, excluding the sampled end token. Slice the encoded `answer` up to `end` before decoding. `marks` is the locked judgment, `states` is the program's classification, and `selected` gives each policy's chosen index. A final selection can be a fallback; inspect `checked` at that index to distinguish an approval.

```bash
python3 -B "$S/live.py" --study "$R/facts" --out "$R/live" --bin "$B" --data "$D"
python3 -B "$S/live.py" --study "$R/facts" --out "$R/live"
```

The first invocation runs the fixed 192-request loopback schedule. The second rechecks saved measurements offline. The server accepts one measured chat request in its lifetime. For checked requests the runner starts a separate [verifier](live_check.py) before the timed POST. The [experimental server](live.c) transmits the actual question, retrieved passages and current prefix on a private socket. The verifier returns a one-byte decision. Full and checked requests both use the production generation loop, with the arithmetic note disabled. The runner compares every decision, selected token ID, prompt, saved V3 byte and parsed response with the reviewed run. It checks every delta against the terminal result and records connection reuse and ticket time.

The local fifth-study archive is `build/cog-to-cogs/facts-evidence.zip`. Extract it into a fresh directory. From the extracted `moltar-facts` root, run:

```bash
python3 -IB build/cog-to-cogs/facts/verify.py
python3 -IB build/cog-to-cogs/facts/independent.py
```

Use the source bundled with each archive for manifest checks. The first four studies retain their original documentation and build rules in `p0-evidence.zip`.

## Red-team checks

Read the [adversarial protocol](RED_TEAM.md) and use the isolated host build above. The additional makefile is opt-in. It builds only the fixed-evidence observer. Keep the `cog-live` and `cog-trace` binaries from the same runtime and the encoder symlink in `$B`.

```bash
make -C research/memory -f Makefile -f ../cog-to-cogs/cross.mk OUT="$B" \
  LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" "$B/cog-cross" "$B/cog-live"
python3 -B "$S/reread.py" --out "$R/audit"
python3 -B "$S/cross.py" --bin "$B" --data "$D" --out "$R/cross"
```

The two studies have separate `freeze.json` and `reviews` directories. On each open sheet change only `marks`. In `audit`, use `S` for a whole pass and `C` for any failure. In `cross`, grade both the total and the named group even for a single question. Use the [red-team rules](RED_TEAM.md#review). After each sheet, issue the corresponding command below. Repeat until that command returns the report. Do not use archived scores as the review key.

```bash
python3 -B "$S/reread.py" --out "$R/audit" --lock
python3 -B "$S/cross.py" --out "$R/cross" --lock
```

The [published ledger](cross.jsonl) gives questions in order `joint`, `reversed`, `total`, `group`. The first two are the alternative joint wordings. The last two form a single pair. `target` is for review only. As before, slice the UTF-8 reply up to `end`. The following commands summarize a completed review and test the total-first joint question with fresh native retrieval on both HTTP routes.

```bash
python3 -B "$S/cross_report.py" --study "$R/cross"
python3 -B "$S/cross_live.py" --study "$R/cross" --out "$R/cross-live" --bin "$B" --data "$D"
```

The post hoc [focused follow-up](cross_follow.py) requires the same two false early approvals as the published review. It issues each single question directly with its own retrieval and the original 96-token server cap. It separately records whether its prompt and first 48 token selections match the fixed-context trial. Run it after the scheduled measurements. Omit `--bin` and `--data` from either live command to check existing data offline.

```bash
python3 -B "$S/cross_follow.py" --study "$R/cross" --out "$R/follow" --bin "$B" --data "$D"
```

The local archive is `build/cog-to-cogs/redfacts-evidence.zip`. Verify its `.sha256` file alongside it. Extract into a new directory, then run these commands at the extracted `moltar-redfacts` root:

```bash
python3 -IB build/cog-to-cogs/redfacts/verify.py
python3 -IB build/cog-to-cogs/redfacts/independent.py
python3 -IB -m unittest discover -s research/cog-to-cogs
```

The independent recount reads the V3 bytes, token pieces and locked grades directly. The tests in [test_cross.py](test_cross.py) preserve the observed counterexamples so a new verifier can be compared to this version. Neither offline check requires a model or network access.

## Complete-answer repair

Use the [isolated build](#isolated-host-build) and the [protocol](REMEDY.md). The two new executables are a first-turn test server and its Python worker. The stock server has no worker connection or repair option. Keep inference jobs serial for timing.

```bash
make -C research/memory -f Makefile -f ../cog-to-cogs/remedy.mk OUT="$B" \
  LLAMA_LIB_DIR="$L" CFLAGS="-O2 -Wall -Wextra -Werror" "$B/cog-remedy"
python3 -B "$S/remedy_history.py"
python3 -B "$S/remedy_study.py" --out "$R/remedy" --bin "$B" --data "$D"
```

Collection draws one seed for the 50 pairs and writes it with the fixtures, hashes and protocol in `freeze.json` before generation. Append `--seed dab6a1150d873adf4679ef880e308fff` to the collection command to reproduce the [reported cases](REMEDY_RESULTS.md) in a new directory. Do not select seeds by score. As in the red-team study, edit only `marks` on the current sheet. Grade the whole answer `S`, `M`, `C` or `C!` as defined in [review and comparisons](REMEDY.md#review-and-comparisons). Here `C!` identifies a later supported correction. Repeat the lock command after each sheet until the report appears, then run the live command once:

```bash
python3 -B "$S/remedy_study.py" --out "$R/remedy" --lock
python3 -B "$S/remedy_live.py" --study "$R/remedy" --out "$R/delivery" --bin "$B" --data "$D"
```

Omit `--lock` to replay a sealed review or omit `--bin` and `--data` to check the completed HTTP block. In [the ledger](remedy.jsonl), `draft` is the complete greedy answer, `endings` indexes its UTF-8 prefixes by exclusive byte offsets, `selected` gives the two **passive** first-approval comparisons with full fallback, and `output` is the result of checking the complete draft. `rendered` uses only the passages and question. A `defer` propagates unverified text. First text on the buffered route is a single delta containing the complete result.

For offline replay, verify `build/cog-to-cogs/remedy-evidence.zip.sha256` alongside the archive, extract it into a new directory, and run at the extracted `moltar-remedy` root:

```bash
python3 -IB build/cog-to-cogs/remedy/verify.py
python3 -IB build/cog-to-cogs/remedy/independent.py
python3 -IB -m unittest discover -s research/cog-to-cogs
```

Use the sources bundled in each historical archive to reproduce its own manifest. The independent recount reads English counts, byte lengths, token pieces, sheets, HTTP events and session bytes without importing the experimental verifier or study modules. The archive also contains `build/cog-to-cogs/remedy/README.md`, which describes the separate historical replay, wording tests, failure controls and in-memory solver measurement. Timing replay recomputes the reported medians from the captured intervals.

### Try the supplemental reader

The [post-study reader](wording.py) accepts one JSON object per line. Provide `question`, `docs` and optionally `draft`. Omitting `draft` tests the evidence-only calculation. A deferral produces `answer: null`. The research HTTP server above uses the original locked grammar and passes through an unverified draft when it defers.

```bash
python3 -B research/cog-to-cogs/wording.py <<'JSON'
{"question":"How many mirrors does the Studio have?","docs":["The Studio has 5 large mirrors.","The Studio also has 16 round mirrors. The large and round groups together cover all mirrors at the Studio. Exactly 2 mirrors belong to both groups."],"draft":"The Studio has 21 mirrors."}
JSON
```

Expected result: `{"action": "repair", "answer": "The Studio has 19 mirrors in total.", "rule": "union", "facts": {"total": 19}}`. Change `all mirrors` to `most mirrors` and the reader defers. Use the archived `variants.py` and `wording_check.py` to reproduce the written comparisons.
