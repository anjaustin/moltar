# Experimental evidence scoring

Moltar can retrieve the right subject even when the document omits the answer. A lab that freezes maps **for two days** has supplied a duration. That sentence gives no temperature. This experiment scores whether a retrieved passage supports the requested quantity.

**Recommendation: start with `shadow`.** The [red-team study](REDTEAM.md) found that both fitted profiles selected 24/30 unsupported passages and chose a side in 12/12 conflicts. An optional text check suppressed these selections while also dropping many valid answers. It still missed conflicts when one source used different wording. The [original measurements](#measurements) include the earlier controls.

## Try it

Build from the repository root with `make` and install [both pinned checkpoints](../../../README.md#checkpoints). Use a separate index:

```bash
index=$(mktemp -d)
G=data/LFM2-350M-Q4_0.gguf
C=data/LFM2-ColBERT-350M-Q4_0.gguf
printf '%s\n' 'The lab freezes old maps for two days.' > "$index/source"
research/colbert/moltar_rag_native ingest "$index/source" "$index" native "$C"
for mode in shadow filter guarded; do
    research/memory/moltar-agent "$G" --rag --rag-index "$index" --no-memory \
        --evidence "$mode" --prompt 'At what temperature does the lab freeze old maps?'
done
```

The agent writes diagnostics to stderr. On HTTP, start `research/memory/moltar-server "$G" --rag --rag-index "$index" --evidence shadow` and inspect `evidence` in `POST /api/chat`. On a fresh [Android deployment](../../../README.md#android), `./run_lfm_mt6855v.sh chat --evidence shadow` and `./run_lfm_mt6855v.sh server --evidence filter` use the same compiled weights.

- With no flag, the ordinary ranker, prompts and API schema apply.
- `shadow` adds measurements without changing the prompt. Each `[id, margin]` entry identifies a retrieved chunk and a signed score in thousandths. Positive scores favor support. These scores are uncalibrated.
- `filter` compares the highest margin to two boundaries derived from the development examples. Above the upper boundary, it puts that whole passage after the question and asks the model to return the requested value. Ties follow retrieval order. The filter skips recalled history for this question so old assistant replies cannot reintroduce a discarded value. Below the lower boundary it returns `UNKNOWN` without decoding, with zero prompt tokens and `finish_reason: "abstain"`. In the overlap (`defer`) it leaves the ordinary chat prompt and generation intact. All three paths store the turn normally if memory is enabled. A retrieval failure still fails the turn.
- `guarded` applies the same scores and thresholds. It can veto a proposed selection using the original question and retrieved passages. Chat also vetoes selections when the index has more passages than the ranker returned and two returned passages have identical text. It returns `UNKNOWN` without generation for a veto or deferral. The latter still reports `decision: "defer"` for review, with `finish_reason: "abstain"`. An accepted passage still goes through the original answer prompt. The guard cannot prevent a wrong answer from that model.
- All modes bypass scoring when retrieval is disabled or when a question falls outside the recognizer. Bypass still permits ordinary generation. Use `--rag` if a missing index should be an error. The experiment requires `moltar_rag_native` with the pinned model; it uses the existing `MCB1` files.

## What is learned

The two LFM2 checkpoints stay frozen. The idea borrowed from [TinyLoRA](https://arxiv.org/abs/2602.04118) is to fit a small set of shared coefficients in a fixed basis. Here the basis is learned from differences between evidence examples. No LoRA adapter is attached to either model.

1. Rank the corpus by the original cosine MaxSim score. For top candidates only, collect each real question token's best cosine and document row. Omit the tag, padding and instructions after `?` from these statistics. The original query embeddings and ranking still use all 32 rows.
2. Combine eight alignment statistics and interactions with ten lexical features: a compatible measurement, numbers, subject coverage in each sentence and in the sentence containing a value, negation and explicit time markers. These are hand-written English features. The scorer has no access to fixture labels, expected answers, document IDs or ranks.
3. Standardize on training data. Estimate variation between supported examples after a value change or the addition or reordering of a distraction. Use a regularized covariance to reduce the influence of that variation. Take the SVD of the transformed differences between matched supported and unsupported examples.
4. Freeze the directions. Fit a logistic regression with L2 regularization for each candidate rank. Choose the rank on development pairs, preferring both decisions correct, then fewer false accepts, then fewer dimensions. Fuse the normalization, basis and classifier into 18 weights and an intercept for native inference. The basis and normalization also depend on the training data. Counting only the fitted coefficients understates the model's learned state.
5. The binary classification benchmark splits at zero. The chat policy is more cautious: it defers between the lowest supported and highest unsupported development scores, inclusive, expanding that range to include zero. The current integer bounds are −1,726 and 2,069. This protects some uncertain cases but does not guarantee the correct decision on new wording.

## Reproduce

```bash
# Only training needs NumPy (tested with 1.26.4).
make train-lexical
diff -u research/evidence/lexical_weights.h build/evidence/lexical_weights.h
make train-evidence
diff -u research/evidence/evidence_weights.h build/evidence/evidence_weights.h
make -C research/evidence test
python3 -B research/colbert/experiment/test_standalone.py research/evidence/build/host \
    --cases build/evidence/cases.json
make check-evidence
make redteam-evidence
```

`train-lexical` reproduces the ten-feature logistic regression control without either GGUF. It calls the [standalone library](../../evidence/README.md) for text features only. It fits the same regularized regression on the 3,120 training rows and derives independent deferral bounds from the 252 development rows. `make check` compares all 3,732 signed lexical margins to the frozen control, including test and reserve rows. Neither training target replaces a checked-in header.

`train-evidence` runs `evidence_pairs` on CPU. Its tab-separated input has only the question and passage. `build/evidence/fit.json` records the basis, classifier, choice of rank and control metrics. `cases.json` has every label, feature vector and prediction. The exported header is a candidate. The live scorer uses the checked-in header until it is explicitly replaced and rebuilt. Floating-point variation between backends can affect the coefficients. The optional `--cases` check requires exact agreement with the original host fit: it removes MaxSim, checks every integer margin and verifies the ordered digest. It also accepts an archived `cases.json` without rerunning either model.

`check-evidence` uses the compiled scorer, real HTTP servers and disposable indices. It requires the checkpoints but no Python packages. In each mode it runs 60 controlled turns and 16 earlier audit questions (`build/evidence/answers.json`), then 24 separate transfer questions (`build/evidence/transfer.json`). It uses greedy decoding, no conversation history and natural completion. The original measurements used a 64-token response budget. Both files preserve responses, provenance, decisions and client timings. The script checks shadow parity, candidate order, passage selection, deferrals, bypasses and abstentions. Exact string checks count extra units or explanatory prose as misses. Read the raw answers before interpreting them as factual errors.

`redteam-evidence` runs four modes on the 110 original probes and six separate 24-turn sets. Each run creates a new directory under `build/evidence/`. A separate `redteam.py --paraphrases` run exercises conflicting claims that can still fool the guard. See [the audit](REDTEAM.md) for the commands, the split definitions and how to replay the recorded data without a checkpoint.

The optional targets accept `MOLTAR_DATA_DIR`. `make check` exercises alignment, sentence boundaries and question scope without a checkpoint. `make check-model` includes real abstention, shadow, retrieval errors, malformed margins, selection and persistence.

## Measurements

Base: `eb11543`, pinned llama.cpp `2cce9fd`, Q4_0 checkpoints. Host: Apple M4, CPU encoding and decoding. Handset: Moto G Power 5G (2023), Android 14 shell, CPU mask `c0`. The phone encoded its own documents and queries. These are small controlled tests. The examples repeat subjects and templates, so rows within a test are related.

### Does the passage support the question?

The initial fit used 1,680 training rows and got 303/336 binary decisions right. It mistakenly suppressed the supported map duration in chat. After seeing those errors, we broadened the training paraphrases and added competing nouns. The second fit used 3,120 rows (3,036 distinct question/document pairs) and a separate 252-row development set. Rank 6 won the development comparison: 108/126 complete pairs and 3 false accepts. The second score on the original test is a repeat measurement. The manual reserve has 12 additional pairs excluded from fitting and rank selection.

| Binary support decision | Synthetic, /336 | Manual reserve, /24 |
|---|---:|---:|
| Always accept | 168 | 12 |
| Compatible unit or count | 212 | 13 |
| MaxSim logistic regression | 243 | 16 |
| Unit, ≥75% coverage, no denial or time conflict | 252 | 15 |
| Lexical logistic regression | 308 | 15 |
| All-feature logistic regression | 308 | 15 |
| Rank-6 projection | 312 | 16 |

The projection accepted 148/168 supported passages and rejected 164/168 unsupported ones on the synthetic set. Both decisions were correct for 144/168 pairs. All 20 false rejections concerned duration, and all 4 false accepts concerned counts. On the manual reserve it accepted 6/12 supported passages, rejected 10/12 unsupported ones and got both decisions right for 4/12 pairs. For example, a 17-minute walk following a safety briefing fooled the scorer about the duration of the briefing.

The host and phone agreed on all 360 binary projection decisions. The raw MaxSim scores differed on 25 of the 336 synthetic rows. With the chat deferral interval applied to individual passages, 70/336 synthetic and 6/24 reserve decisions fell inside the interval. The live chat decision uses the **best** candidate.

### Did the answer improve?

The 60-turn challenge changes one fact, moves a distractor, contrasts earlier and corrected values, and tests absent or denied claims. The second policy and answer prompt were developed after inspecting the first run. The 24 transfer turns were written after fixing that policy, weights and prompt. In each transfer pair the same question has a supporting passage in one index and a similar but inapplicable statement in the other.

| Exact output | Ordinary | Filter |
|---|---:|---:|
| Challenge, number supplied | 18/36 | 30/36 |
| Challenge, missing (`UNKNOWN`) | 14/24 | 20/24 |
| Both values after a change | 4/6 | 5/6 |
| Correct with and without a reordered distractor | 4/6 | 5/6 |
| Both current and previous values | 0/6 | 5/6 |
| Transfer, number supplied | 5/12 | 3/12 |
| Transfer, missing (`UNKNOWN`) | 8/12 | 12/12 |
| Transfer, both in each pair | 2/12 | 3/12 |

Both platforms produced identical response bodies on all 84 challenge and transfer turns in each mode. Shadow matched ordinary chat on all 100 turns per platform, including the audit, after removing the extra diagnostics. A separate comparison to the published cosine implementation matched 1,024/1,024 scores in each of the native and scalar builds.

Retrieval already contained all 36 challenge answers (33 first) and all 12 transfer answers (12 first). Every index in these two sets has at most three chunks. Filtering retained 36 and 10 supporting passages respectively. On the challenge it selected one passage 37 times, abstained without decoding 17 times, and deferred 6 times. All 6 supported temperature questions still produced `UNKNOWN` despite selecting the right passage. Four unsupported values came from another subject in the same chunk.

On transfer, the ordinary generator gave two correct answers with extra units. Allowing those units brings supported correctness to 7/12. Filtering gave 3 unambiguous supported answers, 8 `UNKNOWN` responses and one contradictory reply (`13` followed by `UNKNOWN`). It eliminated all four unsupported values. This leaves **15/24 factually correct in both modes** under that reading. An increase in exact matches alone would overstate the benefit.

In the separate 16-turn audit, the second filter kept all eight baseline responses to answerable questions, including “two days”. It abstained on seven missing quantities, eliminating the invented −40 °C and one permit per day. The missing instructor name bypassed scoring. Ordinary chat can still introduce irrelevant details on bypass or deferral.

### How much comes from the selector?

Filtering changes the answer prompt as well as the evidence. A host replay passed the same ranked candidates through different selection policies and the same generation path. The replay reproduced the native projection's candidate margins and answers on all 84 turns. MaxSim-only regression abstained on every turn here: the appended answer instructions shifted its scores below its development boundary.

| Selector with the same prompt policy | Challenge, /60 | Transfer, /24 |
|---|---:|---:|
| First retrieved passage | 42 | 11 |
| Unit check | 41 | 11 |
| MaxSim logistic regression | 24 | 12 |
| Hand-written rule | 52 | 14 |
| Lexical logistic regression | 50 | 12 |
| All-feature logistic regression | 52 | 15 |
| Rank-6 projection | 50 | 15 |

The projection's synthetic lead did not carry through to better answers than the full linear control. The small manual sets give no basis for enabling filtering by default.

### Latency and resident memory

Median client wall time in milliseconds, including retrieval and the Android ADB forward where applicable. Each mode used a resident server, one request per example, in off/shadow/filter order. The host timings below are from a second run that reproduced all 300 response bodies. The modes do different amounts of decoding. These timings describe this workload; they cannot isolate the cost of scoring.

| Platform and workload | Ordinary | Shadow | Filter |
|---|---:|---:|---:|
| M4, challenge | 742.550 | 748.796 | 710.199 |
| M4, transfer | 721.895 | 723.556 | 657.596 |
| Android, challenge | 1,344.942 | 1,350.830 | 1,317.573 |
| Android, transfer | 1,345.595 | 1,348.588 | 1,087.528 |

For a fixed, already encoded map-duration query, locating the question rows and scoring the top five chunks took a median **334 µs on the M4 and 165 µs on Android** over 101 warm trials per platform. This includes reopening and verifying those five chunks. Model loading, query encoding and the initial ranking were outside this timer.

Median peak resident memory in MiB, measured separately for the generation process and a standalone ranker. Both shadow and filter call the same scoring command. These peaks cannot be added to infer a simultaneous peak.

| Process | Ordinary | Shadow | Filter |
|---|---:|---:|---:|
| M4 generation | 529.30 | 529.30 | 519.11 |
| M4 retrieval | 692.06 | 692.10 | same command |
| Android generation | 493.69 | 493.65 | 492.33 |
| Android retrieval | 403.54 | 403.61 | same command |

The memory probes alternated modes over three repeats of the supported and unsupported crossing questions. Retrieval used six standalone processes per mode (`time` maximum RSS). The host used six single-turn agents per mode (`RUSAGE_SELF`), and Android used three two-turn agents per mode (`VmHWM` after both turns). The host filter median includes three processes that skipped decoding. The device governor remained `sugov_ext`; Android services stayed running.

### Standalone library before the red-team review

These are the original extraction measurements. See [the audit](REDTEAM.md) for the **revised** sizes and comparisons after input validation and the optional guarded policy. The [extracted library](../../evidence/README.md) includes the original projection, the separately fitted lexical control and both decision policies. The static archive, shared library and CLI are separate deployment choices. Each of these six files matched an isolated rebuild from the packaged sources, byte for byte.

| ARM64 build, `-O2` | Static archive, bytes | Shared library, bytes | CLI, bytes |
|---|---:|---:|---:|
| Apple M4, Apple Clang 21 | 14,120 | 34,088 | 34,688 |
| Android API 33, NDK r27c | 18,806 | 17,552 | 20,744 |

The CLI links the scorer statically. On Android it ran in a fresh directory with only that executable. Both the executable and the shared library import only `libc`, `libm` and `libdl` on this target. A separate Android client with one hard-coded vector, the scorer and the policy used 8,384 bytes and reproduced the expected margin and selection on the phone.

The linked Android agent, server and retriever grew by a combined 5,784 bytes relative to the earlier experiment, or 19,976 bytes relative to `eb11543`. These comparisons use unstripped files and the same NDK and runtime libraries. The earlier builds reproduced their recorded hashes. Neither frontend needs a separately installed copy of the library.

| Median per call, shared library | Apple M4 | Moto G Power 5G (2023) |
|---|---:|---:|
| Score one precomputed 18-feature vector | 17.39 ns | 63.52692 ns |
| Extract text features and score one passage | 6,336.5 ns | 12,930.3075 ns |

The timer covered repeated calls and result checks on the same Aster freezer example. After one warmup batch per operation, 11 batches alternated order, with 100,000 vector calls or 2,000 lexical calls per batch. Each measurement divides elapsed `CLOCK_MONOTONIC` nanoseconds by the number of calls. The timer excludes the policy, process startup, retrieval, encoding and generation. Separately, the CLI executable occupied 24 KiB of allocated space on Android. Running the two-passage example in 11 fresh processes per platform gave median peak RSS of 3,236 KiB on the Moto (`time -v`) and 1,392,640 bytes on macOS (`/usr/bin/time -l`). These figures include the platform runtime.

Both libraries reproduced all 3,732 archived margins for each profile, 162 ranked candidate margins and 84 filter decisions. The aligned fit regenerated `fit.json` and `cases.json` byte for byte. With the real models, all 300 decoded response bodies on each platform matched that platform’s earlier run. The platforms agreed on all 100 filter diagnostics and 297/300 entire bodies. The same three wording differences occurred on the missing instructor name in all three modes; that question bypasses scoring.

On 24 transfer trials with the original document order, the standalone lexical policy selected the applicable fact in 9/12 supported cases, deferred twice and abstained once. With support absent it abstained seven times, deferred three times and selected two wrong facts. Those were a thermometer next to a cabinet and a walk to a lookout instead of a waterfall. These results measure passage choice before generation.

## Scope

The recognizer covers short English questions about temperature, price, duration, mass, distance and counts. It uses a limited unit vocabulary and approximate word matches. Multiple question marks or a question beyond the encoder's token budget trigger bypass. Unusual syntax can be misclassified. The scorer cannot recover a missing candidate, resolve arbitrary contradictions, verify causal relationships, or guarantee the generator copies a supported number. It scores documents; conversation memory updates still use the existing recall system.
