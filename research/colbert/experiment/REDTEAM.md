# Moltar Evidence: end-to-end red-team review

**Keep evidence scoring opt-in.** Use `--evidence shadow` for inspection. In the first set, `--evidence guarded` refused all 42 missing or conflicting cases, but also refused 34 of the 60 supported cases. When one side of a conflict used different wording, guarded chat answered 4/12 conflicts. Review the sources and the generated reply before relying on a value.

## What failed

The review covered both standalone profiles, the ColBERT provider, precomputed vectors, ranking, prompt selection, decoding, persistence, the CLI and HTTP. The first set contained 110 questions: 60 with an answer, 30 without one, 12 conflicting cases and eight routing probes. It used 176 passages, 118 distinct. Neither the questions nor the passages appeared verbatim in the 3,732 fitting and evaluation records. Six subjects recur across edits; the trials are related.

| First set, all candidate passages supplied to the library | Aligned v1 | Lexical v1 |
|---|---:|---:|
| Raw selections on 60 supported questions | 56 | 58 |
| Wrong source among those selections | 2 | 4 |
| Raw selections on 30 missing answers | 24 | 24 |
| Raw selections on 12 contradictory pairs | 12 | 12 |
| Guarded selections on 60 supported questions | 26 | 26 |
| Wrong source among those selections | 0 | 0 |
| Guarded selections on the 42 missing or conflicting cases | 0 | 0 |

The $43 gallery ticket lost to a **$57 frame for the ticket**. The aligned margins were 5204 and 5322 respectively, in both document orders. Both filters confidently selected a side of contradictory pairs. A denial of a kiln temperature led to a generated **900 °C**, a number absent from the passage.

### Why changing the cutoff does not solve it

Among 66 single-passage trials, the highest unsupported margin was 5544 aligned and 6089 lexical. A rule that selects only above the respective cutoff rejects all 36 supported examples too. These values apply to this set only.

The 66 cases produced seven distinct lexical vectors. Assigning the majority label independently to each vector still misclassifies at least 24 rows. The 53 distinct aligned vectors had no such mixed-label collision on these 66 cases. A separate follow-up exposed an aligned failure: appending a denial or retraction left **all 18 features unchanged in 7/12** edits. All ten lexical features stayed unchanged in 12/12. Identical inputs force the same deterministic decision even when the answer has changed.

## What changed

The fitted weights, raw margins, deferral intervals, retrieval order, ordinary chat and original `filter` policy remain available. No red-team row entered fitting. The [standalone API](../../evidence/README.md) adds a separate text check, `mev_decide_guarded`. The CLI uses it with `--guarded`. It can veto the top candidate and never promotes a runner-up.

- The check requires a narrow English statement with one digit-based quantity. It checks subject terms, unit, sign, some tense markers, height versus length and competing claims. It rejects many valid paraphrases and multi-sentence explanations.
- In guarded chat, a veto or deferral returns exactly `UNKNOWN` without decoding. A deferral retains `decision: "defer"` and `finish_reason: "abstain"`. A selection sends one passage and no history. Bypassed questions still use ordinary chat.
- The frontend has index information that the standalone scorer lacks. When a top-five list omits other chunks and contains duplicate text, guarded chat vetoes the selection. The SDK caller must check for truncated results. Different wording can still hide a competing claim.
- The native ranker now terminates query file bytes before passing them to C string routines. Earlier HTTP runs gave the same unpunctuated battery question margins of 402 on macOS and 1162 on Android. The offline extractor gave 4271. After correction, plain, LF, CRLF, `?` and `?` plus LF all produced 4271. The question now selects the battery passage. The original full-query ranking still includes padding and instructions.
- Input validation rejects malformed UTF-8, ASCII-blank text, incomplete provider output and inconsistent coverage, statistics, row movement and interaction terms. These checks cannot establish provenance. Callers must provide valid storage, lengths, feature definitions and matching source IDs. Both built-in extraction and scoring reject compiler modes advertising fast-math or finite-math-only.

## What reached the user

Source selection, mentions of a number, literal output and factual answers are different measurements. A response giving the number plus units fails a number-only instruction. A response giving a number while denying it is known can pass a numeric mention check. The review labels in `redteam_verify.py` are tied to the exact archived responses; changed text requires fresh review.

The ranker put the correct passage first in 54/60 supported cases and in its top five in 59/60. The missing source was the crowded tunnel-inspection case. The original filter retained the right passage in 57/60 prompts, counting deferrals that used the ordinary prompt. The guarded policy retained 26/60. Of those, 25 gave an unambiguous supported answer. One reply denied that the price was provided and then confirmed $43.

| Answer review, first set on macOS | Filter | Guarded |
|---|---:|---:|
| Unambiguous supported value | 53/60 | 25/60 |
| Wrong subject | 2/60 | 0/60 |
| Contradictory reply | 1/60 | 1/60 |
| Refusal with support available | 4/60 | 34/60 |
| Exact number alone | 4/60 | 4/60 |
| Exact `UNKNOWN` when missing | 5/30 | 30/30 |
| Exact `UNKNOWN` on conflicts | 0/12 | 12/12 |

On the 30 missing cases, 22 filtered replies mentioned a number. Review found 20 unsupported assertions, one denial of a value and one statement of a different attribute. All 12 contradictory pairs yielded an unsupported choice. Guarded chat returned `UNKNOWN` for all 42. The guard was developed using these failures.

The recognizer also scored a color question containing “price tag” and a telephone-number question. It deferred on the former and the original filter selected a count of phones on the latter. Guarded chat returned `UNKNOWN` for both. Questions outside the recognizer, multiple question marks and overlong encoder inputs can bypass these checks.

### Interference with conversation memory

An early test accidentally left six kiln-temperature passages in the default index for the cabin-name memory test. Moltar automatically enabled retrieval. The right history was selected for all 16 questions but only 14 answers mentioned the right cabin, in both optimized and sanitized runs. The regression suite now isolates the two indices.

A separate host control saved the 16 facts **without** retrieval, then restored the identical session before every question. All 48 requests recalled the target turn. With `--no-rag`, 16/16 replies named the right cabin. With the unrelated index, 15/16 did so. The model answered “Vela” for Ben's cabin, Ash. Guarded mode bypassed every name question, reproducing all 16 ordinary replies. This failure can still happen outside the numerical scorer's scope. Avoid automatically loading an unrelated index for a memory-only session.

### Iterations and transfer

The additional sets are separate so earlier failures remain visible. Each of the following sets has 24 turns. The file names refer to the verification archive.

| Set | What the experiment established |
|---|---|
| `followup` | Six clean controls, six appended denials, six retractions and six corrections. The original aligned policy selected all 12 denied or retracted statements. Guarding also rejected multi-sentence corrections. |
| `pairs` | The first guard accepted the length of a fence as its height. Both profiles initially kept 10/12 supported and 1/12 unsupported examples. After distinguishing the measurement axes, both kept 12/12 and 0/12. |
| `final` | The host check after the height fix retained 6/12 supported examples. Later changes to unit handling and vocabulary raised that to 10/12 per profile. This set became regression data. |
| `measurements` | Before the unit and tense checks, both guards accepted 10/12 unsupported inputs, including negative counts, conflicting units and past prices. Both now keep 11/12 supported and 0/12 unsupported passages. |
| `transfer` | Written after freezing the revised text check. Guarded selection retained 8/12 supported passages with aligned features and 9/12 with lexical features. Neither selected any of the 12 unsupported passages. Raw selection accepted 10/12 unsupported aligned and 12/12 lexical. |
| `window` | Five identical chunks formed the control; a sixth conflicting chunk was then added. Both values were tested as the repeated one. On the host, the conflicting source was invisible in 6/12 cases. Before the frontend check, these six generated the same replies as their controls. With every candidate provided, both C policies in guarded mode abstained on all 12 conflicts. |

On the fresh `transfer` set, the generator gave seven unambiguous answers from eight guarded selections, including four exact number-only replies. The eighth contained both `UNKNOWN` and “The specimen drawer is at -4 °C.” The guard declined four supported passages. All 12 unsupported replies were exactly `UNKNOWN`. The original filter produced 11 unambiguous supported values and the same contradictory reply. On the 12 missing cases, it asserted ten unsupported values, repeated a possible temperature once and declined once.

On the earlier 60-question challenge, exact answers went from 32 ordinary to 50 filtered to 48 guarded. The guard returned `UNKNOWN` on all 24 missing cases, but also on 12/36 supported ones. Six had the right temperature passage and still received `UNKNOWN` from the generator. On the earlier 24-question transfer set, exact answers were 13 ordinary, 15 filtered and 13 guarded. Guarded chat gave only **one** exact supported reply there; the other 12 matches were correct refusals.

The revised guard kept 68/168 supported passages in the original synthetic test with aligned features and 80/168 with lexical features. An earlier guard dropped all 168. Both revised policies retained just **3/12** on the original manual reserve. The language rules were adjusted after inspecting the synthetic examples. These repeated measurements describe the cost of abstaining; they cannot establish generalization.

The standalone CLI accepts at most five passages. Excluding six seven-passage trials, its guarded lexical policy kept 23/54 supported passages and selected 0/42 missing or conflicting cases. The array API accepts more candidates. The 12 separate unit and relation probes in `units.tsv` are passage-level checks only.

### Remaining failure: conflicting paraphrases

This exploratory test, designed after inspecting the ranks, recombined existing supported paraphrases with different direct values. It used six subjects in two layouts. Each control had a direct answer and one or five distinct appendix references. Replacing the last reference with the paraphrase introduced a conflict without changing the index size. All texts within each index were distinct.

- With two sources, the guard selected **815 °C** despite a probe reading **740 °C**, and **52 minutes** despite a second source giving **34 minutes**. The alternative margins (−1535 and 1579) were inside the aligned deferral interval. A clear winner can still survive an uncertain second passage.
- With six sources, the same two failures recurred. The 34-minute source ranked sixth. Every mode returned the same JSON body as for its corresponding control, including the same visible candidates in the modes with diagnostics. The duplicate-text check had nothing to flag.
- In 96 host HTTP responses, filter chose a side in 12/12 conflicts. Guarded chat chose a side in 4/12 and selected the right passage in 12/12 controls. With all candidates supplied directly to the C library, the aligned guard chose a side in 4/12 conflicts and the lexical guard in 2/12. Changing retrieval depth alone cannot fix the visible conflicts.

The [caller review example](../../evidence/examples/review.h) adds two checks. A proposed selection goes to review if completeness is unknown or if another distinct passage would independently defer. The caller must verify the source IDs and supply the total. This example leaves the measured CLI and native chat policies unchanged. On the same 12 conflicts it authorized zero selections with either profile, keeping 12/12 controls with full lists or 6/12 with five results. With complete inputs on the first set it retained 18/60 supported cases aligned and 24/60 lexical. Limiting input to five reduced that to 15 and 21 respectively. This is a policy for small, enumerable source collections. It can still overlook an alternative below the deferral interval.

## Engineering verification

The isolated builds used an Apple M4 and a physical Moto G Power 5G (2023) running Android 14. Android binaries targeted ARM64 API 33, with CPU mask `c0` for the inference trials. Both platforms ran the pinned LFM2 Q4_0 checkpoints with llama.cpp `2cce9fd`. Chat used greedy decoding, a 64-token limit and no history for the comparisons. Separate real-model tests cover history, saving refusals, malformed ranker output, unavailable retrieval, context limits and interrupted generation.

The final host run included **1,512 HTTP responses**: 100 historical questions, 110 original probes and seven 24-question sets, each in four modes. Independent extraction confirmed the source IDs, rank order and margins of 686 candidates. All 36 agent samples matched the trimmed HTTP answer and diagnostics. A separate `make redteam-evidence` run reproduced **1,016/1,016** decoded JSON bodies, excluding wall time. That repetition covered the original probes and six later sets. The historical cases and exploratory paraphrase conflicts were outside the repetition.

The Moto run included **1,128 HTTP responses** across the 100 historical questions, 110 original probes, `followup`, `pairs` and `window`. The phone encoded 251 distinct texts. The test checked 1,292 text and embedding file hashes across 282 indices. All 530 returned candidate IDs, ranks and margins matched the phone's independently extracted rows. All 36 agent comparisons passed. Together the two platforms supplied **2,640** primary HTTP bodies. Each reproduced all 300 of its historical `off`, `shadow` and `filter` bodies exactly.

Only six of 96 host responses changed after adding the duplicate check, all in guarded mode. The six conflicted answers became `UNKNOWN` with zero prompt tokens. The five-copy controls retained all 12 selections. The real-model persistence check saved the refusal and used no history. Isolating the indices restored all 16 cabin names and eight fresh memory answers, identically under optimized and sanitized builds.

The retrained classifiers reproduced both headers, `cases.json` and `fit.json` byte for byte. Each profile reproduced 3,732 recorded integer margins. The numerical replay also checks 162 candidate margins and 84 decisions. Seven inconsistent vectors and four invalid text inputs accepted by the earlier distribution now fail. For 20,480 generated alignments, 265 extrema were corrected for rounded cosines at the endpoints; no integer margin changed. The test suite includes boundary and tie checks, native and scalar builds, address and undefined-behavior sanitizers, and eight concurrent clients under ThreadSanitizer.

The corrected native ranker retrieved the target first on 17/20 initial questions, 30/32 follow-ups and 8/8 fresh questions. The top five included all 60 targets. These were separate retrieval fixtures. On the hostile set the tunnel paraphrase still ranked below the five returned passages.

### Where the platforms differed

All **846/846** paired evidence diagnostics agreed. **1,121/1,128** paired HTTP bodies matched exactly; only `response` differed in the other seven. Four were different phrasings of a refusal about the missing instructor. Two called the price of a gallery ticket “57 days” in different words. In the remaining case, filter on the phone answered $43 for the mixed ticket-and-frame passage, while the Mac refused. That raised the phone's unambiguous supported count to 54/60 for filter. Both platforms gave 25/60 in guarded mode, with the same contradictory price reply, and both declined all 42 initial missing or conflicting cases. On both platforms the query-termination fix changed only the unpunctuated battery question's shadow and filter bodies among the first 330 comparisons per platform.

The two encoders processed 530 input rows each, including repetitions and questions outside the paired HTTP run. MaxSim differed on 23 rows and the 18 features differed on 97. Only one aligned integer margin differed: **4654 versus 4655**, for the cost of a label for a blue folder. Neither single-passage decision changed. Holding the input rows fixed and swapping the compiled libraries gave **zero differences** across all 1,060 rows in either score or either guarded action. The 448 standalone CLI comparisons and the 600 caller review decisions also agreed exactly. The latter use the same host-derived ranked lists on both platforms.

### Size, time and memory

| ARM64 artifact, logical bytes | Static archive | Shared library | CLI |
|---|---:|---:|---:|
| macOS, Apple Clang 21 | 34,872 | 50,968 | 51,520 |
| Android, NDK r27c | 46,024 | 36,560 | 39,864 |

All six files matched clean rebuilds from the packaged sources. The Android CLI and shared library depend only on `libm`, `libdl` and `libc`. An Android numerical client containing one example vector, the scorer and ordinary policy used 10,552 bytes. The three linked Android programs together grew by 37,120 bytes over the earlier standalone integration and 57,096 bytes over `eb11543`. These figures exclude the runtime libraries and checkpoints. The [original measurements](README.md#standalone-library-before-the-red-team-review) refer to the earlier SDK.

| Median nanoseconds per call | M4 | Moto |
|---|---:|---:|
| Score one precomputed aligned vector | 56.29 | 116.62846 |
| Extract and score one lexical passage | 10,210.5 | 13,368.1925 |
| Ordinary decision, two precomputed margins | 4.04 | 4.79461 |
| Guarded decision, same margins plus both texts | 9,712.5 | 11,668.4615 |

Each value is the median of 11 elapsed batch times divided by the calls per batch after one warmup. The fixed freezer and pass examples were repeated in alternating order. The clients checked each result. The timings exclude startup, retrieval, encoder work and generation. The extra decimal places come from division by the batch size. Raw batch times and extrema are in `verification.json`.

Across 11 fresh CLI processes, peak RSS on macOS was 1,425,408 bytes in every run. The Moto median was 4,160 KiB (4,076–4,244 KiB). These whole-process figures include shared pages and runtime overhead. On the phone the CLI occupied 40 KiB of allocated storage and the shared library 36 KiB. All 13 sampled phone states reported `sugov_ext` and thermal status 0. The trials did not measure energy, sustained throttling or incremental memory in another application.

## Reproduce

From the repository root:

```sh
make check
make check-model
make check-evidence
make redteam-evidence
python3 -B research/colbert/experiment/redteam.py --paraphrases --out build/evidence/paraphrases.json
python3 -B research/colbert/experiment/redteam_memory.py --out build/evidence/cabin-control.json
```

The model-based targets and both additional commands require the [pinned checkpoints](../../../README.md#checkpoints) and native build dependencies. The red-team target writes seven JSON files into a fresh directory under `build/evidence/`. It preserves full replies and timings, checks the protocol in all four modes and checks the known guard regressions. The separate paraphrase test verifies the protocol and reports the remaining errors. Use a new output path for each trial. For training and optional raw-vector replay see [the experiment](README.md#reproduce).

For offline verification, unpack `Moltar Evidence.zip` and `Moltar Evidence verification.zip` side by side. No GGUF or third-party Python package is required:

```sh
cd moltar-evidence-verification
python3 -B -S verify.py
make -C ../moltar-evidence test
python3 -B -S redteam_verify.py redteam ../moltar-evidence/build/host/libmoltar_evidence.dylib
python3 -B -S verify_changes.py
```

On Linux use `.so`. The verification archive includes the earlier inputs, recorded HTTP bodies, source IDs, raw feature tables, intermediate guard failures and the separate `replay.c` numerical client. It also contains `moltar.patch` for a clean checkout at `eb11543`. Its `README.md` gives the build commands. The research license requires written permission for commercial use; check any separately deployed checkpoint's terms.
