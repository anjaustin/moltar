# Native measurements

The results below describe the builds named in each section. Historical `-n` flags apply to those chat binaries. Current Moltar runs to the model's end token within the shared context; see [natural completion](research/cog-to-cogs/NATURAL_RESULTS.md). The upstream `llama-bench` workload flags are unchanged.

The [HTTP streaming comparison](#streaming-http) uses `5825cfa` as its baseline. The [encoder comparison](#reusing-the-colbert-encoder) uses `de9820f`. The [December 2026 retest](#december-2026-audit-and-retest) compares the changes since `a8b8009` with that revision. Earlier measurements compare the native remediation build with [`ea753fb`](https://github.com/anjaustin/moltar/tree/ea753fb45f78d7ab3f70cbafa73299376e88099f) and precede the launcher changes and automatic index discovery. These studies used llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011` and the [same two Q4_0 checkpoints](README.md#checkpoints). Counts refer to the named fixtures.

| System | Configuration |
|---|---|
| Host | Apple M4, Darwin arm64, Apple Clang 21, CMake 3.31.6. Generation on CPU. ColBERT on CPU or Metal; backend logs confirmed 0/17 or 17/17 layers offloaded. |
| Phone | [Moto G Power 5G (2023)](HARDWARE_COMPATIBILITY.md), Android 14, NDK r27c targeting API 33. ADB shell UID 2000, `taskset c0` (CPUs 6–7), Android running, governors unchanged. |

## Cog to Cogs

[Product takeaway](COG_TO_COGS.md) · [Study log](research/cog-to-cogs/README.md#research-log) · [Protocols and reproduction](research/cog-to-cogs/REPRODUCE.md)

The series began at `9c64117` with the pinned checkpoints and llama.cpp revision above. The [M4 research build](research/cog-to-cogs/RESULTS.md#what-we-measured) used CMake 4.5.1, greedy CPU generation, two threads and 3,072 context positions. Studies 1–7 used historical builds. From study 8 onward generation ran to the model’s end token without a response-token setting. The [replication](research/cog-to-cogs/NATURAL_RESULTS.md#historical-replication) reproduced all 100 scored historical drafts byte for byte. All had already finished naturally.

### Answer notes on the M4 and Motorola

The [ordinary chat replay](research/cog-to-cogs/reliability/README.md) used the two pinned Q4_0 checkpoints, two CPU threads, 3,072 positions and greedy decoding to the end token. `--no-answer-notes` reproduced all 68 replies, prompt lengths and selected IDs from `a1011bf`. The original [count grades](#stress-tests-after-828538d) remain fixed. All 44 counts, including the 16 previously held out, were development cases here.

| Complete replies | `--no-answer-notes` | Default (counts) | `--answer-notes` (counts and names) |
|---|---:|---:|---:|
| Development counts | 16/44 | 44/44 | 44/44 |
| Development parrot history | 0/4 | 0/4 | 4/4 |
| Separate product controls | 5/12 | 11/12 | 11/12 |
| Separate name controls | 4/8 | 4/8 | 6/8 |
| Both replies correct in a control pair | 3/10 | 7/10 | 7/10 |

The new default repaired 28 development counts and six separate counts with no losses. The remaining count miss gave just one of two disputed voltages. Enabling name notes also repaired eight replies but lost two current names after correctly answering “No”. We selected the default after reviewing these controls. These internal tests give no estimate of general English accuracy.

The [Motorola replay](research/cog-to-cogs/reliability/README.md#delivery-on-the-motorola) matched the M4 on all 68 default requests and 12 flag comparisons, including prompt and sampled tokens, text, IDs and V3 bytes. This build used NDK r28c, API 33 and CPUs 6–7. On eight changed count requests the median paired increase in stream completion time was [54 ms on the M4](research/cog-to-cogs/reliability/README.md#delivery-on-the-m4) and 246 ms on the phone. First text on the phone arrived 147 ms later in the median pair.

### Four-panel release replay

In the [four-panel test](research/cog-to-cogs/transfer/README.md#current-delivery-checks),
both systems matched 399/400 historical strict replies and 199/200 pairs.
The reader kept 40 drafts, replaced 330, qualified 29 and deferred once.
The deferral was [mixed case 86](research/cog-to-cogs/transfer/answers.jsonl#L87):
neither passage identifies the road. All 45 additional transfer cases
matched their earlier records. Across the panels, controls and repeats,
the devices agreed on all 468 HTTP replies and 460 saved V3 snapshots.

Median milliseconds from POST to the first parsed nonempty text and
to the complete parsed response, including stream validation. Each
case started a new server. Chat reused the connection that issued the
ticket. The times exclude startup, ticket issuance, explicit save,
reload and shutdown. The phone times include ADB forwarding. Strict
streams sent one text event after the draft finished and was checked.

| First strict stream | Cases | M4 first text | M4 complete | Motorola first text | Motorola complete |
|---|---:|---:|---:|---:|---:|
| Verification | 100 | 932.195 | 932.244 | 1,370.788 | 1,370.833 |
| Coverage, cabin questions | 32 | 727.452 | 727.497 | 12,548.604 | 12,548.668 |
| Coverage, remaining questions | 68 | 1,740.771 | 1,740.818 | 3,243.279 | 3,243.318 |
| Mixed, excluding 86 | 99 | 2,160.016 | 2,160.066 | 1,526.434 | 1,526.457 |
| Movement | 100 | 1,165.596 | 1,165.648 | 1,338.264 | 1,338.298 |
| Additional transfer cases | 45 | 993.332 | 993.389 | 1,449.745 | 1,449.767 |

The 32 cabin requests retained the original three threads and 2,048
context positions. The other 412 first streams used two threads and
3,072 positions. Their median phone completion was 1,416.991 ms.
See the [matched thread comparison](research/cog-to-cogs/coverage/threads/README.md)
for the effect of changing the thread count on the same requests.

Mixed case 86 and seven new strict controls used JSON first, followed
by a streamed repeat after saving and reloading. Median JSON completion
was 1,054.985 ms on the M4 and 1,538.787 ms on the phone. Median first
text and completion on the repeats were 758.226 and 758.269 ms on the
M4, 960.968 and 961.008 ms on the phone. These requests changed both
history and encoder state. All 16 CLI turns on each device matched HTTP
including decisions, citations and session bytes.

The M4 used Apple Clang 21 and CMake 3.31.10 with concurrent tests.
The phone ran as shell UID 2000 on CPUs 6–7 with Android services
running. Thermal status was zero before all 456 cases; battery
temperature ranged from 28 to 31 °C. These uninstrumented runs measure
delivery under load. They do not isolate verifier cost or establish a
speedup. [Recount both devices offline](research/cog-to-cogs/transfer/REPRODUCE.md#verify-the-four-panel-replay).

### Checking a complete answer

[Engineering trial 1](research/cog-to-cogs/verification/README.md) used a new server per request, real native ColBERT retrieval on indexed cases and restored V3 history on memory cases. The same 100 questions ran on each path. The model gave 53 complete supported answers, 46 unsupported replies and one omission per system. The source reader alone and strict delivery each matched all 100 expected answers and qualifications. All 16 additional challenges were declined, including eight correct drafts. These are same-author fixtures.

Medians in milliseconds, from POST to the first parsed nonempty delta or the complete parsed result. The separate ticket request, process startup and shutdown are outside these times. The residual is the median of **client completion − native chat + timed streamed writes** per request. It includes HTTP framing, writes, scheduling, parsing and ADB forwarding on the phone. It cannot isolate wire time.

| Device and path | First text | Complete | Native chat | Retrieval | Residual | Ticket |
|---|---:|---:|---:|---:|---:|---:|
| M4 shadow stream | 353.547771 | 431.2036875 | 431.089 | 197.4875 | 0.405979 | 0.183646 |
| M4 strict stream | 431.2945625 | 431.31875 | 431.092 | 193.736 | 0.2713335 | 0.1821035 |
| M4 strict JSON | — | 425.342396 | 425.0345 | 187.531 | 0.2644585 | 0.180167 |
| Motorola shadow stream | 1,131.021771 | 1,369.173146 | 1,366.595654 | 597.3936925 | 3.8658065 | 2.89625 |
| Motorola strict stream | 1,363.608604 | 1,363.6349165 | 1,361.9084235 | 595.4055385 | 2.756385 | 2.8120625 |
| Motorola strict JSON | — | 1,359.0059585 | 1,356.1278845 | 596.249385 | 2.9355635 | 2.9358545 |

For each question subtract shadow from strict stream. The median change in first text was +58.3652085 ms on the M4 and +179.586667 ms on the phone. The corresponding completion changes were −1.15402 and −3.640875 ms. This run included concurrent work on the host; the small differences in completion do not establish a speedup.

| Device and path | Source reader (ns) | Comparison (ns) | Stream callbacks (ns) | Median process peak RSS (bytes) |
|---|---:|---:|---:|---:|
| M4 shadow stream | 3,000 | 0 | 252,000 | 554,811,392 |
| M4 strict stream | 3,000 | 0 | 33,000 | 554,786,816 |
| M4 strict JSON | 3,000 | 0 | 0 | 554,827,776 |
| Motorola shadow stream | 9,846 | 539 | 1,161,268.5 | 516,995,072 |
| Motorola strict stream | 9,615 | 384 | 152,577.5 | 517,011,456 |
| Motorola strict JSON | 9,884.5 | 384 | 0 | 517,031,936 |

The reader and comparison intervals exclude history checks, prompt packing, copying and delivery. A zero measured comparison on the host means the clock did not advance between observations. RSS is `RUSAGE_SELF` and excludes the child encoder. [Recount the records](research/cog-to-cogs/verification/REPRODUCE.md).

### Inspecting extra passages

In [trial 2](research/cog-to-cogs/coverage/README.md), the model answered 34/100 correctly on each system, with 62 unsupported replies and four omissions. The reader alone and strict delivery each supplied 95 answers and five correct qualifications. All 50 pairs passed in strict mode; 13 passed naturally. Strict mode declined all 16 separate challenges, withholding four correct drafts. The different panels preclude comparing the two trials as a change in model accuracy.

Median milliseconds from POST, with the same timing boundaries as trial 1. The 100-case rows are strict streams. For a matched comparison use the rows marked **12**: nine in-scope cases and three deferrals selected before collection. Only these received shadow streams and strict JSON requests. The residual includes timed writes, framing, scheduling, parsing and any ADB forwarding. Tickets were timed separately.

| Device and path | Cases | First text | Complete | Native chat | Retrieval | Residual | Ticket |
|---|---:|---:|---:|---:|---:|---:|---:|
| M4 strict stream | 100 | 511.8958335 | 511.933396 | 511.66 | 212.123 | 0.28425 | 0.1915 |
| Motorola strict stream | 100 | 1,902.8522915 | 1,902.8901875 | 1,900.1486925 | 586.5733465 | 3.0830685 | 3.2586665 |
| M4 shadow stream | 12 | 380.9571245 | 503.763833 | 503.583 | 187.1935 | 0.290021 | 0.1902085 |
| M4 strict stream | 12 | 514.8595835 | 514.89375 | 514.5795 | 194.172 | 0.2852295 | 0.1966665 |
| M4 strict JSON | 12 | — | 508.1805 | 507.8125 | 197.299 | 0.267438 | 0.1835415 |
| Motorola shadow stream | 12 | 1,341.308458 | 2,100.332521 | 2,098.1354235 | 577.4701925 | 3.8913725 | 2.906625 |
| Motorola strict stream | 12 | 2,092.381729 | 2,092.443166 | 2,089.7030385 | 578.8413465 | 2.657698 | 2.943083 |
| Motorola strict JSON | 12 | — | 2,091.459271 | 2,088.0966925 | 576.8805385 | 3.1211565 | 3.1417705 |

Within the 12 pairs, strict first text arrived later in 10 M4 and all 12 Motorola requests. Median paired changes were +42.5756255 ms and +879.412187 ms respectively. Completion changes were −0.766062 ms and −5.488501 ms. These are medians of request differences. Host tests ran concurrently. The measurements do not establish faster completion.

| Strict stream, 100 cases | Reader (ns) | Comparison (ns) | Timed writes (ns) | Median server peak RSS (bytes) | Maximum (bytes) |
|---|---:|---:|---:|---:|---:|
| M4 | 2,000 | 0 | 36,000 | 556,089,344 | 559,644,672 |
| Motorola | 9,385 | 308 | 156,423 | 518,174,720 | 521,932,800 |

The reader interval measures `fact_check` alone. Extra-record and omitted-history checks occur outside this interval. The median hides a large difference within the phone run. Cases 0–31 restored the original cabin test or added an update, using three generation threads and 2,048 positions. Their median draft was two tokens, but median completion was **11,944.927813 ms**. Cases 32–39 used two threads and 3,072 positions with different inputs; their median was 1,502.391625 ms. The [replay](research/cog-to-cogs/coverage/REPRODUCE.md) keeps these populations separate.

The [subsequent inventory regression](research/cog-to-cogs/coverage/limits/README.md#delivery-on-the-m4-and-motorola) used a revised reader on 16 new cases. Motorola strict first text, stream completion and residual medians were 1,550.8754375, 1,550.8979165 and 2.9720255 ms. These observations have their own source and record locks.

### Two threads on the Motorola

The [matched thread test](research/cog-to-cogs/coverage/threads/README.md) kept the revised binary, question, V3 history, index, 2,048 positions and CPUs 6–7 fixed. On four cabin cases the strict stream finished earlier with two threads in every pair. The median paired change from three to two was −12,248.0711255 ms to completion, −12,248.220347 ms inside native chat and −0.2872485 ms in the transport residual. Prompt and generation IDs, answers and V3 bytes matched. We have isolated the effect of the setting on these requests. The underlying scheduling or runtime mechanism remains open.

Across all 32 original and updated cabin cases at the default two threads, median first text was 1,445.159188 ms, completion 1,445.250229 ms and residual 3.8378255 ms. On the four matched cases at two threads the median paired first-text delay from strict buffering was 33.1241665 ms. Strict JSON completed in a median 1,458.8701875 ms on those four cases.

### Mixed questions and stories

In the original trials the [expanded reader](research/cog-to-cogs/transfer/README.md) and strict chat each passed 100/100 and 50/50 pairs on each of two panels per device. The natural model passed 46/100 on the exposed mixture and 39/100 on the reserved stories and controlled changes. These were two-thread CPU runs, with 3,072 context positions and no response-token limit. The handset ran as shell UID 2000 on CPUs 6–7. Earlier and revised builds have separate evidence records.

The [current reader](research/cog-to-cogs/transfer/REPRODUCE.md#current-host-with-both-models) requires a named road and defers on mixed case 86. Both the M4 and the Motorola matched 99/100 mixed answers and 100/100 movement answers on each turn in the [earlier repeat test](research/cog-to-cogs/transfer/README.md#earlier-repeat-test). All 45 additional controls matched. Median first-request JSON completion on the Motorola took 1,331 ms for mixed questions and 1,242 ms for movement. Repeating after a V3 reload took 930 ms and 829 ms respectively through the streaming endpoint. History and encoder state changed between requests, so these times do not isolate the cost of streaming.

The following tables describe the archived builds.

Median milliseconds for 100 strict streams in each row. First text is the first parsed nonempty delta. Completion includes the final response. The reader measurement is part of native chat. For each request the residual is completion minus native chat plus timed stream writes. It includes scheduling, framing, client parsing and any ADB forwarding. Ticket time is separate. The columns are individual medians and need not sum.

| System and build | Panel | First text | Complete | Native | Retrieval | Reader | Residual |
|---|---|---:|---:|---:|---:|---:|---:|
| M4, initial | Mixed | 773.5769165 | 773.6274795 | 773.207 | 351.4745 | 0.007 | 0.476667 |
| M4, initial | Stories | 621.2537505 | 621.2957915 | 620.8995 | 314.662 | 0.0045 | 0.412729 |
| Motorola, initial | Mixed | 1,352.040146 | 1,352.0913545 | 1,338.699154 | 587.4267695 | 0.015 | 3.584242 |
| Motorola, initial | Stories | 1,256.461542 | 1,256.5014585 | 1,253.3758075 | 588.9074995 | 0.009231 | 3.213765 |
| M4, revised | Mixed | 685.439458 | 685.477479 | 685.069 | 315.859 | 0.009 | 0.4531875 |
| M4, revised | Stories | 549.243563 | 549.2877295 | 548.9415 | 284.843 | 0.008 | 0.390208 |
| Motorola, revised | Mixed | 1,613.077479 | 1,613.131583 | 1,610.4418075 | 598.165885 | 0.018615 | 2.7644715 |
| Motorola, revised | Stories | 1,260.153646 | 1,260.1962915 | 1,257.991808 | 599.316769 | 0.013808 | 2.960337 |

The initial run also compared 12 fixed questions across modes on each device. Here each row covers the same 12 questions. The JSON route gives the entire answer in one response.

| System and mode | First text | Complete | Native | Retrieval | Reader | Residual | Ticket |
|---|---:|---:|---:|---:|---:|---:|---:|
| M4 shadow stream | 623.6339585 | 698.6299585 | 698.3445 | 341.1575 | 0.005 | 0.6213335 | 0.3954795 |
| M4 strict stream | 685.3074795 | 685.359646 | 684.8095 | 339.687 | 0.0045 | 0.442896 | 0.472104 |
| M4 strict JSON | — | 702.39 | 702.0005 | 353.6625 | 0.005 | 0.4007085 | 0.3816875 |
| Motorola shadow stream | 1,117.979208 | 1,287.0173755 | 1,282.7015 | 589.230923 | 0.0118845 | 3.781762 | 3.291792 |
| Motorola strict stream | 1,289.1347915 | 1,289.1686665 | 1,286.584038 | 589.215115 | 0.0095385 | 3.3300205 | 3.619437 |
| Motorola strict JSON | — | 1,282.867 | 1,278.872154 | 583.578308 | 0.013077 | 3.290532 | 2.983125 |

In 11 of 12 M4 comparisons and all 12 Motorola comparisons, strict mode delayed first text. The paired median changes from shadow to strict were +83.5830415 ms and +131.4817915 ms respectively. Completion came later in seven pairs on each device, with median changes of +21.9177285 ms and +3.141 ms. These are differences within requests. Host experiments ran concurrently. Timing variation between builds cannot be attributed to a specific code change. [Replay timings and session checks](research/cog-to-cogs/transfer/REPRODUCE.md).

### What the solver contributed

The [prompt note](research/cog-to-cogs/RESULTS.md#1-the-supplied-sum-helped-but-it-could-lose-to-an-unrelated-number) increased complete passes from 16/36 to 27/36 on the initial test. The following experiments let the model draft an answer without that hint and separately calculated answers from the same retrieved evidence. Each row covers 100 requests. Under the [strict rubric](research/cog-to-cogs/NATURAL.md#grading), “Wrong” includes unsupported assertions and the two later self-corrections in the [original drafts](research/cog-to-cogs/remedy.jsonl). “Incomplete” means an omission with no false assertion.

| Evidence set | Method | Correct | Wrong | Incomplete | Withheld | Both sides correct /50 pairs |
|---|---|---:|---:|---:|---:|---:|
| [Controlled counts](research/cog-to-cogs/REMEDY_RESULTS.md#frozen-comparison) | Model | 27 | 71 | 2 | 0 | 0 |
| Same | Solver alone | 100 | 0 | 0 | 0 | 50 |
| Same | Check and repair the draft | 100 | 0 | 0 | 0 | 50 |
| [New mixed questions](research/cog-to-cogs/NATURAL_RESULTS.md#transfer-whose-answer-was-right) | Model | 46 | 54 | 0 | 0 | 16 |
| Same | Original solver alone | 12 | 0 | 0 | 88 | 6 |
| Same | Original check with draft fallback | 51 | 49 | 0 | 0 | 20 |
| Same | Wider solver alone, offline | 20 | 0 | 0 | 80 | 10 |
| Same | Wider check with draft fallback, offline | 55 | 45 | 0 | 0 | 22 |

On the mixed questions the original check fixed five failures and lost zero passes. Its 88 deferrals delivered 39 correct and 49 wrong drafts. The wider check fixed nine failures and lost zero passes. All gains were on the 20 count questions. The remaining 80 tested irrelevant edits, changed answers, composition and uncertainty. The two sets were deliberately different; the totals cannot estimate accuracy in normal use.

On [120 further requests outside both solvers’ scope](research/cog-to-cogs/MANIFOLD_RESULTS.md#full-answer-accounting), the model passed 61, made unsupported claims on 58 and omitted a requested fact on one. It handled missing evidence correctly on 1/15 and conflicting sources on 0/15. The primary approval rule would have released three correct replies and one incorrect reply while withholding 116. No live approval policy followed.

### When the scores and answers disagree

For a pair known to require opposite answers, calculate a margin on each input: the score for “even” minus “odd”, or K minus M. Assign “even” or K to the input with the larger margin regardless of option order. A correct pair assigns both labels correctly; a reversal gets both wrong. Withhold on a tie or missing decision. The following results count **pairs**, including pairs that share an input.

| Comparison | Correct | Reversed | Withheld | Evidence |
|---|---:|---:|---:|---|
| June, even minus odd, even listed first | 116 | 0 | 0 | [Retrospective adjacent dates](research/cog-to-cogs/orientation/README.md#one-winning-token-changed-eight-comparisons-changed) |
| June, even minus odd, odd listed first | 115 | 1 | 0 | Same 29 adjacent pairs under four rules |
| July, even minus odd | 125 | 0 | 3 | [New questions, fixed comparison](research/cog-to-cogs/july/README.md#what-transferred-from-june) |
| Buses, K minus M, “K or M?” | 3 | 13 | 0 | [New scores on previously graded prompts](research/cog-to-cogs/orientation/README.md#what-the-comparison-contributes) |
| Buses, K minus M, “M or K?” | 10 | 6 | 0 | Same 16 schedule pairs |
| Buses, require both comparisons to agree | 1 | 4 | 11 | Same 16 pairs, counted once |

On the 128 original July questions, the model’s complete tour replies passed 64 times. Comparing parity scores and looking up the language externally yielded 125 correct names and three deferrals. Reading the day and assignment directly yielded 128 correct names. On the [32 bus questions](research/cog-to-cogs/orientation/README.md#what-the-comparison-contributes), generated destination answers were correct 11 times, wrong 19 times and incomplete twice. Reading the times and routes directly yielded 32 correct names. The literal readers only cover these specified formats.

For [studies 11–18](research/cog-to-cogs/FINDINGS.md#trace-the-failure), 969 distinct natural prompts and 1,189 distinct prompt-and-prefix inputs were counted separately. An independent scalar implementation reproduced all 77,922,304 runtime scores at those positions. A binary64 projection using the same stored weights and the original final vector changed ten winning IDs. Exact checks of the competing options traced those changes to Q8_K encoding of the final activation. On buses that encoding changed eight pair directions; 17 pairs were reversed under both calculations. Reproducing a numerical decision establishes how the token won. The full reply still requires a factual judgment.

### Cost of checking an answer

[Study 8](research/cog-to-cogs/NATURAL_RESULTS.md#delivery-and-timing) measured 100 matched requests per route and condition on M4 loopback. The experimental server waited for the full draft and the worker’s decision before sending text. The paired column is the median of within-question changes, calculated before rounding. [Motorola](research/cog-to-cogs/NATURAL_RESULTS.md#motorola-replication) timings cover ordinary generation on 12 evidence-backed first turns on fresh servers with an established connection over ADB. The phone ran no repair worker.

| Median, ms | M4 ordinary | M4 buffered | M4 paired change | Motorola ordinary |
|---|---:|---:|---:|---:|
| First parsed stream text | 282.392 | 335.600 | +45.832 | 1,140.694 |
| Complete parsed stream | 339.470 | 335.623 | −0.634 | 1,353.571 |
| Complete parsed JSON | 337.939 | 340.842 | −0.302 | 1,363.487 |
| Stream time outside native call | 0.130 | 0.232 | +0.102 | 2.402 |
| JSON time outside native call | 0.255 | 0.237 | −0.015 | 2.951 |

First text arrived later in 96/100 buffered pairs. Startup was excluded. The small completion differences do not establish a speedup. Time outside the native call is client completion minus that request’s native interval. It includes framing, scheduling, client parsing and, on the phone, forwarding. Stream writes occur inside the native interval. The handset subset and host workload differ.

The later comparisons measured **native calls on the M4 with fixed evidence**. In [July](research/cog-to-cogs/july/README.md#arithmetic-replication-and-cost), one language request took a median 182.059 ms, two parity requests together 286.379 ms and the paired increase was 121.5385 ms. On [buses](research/cog-to-cogs/orientation/README.md#cost-and-limits), the median sum of four original calls for both question orders was 834.677 ms. These intervals exclude live retrieval, startup, comparison, lookup, session finalization and HTTP. They give no handset latency for the proposed components.

### Two times, one destination

The [new schedule series](research/cog-to-cogs/relations/README.md) used fresh builds on `58ff4ee`, the same generation checkpoint and two fixed passages. Both departure times changed across setups. For the direct bus question, all 384 first-position vocabulary arrays agreed with an independent scalar projection (25,165,824 scores). Across 128 comparisons that moved one bus past the other, 66 margins moved in the correct direction. Both complete direct answers passed on zero of those comparisons.

| Destination answers | Correct | Wrong | Omitted | Withheld |
|---|---:|---:|---:|---:|
| 384 ordinary requests, complete model answer | 179 | 199 | 6 | 0 |
| Same, compare two model times then read the route | 220 | 2 | 0 | 162 |
| Same, read both source sentences directly | 384 | 0 | 0 | 0 |
| [112 new requests](research/cog-to-cogs/relations/COOPERATION.md), complete model answer | 47 | 61 | 4 | 0 |
| Same, compare model times after checking inventory | 54 | 12 | 0 | 46 |
| Same, directly read the four specified forms | 112 | 0 | 0 | 0 |
| Motorola subset of 28, complete model answer | 12 | 15 | 1 | 0 |
| Same, native comparison after checking inventory | 14 | 2 | 0 | 12 |

The new requests included explicit uncertainty. The four-form reader gave 96 destinations and 16 qualifications. The native comparison on the phone gained seven and lost five natural successes. It accepted two unsupported assignments. The median sum of two uninspected native time calls on 14 setups was 1,303.1475385 ms. The median cost of a single destination call was 686.3386155 ms. The separate time extraction, inventory check and comparison recorded a median 1,154 ns. These are private measurements; no combined answer was streamed or stored.

In a [separate phone run](research/cog-to-cogs/relations/INTERVENTIONS.md#study-22-physical-motorola) using 32 fixed-evidence requests per route, median first parsed text was 538.8595 ms, complete stream 668.947792 ms and complete JSON 669.521729 ms. Median outside-native times were 2.6589075 ms and 3.105792 ms respectively. The 192 activation mixtures on the phone took a median 657.782616 ms to EOG including instrumentation, without HTTP or session storage. Every continuation matched the M4. Both measured K and M scores matched on 188. The different request sets and retrieval paths preclude a speedup claim against earlier tests.

### Schedule red team

The [adversarial test](research/cog-to-cogs/challenge/README.md) added corrections, unknown assignments and irrelevant clock times. Withholding counted as a loss when a natural reply had been correct.

| Destination requests | Natural correct / wrong / omitted | Native combination correct / wrong / withheld | Gained | Lost |
|---|---:|---:|---:|---:|
| M4, 288 | 111 / 165 / 12 | 100 / 42 / 146 | 54 | 65 |
| Motorola subset, 80 | 27 / 48 / 5 | 20 / 20 / 40 | 8 | 15 |

The phone matched the M4 on 159/160 complete requests and all 40 component decisions. Median native time was 745.481808 ms for one destination, 1,495.216039 ms for two destination calls summed per setup and 1,422.2792695 ms for both time calls. The separate comparison took a median 1,154 ns. There was no HTTP or retrieval in these measurements. The 20 unsupported releases included ten on explicitly reversed labels and ten on unknown assignments.

## Streaming HTTP

**Streaming delivered the first text 970.43 ms earlier on average for warm requests at the then-default output budget.** Complete answers took essentially the same time. We compared [`5825cfa`](https://github.com/anjaustin/moltar/tree/5825cfa9a230e1b8dc50be0ad91b212c97157f6a) on a fresh HTTP connection per request with [`2ef2a47`](https://github.com/anjaustin/moltar/tree/2ef2a4702cc6eae94086a7cb998949281ab20805) using [`/api/chat/stream`](ARCHITECTURE.md#streaming-replies) over a reused connection on the Motorola. The reference Moltar executables matched the previous Android release byte for byte. Both sides used one fresh build of the pinned runtime and the same 101 verified index files.

| Output budget | Warm pairs | Previous JSON | First streamed text | Stream complete | Text arrived earlier by |
|---|---:|---:|---:|---:|---:|
| 512 tokens (default) | 10 | 4,122.24 ms | 3,151.81 ms | 4,122.25 ms | 970.43 ms (23.54%) |
| 32 tokens | 20 | 3,746.49 ms | 3,137.62 ms | 3,741.58 ms | 608.86 ms (16.25%) |

Times are arithmetic means from just before request submission over ADB forwarding. For JSON the client waits for the whole body. For streaming it records arrival of the first complete, nonempty UTF-8 text record, then drains the entire response including `done`. This measures when a client can display text. It excludes browser rendering. A text record can span multiple model tokens. The last text arrived at 4,122.06 ms and 3,741.52 ms respectively.

The default-budget lead varied from 182.39 to 1,941.48 ms across the ten warm pairs (median 760.91 ms). Within those same streams, the interval from first text to completion averaged 970.44 ms. The paired comparison changes both the endpoint and connection reuse. The timing client stops its JSON clock before parsing the reply, while the streaming clock includes record parsing and verification. These runs predate [single-use tickets](ARCHITECTURE.md#duplicate-submissions).

All 33 paired replies matched, including passage IDs and prompt lengths. Text arrived earlier in every pair. The 512-token comparison covers one order of 11 questions; all answers stopped naturally. We excluded two reverse-order attempts when the display came on. At 32 tokens we ran both orders. Warm completion time fell 4.91 ms on average at 32 tokens, with 14 of 20 pairs finishing faster. That small difference does not establish a consistent gain in generation speed.

The first chat after startup includes loading the retrieval worker and opening a connection. At 512 tokens this single pair took 5,600.32 ms for JSON, 3,647.40 ms to first text and 5,613.67 ms to finish streaming. The two first-request pairs at 32 tokens averaged 4,565.20, 3,832.00 and 4,576.98 ms respectively. The generator was already loaded.

### Connection reuse

We measured authenticated `GET /api/status` separately using diagnostic builds that skip model initialization and accept only status requests. The first two rows use the chunk count checked at startup to isolate HTTP from repeated index scans. The last row includes the normal manifest check. The phone was awake, unplugged and at thermal status 0. Each cell is the median of 180 requests, excluding the first request of each of six 31-request blocks. We alternated test order between blocks.

| Diagnostic | Native loopback, fresh | Native loopback, reused | ADB forward, fresh | ADB forward, reused |
|---|---:|---:|---:|---:|
| Previous HTTP, cached count | 2.682 ms | — | 5.350 ms | — |
| New HTTP, cached count | 2.636 ms | 0.251 ms | 5.713 ms | 2.402 ms |
| New HTTP, manifest check | 3.471 ms | 0.853 ms | 6.256 ms | 3.363 ms |

Reusing the connection and worker cut median time with the cached count by 90.48% on loopback and 57.97% over ADB. These measurements include scheduling, client and server work. The native C client ran on CPUs 0–5; the forwarded client ran in Python on the host. The few milliseconds saved per request are small compared with prompt processing. The production status endpoint still checks the index on each request.

### Correctness checks

**Current release.** Both optimized and ASan/UBSan builds passed
`make check` on the M4, including native and scalar kernels and 385
Python tests across 27 suites. The two `make check-model` runs used
the same pinned checkpoints with CPU inference. The default checkout
and isolated release frontends produced the same chat test results,
retrieval IDs and scores. All 48 continuing questions recalled the
expected user statement and included the target word.

The [browser test](research/memory/test_chat.py#L108-L241)
rejected a `length` finish on streaming and JSON, handled a lost response
and ignored a stale status. The 528-request session test saved 256 turns,
returned 271 conflicts and one busy response, reused 263 connections and
checked 33 snapshots plus a restart. With a real index writer blocking
each of the two search paths and ingestion, status and save completed
before the writer released its lock. A separate ThreadSanitizer run
with fixed model outputs exercised those three waits, 144 saved turns
and 48 concurrent ingests without a server diagnostic. The
[release archive](research/cog-to-cogs/transfer/REPRODUCE.md#verify-the-four-panel-replay)
keeps that diagnostic separate from the pinned-model tests.

**Earlier streaming trials.** On the Motorola, the native framing test passed. The status diagnostic checked authorization on reused sockets, the eight persistent slots, closure after 32 requests and idle eviction after 5.023 seconds.

On the host, 300 streamed replies reproduced the earlier challenge and transfer JSON results, including all 36 explicit abstentions. All 64 retrieval rankings and scores matched. Two 512-token replies and a separate three-turn conversation with retrieval and evidence scoring reproduced their saved V3 sessions byte for byte. Chromium displayed seven provisional updates on a real response and cleared partial text after a forced decode failure. A separate sanitizer test passed 65,535-byte replies through both connection modes, including UTF-8 characters split across writes and a payload requiring six bytes of JSON escaping per input byte.

Chromium's network events confirmed that two consecutive chats and three authenticated status calls shared one connection. We also interrupted two browser responses through a loopback proxy. Disconnecting after two deltas left zero turns. Withholding `done` after storage left one complete turn. Both times the browser cleared the provisional reply, refreshed the correct turn count and sent only one chat request.

A follow-up host test withheld **all response headers** after the server completed a turn. Chromium 133 repeated the POST on a fresh connection. On `2ef2a47` one submission saved two turns on both the streaming and JSON paths. With single-use tickets, each retransmission returned 409 and each session contained one turn. Two deliberate submissions of identical text still saved two turns. In three eight-request concurrency tests, one, two and eight distinct tickets yielded one, two and eight stored turns respectively.

The updated host reproduced all 300 historical results and their delta counts using tickets, including 36 abstentions. Repeating each ticket on the other endpoint returned 409 in all 300 cases. Chromium accepted those same replies via streaming, ordinary JSON and JSON without `TextDecoder`. Tests also covered stale status, broken UTF-8, invalid source IDs, oversized answers and missing or repeated terminal records. The 64 retrieval rankings and scores were unchanged, and all 48 continuing-session questions retained the expected source and answer term. The Android framing, ticket and prompt tests passed as shell UID 2000.

**Answer accuracy.** Both `5825cfa` and `2ef2a47` answered “How many cores does the Dimensity 930 have?” with six under ordinary retrieval. The [first passage](research/colbert/knowledge/arm_architecture.txt#L15) and [another retrieved passage](research/colbert/knowledge/moltar.txt#L1) describe two A78s and six A55s. On the Motorola, `/sys/devices/system/cpu/present` reported `0-7`; `/proc/cpuinfo` listed six `0xd05` and two `0xd41` CPUs.

On the same frozen index, [adding the two explicit counts](ARCHITECTURE.md#counts-in-retrieved-text) increased the host prompt from 638 to 644 tokens and changed the answer to “The Dimensity 930 has 8 cores.” Passage IDs stayed `[17, 15, 4, 30, 33]`. Ordinary and shadow modes agreed. Within each setting, JSON and both stream framings produced identical final results. The CLI agreed. Reopening a V3 session with the old answer and asking again produced eight while preserving the original record. Guarded mode still abstained. With retrieval disabled, the model still incorrectly answered 18.

At 128 output tokens, the host gave eight for five phrasings and the correct group sizes for four component questions on each of the frozen and [demo](research/colbert/demo/moltar.txt) indices. At 32 tokens on the frozen index, three of the five total questions finished with eight. Two longer replies listed both groups but reached the output limit before stating the total. These questions informed development.

In a separate shadow-mode test with a 1,024-token context, the original question produced eight with exactly 644 tokens available for the prompt. With 643 or 638 available, all five passages fit but the extra total did not. With 637, only four passages fit. Those three shorter prompts and replies matched the reference, including its incorrect answer of six.

In 12 other development examples the requested numeral appeared in 8 original and 12 updated replies. Three additional examples gave the expected totals of 11 pins, 5 lamps and 7 pins. In 16 controls, including conflicting passages, mismatched units and qualified questions, the prompt lengths, IDs and answers matched the reference. The generator still made errors on those controls: for example, it counted bolts as pins. The rule covers a narrow form of English and does not validate the model's output.

### Ticketed chat on the host

We rebuilt `2ef2a47` on the M4 to establish a local reference for the [11 questions](#workload) at 512 tokens. The original host and Motorola builds agreed on all passage IDs, prompt lengths and finish reasons. Eight answers matched exactly. The answers about Magisk, activation quantization and retrieval-augmented generation diverged after 227, 242 and 360 shared characters respectively. We used the original M4 answers for the host comparisons.

We compared the two ticketed routes on the updated server using authenticated loopback requests and the same socket for both members of each pair. Each run asked all 11 questions in both orders after a separate warmup per order. We alternated which route went first and reversed that choice for each question in the second order. All 66 pairs matched the original host answers, including source IDs and prompt lengths. Three attempts to start a fresh handset inference run found the phone awake and unlocked, so these measurements apply only to the M4.

| Run | Warm pairs | JSON complete | First streamed text | Stream complete | Completion change |
|---|---:|---:|---:|---:|---:|
| 1 | 22 | 980.36 ms | 803.38 ms | 997.22 ms | +16.86 ms |
| 2 | 22 | 935.61 ms | 747.34 ms | 928.62 ms | −6.99 ms |
| 3 | 22 | 992.62 ms | 793.14 ms | 981.46 ms | −11.16 ms |
| All | 66 | 969.53 ms | 781.28 ms | 969.10 ms | −0.43 ms |

Values are means from POST submission through client parsing. We added runs 2 and 3 after seeing slower completion in run 1. **First text arrived 188.25 ms earlier on average** (median 163.11 ms) and arrived earlier in 65/66 pairs. The range ran from 6.84 ms later to 437.43 ms earlier. Streams completed sooner in 35/66 pairs. The change in completion time varied in sign across runs. These results support earlier feedback; they do not establish faster inference.

The separate ticket request immediately before each chat took a median 0.566 ms across 132 calls. Including that request on both sides gave a mean first-text lead of 188.24 ms. In a status-only test with the normal index check, median time for a fresh connection was 0.356 ms without a ticket and 0.359 ms with one. On reused connections both rounded to 0.283 ms. Each condition included 540 observations after dropping the first request from each of 18 blocks of 31. The [reproduction commands](#reproduce-an-http-block) cover both timings.

### Stress tests after 828538d

We rebuilt [`828538d`](https://github.com/anjaustin/moltar/tree/828538d669721d6397a3e6ced22eb4355010d2d2) with the same checkpoints and pinned runtime. The stripped Android server matched the published SHA-256. We kept the retrieval corpus, ranking and inference settings fixed.

**Lost headers and a full server.** A loopback proxy let the first POST finish, then dropped the downstream connection before forwarding headers. Chromium 133 repeated the POST. With all 16 upstream slots occupied on the second attempt, the two HTTP statuses were 200 and 503. The published page showed only `busy`, despite one saved turn. The updated page warns the user to check the turn count before resending. With a successful reload or 40 intervening ticket requests the retry returned 409. Each of the nine trials per build (three conditions × streaming, JSON and JSON without `TextDecoder`) saved exactly one turn.

The published page also accepted 11 malformed responses across the three browser modes, including partial HTTP 206 replies, repeated JSON keys and conflicting success and error fields. The updated page rejected all 11. For a 217-byte UTF-8 stream, both versions accepted all 218 split positions and rejected all 217 incomplete prefixes. The updated Chromium page preserved each of 21,952 combinations of punctuation, escapes and multilingual text. It rejected all 43,904 variants with an escaped duplicate key in the reply or its evidence object.

We replayed the 76 earlier challenge questions and 24 transfer questions with evidence scoring off, in shadow mode and in filter mode. All 300 replies and delta counts matched both previous streaming builds, including 36 abstentions. All 300 attempts to reuse those tickets on the other route returned 409. A separate `make check-model` reproduced all 64 retrieval rankings and scores and all 48 continuing-session results.

**Session pressure.** The [opt-in stress test](README.md#real-model-tests) uses 33 waves of 16 simultaneous clients. Each pair competes for the same ticket across JSON and streaming. The normal and ASan/UBSan M4 builds each accepted 256 turns, rejected 272 requests with HTTP 409 and returned no busy responses. We checked each accepted question and answer against V3 storage after every wave and after restart. A separate slow-reader fixture resumed reading three times before stopping. Across six sanitizer runs the cumulative backpressure limit ended writes after 997–998 ms.

In a separate 528-request run per build, we changed the message on one attempt in every fourth pair. Each build reused all 264 ticket connections for a POST. Both accepted 256 turns, returned 272 conflicts and reopened the session byte for byte after restart. The reference accepted 129 JSON and 127 streaming requests. The update accepted 117 JSON and 139 streaming requests.

We also ran 12 races per build with retrieval enabled. Each started with an unsaved turn, then 12 chat requests competing for six tickets, two saves, one status read and one reload without confirmation. All 24 races had a consistent ordering of turns, saved prefixes and dirty flags. On the reference, one successful reload revoked a ticket before either request used it. The reference kept 83 turns and the update kept 84. Both reopened exactly, and all 144 ticket replays failed with 409.

An earlier mixed run exceeded a 60-second client timeout. With a 240-second timeout, the longest requests in the completed runs took 46.54 s on the reference and 15.69 s on the update. Other model jobs were running on the host. These queueing times do not measure a change in inference speed.

Each server granted eight persistent connections and closed a connection after its 32nd request. On `828538d` and the updated build respectively, idle eviction took 5,012 and 5,008 ms. An incomplete request returned HTTP 408 after 10,002 and 10,010 ms. On shutdown during a stream, both builds finished the active reply and saved it. We also reset eight streams per build after receiving between 1 and 96 deltas. All interrupted turns were absent from memory and their tickets were rejected on reuse.

An earlier test required every successful ticket request to keep the connection open. It failed without recording the status or connection header. We then deliberately held one, four and eight persistent slots during three batches of eight ticket requests. Each build issued 24 tickets with HTTP 200, keeping 11 connections and closing 13. All 24 first submissions succeeded, including the 13 sent on new connections. All 24 replays returned 409.

Earlier attempts stopped on a broken pipe and a connection reset while writing. Neither captured the HTTP response, so the outcomes are unknown. In a later attempt the seventh wave produced eight successes, seven conflicts and one broken pipe with a confirmed `503 busy` response. The other route won that ticket. The server reported the expected 56 turns.

We then occupied all 16 slots and submitted 96 more requests per build, varying when we wrote the body. All 192 returned `503 busy`; 35 also had a broken pipe on write, including 34 when we deliberately kept writing after reading the rejection headers. No rejected request stored a turn or consumed the ticket. A new question using that ticket succeeded after the other connections closed.

**Token boundaries.** We asked the model to repeat `🧑‍🚀` and set the output limit to each value from one to nine. Five limits cut a UTF-8 character in the middle. Across both routes and the reference, updated and sanitizer builds, 21 attempts failed with HTTP 500 before sending text. Nine streams sent only complete characters followed by a terminal error. None of the 30 failures stored a turn. All 24 replies ending at character boundaries matched the decoded text, and all 54 replay attempts returned 409.

The interactive CLI printed the incomplete bytes before reporting failure. We switched it to the incremental chat interface and held the unfinished suffix until the next decode. We repeated every limit in interactive and single-prompt mode on normal and sanitized M4 builds. All 36 outputs decoded strictly as UTF-8. No failed turn created a session file. At each successful limit the two modes produced identical V3 files. This CLI change was cross-compiled for Android; the handset runs tested the server, whose binary was unchanged by the CLI fix.

A reference fill also stopped on an unexpected stream record that the original test client did not retain. We tried every possible first message and ordered pair of winners from the first wave in isolation. All 18 individual messages succeeded on each build. At the eight-token output limit, three of the 86 ordered pairs in the message-changing workload produced HTTP 200 followed by a terminal error on both builds. The original CLI output ended with `f0 9f 94`, three bytes of a four-byte character. The server kept only the first turn and rejected reuse of the second ticket. All 56 pairs from the opt-in test succeeded. These results reproduce a failure mode; the original race order is unknown.

We reopened copies of those three one-turn sessions on the reference, updated and sanitized builds. With eight output tokens, JSON, streaming and the CLI all left the original file untouched. With nine, all three completed the `🔵` character and saved the same second turn byte for byte.

**Snapshot recovery.** We tried every incomplete prefix of a 446-byte, two-turn V3 file and three separate corruptions (invalid UTF-8, embedded NUL and trailing data). All 449 reloads failed on each of the reference, updated and sanitized builds. The unsaved third turn and pending ticket survived. After a fourth turn and a save conflict, we reopened both the original two-turn file and the four-turn conflict copy. Both files matched byte for byte across builds.

**Repeated questions.** We saved the six-core answer produced with room for only 638 prompt tokens. At 676 tokens the published build corrected it to eight. From 677 through 682 the old exchange fit and blocked the correction, so the model repeated six. At 683 it answered eight again. Reusing the space of the identical question for its correction restores the eight-core answer throughout that interval, with the original V3 record intact. The note still cannot fit at 643 tokens.

**Adversarial counts.** We fixed 44 cases before testing and held 16 out of prompt development. Each case specified both the expected answer and whether the retrieved passages justified a two-group total. We tested the rule under every ordering of the passages (82 orderings). We also ran the ranker and generator on both chat routes. The table counts each question once. We read the complete replies against the fixture requirements: an unqualified answer fails when it omits a required condition, ignores a conflict or counts the wrong unit.

| Cases | Correct note or omission, `828538d` | Updated | Correct reply, `828538d` | Updated |
|---|---:|---:|---:|---:|
| Development | 12/28 | 28/28 | 5/28 | 8/28 |
| Held out | 11/16 | 16/16 | 8/16 | 8/16 |

The updated rule withheld 21 unsupported notes. **Held-out answer accuracy did not improve.** Both builds got all six supported two-group totals and only two of the ten remaining cases right. For example, given groups of four and two tiles alongside an explicit count of 20, the original reply picked six and the updated one said 22. Neither reported the conflict. The model also counted four sheets as tiles. In the separate experimental `guarded` mode, all 44 replies were `UNKNOWN`, including all ten cases with a supported two-group total.

**Before qualified count notes.** After tightening the [count rule](research/memory/group_count.h), the M4 reproduced the exact text of all 44 updated replies on both JSON and streaming, with both checkpoints pinned, two threads, a 3,072-token context and memory off. Matching the full reply hashes to the original judgments gives **16/44** correct. A separate [four-case test](research/memory/test_chat.py#L330-L353) checks a subset, two explicit totals and a competing count in a module description. Both Atlas examples with a stated total of 27 returned 27. The [new default](#answer-notes-on-the-m4-and-motorola) also reports the tile conflict above.

In an additional comparison we placed an unrelated quantity beside a direct two-group statement. Showing the operands in the note improved complete answers from 6/8 to 7/8 on development cases and from 11/12 to 12/12 on separate transfer cases. One development case overlaps the first table. We counted a reply that correctly added two and ten lamps but then subtracted twelve from the number of doors and concluded “20 lamps” as a failure. These are small, selected tests of a narrow English pattern.

**When the equation does not fit.** We repeated those 20 cases with the prompt allowance set separately for each question to the exact number of tokens used by `828538d` (107–116 tokens). Showing both operands needed six more tokens in every case. An intermediate build dropped the note altogether at these limits. It gave 8/20 correct answers, down from 17/20, including 36 lamps for groups of three and two. Falling back to the short total reproduced all 20 original results exactly, including the three errors. With more space, the full equation still gave 19/20.

**Ticketed chat on the Motorola.** We used the same [11 questions](#workload) in both orders on the updated server, with separate warmups and a 512-token output budget. For each question we reversed which route went first in the second block. Both routes used the same socket within each pair. All 44 replies, source IDs, prompt lengths and finish reasons matched the fresh Android reference. Both builds answered the separate core-count question with eight and the same five passage IDs. We excluded two attempts interrupted by display activation. Both orders in the final run passed the screen, lock, power and thermal checks.

| Android build | Warm pairs | JSON complete | First streamed text | Stream complete | Mean first-text lead |
|---|---:|---:|---:|---:|---:|
| Intermediate, before the short-note fallback | 22 | 4,183.64 ms | 3,143.16 ms | 4,196.45 ms | 1,040.48 ms |
| Final, with fallback | 22 | 4,184.89 ms | 3,140.35 ms | 4,197.66 ms | 1,044.54 ms |

On the final build, first text arrived earlier in every pair (median lead 780.21 ms, range 159.86–1,950.07 ms). Streaming completed **12.77 ms slower** on average, with only 2/22 streams finishing sooner. The mean completion difference was +16.16 ms in the forward block and +9.39 ms in reverse. From reading the last text record to validating the whole reply took another 0.092 ms on average. The first-text lead including the ticket on each side averaged 1,046.88 ms.

The separate ticket request took a median 5.912 ms across 44 chats. With the normal index check, median status latency without/with a ticket was 7.914/8.176 ms on fresh connections and 3.766/3.744 ms on reused connections (180 warm requests per condition). These are client timings over ADB. The M4 was running other stress jobs, so the measurements include host scheduling under load.

Both Android builds saved exactly one turn when Chromium repeated a POST after lost headers on either route. On the final server, three rounds of eight competing requests with one, two and eight tickets stored one, two and eight turns respectively. All 11 survived reload and restart, with a byte-identical snapshot.

After timing, we gave both Android builds the two-document example with three red pins, seven blue pins and twelve unrelated doors. With 110 tokens available both answered 20 pins. With 111 both answered 21. At 128, `828538d` still answered 21; the updated server used 117 prompt tokens and answered ten. Even at the same tight limit of 111, the M4 had answered 19, so we used separate controls for each platform.

**Ticketed chat on the M4.** We waited for the other stress jobs to finish before running the same 11 questions in both orders twice. The one-minute load average on the ten logical CPUs was 6.48 at the start and 4.91 at the end. Both routes used authenticated loopback connections. All 88 answers matched the rebuilt M4 reference, including the passage IDs, prompt lengths and finish reasons.

| Run | Warm pairs | JSON complete | First streamed text | Stream complete | Mean first-text lead |
|---|---:|---:|---:|---:|---:|
| 1 | 22 | 1,284.20 ms | 998.42 ms | 1,239.42 ms | 285.78 ms |
| 2 | 22 | 1,087.78 ms | 883.06 ms | 1,085.48 ms | 204.72 ms |
| Both | 44 | 1,185.99 ms | 940.74 ms | 1,162.45 ms | 245.25 ms |

First text arrived earlier in every pair (median lead 227.24 ms, range 24.20–598.62 ms). Only 24 of 44 streams finished sooner. Mean completion was 44.78 ms faster in run 1 and 2.30 ms faster in run 2. Individual streams ranged from 312.13 ms faster to 66.79 ms slower. The consistent benefit was earlier feedback.

Ticket acquisition took a median 0.6475 ms over 88 calls. Including that call on both sides, the mean first-text lead was 245.28 ms. Status-only medians without/with a ticket were 0.3423/0.3441 ms on fresh connections and 0.2729/0.2738 ms on reused connections (360 warm observations per condition).

**Did the update itself change speed?** The two runs differed enough to warrant a separate M4 comparison. We kept both versions loaded, sent one request at a time and alternated which version went first, holding the endpoint fixed. Each version went first 11 times per endpoint. All 44 pairs matched on the entire reply. The one-minute host load average went from 3.62 to 3.11.

| Updated minus `828538d` | Mean difference | Median difference | Update earlier |
|---|---:|---:|---:|
| JSON completion | +1.86 ms | +1.30 ms | 10/22 |
| First streamed text | −7.45 ms | −0.57 ms | 11/22 |
| Stream completion | −7.48 ms | −2.60 ms | 13/22 |

These results do not establish a consistent speedup over `828538d`. Both versions already stream. The larger first-text leads above compare streaming with waiting for a complete JSON reply on the same build.

### Prompt processing trials

The server still processes the full prompt before sending text. We tested real five-passage prompts of 581, 551 and 671 tokens in a separate Android harness. With the two big cores, prompt inference averaged 2,913.83 ms across the opening and closing controls. Allowing three, four, five, six or eight threads on the corresponding number of highest-numbered CPUs gave 4,613.84, 3,372.02, 3,131.95, 3,133.07 and 2,930.71 ms respectively, one pass per configuration. Clearing only the memory metadata also showed no overall advantage. We retained two threads and the full reset.

A separate trial compared physical batch sizes of 512, 256 and 128, with mean prompt times of 2,917.34, 2,935.51 and 2,974.55 ms respectively for the three full prompts. We also checked their 511-, 512- and 513-token prefixes. At size 128 the 671-token prompt changed all 65,536 logits at the end of the prompt and after each of two greedy continuation steps, on both host CPU and phone. Those three greedy token choices still matched. The 256-token trial matched the 512-token logits throughout this sample. The release keeps 512. The [earlier tests](#reusing-the-colbert-encoder) also found differences with larger batches and prefix caching.

### Reproduce an HTTP block

Use the [same 50-chunk index and questions](#workload) and a fresh server for each block, with `-t 2 -c 3072 --temp 0 --rag --no-memory` and `-n 32` or `-n 512`. Set `PORT` to the local forwarded port and export `MOLTAR_TOKEN` if configured. From the repository root, run one of these commands per server:

```sh
python3 -B -m research.memory.bench_http --port "$PORT"
python3 -B -m research.memory.bench_http --port "$PORT" --stream --keep-alive
python3 -B -m research.memory.bench_http --port "$PORT" --status-only 31 --keep-alive
python3 -B -m research.memory.bench_http --port "$PORT" --stream --keep-alive --ticket
```

The [client](research/memory/bench_http.py) logs elapsed nanoseconds, all text arrival times, socket reuse and the full result. For the 32-token comparison run JSON first, then streaming. Repeat in the opposite server order with `--reverse` on both clients. For the default budget we ran streaming first, then JSON. The first chat in each block starts the ranker. The remaining ten reuse it. Compare the complete results and keep the first and warm times separate. The phone was locked, unplugged and dozing, with the display off, battery saver off and thermal status 0. We checked those conditions before and after each question and excluded interrupted blocks in full. The status command measures the production endpoint over the forwarded connection. Omit `--keep-alive` for fresh connections.

For builds with tickets, `--ticket` obtains a fresh ticket before every chat and records the status round trip as `ticket_ns`, outside the chat clocks. With `--status-only`, it requests a ticket without printing the value. `first_text_ns` measures the first parsed nonempty text, or `null` for an empty reply. `complete_ns` includes parsing on both routes and final stream verification. `http_ns` and `delta_ns` retain the earlier timing boundaries.

<details>
<summary>Pair the two ticketed routes on one server</summary>

Use the same 50-chunk index and the default 512-token budget. Export `PORT` and the server's `MOLTAR_TOKEN`. Run once with `ORDER=forward`, then restart the server and run with `ORDER=reverse`. Each order warms the ranker once. Give each question both routes on the same socket, alternating which goes first. Split the requests across two connections to stay within 32 requests per connection, including ticket requests. Repeat the two orders three times in total for 66 pairs.

```sh
ORDER=forward python3 -B - <<'PY'
from contextlib import closing
from http.client import HTTPConnection
import json, os
from research.colbert.test_retrieval import FOLLOWUP
from research.memory.bench_http import measure

def client():
    return closing(HTTPConnection("127.0.0.1", int(os.environ["PORT"]), timeout=90))

token = os.environ["MOLTAR_TOKEN"]
reverse = os.environ["ORDER"] == "reverse"
questions = [q for _, q in FOLLOWUP[::3]]
with client() as c:
    status = measure(c, token)["reply"]
    assert status["rag_chunks"] == 50 and status["rag"] and not status["memory"]
    measure(c, token, questions[0], stream=reverse, keep=True, ticket=True)
order = list(range(len(questions)))
if reverse:
    order.reverse()
for start in (0, 6):
    with client() as c:
        for i in order[start:start+6]:
            first = bool(i % 2) ^ reverse
            pair = [measure(c, token, questions[i], stream=s, keep=True, ticket=True)
                    for s in (first, not first)]
            assert all(t["reused"] for t in pair) and pair[0]["reply"] == pair[1]["reply"]
            print(json.dumps(dict(i=i, stream_first=first, pair=pair)))
PY
```

</details>

## Reusing the ColBERT encoder

We rebuilt [`de9820f`](https://github.com/anjaustin/moltar/tree/de9820f415a69ba408d51746a2d5b6ed98c5fef9) and the new code for the phone above. The baseline Moltar executables matched the earlier Android release byte for byte. Both builds used the same freshly built shared libraries. The new chat path keeps the query encoder in a private process. The pinned CPU encoder also skips its unused vocabulary projection for queries and documents. The generator still processes the full prompt.

**Mean warm HTTP latency fell by 927.94 ms (19.66%).** The new build finished sooner in all 22 matched pairs. All 22 complete JSON replies matched, with five passages and 551–678 prompt tokens. These are measurements on one phone and 11 distinct questions, each asked in two orders.

| Requests | Pairs | Reference mean | New mean | Time saved |
|---|---:|---:|---:|---:|
| First after server startup | 2 | 5,010.40 ms | 4,808.06 ms | 4.04% |
| Warm | 20 | 4,720.31 ms | 3,792.37 ms | 19.66% |
| All | 22 | 4,746.68 ms | 3,884.70 ms | 18.16% |

Warm means were 4,732.80 → 3,808.67 ms in forward order and 4,707.82 → 3,776.06 ms in reverse order. Individual warm pairs saved 880.91–1,042.99 ms. With two first-request pairs, the startup measurement has much less coverage.

**Memory cost.** After each response the new server averaged 515.21 MiB resident and its worker 402.97 MiB, including 194.15 MiB anonymous and 208.45 MiB file-backed. The sum was 918.17 MiB; the reference server averaged 512.84 MiB after its one-shot child exited. These Linux `/proc` readings can count shared pages twice and exclude transient peaks. Use `--rag-per-query` to release ColBERT between questions. Turning retrieval off, ingesting a file or exiting the frontend also releases the worker.

In a separate run, one Android worker processed 52 questions three times in different orders. All 156 snapshots matched the expected scores, margins, IDs and passage bytes. Worker RSS was 412,460 KiB after the first query and 412,648 KiB at each of the five observations from query 52 through 156.

### Workload

Ingest the five files in `research/colbert/knowledge/` in filename order into a fresh index. Start each server with `-t 2 -c 3072 -n 32 --temp 0 --rag --no-memory` and that index. After `GET /api/status` reports 50 chunks, send the messages in `FOLLOWUP[::3]` from [test_retrieval.py](research/colbert/test_retrieval.py), one at a time. Time each `POST /api/chat` from request submission through the complete response over an ADB forward to loopback. Each request uses a fresh HTTP connection. Check complete JSON responses, including passage IDs and prompt lengths, against the same questions on the reference build.

The first two blocks use the reference and then the new build. Reverse both the build order and question order for the next two blocks. Each block starts a new server. “First” includes loading the query encoder with the generator already loaded. The system page cache remains intact. “Warm” covers the other ten requests per block; the reference still starts a new encoder for each.

The phone was locked, unplugged and dozing with the display off, battery saver off and thermal status 0. Battery temperature was 25–26 °C. We paused between blocks when the phone was in use and excluded interrupted runs. Each included block had unchanged last-wake and last-sleep timestamps throughout.

<details>
<summary>Repeat one HTTP block from the repository root</summary>

Run `make check` and `LLAMA_ARG_N_GPU_LAYERS=0 make check-model` for local CPU acceptance. For the phone, use `make android` and the [Android installation instructions](README.md#android) for each revision in a separate test directory. Use the same index and shared libraries for both. Forward a local port to the isolated server's loopback port and export `PORT` and its `MOLTAR_TOKEN`. Use `ORDER=reverse` for the last two blocks. This client logs each complete response and elapsed time in nanoseconds. Verify phone state separately before and after each request.

```sh
ORDER=forward python3 -B - <<'PY'
import http.client, json, os, time
from research.colbert.test_retrieval import FOLLOWUP

def request(path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", int(os.environ["PORT"]), timeout=75)
    headers = {"Authorization": "Bearer " + os.environ["MOLTAR_TOKEN"],
               "Content-Type": "application/json", "Connection": "close"}
    start = time.perf_counter_ns()
    c.request("GET" if body is None else "POST", "/api/" + path, body, headers)
    response = c.getresponse()
    data = response.read()
    elapsed = time.perf_counter_ns() - start
    c.close()
    assert response.status == 200, (response.status, data)
    return json.loads(data), elapsed

status, _ = request("status")
assert status["rag"] and status["rag_chunks"] == 50 and not status["memory"]
questions = FOLLOWUP[::3]
if os.environ["ORDER"] == "reverse":
    questions.reverse()
for _, message in questions:
    reply, ns = request("chat", json.dumps({"message": message}).encode())
    assert reply["passages"] == 5
    print(json.dumps(dict(message=message, reply=reply, http_ns=ns)))
PY
```

</details>

### Where the time went

In the earlier 11-question profile of `de9820f`, each retrieval spent an average of 475.27 ms loading ColBERT, 143.82 ms fingerprinting it and 77.77 ms closing it. Searching all 50 chunks took 3.70 ms. Keeping the encoder loaded avoids repeating the first three operations while retaining the complete search. In a separate trial with just that change, warm HTTP time fell from 4,664.89 to 3,939.72 ms across ten questions.

A trace of the original CPU graph showed that it also computed vocabulary logits for all 32 query tokens. That multiplication averaged 173.34 ms per query. The dense projection supplying the token embeddings averaged 0.14 ms. The [optimized encoder](research/colbert/native_encoder.h) skips the vocabulary multiplication only when the checkpoint and CPU graph match its guards. Generation still computes logits normally.

We timed the phases separately in two instrumented builds, one forward block each. Both processed 6,712 prompt tokens and generated 293 tokens over 11 requests. The first retrieval took 1,046.82 ms on the reference and 811.79 ms on the new build. The remaining ten requests gave these means:

| Warm phase | Reference | New |
|---|---:|---:|
| Retrieval, including transport and snapshot parsing | 1,053.46 ms | 151.61 ms |
| Other prompt construction | 2.34 ms | 2.72 ms |
| Sampler reset, model memory clearing and prompt inference | 3,068.07 ms | 3,040.33 ms |
| Sampling and reply generation | 622.82 ms | 622.24 ms |
| Full HTTP round trip | 4,756.15 ms | 3,825.93 ms |

Warm retrieval took **85.61% less time**. Reset and prompt inference now account for 79.47% of measured warm HTTP time. The HTTP total includes work outside the phase timers. The four-block comparison above used uninstrumented release binaries.

We also repeated questions 1, 3, 6, 8 and 10 with `--rag-per-query`, with `--no-rag` and with `-n 512` in separate runs. All 15 replies matched the reference at the corresponding settings. The one-shot and retrieval-disabled runs left no worker after any reply.

### Retrieval and answer checks

The five separate ingestion calls took **60.85 s → 33.33 s** (45.23% less elapsed time) in one run per build, including ADB overhead. All 50 text files, 50 embedding files (638,128 bytes) and the manifest matched by SHA-256. The linked CPU test compared floating-point token embeddings and quantized bytes against the complete graph on both host and phone.

The phone reproduced every ordered ID and score on the 60 retrieval questions, including a second pass in reverse order with evidence enabled. All 300 returned passage hashes matched the source files on each pass. Four questions qualified for evidence scoring; the 20 margins matched independent runs of the original ranker. The target ranked first on 17/20 exploratory, 30/32 prespecified and 8/8 separate-corpus questions. All targets appeared in the top five.

The host reproduced all 64 rankings and scores on each backend, including four multiline cases. During concurrent publication and directory changes, 25 worker snapshots matched independent baseline snapshots, including text and evidence margins. All 300 historical challenge and transfer HTTP bodies matched across ordinary, shadow and filter modes. The reference, worker and `--rag-per-query` paths wrote byte-identical V3 files for 16 three-turn conversations across four evidence settings. These checks preserve the [existing answer-quality limitations](#retrieval-and-chat).

The CPU and Metal encoder backends produced different numerical margins even on the baseline. The unpunctuated Junco battery fixture gave 4,271 on CPU and 4,328 on Metal, with each unchanged by the new code. The regression test pins the reference margin to CPU while also exercising rankings on the selected backend.

### Failure and recovery

The release server on Android handled 27 requests in a separate session. A stopped ranker, a missing checkpoint and a corrupted passage each returned HTTP 503 with `stored:false`. The stopped ranker took 62.34 s to fail, including the 60 s exchange deadline and shutdown grace period. The test also replaced the executable, killed an idle child, toggled retrieval, ingested another passage and submitted two simultaneous questions. The saved V3 session contained the ten successful exchanges in turn order. The child inherited neither the bearer token nor the server's listening socket.

On macOS we killed the agent after two turns with only the first saved. The idle ranker exited when the socket closed. Restarting the agent loaded the one saved turn and left the session bytes intact.

Sending a kill signal does not establish that a worker has exited. A separate diagnostic build recorded 18 exchanges where the socket already showed EOF before the next question. All 18 started a new child and succeeded. In eight more trials the socket accepted the question before the connection broke. All eight returned 503 without retrying. This avoids replay against a potentially different index.

### Generation experiments

The release keeps five passages when they fit, clears the generation state each turn and uses the original sampler, thread and batch settings. Three experiments illustrate why we checked the model's next-token scores as well as answer text:

- One-passage prompts reduced mean prompt processing time from 2,975 ms to 887 ms on the original 11-question profile, but changed ten answer texts.
- Restoring a 44-token system prefix on the phone preserved all five trial replies. A direct comparison found different final logits at 13 of 26 tested prompt lengths, including 513 tokens.
- Increasing the physical batch size from 512 to 768 or 1,024 preserved all 65,536 final logits for three full prompts (581, 551 and 671 tokens). For the first 513 tokens of those same prompts, 65,536, 65,535 and 65,536 logits differed, respectively, on both host CPU and phone. Repeating the test with the original batch size of 512 reproduced all logits in all six cases on both platforms.

A separate thread-pool trial on the earlier build averaged 3,742.92 ms warm versus 3,743.59 ms with the original scheduling, four requests per configuration. That single comparison did not establish a repeatable gain.

## December 2026 audit and retest

On December 21 we rebuilt [`a8b8009`](https://github.com/anjaustin/moltar/tree/a8b8009312aba7d6b08352123cd53a48e495fb60) and tested the updated code on the systems above. The following results are separate from the original [inference](#inference), [recall](#conversation-recall-and-answers) and [retrieval](#document-retrieval) comparisons.

### Continuing conversations

The [chat test](research/memory/test_chat.py) keeps the entire session across restarts. It saves eight facts, asks about them twice, saves eight `Update:` statements and asks again. One session requests one-word replies; the other uses the plain questions. Each round below combines the two sets of eight. The audit replay used greedy decoding, two threads, a 2,048-token context, eight tokens per statement and 24 per question, with document retrieval off.

| Round | Original host: source included | Updated host and phone, each: source included | Original host: target mentioned | Updated host and phone, each: target mentioned |
|---|---:|---:|---:|---:|
| First | 15/16 | 16/16 | 13/16 | 16/16 |
| Repeat | 2/16 | 16/16 | 5/16 | 16/16 |
| After update | 2/16 | 16/16 | 2/16 | 16/16 |

The updated builds selected only the requested source on all 48 questions. No updated reply repeated the old value. Both builds gave the bare target on 22 of 24 one-word requests. The other two replies said “In the pantry”. With five unrelated passages present, the separate 16-cabin control still recalled 16/16 sources and generated 15/16 names: the model replied “Vela” for Ben instead of “Ash”.

A separate host test filled 16 sessions with 64 statements, 64 questions, 64 revisions and 64 repeated questions, shuffling each round independently. It reopened each session after every round and queried all 64 subjects. The original selector returned the designated source alone on 1,024 of 4,096 lookups; the updated selector did so on 4,096 of 4,096. All 16 final V3 files matched across builds byte for byte. This test stored a fixed acknowledgment and measured selection alone.

**Following an old value through an update.** In a later ordinary CLI check on the M4, “Our parrot is named Juniper.” was followed by “Update: Our parrot is named Rowan.” After a restart, asking whether the parrot is named Juniper selected the update alone. The reply correctly denied the old name but then misstated the question. Branching from the same saved update, “Was our parrot previously named Juniper?” selected the original statement alone. The model still answered “No, Juniper was not previously named Juniper.” The [recall test](research/memory/test_session.c#L139-L160) checks source selection. This example used two threads, a 3,072-token context, greedy generation to completion and no retrieval.

### Recall time and memory

We timed `recall_turns()` on two 256-turn sessions. One contained 256 project milestones. The other contained 128 milestones followed by the 128 questions used for lookup. Each block cycled through the questions 32 times. We alternated the two builds in four pairs, reversing order after each pair. Each run used one warmup block and ten measured blocks. The table shows median time per lookup across 40 blocks of 4,096 lookups, excluding prompt construction and generation.

| Platform | Statements: original | Statements: updated | Mixed: original | Mixed: updated |
|---|---:|---:|---:|---:|
| Host | 452.15 ns | 420.29 ns | 578.25 ns | 481.57 ns |
| Phone | 869.70 ns | 738.35 ns | 1,096.42 ns | 865.39 ns |

On both platforms, both selectors returned the intended statement alone on 4,096/4,096 lookups per statement-only block. With prior questions present, the original returned it alone on 0/4,096 and the updated selector on 4,096/4,096. The fixed session allocation was 39,168 bytes in both builds. The term table occupied 40,960 bytes for statements alone and 20,480 bytes for the mixed session, excluding strings.

We also repeated the [peak memory test](#peak-process-memory) using three runs per cell. The table gives median peak process RSS in MiB. Standard output matched the audit for all 18 runs.

| Platform | Memory | Audit, 10 words | Updated, 10 words | Audit, 491 words | Updated, 491 words |
|---|---|---:|---:|---:|---:|
| Host | Off | 537.75 | 536.61 | 567.83 | 567.09 |
| Host | On | 537.34 | 536.66 | 568.41 | 567.05 |
| Phone | Off | 500.69 | 500.50 | 531.31 | 531.32 |

### Guarded prices

The original guard selected a USD passage for **56/60** requests specifying `€` or `£`. The updated guard selected it for **0/60**. Spelled-out requests for euros or pounds stayed at **0/60**. The 120 aligned margins matched exactly. These fixtures combine six subjects, five question forms and four units or spellings. Each source reports `$12`. The [guard](research/evidence/README.md#guarded-decisions) can reject a unit mismatch; it cannot convert the price.

For the historical challenge and transfer sets, all 300 HTTP response bodies matched the audit across ordinary chat, shadow and filter modes. Exact answers remained 32/60 ordinary and 50/60 filtered on the challenge, 13/24 ordinary and 15/24 filtered on transfer. Of the 12 transfer questions with supporting text, filtering answered only three exactly.

### Handset throughput

All runs used the [command below](#inference). Values are means ± sample standard deviations in tokens/s. The first two series used three runs of five samples each. For the paired comparison we alternated the two builds in four pairs of five-sample runs, reversing the order after each pair.

| Series | Samples per workload | `pp128` | `tg32` |
|---|---:|---:|---:|
| Original audit | 15 | 231.361 ± 1.832 | 64.028 ± 0.323 |
| Updated build, first series | 15 | 210.827 ± 0.611 | 46.415 ± 0.339 |
| Paired, rebuilt original | 20 | 213.851 ± 0.823 | 46.590 ± 0.224 |
| Paired, updated build | 20 | 214.565 ± 0.549 | 46.601 ± 0.102 |

Both paired builds ran below the earlier audit result. At the paired run boundaries, Android reported thermal status 0, `Dozing`, battery saver off and the `sugov_ext` governor. The original was rebuilt from source archives without Git metadata. Its three Moltar executables matched the audit binaries byte for byte; `llama-bench` and `libllama.so` differed in file digest. The cause of the change between series remains unresolved. `llama-bench` exercises the upstream runtime; it does not run Moltar's session selection or retrieval.

In four additional runs, CPU 6's `time_in_state` counter recorded 3,182 of 3,205 ticks at 2,200 MHz. This covers the entire benchmark process, including startup and both workloads. The earlier audit did not capture these counters.

### Retrieval and chat

The rebuilt host and handset agreed with the audit on all 60 ordered top-five lists: 32 prespecified, 20 exploratory and eight separate-corpus questions. The target ranked first on 30/32, 17/20 and 8/8 respectively. All targets appeared in the first five. Of 300 reported scores, 27 differed between host and phone, by at most 5,229 millionths. The 50 frozen-corpus embedding files occupied 638,128 bytes. The phone's median over the 52 frozen queries was 1.172 s, including ADB invocation, model loading, encoding and ranking, excluding writing the question and generating a reply.

The loaded HTTP server handled every third prespecified question starting at zero, with `--no-memory --rag -c 3072 -n 32 --temp 0 -t 2`. Median round-trip time for the 11 requests was 4.180 s. In a separate comparison we repeated those 11 requests in each of four blocks, starting a fresh server per block:

| Build | Block medians, in order for that build | Pooled median, 22 requests |
|---|---:|---:|
| Original (blocks 1, 4) | 4.828 s, 4.827 s | 4.828 s |
| Updated (blocks 2, 3) | 4.832 s, 4.828 s | 4.830 s |

All 44 responses matched the corresponding audit response, including passage IDs and generated text. Six of 11 replies in each block reached the 32-token limit. The phone changed from `Dozing` to `Awake` during the retrieval and 11-request phase, then back to `Dozing` during block 1. The remaining blocks began and ended in `Dozing`. These are observations at phase boundaries; they do not establish what caused the timing differences.

## Inference

Three handset `llama-bench` runs, five samples per workload per run. The figures pool the 15 reported tokens/s samples and use sample standard deviation. Android thermal status was 0 before and after each run. No sustained thermal test was performed.

| Workload | Mean tokens/s | Sample SD |
|---|---:|---:|
| `pp128` prompt processing | 231.096 | 2.170 |
| `tg32` token generation | 64.641 | 0.152 |

To repeat after [deployment](README.md#android):

```bash
for i in 1 2 3; do
    ./tools/android/adb shell "cd '$MOLTAR_DEVICE_DIR' && LD_LIBRARY_PATH=. taskset c0 \
        ./llama-bench -m LFM2-350M-Q4_0.gguf -t 2 -fa 1 -p 128 -n 32 -r 5 -o json" \
        > "bench-$i.json"
done
```

**End-to-end chat latency:** with the generation model loaded, 11 HTTP requests over ADB forwarding took a median **4.133 s** (range 3.469–4.523 s). These were every third prespecified question starting at index zero, `--no-memory --rag -c 3072 -n 32 --temp 0 -t 2`. Each response included all five expected passage IDs in order. Prompts were 551–678 tokens. Five replies stopped at end of generation; six reached the 32-token limit. Timing includes the HTTP round trip, a new retrieval process per question, query encoding, search, prompt processing and generation.

### Peak process memory

Each cell is the median of three interleaved runs. Input was the indicated number of space-separated `x` words followed by `quit`, with `-c 4096 -n 1 --temp 0`, retrieval off. Host: `/usr/bin/time -l`, three threads. Phone: `/system/bin/time -v`, two threads. Standard output matched within each comparison. Generation no longer requests per-token embeddings.

| Platform | Conversation memory | Words | Published peak MiB | Current peak MiB |
|---|---|---:|---:|---:|
| Host | off | 10 | 564.30 | 536.61 |
| Host | off | 491 | 804.02 | 567.06 |
| Host | on | 10 | 564.42 | 536.59 |
| Host | on | 491 | 794.53 | 567.06 |
| Phone | off | 10 | 527.80 | 500.02 |
| Phone | off | 491 | 757.75 | 530.79 |

**Session allocations:** the 256-turn structured replay used 39,168 fixed bytes, 15,334 bytes for strings including terminators and 5,120 bytes for the term table on both systems. The subtotal was **59,622 bytes**, excluding allocator overhead and inference buffers. The saved V3 file was 50,694 bytes. The published fixed structures alone occupied 656,456 bytes. Strings and term storage vary with input. The graph arrays account for 32 KiB of the fixed allocation.

## Conversation recall and answers

The original cabin experiment starts each question from the same 16-turn snapshot. Each user statement gives a person's name and cabin. A prompt hit means the requested original exchange was present. An answer hit means the expected cabin name appeared as a word in the generated reply. The host used greedy decoding, `-c 2048 -t 3`, eight tokens per fact and 24 per question.

| Host, original questions | Exchange included | Expected name generated |
|---|---:|---:|
| Published | 4/16 | 2/16 |
| Current | 16/16 | 16/16 |

The [chat regression test](research/memory/test_chat.py) also selected 8/8 additional facts and produced 8/8 expected terms. A further development set on host and phone selected 12/12 conversation facts and produced 12/12 expected terms. On the separate eight-document retrieval fixture, all eight answers contained the target; the telescope answer also discussed a night bus. These cases informed prompt development.

For the original 256-turn structured fixture, the selector put the designated turn first and included it **9/10** times on both systems. The miss was “Whose cat is black and white?” Sixteen statements assigned such a cat to different people. The selector returned four of those statements, omitting the designated one. Median selection time across six blocks of 2,000 queries was 921 ns on the host and 1,434 ns on the phone. This excludes prompt construction and generation.

**Additional check after the prompt was fixed:** ten new facts were loaded into a conversation, then separately into a ten-document index. Each conversation question started from the same saved state. Retrieval questions ran with memory off. Both systems gave the same results:

| Path | Target first | Target included | Answer contained target |
|---|---:|---:|---:|
| Conversation | 10/10 | 10/10 | 10/10 |
| ColBERT | 9/10 | 10/10 | 10/10 |

The north-greenhouse question ranked the south greenhouse first, then the north greenhouse. The answer correctly named orchids. The passport answer said “Passports are kept in a gray tin inside a bakery.” The source supported “gray tin” only. **Target matches overstate factual accuracy.** The model can combine unrelated details even when the right passage ranks first.

## Document retrieval

The five [frozen knowledge files](research/colbert/knowledge) total 24,030 bytes and produce 50 chunks. The 32 follow-up targets were assigned before the original scoring run. The 20 exploratory labels were assigned after inspecting earlier results. The sets share the corpus. A hit means a designated chunk ID appears at the stated rank or within the first five.

| Implementation | Prespecified first | Prespecified top five | Exploratory first | Exploratory top five |
|---|---:|---:|---:|---:|
| Published CPU | 6/32 | 19/32 | 0/20 | 10/20 |
| Published Metal | 8/32 | 19/32 | 1/20 | 10/20 |
| Linked CPU, linked Metal, Android CPU, standalone scalar host (each) | 30/32 | 32/32 | 17/20 | 20/20 |

Each current implementation agreed with the original CPU float model-card MaxSim reference on **52/52 first choices**. The two prespecified misses asked about HNSW organization and the expansion of ColBERT. The designated chunks ranked second and third respectively. All four builds placed the intended document first on 8/8 additional questions on a separate corpus.

The published scorer reversed the order of an exact and a near match in a two-vector unit test. The corrected cosine scorer ranks the exact match first. The full retrieval comparison also changes preprocessing, query padding, punctuation handling, multiline encoding and aggregation. It does not isolate the effect of quantization. In the swapped-room test all four previously tied queries had distinct scores. CPU and Android preferred documents `0,0,1,1`; Metal preferred `0,1,1,1`. The last statement, “The blue team meets in Cedar,” corresponds to document 0. The first two questions alone do not specify which of the two alternative assignments is true.

### Storage and search latency

| Host warm-cache probe | Published | Current |
|---|---:|---:|
| Embedding files only | 7,262,454 bytes | 638,128 bytes |
| Stored token rows | 5,412 | 4,976 |
| Read and prepare | 16.574 ms | 3.161 ms |
| Full search | 16.659 ms | 3.417 ms |

The controlled comparison uses the same seven-row float query (“What does taskset do?”) and each build's own index. It alternates the read and full paths over 26 pairs and reports medians after discarding two warmup pairs. All 26 full outputs agreed with the corresponding executable for that build. The new read path checks the text and vector fingerprints. The diagnostic excludes process startup and query encoding. Normal `query` uses 32 rows.

| Normal `query`, medians over 52 questions | Search alone | Wall time |
|---|---:|---:|
| Host, linked CPU | 3.726 ms | 610.018 ms |
| Host, linked Metal | 4.139 ms | 618.187 ms |
| Host, standalone CPU and scalar scorer | 3.591 ms | 1,132.864 ms |
| Phone, linked CPU | 3.318 ms | 901.935 ms |

Search spans reading, checking, scoring and sorting the chunks. Wall time includes new processes, model loading, fingerprinting and encoding. The phone measurement also includes pushing the query file and invoking ADB. It excludes generation.

## Vector search

The seeded [recall suite](research/lcvdb/test_recall.c) compares ordered IDs and scores with a brute-force reference for 50 queries per `k` at `k=1,5,10` and eight sizes from 32 through 4,096 nodes. The default exact search matched every reference result. At 1,024, 2,048 and 4,096 nodes the optional graph found 250/250, 248/250 and 243/250 top-five neighbors. A separate test covers all 65,535 available IDs, deletions, ties, overflow and requests wider than the graph beam.

On the phone, the seeded `test_bench` mean at `k=5` fell from **21,452 to 1,669 ns** at 256 vectors (100,000 timed searches), and from **24,922 to 5,386 ns** at 1,024 vectors (10,000 searches). Each used 2,000 warmups. The published default was approximate.

All 256 nodes of the structured session were reachable. Graph traversal matched 762/762 available nonself top-three scores as the graph grew and 768/768 on the completed graph. With ties, matching scores can represent different IDs. For `k=4` on the completed graph the median of eight alternating blocks of 16,384 searches was 1.336 µs exact versus 27.643 µs graph on the phone, and 0.886 µs versus 19.353 µs on the host.

An independent size sweep used 256 seeded queries, `k=5`, and six alternating blocks of 1,024 searches per method and size. Times below are median microseconds per search. Both platforms produced the same graph hit counts against exact search.

| Nodes | Host exact | Host graph | Phone exact | Phone graph | Graph hits / 1,280 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 3.301 | 43.401 | 10.150 | 137.656 | 1,271 |
| 4,096 | 6.144 | 48.729 | 19.602 | 160.027 | 1,223 |
| 8,192 | 11.853 | 51.941 | 53.638 | 198.897 | 1,139 |
| 16,384 | 30.574 | 66.985 | 86.046 | 263.563 | 1,050 |
| 32,768 | 46.739 | 58.078 | 228.468 | 307.485 | 884 |
| 49,152 | 69.888 | 60.230 | 371.172 | 321.212 | 792 |
| 65,535 | 91.724 | 60.723 | 511.003 | 330.842 | 733 |

Exact search was faster at every measured size through 32,768 nodes. Graph traversal was faster at the two largest sizes and missed hundreds of neighbors. Callers choose approximation explicitly. Conversation ranking uses the [user-term index](ARCHITECTURE.md#conversation-recall).

## Reproduction and scope

Run the [model-free checks](README.md#quick-start) and [real-model tests](README.md#real-model-tests). Use `make -C research/lcvdb bench` for the host microbenchmark. For physical vector tests, build `make -C research/lcvdb TARGET=android all build/android/test_abi`, push the four `test_*` executables into the private deployment directory and run each with `taskset c0`. The [acceptance checks](PRD.md) describe failure cases and ranking thresholds. The remediation evidence bundle includes the extra replay probes, raw outputs and baseline data.

Measurements apply to these builds, workloads and devices. Prior custom-runtime, privileged Android and 1.2B numbers have separate conditions and were excluded.
