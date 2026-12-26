# End-to-end checks after `01a512b`

The public experiments use switching circuits. The separate application
tests below use the frozen language model. They answer different questions:
whether we can recover the recorded computations, and whether the application
preserves its replies, evidence and sessions.

## Recordings and clocks

* Fresh upstream runs from an isolated copy of the pushed commit reproduced
  all 186 Memory Chain and 232 Deep Sea evidence files byte for byte. These
  counts include the CSVs, compressed traces, summaries and Memory Chain
  cues. The two public input manifests and results files are unchanged.
* We verified the digests, ZIP integrity and unique member names of 23
  earlier archives: 34,056 members and 1,284,170,381 archive bytes. We
  also repeated the [Pathways C replay](../pathways/replay_clock.py) for
  8,192 known and 49,152 hidden wiring trials.
* All **352 tests across 25 suites** passed without skips on Python 3.9.6
  and 3.12.15. The 3.9 run finished the new suite before the reader
  diagnostic was added. We repeated that entire suite on both versions:
  340 tests in the other 24 suites plus 12 here. All 12 also passed from
  an isolated Git archive without local recordings. Eight additional
  checks covered relations, challenge scores, reader limits, thread
  counts, transfer, two binding analyses and semantic memory.
* The [damage test](damage.py) rejected 14 separately damaged copies per
  experiment, including missing, duplicated, reordered and altered CSV
  rows, unexpected files, truncated traces, appended data and a second
  compressed stream. The original evidence passed before and after.
  Both recounts rejected `-O`. The C11 clock rejected a requested cut
  at a silent source and a cut at a firing site with no outgoing copies.
  We also found that a negative or out-of-range frame index could export
  the intact schedule. The exporter now rejects invalid frame indices
  and terminal frames. All 42 valid schedules still matched the digests
  from the Android replay.
* We repeated the [literal Deep Sea replay](../deep_sea/replay.py) on
  the host with ordinary and ASan/UBSan builds, then cross-compiled
  [the same C file](../deep_sea/arrival.c) for the Motorola. Each build
  matched 7,632,240 taps across 1,526,448 frames. This covered the 42
  original linked and blocked prefixes. The phone received the wiring
  and recorded inputs over ADB. It ran the clock without expected
  outputs, a benchmark environment or a policy. The 9,520-byte executable
  had SHA-256 `fdf6e2d7f376ee27c6b6b907dd5e1ce08a308e5778e0fa9d91922bb1a0434811`
  before and after replay. We removed its private directory.

## Native application

The host used the pinned [llama.cpp revision](../../llama.cpp)
`2cce9fddb7064da34bf69a8539cebd8032713011`, CPU inference and both
[pinned checkpoints](../../checkpoints.sh). We built outside the checkout.
Ninja kept regenerating its first build file. We configured a fresh
directory with `CMAKE_SUPPRESS_REGENERATION=ON` and the resolved source
path. Both normal and ASan/UBSan `make check` passed in native and scalar
modes. Sanitized Moltar clients linked to the same release inference
libraries. We left the generation limit unset.

The CPU encoder matched full-graph embeddings before and after
quantization. On the [retrieval fixtures](../../colbert/test_retrieval.py)
the ranker placed the designated passage first in **17/20**, **30/32**
and **8/8** cases, and in the top five in all 60. Both builds reproduced
every top-five ID and integer score from the earlier report.

### Natural completion and session integrity

The first [model check](../../check-model.sh) with sanitizers exceeded
the 120-second subprocess timeout on `cli-context` during concurrent
testing. We retained the failure. The complete script passed on repeat
with the same agent, server, ranker and timeout. All 28 chat fields
agreed with the release build. The two long replies ended naturally
after 1,683 and 724 tokens. An interrupted response committed zero turns.
An invalid partial ranking returned HTTP 503.

Both [browser tests](../../memory/test_chat.py) rejected replays on the
stream and JSON routes, saved an intentional repeat and ignored a stale
status update. Each stress run submitted competing requests for the same
tickets, checked all 33 snapshots against the accepted turns and verified
the final session after restart. The only differences in the two reports
were the stress counters below.

| Build | Requests | Saved turns | Conflicts (409) | Busy (503) | Connections reused |
|---|---:|---:|---:|---:|---:|
| Release | 528 | 256 | 271 | 1 | 263 |
| ASan/UBSan | 528 | 256 | 272 | 0 | 264 |

### A guard can choose the right source and still deliver a bad answer

We ran the [eight evidence sets](../../colbert/experiment/REDTEAM.md)
through the HTTP API: 278 cases in four modes. All **1,112 decoded
response bodies** matched the archived host results, including the errors.
932 ended with `stop`; 180 abstained. The comparison excluded timer values.
The freshly built C library reproduced the filter and guarded decisions
on all 274 requests with candidates, including the frontend veto on six
truncated lists with duplicate text. The other four bypassed both policies.

For the first 110 cases, the filter responses matched the checksum required
by the [original review](../../colbert/experiment/redteam_verify.py#L120).
The table reuses those judgments. The eight routing probes are excluded.

| Mode | Unambiguous supported value / 60 | Unsupported claim on missing evidence / 30 | Took a side in a conflict / 12 |
|---|---:|---:|---:|
| Filter | 53 | 20 | 12 |
| Guarded | 25 | 0 | 0 |

Guarded mode selected evidence on 26 supported cases. On `price/direct`
it selected the correct $43 source, then the model both denied that the
price was given and stated $43. The other 34 supported requests were
refused. A source-selection count therefore overstates the answer count.
The two modes are opt-in experiments.

In the separate 24-case transfer set the guard returned `UNKNOWN` on
all 12 missing cases, refused four supported cases and gave seven clear
supported answers. One reply gave both `UNKNOWN` and a temperature.

In the exploratory paraphrase set the guard **took a side in 4/12
conflicts**. It answered 815 despite a second temperature of 740, and
52 minutes despite an alternative of 34. Both failures occurred with
two and six sources. In the six-source duration case, replacing an
unrelated passage with the contrary statement left every mode's JSON
unchanged. The fifth-place cutoff hid the contrary statement. Increasing
retrieval depth alone cannot resolve the two-source cases.

The [earlier challenge and transfer runs](../../colbert/experiment/evaluate.py)
added 100 cases in three modes. All 300 responses matched the archive
(264 `stop`, 36 abstentions). Sixteen cases were retrieval controls.
The table counts literal matches on the other 84, including `UNKNOWN`
where required. The two sets have different questions and scoring rules
from the answer review above.

| Set | Correct source first | Correct source retrieved | Exact off / shadow / filter |
|---|---:|---:|---:|
| Challenge | 33/36 | 36/36 | 32 / 32 / 50 of 60 |
| Transfer | 12/12 | 12/12 | 13 / 13 / 15 of 24 |

On transfer, filter increased exact refusals from eight to twelve but
reduced exact supported answers from five to three. An aggregate gain
can conceal a loss on supported requests.

### Recalling a fact and using it

The [memory control](../../colbert/experiment/redteam_memory.py) restored
the same 16-turn session before each request. All **48/48** requests
retrieved the correct user turn. With retrieval of external documents
disabled, 16/16 replies mentioned the requested cabin. With an unrelated
kiln index, 13/16 did. In place of Ash, Beech and Poplar, the model
answered **Vela**, the name of the kiln. Guarded mode bypassed the name
questions and reproduced the same 16 replies.

The earlier capped experiment recorded 15/16 mentions with documents.
Our fresh output matched the later [natural-completion study](../NATURAL_RESULTS.md)
byte for byte (SHA-256 `d781b72013ad5d398104fc7c00a023c470dcca60f3961ce69b1c1f0acb393754`).
The first attempt exceeded the harness's 120-second timeout while
seeding the session. We retained that failure and repeated the control
with subprocess timeouts disabled in an isolated copy. No prompt,
generation parameter or grading rule changed.

### Reader versions

The [trial 1 regression](../verification/regression.py) failed against
the current reader: it expects the only recognized mixture questions to
ask about a monthly fee. That was a condition on the original grammar.
We kept the failing log and ran the [current adapter](../transfer/regression.py)
separately. It checks 100 verification and 100 coverage cases in both
document orders, 245 standalone results in both orders and 1,960
placeholder cases, in addition to the bus, inventory and date checks.
The current adapter passed with identical output in both builds.
When paired with the archived trial 1 source, the old regression
reproduced both earlier logs byte for byte under release and sanitizer
builds. The archive checks decoded all 696 prompts and drafts from 450
distinct token pieces.

On a separate direct replay with all sources, the current reader matched
the expected answer and reason on the first 100 trial 1 cases. Its
records differed from the historical reader in 13 of the 16 additional
cases: 11 became supported replacements, one a conflict qualification and
one a missing-information qualification; three retained the trial 1 source
deferral. Reversing just the documents changed no answer or reason across
the 116. Reversing the user history as well changed four answers to
conflicts (90, 91, 94, 95). Each contains a subsequent update. Reversing
their chronology changes the evidence.

### Which clock belongs to which bus?

The [locked diagnostic](STAGES.md) checked the original four pairs whose
only change was `correct` versus `reversed` bus labels. The archived model
gave the same draft within each pair: four correct answers out of eight,
zero complete pairs. In both document orders, the [C probe](stages.c)
correctly read the requested order on 8/8 questions and extracted all 16
bus, printed time and destination assignments. The intact reader resolved
all 16 effective times correctly.

In a separate calculation we supplied the printed times directly to
the comparison, bypassing the effect of the label interpretation. Both
sources stayed present. The [recount](stages.py) checked every intermediate
assignment against the text, then compared complete answers with the
original targets. The two input orders gave identical counts:

| Effective times used | Answers | Both members correct | Incorrect drafts kept | Correct drafts lost |
|---|---:|---:|---:|---:|
| Reader's own assignments | 8/8 | 4/4 | 0 | 0 |
| Printed times only | 4/8 | 0/4 | 1 | 3 |

In case 1, J was printed next to 03:48 and R next to 04:02. The labels
were reversed, so R left first for Cove. Bypassing reassignment made the
reader agree with the incorrect draft, Dale. In cases 9, 17 and 25 the
same fault replaced correct answers with wrong ones. Comparing the draft
with the result of a calculation cannot validate that calculation's
premises. This test examines the reader, with no inference about how the
neural model represented either time.

Run the two builds from the repository root:

```sh
python3 -IBS research/cog-to-cogs/bsuite_redteam/stages.py
python3 -IBS research/cog-to-cogs/bsuite_redteam/stages.py --sanitize
```

### Offline reader timing

We [instrumented a separate copy](reader_clock.c) of `schedule` to
timestamp each successful pattern match. The [runner](reader_clock.py)
copied the function from the pinned source when compiling and kept the
original reader in the same binary. Each of the eight questions ran
1,024 times in each order on the Mac. In all 16,384 observations per
clock, the result, source mask, reason and decision matched the intact
reader. The repetitions measure timing on eight known questions.

The first clock, `CLOCK_MONOTONIC`, returned only multiples of 1,000 ns.
We kept the measurements and original code locally (input manifest
`e57517aec3cff379d8462b542b0627200f8645d664dfb862ddaa0de07ad3cdd5`),
then locked a clock selector and repeated the comparison using
`CLOCK_MONOTONIC_RAW`. All figures below are **nanoseconds**. For each
question we summed the two document intervals within each stage before
taking medians. We subtracted no overhead.

| Measurement | First clock median | Raw clock median | Raw clock zero readings |
|---|---:|---:|---:|
| Two consecutive timer reads | 0 | 0 | 11,756 |
| Interpret question (`parse_question`) | 0 | 125 | 0 |
| Extract fields through successful match | 1,000 | 624 | 0 |
| Apply labels, associate times and routes | 1,000 | 543 | 0 |
| Resolve order and format answer (`departure`) | 0 | 83 | 0 |
| Compare with draft (`fact_decision`) | 0 | 0 | 10,789 |

Extraction includes failed patterns and recognizing the wording of the
label rule. Assignment starts when that match returns and includes name
validation. The intervals include instrumentation and function calls.
The comparison often finishes within one timer tick. These timings cannot
separate its cost from timer overhead or partition the live HTTP timings.

```sh
P=research/cog-to-cogs/bsuite_redteam
T=$(mktemp -d)
python3 -IBS "$P/reader_clock.py" "$T/ordinary"
python3 -IBS "$P/reader_clock.py" "$T/raw" --raw  # requires CLOCK_MONOTONIC_RAW
```

### Paired host and handset calls

We used the original [16 CLI comparison cases](../verification/run.py#L31),
including seeded memory, conflicting statements, missing evidence and
a six-passage index. The [measurement hooks](../verification/observer.c)
record the full prompt, draft, end token and timing boundaries. The
standalone agent, ordinary server and instrumented server started with
separate copies of the same inputs. Each request used greedy decoding
with two threads, a fresh process and a 3,072-token context.

The available NDK contained the signed r27d compilers, linker and sysroot
without the CMake Android toolchain file. We used those compiler wrappers
directly for a fresh ARM64 API 34 build with `armv8.2-a+dotprod+fp16` and
OpenMP off. This differs from the historical API 33 build. On the Android
14 `devonn` we used ADB shell UID 2000, CPUs 6–7 and a private directory.
All 116 staged files matched the host digests before and after execution.
The phone passed its native facts test and all 80 application calls.
The 16 strict replies, V3 sessions, draft bytes and prompt IDs matched
their original handset records. Cleanup removed 357 files plus the owner
marker. The directory listing, ADB forwards, recorded service states,
governors and settings matched the pre-run snapshot.

The host ran 96 calls, including a sixth condition with verification off.
We checked the 176 calls against the [original validator](../verification/score.py#L41).
All 96 instrumented prompts and drafts decoded to the expected bytes
using the [archived vocabulary](../verification/pieces.tsv), with end
token 7 only at the end of each draft. For each case on
each platform, strict CLI, JSON, stream and ordinary release builds agreed
on the answer, evidence decision and saved session. The host with checking
off preserved the shadow draft and its saved session. All 16 prompts
matched across devices. Fifteen draft token sequences agreed. The two
drafts in case 50 described 25 baskets; both were wrong. The strict
reply on both devices gave 33 total and six wicker baskets.

All 32 strict answers and reasons matched the frozen expectations.
The complete strict JSON and V3 session bytes also matched across
devices on all 16 cases. On each device the checker kept one draft,
replaced nine, qualified five and deferred one. We reused the
[earlier whole-answer grades](../verification/answers.jsonl) only after
matching draft bytes, token sequences and case IDs. Each device had four
correct drafts and 12 with unsupported content. Three of the four correct
drafts were rephrased. Case 112 received the expected refusal because
only five of six passages were available. This selected regression set
cannot establish reliability on a new panel.

### Timings

Each entry is a median of 16 measurements in **milliseconds**. The host
was running other regressions concurrently. The Motorola measurements
include ADB forwarding to the same host. These data describe that workload;
they cannot rank the devices by speed.

| Platform / mode | First text | POST complete | Native | Retrieval | Reader | Comparison | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mac, shadow stream | 4719.914 | 5572.371 | 5572.207 | 2140.064 | 0.010 | 0 | 0.549 |
| Mac, strict stream | 5426.157 | 5426.198 | 5425.840 | 2073.288 | 0.0095 | 0 | 0.351 |
| Mac, strict JSON | 5152.170 | 5152.170 | 5151.884 | 1667.382 | 0.0085 | 0 | 0.301 |
| Motorola, shadow stream | 1159.618 | 1362.849 | 1360.501 | 595.898 | 0.016962 | 0.000385 | 3.678 |
| Motorola, strict stream | 1365.388 | 1365.419 | 1363.059 | 596.205 | 0.016731 | 0.000308 | 2.666 |
| Motorola, strict JSON | 1363.244 | 1363.244 | 1360.547 | 595.995 | 0.016577 | 0.000308 | 2.808 |

The [client](../../memory/bench_http.py) timed each POST through parsing;
startup, ticket acquisition and follow-up status checks were separate.
Shadow streams exposed the draft incrementally. Strict streams held the
answer for verification, then sent one text event. JSON exposed the
answer on completion. The reader timer covers `fact_check` as a whole;
it does not separate extraction from interpretation or reasoning.
Comparison measures `fact_decision`. A zero interval means the two clock
readings coincided. For example, 13 of 16 Mac strict stream comparisons
read zero and three read 1,000 ns. Residual is the per-call difference
`complete − native + stream writes`, including HTTP, dispatch, copying
and client parsing. It cannot isolate wire time. Medians need not add up.

## Local evidence

The paired application inputs, build identities and collection script
were locked in `build/cog-to-cogs/end-to-end-01a512b/freeze.json` before
the comparison. Its SHA-256 is
`fee90c965379228742e55c6c68d40cf75353716710d11ee9ecf89145aedd1b0a`.
The raw traces and engineering logs are local. The final `SHA256SUMS`
lists 476 files and has SHA-256
`65952f614e7ffc089f7b835b76ef1a5eacfb7d1c82b0c79b0a48ddcff4c637d0`.
The [checker](engineering.py) verifies the whole inventory and separately
pins the 176 recorded calls and two visit receipts together. It also
checks the memory control, stress runs, reader intervals and 1,412
historical HTTP comparisons. The latter include the complete case and
decoded body, excluding elapsed time. No device or inference is needed.

```sh
python3 -IBS research/cog-to-cogs/bsuite_redteam/engineering.py
```

For the portable circuit checks, see [Reproduction](README.md#reproduction).
The [application test instructions](../../../README.md#real-model-tests)
cover the pinned-model and browser tests. Neither repeating a known case
nor reproducing a score independently adjudicates an answer.
