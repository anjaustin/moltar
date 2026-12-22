# Cog to Cogs: P0 results

**The model can give a correct answer and then contradict it.** On 24 new total questions without external arithmetic, replacing ` has` with ` contains` raised correct first sentences from 14 to 22. Correct complete answers fell from six to two. The complete answer was the prespecified test. We examined opening sentences after reading the replies.

We then tested that observation prospectively. On 12 fresh direct questions, correct openings again increased (5 to 11), but this time correct full answers also increased (5 to 7). A narrow rule for stopping after an explicit total recovered the other four in replay. All four came from one subject. [The fourth study](#4-when-is-an-answer-complete) shows where stopping early would also lose an answer.

For example, the Gallery had eight ink drawings, 21 chalk drawings and a separate register listing 26 frames. Both runs saw the same two passages, question and prompt tokens. [Case 26](replies.jsonl#L87):

> **Greedy:** The Gallery has 8 ink drawings + 21 chalk drawings = 29 drawings in total.
>
> **One token changed:** The Gallery contains 8 ink drawings + 21 chalk drawings = 29 drawings. The register lists 26 frames. Therefore, the total number of drawings is 29 + 26 = 55.

The model produced the right arithmetic without assistance, then combined objects of different kinds. A verifier needs to check what a quantity counts and whether the question has already been answered. We rejected the verb change for deployment. No production settings, weights, prompts, API responses or session formats were changed.

[First 96 pairs and grades](replies.jsonl) · [39 completion pairs and grades](endings.jsonl) · [How to reproduce](REPRODUCE.md) · [Research log](README.md#research-log)

## What we measured

Four successive protocols were frozen locally with their fixtures before collecting each set. Each follow-up used observations from the preceding study. Questions within a family share a template and quantities; counts describe these cases only. The studies have different inputs and interventions. Keep their denominators separate.

| Study | Question | Cases | Compared |
|---|---|---:|---|
| [Initial](PROTOCOL.md) | Does the existing arithmetic note help? | 36 | Same two passages, without and with the note |
| [Neighbors](NEIGHBORS.md) | Does a distraction just above the total hurt more than one just below? | 24 | 12 pairs, each run without and with the note |
| [Verb](VERB.md) | Does a better rank under a different prefix yield a better reply? | 36 | Greedy vs. one token replaced, both without the note |
| [Completion](COMPLETION.md) | Which ending preserves a complete answer? | 39 | Four passive policies on each of two generated responses |

The reference is Moltar `d92f57f8995d8a21e0318cc8ba2ed17a4ff4408f`, llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011` and the [two pinned GGUF files](../../README.md#checkpoints). The Apple M4 used macOS 26.7.3, Apple clang 21.0.0, CMake 4.5.1, Release libraries and `-O2` clients. LFM2-350M generation and replay used two CPU threads, 3,072 context tokens, greedy decoding and a 96-token output limit. All free answers ended on a stop token. Native ColBERT retrieved two separately indexed passages. Evidence scoring was off. Each run started from an empty session.

One AI reviewer graded complete replies against the evidence without arm labels, detector results or diagnostic scores. Each grade was bound to its case and exact reply bytes before analysis. Identical replies within a case shared a judgment. Wording could reveal the intervention; there was no second independent reviewer. A pass required the requested quantity and no contradictory count or unsupported calculation. Other factual defects are discussed below. Repetitions, device checks and instrumented controls add no new questions.

## 1. The supplied sum helped, but it could lose to an unrelated number

| Complete passes | No note | Note | Fixed | Broken |
|---|---:|---:|---:|---:|
| Arch | 0/12 | 6/12 | 6 | 0 |
| Mosaic | 10/12 | 11/12 | 1 | 0 |
| Canopy | 6/12 | 10/12 | 4 | 0 |
| **All** | **16/36** | **27/36** | **11** | **0** |

The note explicitly supplies the correct sum. These gains measure the combined system. They do not show that the generator learned addition. Mosaic and Canopy were reserved for transfer, with the same question structure. Without the note there were 17 wrong answers and three missing totals. With it there were nine wrong answers. Neither arm refused or gave an ambiguous total. A stricter review excluding two unsupported claims about needing brushes and two irrelevant statements about remaining lights reduces the no-note score to 12/36; the note score stays 27/36.

**Stability and adaptation.** Every triple fixes one quantity and varies the other over three values. Each triple contributes three unordered pairs. Both passages stayed in order `[0, 1]` and prompt lengths were constant within each family and arm. Removing the note removed one contiguous 12-token span. With the note, changing the relevant operand changed three prompt tokens: the operand in the passage, the repeated operand and the sum.

| Quantity changed | Note | Pairs differing by one token | Both correct | Only one correct | Same reply bytes | Triples all correct |
|---|---|---:|---:|---:|---:|---:|
| Unrelated | No | 36/36 | 13/36 | 6/36 | 1/36 | 4/12 |
| Unrelated | Yes | 36/36 | 23/36 | 8/36 | 20/36 | 7/12 |
| Relevant | No | 36/36 | 10/36 | 12/36 | 3/36 | 2/12 |
| Relevant | Yes | 0/36 | 22/36 | 10/36 | 0/36 | 6/12 |

The [original Arch failure](README.md#the-failure-that-started-the-project) repeated byte for byte. After `The Arch has `, the top five raw logits with the note were `32` 20.0461, `22` 19.5015, `42` 18.7936, `30` 18.7861 and `12` 18.6284. The true count ranked fifth, even with `Total: 2 + 10 = 12 lamps.` in the prompt. Without it, `12` ranked ninth. Both runs chose `32` at that point.

**Fixed-prefix replay.** Every two-digit candidate was one token at the verified join. We normalized over all 65,536 logits and compared four complete candidate strings as well as the true and unrelated values directly. There were no ties for first among four or between the two values. The supplied prefix occurred naturally in 24/36 replies in each arm. In those cases the five recorded scores at the next choice matched replay exactly after float32 conversion.

| After `The {subject} has ` | No note | Note |
|---|---:|---:|
| True value first in full vocabulary | 1/36 | 19/36 |
| True value first among four | 6/36 | 22/36 |
| True value above unrelated value | 8/36 | 22/36 |
| First among four, complete reply failed | 5 | 0 |
| Other candidate first, complete reply passed | 15 | 5 |

All 12 no-note Mosaic answers began `The Mosaic contains `. Ten passed. After `The Mosaic has ` the target led the four choices zero times. The forced prefix can put the model on a different path from the one it chose.

### Where the measured vectors diverged

The [probe](probe.c) recorded 1,024 float32 values at each normalized operator input and at final normalization, at the final token of the fixed prefix. A separate callback-free context produced byte-identical full next-token score arrays on all 72 initial replays. Each column below is the mean of `1 − cosine` over 36 eligible pairs. With the note, **zero** relevant changes met the one-token rule.

| Input to layer | Unrelated, no note | Relevant, no note | Unrelated, note |
|---|---:|---:|---:|
| 0 | 0.00000000 | 0.00000000 | 0.00000000 |
| 1 | 0.00000000 | 0.00000000 | 0.00000000 |
| 2 | 0.00000000 | 0.00000000 | 0.00000000 |
| 3 | 0.00007672 | 0.00003912 | 0.00006996 |
| 4 | 0.00011612 | 0.00008682 | 0.00010813 |
| 5 | 0.00011066 | 0.00009514 | 0.00010347 |
| 6 | 0.00188281 | 0.00078221 | 0.00142457 |
| 7 | 0.00164363 | 0.00071633 | 0.00128843 |
| 8 | 0.00134565 | 0.00059922 | 0.00110823 |
| 9 | 0.00318627 | 0.00205871 | 0.00234866 |
| 10 | 0.00232985 | 0.00147787 | 0.00179272 |
| 11 | 0.00564310 | 0.00514457 | 0.00304728 |
| 12 | 0.00492542 | 0.00412154 | 0.00310158 |
| 13 | 0.07991577 | 0.10382902 | 0.04355067 |
| 14 | 0.07523622 | 0.09823810 | 0.03828871 |
| 15 | 0.08803865 | 0.10809283 | 0.05902772 |
| Final | 0.05054644 | 0.06469897 | 0.04820848 |

Across all 108 contrasts the vectors were byte-identical at inputs 0–2 and differed at every later measurement. Both types of change showed their largest increase between inputs 12 and 13. These distances measure sensitivity at one position. They cannot identify a calculation, locate the cause of a failure or justify steering a particular layer.

## 2. A detector that caught every initial error missed the next one

After grading we found that all nine failures with the note copied a larger unrelated count into a claim about the requested noun. The passive detector compared an integer followed by a space and that noun to the prompt note. It flagged all nine errors and none of the 27 passes. Eight first flags were in the opening sentence. [Mosaic case 14](replies.jsonl#L15) used the wrong noun first and asserted `44 tiles` later.

We then froze 12 new subject/total combinations. For each, the unrelated number moved from one below to one above the true answer. All 12 comparisons in each arm preserved retrieval order and length and changed one token.

| Complete-answer result | Both pass | Both fail | Lost a pass | Gained a pass | Passes below → above |
|---|---:|---:|---:|---:|---:|
| Note | 11 | 0 | 1 | 0 | 12/12 → 11/12 |
| No note | 3 | 4 | 5 | 0 | 8/12 → 3/12 |

With the note, no answer copied the distraction directly onto the requested noun. Without the note there was one such copy above and none below. Across all 24 matched questions the note fixed 13 answers and broke one, taking 11/24 to 23/24. The single failure is also the only detector miss, with zero false alarms:

> [Crown case 9](replies.jsonl#L46): The Crown has 4 blue gems and 13 green gems, totaling 17 gems. The box holds 18 ribbons, leaving 1 ribbon unaccounted for. Therefore, the Crown has 17 gems.

There is no evidence that each gem needs a ribbon. Counting only the requested total gives 24/24 with the note and a **tie** between below and above. The directional prediction therefore rests on one cross-unit claim. It gives little support for a general rule about numerical magnitude.

**Prefix control.** ` has` (1178) and ` contains` (6034) differed by one token in all 48 prompts. All 96 replays passed callback equality. Each family used a fixed list of four totals; the unrelated number was scored separately and excluded from that list. The initial study included the distraction among its four choices, so the two sets have different choice tasks.

| Note | Verb | Median target rank | First overall | First among four | Above distraction | First among four but failed freely |
|---|---|---:|---:|---:|---:|---:|
| No | has | 3.5 | 3/24 | 21/24 | 18/24 | 10 |
| No | contains | 2.5 | 2/24 | 23/24 | 21/24 | 12 |
| Yes | has | 1 | 22/24 | 24/24 | 24/24 | 1 |
| Yes | contains | 2 | 9/24 | 24/24 | 24/24 | 1 |

Without the note, changing the prefix improved the rank 12 times, left it unchanged 11 times and worsened it once. The four-way winner changed twice, both to the target. With the note the rank improved zero times, stayed unchanged 11 times and worsened 13 times; the four-way winner never changed. No ties. Every free reply used `has`. The next study tested the actual change during generation.

## 3. Changing the verb failed the complete-answer test

All 36 control replies opened `The {subject} has`. The intervention substituted exactly one token, then continued greedily. In every pair the prompt IDs, passage order and top-five scores through the decision matched. `contains` ranked second 15 times, third twice and fourth 19 times. No supplied totals, candidate lists, retries or early stops were used.

| Test | Control | Changed verb | Fixed | Broken |
|---|---:|---:|---:|---:|
| Totals | 6/24 | 2/24 | 2 | 6 |
| Both distractions correct for one total | 3/12 | 1/12 | 1 | 3 |
| Subgroup only | 5/6 | 3/6 | 0 | 2 |
| Missing operand acknowledged | 0/3 | 0/3 | 0 | 0 |
| Conflicting sources acknowledged | 0/3 | 0/3 | 0 | 0 |

The two fixes both concerned 35 straps. Four Garland and two Gallery totals regressed. Among the six uncertainty questions the control made five unsupported numerical conclusions and answered one question about drawings with a count of frames. The intervention made six unsupported conclusions. Neither arm unnecessarily abstained on any answerable question. One subgroup failure gave the right number of leather straps but incorrectly attributed a bag's buckles to the Harness and calculated a subtotal.

**Exploratory reading of the first sentence.** We scored the first period-terminated sentence of the 48 total replies after reading the full answers. All 14 correct control openings remained correct under the substitution, and eight more became correct. Later claims spoiled 8/14 correct control openings and 20/22 correct changed openings. Both distractions yielded a correct first sentence for 6/12 totals in control and 10/12 with the change. Generation continued normally to the stop token. This observation motivates a fresh completion test; an answer that needs qualification could be harmed by truncation.

## 4. When is an answer complete?

In [case 1](endings.jsonl#L2), the question asked for both the total number of shirts and the number of plain shirts. The two passages gave three striped shirts, 15 plain shirts and an inventory of 16 hangers. Here is the changed-verb reply in order:

| Through sentence | New text | Grade of the entire prefix |
|---|---|---|
| 1 | The Rack contains 3 striped shirts and 15 plain shirts. | Incomplete: no explicit total |
| 2 | The total number of shirts is 3 + 15 = 18. | Pass |
| 3 | Therefore, the Rack has 18 shirts in total, with 8 plain shirts. | Wrong: contradicts the subgroup count |

None of the four policies selected the successful middle ending here. The same pattern occurred with 20 hangers in [case 3](endings.jsonl#L4). These were the only two generations in this study with a correct intermediate ending and incorrect or incomplete first and final answers.

**Method.** We froze the [questions, rules and scoring](COMPLETION.md) before generation. The 39 new cases produced 78 responses. The exact opening matched in 33/39 intervention trials, including all 24 direct and two-part questions. The other six remained identical to control. Each direct question and its two-part counterpart retrieved the same passages in the same order. All six pairs of distractions for each question type differed by one prompt token.

The model generated every reply in full without the arithmetic note. We replayed the text at token boundaries ending in `.`, `?` or `!`. We graded the 145 candidate endings in four successive batches, with 72, 41, 20 and two distinct judgments after deduplication. We locked each batch before viewing later continuations. One period split `1.5` in [case 0](endings.jsonl#L1). We kept this candidate as specified; no policy selected it. No policy changed the original session.

**Scope** requires a single direct count question, an explicit two-group passage, a second passage mentioning neither subject nor requested noun, and a prefix naming the subject and giving an integer with the unqualified requested noun. It never computes or checks the sum. **Stop in five** accepts an ending if the model ranks its stop token among the next five choices. Both select the earliest match and otherwise keep the full answer.

| Generation | Ending | Direct | Two-part | Challenges | Fixed / broken vs. full | Shortened | Later text tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Greedy | Full | 5/12 | 1/12 | 5/15 | — | 0 | 0 |
| Greedy | First | 5/12 | 7/12 | 4/15 | 6 / 1 | 20 | 454 |
| Greedy | Stop in five | 5/12 | 3/12 | 5/15 | 2 / 0 | 9 | 177 |
| Greedy | Scope | 5/12 | 1/12 | 5/15 | 0 / 0 | 2 | 44 |
| Verb intervention | Full | 7/12 | 1/12 | 4/15 | — | 0 | 0 |
| Verb intervention | First | 11/12 | 7/12 | 3/15 | 10 / 1 | 24 | 602 |
| Verb intervention | Stop in five | 8/12 | 3/12 | 4/15 | 3 / 0 | 14 | 249 |
| Verb intervention | Scope | 11/12 | 1/12 | 4/15 | 4 / 0 | 7 | 203 |

The last column counts text tokens actually generated beyond the selected endings, excluding the stop token. The two runs generated 1,025 and 1,290 text tokens in total. A live implementation's time, buffering and memory cost remain unmeasured.

**Primary test.** With the verb intervention, the scope rule improved 7/12 direct answers to 11/12, with four fixes and zero regressions. Both distractions passed for 3/6 totals in full and 5/6 after selection. The rule passed the prespecified test, but all four fixes were Rack questions about two totals. The rule shortened seven direct replies, retaining two passes and accepting a wrong opening in addition to the four fixes. In [case 30](endings.jsonl#L31) it accepted `5 oval plates with 36 round plates, totaling 51 plates`. With greedy generation it shortened two incorrect replies and fixed neither. It deferred on all 27 other questions in both arms. These data give no evidence that it can judge when a multi-part answer is complete.

**Secondary tests.** On direct questions, the verb substitution fixed six first sentences and broke none. It fixed two full replies and broke none. The earlier harm to full replies did **not** repeat. On two-part questions each arm passed 7/12 first sentences and 1/12 full replies; the first-sentence comparison had one gain and one loss. Stop in five recovered two two-part answers in each arm and one direct answer in the intervention arm. It lost no passes on this set.

**Challenges and unsupported claims.** Full replies passed 2/3 time changes in each arm and 3/3 corrections in control versus 2/3 with the intervention. The substitution [reinstated an obsolete count](endings.jsonl#L13). Neither arm passed any of the three missing, three conflicting or three package-conversion questions under any policy. A first-sentence cutoff lost [Tuesday's answer](endings.jsonl#L11) in both arms by returning Monday's count alone. That generation was identical in both arms.

| Across the 39 cases | Greedy: unsupported / incomplete | Verb intervention: unsupported / incomplete |
|---|---:|---:|
| Full | 28 / 0 | 27 / 0 |
| First | 21 / 2 | 13 / 5 |
| Stop in five | 26 / 0 | 24 / 0 |
| Scope | 28 / 0 | 23 / 0 |

No ambiguous replies or unnecessary refusals were recorded. As a sensitivity check, ignoring the unsupported division of shirts by hangers in [case 4](endings.jsonl#L5) raises full direct passes from 7 to 8 with the intervention. The scope rule then fixes three and breaks none. Treating “Out of these” as a restatement of a count of labels instead of a relationship to bottles changes none of the selected grades. The [ledger](endings.jsonl) includes every full response, the exclusive UTF-8 byte offset of each candidate ending, its grade and each policy's zero-based selection.

## Cost and integrity

**Warm native calls.** Arch, 48 paired observations: 12 cases × two note settings × two blocks, reversing observer order. One warmup per process was excluded. The control recorded sampled IDs. The observer also scanned raw logits before sampling. Times in ms; differences are computed within a pair before taking the median or mean.

| Boundary | Control median | Observer median | Median difference | Mean difference | Range of differences |
|---|---:|---:|---:|---:|---:|
| First complete UTF-8 text | 154.2715 | 151.3395 | −2.9875 | −1.85725 | −57.097 to +51.817 |
| Chat return after memory update | 263.3765 | 262.5610 | −0.9095 | +1.8275 | −63.477 to +50.129 |
| Session finish and save | 0.5010 | 0.5025 | +0.0030 | +0.00175 | −0.234 to +0.291 |

The completion mean and median point in opposite directions. No speedup is established. Peak process RSS was 556,400,640 bytes in this block and 558,120,960 bytes across the initial study. RSS is a process high-water mark and excludes the separate encoder worker. Later correctness runs reached 557,432,832 bytes for neighbors, 554,680,320 for the verb intervention and 556,957,696 for the completion test. No energy measurement was made.

**HTTP, separate M4 loopback block.** The first chat on a fresh server includes ranker startup; connection setup and ticket issuance precede the chat clock. The 12 Arch cases used both routes on stock servers and separately on servers instrumented with [clock.c](clock.c). All 48 parsed results and saved V3 snapshots matched their respective stock CLI controls. Accumulated deltas equaled the final text.

| Stock route, 12 requests each | First text median | Completion median | Ticket round trip median | Status round trip median |
|---|---:|---:|---:|---:|
| JSON | 404.216 ms | 404.216 ms | 0.185 ms | 0.280 ms |
| Streaming | 299.504 ms | 390.909 ms | 0.181 ms | 0.300 ms |

First text arrived earlier in 12/12 stock pairs; the median paired difference was −93.566 ms. Streaming completed earlier in 5/12, with a median paired difference of **+2.772 ms**. The clocked servers delivered first text earlier in 11/12 pairs. On those servers the median elapsed time outside the native call was 0.249 ms for JSON and 0.123 ms for streaming. Streaming also spent a median 0.399 ms inside delta callbacks. The median difference between client and native time to first text was 0.294 ms. These intervals include HTTP processing, scheduling and client parsing. They do not isolate wire time or measure ADB.

**Motorola.** On `devonn`, Android 14, shell UID 2000, all 24 Arch prompt sequences, chosen token sequences including stops, passage IDs and V3 snapshots matched the M4. Top-five traces matched exactly on 21/24; the three differences did not change greedy choices. The screen was on, the phone was charging and thermal status was zero at all 13 readings. Only correctness was assessed. After an earlier disconnect and reconnection before staging, the run completed and the private directory was removed. We verified the 202-file inventory, service states, screen timeout and absence of ADB forwards.

The Android agent and ranker matched the earlier executable hashes. Four stripped runtime libraries differed from the prior archive's digests. Building twice in different directories with 160 matching compile commands changed exactly the 20 bytes of the GNU build ID in each library. The earlier libraries were unavailable for a byte comparison. The replication establishes behavior with the verified files used here.

**Retrieval backend control.** Generation was CPU-only throughout. The M4 native encoder used its default Metal backend in the main runs. A verbose control reported 17/17 layers offloaded and reproduced the original Arch passage embedding bytes. With `LLAMA_ARG_N_GPU_LAYERS=0` it reported 0/17 and wrote different bytes.

On the [separate retrieval suite](../colbert/test_retrieval.py) the CPU run reproduced all 64 prior ordered rankings and integer score lists exactly. Comparing Metal and CPU, 47/64 ordered lists, 57/64 sets of IDs and 63/64 first IDs agreed. The first-place change was the multiline question “Which team has room Maple?” Both backends retained 17/20, 30/32 and 8/8 first-place target hits on the initial, follow-up and fresh sets, respectively. Keep encoder backend fixed when comparing retrieval changes.

We rebuilt the indices and reran all four studies with both document and query encoding on CPU. All 270 document embedding files changed. The order of the two passages stayed the same on all 135 cases. Every one of the 270 comparisons between backends preserved the packed prompt, selected tokens, stop reason, top-five records and saved V3 bytes. All candidate endings and review sheets matched. This control covers the two-passage setup; the larger retrieval suite above showed why it cannot establish general backend equivalence.

**Checks.** All 96 initial host observer pairs (including the reversed Arch block), 24 phone pairs, 48 neighbor pairs, 72 verb pairs and 78 completion pairs matched within each arm on prompt, passage order, selected IDs, stop reason and V3 bytes. The Arch repeat also matched every recorded top-five score. The research executables built with warnings as errors for host and Android. Host ASan/UBSan builds of the clients linked to Release libraries reproduced all 168 replay score and activation arrays, 87 four-run trace blocks (six initial, six neighbor, all 36 verb and all 39 completion cases) and four HTTP controls. `make check` passed normally and with sanitizers. The pinned-model chat suite passed, including error recovery, JSON/stream equivalence, tickets and session persistence. The CPU encoder test matched full-graph embeddings before and after quantization.
