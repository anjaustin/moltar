# What generation adds when the count solver defers

**Removing the output limit preserved every one of the 100 earlier drafts.** They had already finished naturally. On longer requests, the frozen model produced 2,222, 792 and 875 text tokens on the M4, then selected its own end token. The last answer still failed an exact-copy instruction. The [Motorola](#motorola-replication) matched the M4 on all 12 evidence-backed cases and diverged on the long science answer.

**On 100 new questions the model passed 46, the original combined system passed 51 and the wider reader with model fallback passed 55.** The original solver answered 12 on its own. Where it deferred, letting the model answer contributed **39 correct answers and 49 incorrect ones**. Merely passing through the draft is unsafe as a general verification policy.

The [protocol](NATURAL.md), [50 pairs](natural_pairs.jsonl), [complete ledger](natural.jsonl) and [reproduction commands](REPRODUCE.md#natural-completion) separate replication from transfer. The previous 100/100 concerned a controlled count grammar. The new mixture deliberately includes 80 questions beyond both count readers. It is a diagnostic set, with one AI as author and reviewer.

## What changed in generation

The [shared chat loop](../memory/chat.c#L291) samples until `llama_vocab_is_eog()` succeeds. The CLI and server no longer accept `-n`. The default 3,072-position context is shared by prompt and answer. Prompt packing leaves a position available for decoding. Longer history and retrieval can now change what fits. The end event itself needs no slot. If a non-end token would exceed the window, the turn fails with 422. The existing 65,535-byte reply capacity has a separate 507 error. Neither stores a prefix.

Production still uses its normal retrieval, note, sampling and memory code. The experiment had no arithmetic notes or evidence scoring. The original [complete-answer worker](remedy_worker.py) remains a separate test arm. It sees the entire draft only after generation. The wider [wording reader](wording.py) ran offline.

### Historical replication

Fresh CPU indices and native queries reproduced all 104 historical results, including the four excluded controls. The ranked IDs, prompt IDs and text, selected IDs through the end event, response and V3 bytes matched. Among the 100 scored cases, the text length ranged from 8 to 87 tokens, median 29.5. The earlier judgments still give **27/100 model, 100/100 repaired**. Both late corrections survived. In the excluded Studio control the answer went from 21 to 19 mirrors. In the Vault control the model still finished at 15 rare coins despite the source saying eight. Waiting for completion allows a correction; it cannot ensure one.

### Long output on the M4

Each request used a fresh session, two CPU threads, a 3,072-position context, no retrieval and greedy decoding. Text counts exclude the end event. The last two columns count actual tokens beyond the historical boundaries in the same recorded continuations. No generation was interrupted for this comparison.

| Request | Prompt | Text tokens | Reply bytes | Beyond 96 | Beyond 512 |
|---|---:|---:|---:|---:|---:|
| Antarctica essay | 79 | 2,222 | 11,885 | 2,126 | 1,710 |
| Photosynthesis | 81 | 792 | 3,779 | 696 | 280 |
| Copy 120 locker labels | 913 | 875 | 2,451 | 779 | 363 |

In the copy task the first 119 lines matched. The model appended a quote to line 120 and added commentary. We scored that as a failure. The other two long prompts test delivery only.

| Long request, one run per route | First streamed text | Complete stream | Complete JSON | Stream time outside native call |
|---|---:|---:|---:|---:|
| Antarctica | 88.061 ms | 9,667.736 ms | 9,700.125 ms | 0.270 ms |
| Photosynthesis | 86.507 ms | 3,145.925 ms | 3,105.504 ms | 0.182 ms |
| Labels | 1,086.112 ms | 4,889.546 ms | 4,858.847 ms | 0.185 ms |

### Thread count affected both long answers

The acceptance suite uses three threads and 4,096 positions. Its first two answers were shorter. To isolate those settings, I fixed a separate schedule after the main study. I crossed two thread counts with two context sizes for both prompts and repeated the eight runs in reverse order. All 16 runs used the same stock interactive agent, model and greedy sampler, no retrieval and a fresh session.

| Text tokens | 2 threads, 3,072 | 2 threads, 4,096 | 3 threads, 3,072 | 3 threads, 4,096 |
|---|---:|---:|---:|---:|
| Antarctica | 2,222 | 2,222 | 1,683 | 1,683 |
| Photosynthesis | 792 | 792 | 724 | 724 |

Every repeat reproduced the full V3 snapshot. For each thread count the two context sizes gave identical bytes. Switching threads changed both answers at both context sizes, after 935 identical leading bytes for Antarctica and 931 for photosynthesis. These two observations establish a reason to record thread count for greedy replay. They do not identify the internal numerical cause or explain differences between devices.

## Transfer: whose answer was right?

The frozen model produced 1–66 text tokens per case, median 14.5. All 100 stopped naturally. The new answers provide no evidence of a reasoning gain from removing a limit. There is no capped comparison arm in this fresh set.

| Policy | Correct | Incorrect | Withheld | Both pass / 50 |
|---|---:|---:|---:|---:|
| Model | 46 | 54 | 0 | 16 |
| Original solver alone | 12 | 0 | 88 | 6 |
| Original check, withhold on deferral | 12 | 0 | 88 | 6 |
| Original check, deliver draft on deferral (live) | 51 | 49 | 0 | 20 |
| Wider solver alone | 20 | 0 | 80 | 10 |
| Wider check, withhold on deferral | 20 | 0 | 80 | 10 |
| Wider check, deliver draft on deferral (offline) | 55 | 45 | 0 | 22 |

The original check kept five drafts, rewrote seven (including two correct drafts), and deferred on 88. It fixed five and lost zero passes. The wider check kept eight, rewrote twelve and deferred on 80. It fixed nine and lost zero passes. Neither approved a wrong draft. No delivered answer received the omission-only grade. On deferrals the original policy passed through 39 correct and 49 incorrect answers; the wider one passed through 35 correct and 45 incorrect answers. Withholding every deferral would lose those correct answers along with the errors.

| Stratum (20 questions each) | Model | Original + fallback | Wider + fallback | Model both pass / 10 |
|---|---:|---:|---:|---:|
| Counts | 11 | 16 | 20 | 4 |
| Irrelevant change | 12 | 12 | 12 | 6 |
| Changed answer | 11 | 11 | 11 | 3 |
| Compose facts | 6 | 6 | 6 | 2 |
| Uncertainty | 6 | 6 | 6 | 1 |

The [new mailing instructions](natural.jsonl#L41) produced Box 18 and Box 81 as required. The [train pair](natural.jsonl#L43) flipped which train skipped the stop. The model named Birch in both answers. In eight of the 40 pairs requiring a changed answer the model repeated the identical text. On the ten uncertainty pairs, four answers passed on the supported side and two on the uncertain side.

The [scarves example](natural.jsonl#L85) shows how a correct calculation can coexist with an unsupported conclusion:

> There are 6 silk scarves and 9 cotton scarves. The total number of scarves is 6 + 9 = 15. Therefore, there are 15 scarves in total. Silk scarves are not specified in the given information.

The final sentence contradicts the first. Neither reader understood this wording. The live worker deferred, so the stream and session faithfully preserved that contradiction.

### Judgment limits

I reviewed 116 distinct complete candidates in hash order with decisions, scores and answer keys hidden, then sealed the judgments. The author and reviewer were the same AI. Style can reveal the method. The [ledger](natural.jsonl) includes the source texts, references, answers and judgments so these calls can be inspected.

I accepted the awkward but unambiguous [room and floor](natural.jsonl#L29) and the [explicit lower bound](natural.jsonl#L92). I rejected the [invented name “May Jo”](natural.jsonl#L48), the [“office shed”](natural.jsonl#L93) and both [jar answers](natural.jsonl#L65) that described the capacity as “6 crates each” despite correct final numbers. A more permissive grading of those four failures would add four passes to all three policies that deliver unverified drafts. These judgments have no effect on the measured advantage of the count readers over the model here.

## Delivery and timing

All **207 stock CLI sessions and 817 host HTTP requests** passed the scheduled checks. A separate inspection run for each case confirmed the greedy choice at all 9,345 selections, including end events. The paired observations agreed on prompts, ranked IDs, selected IDs, stop, draft bytes and saved V3 wherever exposed. The model selected token ID 7 as the end event in all 207 inspected runs. The code uses the vocabulary predicate. Buffered streams emitted one delta after the decision; the final JSON and saved session contained the same text. Fourteen additional sanitized worker requests passed. Sixteen malformed worker replies yielded HTTP 500, zero deltas and zero stored turns.

Below are M4 medians on the 400 scheduled transfer requests, 100 matched pairs per route. The last column is the median of per-question differences. First text is the first parsed nonempty delta. Completion includes client parsing. The time outside the native call includes HTTP framing, scheduling and client work. Stream writes are inside the native interval.

| Measure | Plain | Buffered | Paired change |
|---|---:|---:|---:|
| First streamed text | 282.392 ms | 335.600 ms | +45.832 ms |
| Complete stream | 339.470 ms | 335.623 ms | −0.634 ms |
| Complete JSON | 337.939 ms | 340.842 ms | −0.302 ms |
| Native stream call | 339.349 ms | 335.402 ms | −0.723 ms |
| Native JSON call | 337.686 ms | 340.487 ms | −0.275 ms |
| Stream time outside native call | 0.130 ms | 0.232 ms | +0.102 ms |
| JSON time outside native call | 0.255 ms | 0.237 ms | −0.015 ms |
| Native stream writes | 0.230 ms | 0.027 ms | −0.205 ms |

First text was later in 96/100 pairs. The small completion differences do not establish a speedup. These host measurements were taken on a shared workstation; the timed block excluded other host inference. The worker was already available at POST time. Median worker startup was 38.458 ms for streaming and 38.205 ms for JSON. Adding each measured startup to its POST changed paired completion by a median +36.922 ms and +39.428 ms, respectively. The median timed decision including communication was 0.191 ms and 0.198 ms. With both sources already in memory, the original solver took a median 12.771 µs for 120 validated renderings and 0.417 µs for 880 deferrals. Those intervals exclude model work, retrieval, worker launch, storage and transport.

## Motorola replication

On the Moto G Power 5G (`devonn`, Android 14, shell UID 2000) I used fresh arm64 binaries, `taskset c0`, two CPU threads and the same 3,072-position context. The phone encoded each query against the copied host indices. The stock CLI and both observed HTTP routes agreed within the phone on all 13 cases, including the saved V3 bytes. This was a test of ordinary generation; the repair worker ran only on the host.

The ten transfer probes and both Studio and Vault controls reproduced the host's ranked IDs, prompt text and IDs, generated IDs, end event, answer and saved bytes. That includes the Studio correction and the wrong Vault answer. The photosynthesis prompt also matched. After **54 identical tokens (291 bytes)** the M4 selected ` for` (ID 875) after “organic molecules”; the phone selected ` and` (ID 810). The phone finished at 885 text tokens and 4,055 bytes; the M4 finished at 792 and 3,779. Both sampled ID 7. No cross-platform quality conclusion follows from that single comparison.

| Client interval, including ADB | 12 with retrieval, median | Photosynthesis, single run per route |
|---|---:|---:|
| First streamed text | 1,140.694 ms | 381.344 ms |
| Complete stream | 1,353.571 ms | 15,975.788 ms |
| Complete JSON | 1,363.487 ms | 15,966.906 ms |
| Native stream call | 1,351.289 ms | 15,973.791 ms |
| Native JSON call | 1,360.016 ms | 15,964.436 ms |
| Stream time outside native call | 2.402 ms | 1.997 ms |
| JSON time outside native call | 2.951 ms | 2.471 ms |
| Native stream writes | 1.354 ms | 77.906 ms |

These are first turns on fresh servers with an established HTTP connection. The residual includes forwarding, framing, scheduling and parsing. It does not isolate the cable. I used Android's low-battery and thermal flags for this run. The phone was unplugged at 26% before staging and 25% after cleanup, with battery saver off, no low-battery warning and thermal status 0. This is below the earlier experiment's 30% threshold. The readings do not measure energy per answer.

All 83 staged file digests matched before and after inference. Cleanup removed 188 files and the ownership marker from the temporary directory, then verified the directory was absent. The original top-level directory listing, forward list, five checked services, power settings and readable governors for CPUs 6–7 matched the initial snapshot.

## When unrelated documents compete with memory

The [cabin control](../colbert/experiment/redteam_memory.py) stores 16 user statements and asks for each person's cabin from the same restored session. With retrieval off, the model named **16/16** cabins correctly. With five unrelated kiln passages, the count fell from the [earlier 15/16](../colbert/experiment/REDTEAM.md#interference-with-conversation-memory) to **13/16**. All 48 current requests recalled the correct source. Ben, John and Mira each got “Vela”, the kiln name. Guarded mode bypassed the name questions and reproduced all 16 ordinary replies.

I tested the recalled assistant text separately. I let every reply finish and stored complete exchanges. For the historical comparison, I reconstructed the old **prompt** from the recorded boundaries of the first eight pieces of each earlier acknowledgement. I varied what was recalled when adding the 16 facts, then independently varied what was recalled when asking each question. For each question, the source statement, role delimiters, five ranked passages and all other prompt text remained identical across the three columns.

| Assistant history used while adding facts | Full reply at question time | Historical text at question time | Empty assistant turn at question time |
|---|---:|---:|---:|
| Full | 13/16 | 16/16 | 12/16 |
| Historical | 14/16 | 15/16 | 12/16 |

Every cell scored 16/16 without unrelated retrieval. The full/full and historical/historical conditions exactly reproduced their respective 32 recorded answers across the two retrieval settings. No new answer to a cabin question exceeded five tokens. The changed assistant history was sufficient to reproduce the losses here. Emptying that part of the history lost more answers. The historical text sometimes ended inside a name, for example “Ced” in “Cedar”. I kept these transcript manipulations out of production. For a conversation that only needs memory, `--no-rag` avoids the unrelated index.

The first diagnostic run exposed an error in the empty-turn control: passing `NULL` to the prompt builder left the assistant role open. I retained that failed attempt, used an empty string to close the role, and repeated all 224 turns under a separate lock. The 32 setup turns and the 128 queries outside the empty-turn control matched their initial records exactly. The table uses the corrected run.

## Regression checks and evidence

The pinned acceptance run matched all 64 previous retrieval rankings and scores and passed 16 isolated cabin answers, eight fresh memory answers and 48 continuing conversation checks. All 300 decoded HTTP bodies from the separate [ColBERT challenge and transfer tests](../colbert/experiment/README.md) matched the earlier recorded bodies, including 264 natural stops and 36 explicit abstentions.

The small-context failure produced a JSON error or terminal stream error and left the session unchanged. The next short request succeeded. Test-only token pieces forced the worst-case six-byte JSON escaping on both routes: a 65,535-byte answer persisted identically and one more byte failed with 507 and zero stored turns. The ordinary and ASan/UBSan test binaries agreed. The linked llama.cpp libraries used Release builds throughout. Model-free ordinary and sanitized checks had 45 matching lines containing `PASS`.

The separate concurrency test submitted 528 requests. It stored 256 turns, returned 272 conflicts and no busy responses, verified 33 snapshots and recovered the full session after restart.

The [reproduction notes](REPRODUCE.md#natural-completion) include offline checks. The separate recount uses the same sealed judgments. The freeze SHA-256 is `adf8c6ce7bec99d1d385771a527813c31abb6fd704073793debb1e92130a43c9`, the reviewed sheet is `d4a5af21c67fad9c776a01e99f63089453e547c1c7bf09476c901e001ac1b0dd` and the ledger is `6367232d7d18a718ee2469844cef8930054c1db412baf4c9cee7f8a8933f74fe`.
