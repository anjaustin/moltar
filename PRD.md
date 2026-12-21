# Moltar requirements and acceptance checks

Moltar provides local text generation, conversation recall and optional document retrieval on the [Moto G Power 5G (2023)](HARDWARE_COMPATIBILITY.md). The target is one user and one conversation per process. The command line and local web chat share the same inference and persistence code. A host build supports development and regression testing. Cellular research is maintained separately in [Spacio Ghosto](https://github.com/anjaustin/spacio-ghosto).

## Data integrity

| Requirement | How to verify |
|---|---|
| Append documents without replacing existing chunks. Fail on an inconsistent manifest, bad pair, mismatched model, incomplete encoder output or occupied destination. | `research/colbert/test_index.py` checks the bytes before and after failed appends, parallel writers, a killed encoder's parent, and an interrupted publication fixture. |
| Keep the latest saved session when another instance exits idle. Detect divergent edits even at equal turn counts. | `test_session` and `test_chat.py` verify the published file and the conflicting writer's separate snapshot. |
| Restore earlier session formats, preserve literal message boundaries and retain the entire accepted exchange. | V1/V2 fixtures, V3 round trips, length and UTF-8 boundary checks, transcripts with embedded role labels and two generated replies over 2 KiB. |
| Expose session capacity and persistence failures. | After 256 turns, reject new turns with HTTP 409 or a CLI error. Verify unchanged bytes. Invalid reloads preserve local edits; failed saves and shutdown return errors. |

An explicit successful reload discards unsaved edits. HTTP requires `{"confirm":true}` for this operation when dirty. `test_chat.py` verifies malformed requests, unknown keys and unconfirmed reloads preserve working state and saved bytes. An autosave needs a writable directory. Back up data before upgrading. See [session recovery](ARCHITECTURE.md#session-format-and-recovery) and [index recovery](research/colbert/README.md#migration-and-recovery).

## Chat and retrieval

| Requirement | How to verify |
|---|---|
| Default chat and HTTP use the same generation, recall and retrieval settings. | `make check-model` tests greedy replies, automatic index discovery, explicit opt-out and refusal to use a damaged index. `make check` verifies the Android runner selects Moltar by default and that deployment includes both checkpoints. |
| Use the current question to select saved user messages, keep chronology and fit whole exchanges. | `test_session` checks 256 topic IDs. `test_chat` checks prompt roles, chronology and exact token boundaries. `test_chat.py` separately checks selected turns and expected terms in greedy replies for 16 cabin and eight other conversation questions. |
| Preserve recall as a conversation grows. | In two continuing sessions, ask eight questions, repeat them, update all eight statements, then ask again. For each of the 48 requests, require the source ID alone and the expected word in the reply. Reject a stale value after an update. |
| Keep ranked scores, text and the searched count consistent. | `test_index.py` checks multiline snapshots and padded dense splits. `test_rag_client` checks truncation at every byte of a two-record result, UTF-8 and the 1,600-byte limit. `test_chat.py` schedules appends before ranking and a directory switch after ranking. Check the duplicate-window guard, complete responses and subsequent queries. |
| Reserve the requested response budget. Continue after lengthy history and restart. | Test a mandatory prompt at its token limit, a one-token overflow, a required passage that just fits or no longer fits, and the original multi-turn overflow sequence. |
| Keep sampling independent across turns. Reject interrupted generation. | `test_chat` compares first-token logits before and after the penalty filter after load and with memory disabled. The test server injects a decode failure and verifies HTTP 500 with zero saved turns. |
| Display incremental HTTP text without committing a partial turn. Authorize each request on a reused connection. | `test_http_stream` checks UTF-8 fragments, escaping, chunk framing and blocked or closed readers. `test_chat.py` compares complete JSON and saved V3 bytes, injects failures before and after the first delta, and checks authorization and connection limits. |
| Store at most one turn per web submission, including after a lost response. | `test_http_stream` checks ticket expiry and reuse. `test_chat.py` checks both chat routes, failed inference, reload and restart. Its [optional browser test](README.md#real-model-tests) repeats a committed POST, submits the same message deliberately and delivers a stale status response last. |
| When retrieval is requested, surface failures and identify the evidence used on success. | Verify empty, missing, partial, duplicated, unsorted and malformed results return 503. Check `passage_ids` and `history_ids` on success. |
| Check generated totals separately from retrieval rank. | `test_chat.py` asks about the CPU total and each type of core on the frozen and demo indices. It also checks a different count after restart, a tight prompt budget, and guarded abstention. `test_prompt_builder` checks conflicting counts, different units and requests for a single group. |
| Reuse the native encoder without reusing search results. Keep a one-shot option for low-memory use. | Compare full-graph float and int8 embeddings, then compare scores, IDs, text and evidence across repeated and alternating questions. Exercise live index and checkpoint changes, failed and stalled workers, recovery, ingestion and retrieval toggles. |
| Use model-compatible ColBERT inputs and scale-aware scoring. Preserve multiline associations during encoding. | Quantization reversal fixture, sequence swap checks, and `test_retrieval.py` on the pinned checkpoint. Require distinct scores on all four swaps, at least 30/32 first and 32/32 top five for the prespecified set, 17/20 first and 20/20 top five for the exploratory set, and 8/8 first on the separate corpus. |

These are regression thresholds on fixed fixtures. They do not certify the factual accuracy of generated text on new questions. Keep generated-answer checks, passage hits and nearest-neighbor recall separate. The [measurements](PERFORMANCE.md) record the remaining misses.

## Native libraries and operations

- Exact vector search must match independent scores and IDs in order. Cover duplicates, deleted records, `k` larger than the graph beam, the full 65,535-slot ID space, and rejected overflow. The optional graph path must reach all nodes and retain at least 90% recall at each tested `k` and size in the seeded suite through 4,096 nodes. Larger graphs have separate measured results.
- Test the host's selected kernels and scalar fallback. Use ASan/UBSan on the host, and check Android binaries and the AArch64 ABI probe on physical hardware. A deliberately empty search implementation must fail the vector, projection and recall tests.
- Run Android inference as the ordinary ADB shell user with Android services running. Check required files and checkpoint SHA-256 digests before pushing. Verify device digests, tokenization and generation after deployment. Full deployment must also ingest and query a disposable index.
- Report speed by workload and hardware. Measure storage, session allocations and peak process RSS separately. There is no universal 64 KiB bound on a conversation: the 32 KiB graph arrays exclude strings, the term index, application storage and inference.
- Follow the [build and test procedure](README.md#quick-start). Record the source revision, pinned runtime, model digests, sample counts and timing boundaries for comparisons. A new model, different preprocessing or altered scoring requires fresh measurements.

## Scope limits

Automatic session merging, eviction, privileged boot configuration, GPU inference on Android, other phone models and the former custom 1.2B generation stack are outside this validation. Historical results remain in version history and the [archive](archive/README.md).
