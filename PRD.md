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
| Preserve recall as a conversation grows. | In two continuing sessions, ask eight questions, repeat them, update all eight statements, then ask again. For each of the 48 requests, require the source ID alone and the expected word in the reply. `test_session` also names a superseded value in the question, asks about it historically and tests a pronoun correction after multiple questions. |
| Keep ranked scores, text and the searched count consistent. | `test_index.py` checks multiline snapshots and padded dense splits. `test_rag_client` checks truncation at every byte of a two-record result, UTF-8 and the 1,600-byte limit. `test_chat.py` schedules appends before ranking and a directory switch after ranking. Check the duplicate-window guard, complete responses and subsequent queries. |
| Let the model finish naturally. Never store an interrupted prefix. Continue after lengthy history and restart. | Require an end token on replies past the former 512-token boundary. Check exact-fit completion, context and byte exhaustion, intact required passages, and the original multi-turn overflow sequence. |
| Keep sampling independent across turns. Reject interrupted generation. | `test_chat` compares first-token logits before and after the penalty filter after load and with memory disabled. The test server injects a decode failure and verifies HTTP 500 with zero saved turns. |
| Display incremental HTTP text without committing a partial turn. Authorize each request on a reused connection. | `test_http_stream` checks UTF-8 fragments, escaping, chunk framing and blocked or closed readers. `test_chat.py` compares complete JSON and saved V3 bytes, injects failures before and after the first delta, and checks authorization and connection limits. |
| Store at most one turn per web submission, including after a lost response. | `test_http_stream` checks ticket expiry and reuse. `test_chat.py` checks both chat routes, failed inference, reload and restart. Its [optional browser test](README.md#real-model-tests) repeats a committed POST, submits the same message deliberately, delivers a stale status response last and rejects `finish_reason: "length"` on both chat routes. |
| When retrieval is requested, surface failures and identify the evidence used on success. | Verify empty, missing, partial, duplicated, unsorted and malformed results return 503. Check `passage_ids` and `history_ids` on success. |
| Keep status and saves available while another process holds the index write lock. | `test_chat.py` blocks a worker query, a one-shot query and an ingestion in turn. Before releasing the writer, require busy status, a ticket and a saved snapshot of the last completed turn. Verify recovery and the dirty flag afterward. The optional browser test checks the visible transition from busy to empty. |
| Check generated totals separately from retrieval rank. | `test_chat.py` asks about the CPU total and each type of core on the frozen and demo indices. It also checks a different count after restart, a tight prompt budget, guarded abstention, overlapping attributes and an explicit component total. `test_prompt_builder` separately checks the arithmetic note, competing counts, units and subgroup requests. |
| Reuse the native encoder without reusing search results. Keep a one-shot option for low-memory use. | Compare full-graph float and int8 embeddings, then compare scores, IDs, text and evidence across repeated and alternating questions. Exercise live index and checkpoint changes, failed and stalled workers, recovery, ingestion and retrieval toggles. |
| Use model-compatible ColBERT inputs and scale-aware scoring. Preserve multiline associations during encoding. | Quantization reversal fixture, sequence swap checks, and `test_retrieval.py` on the pinned checkpoint. Require distinct scores on all four swaps, at least 30/32 first and 32/32 top five for the prespecified set, 17/20 first and 20/20 top five for the exploratory set, and 8/8 first on the separate corpus. |

These are regression thresholds on fixed fixtures. They do not certify the factual accuracy of generated text on new questions. Keep generated-answer checks, passage hits and nearest-neighbor recall separate. The [measurements](PERFORMANCE.md) record the remaining misses.

## Evaluating answer reliability

**P0, priority 100/100 for every item below.** Improve complete answers on the Motorola with the [generation and retrieval checkpoints](README.md#checkpoints) fixed. The priority is independent of measured accuracy. [Cog to Cogs](COG_TO_COGS.md) separates model answers, checks and actual delivery. Ordinary chat has no general answer verifier.

| P0 requirement | Release check |
|---|---|
| Question understanding | Identify the requested subject, relation, units, conditions and every requested part. Reverse options and change the requested relation separately. |
| Fact association | Preserve the source of each assignment. Swap labels, names, values, units and list positions independently. Unaffected answers must stay correct. |
| Evidence reconciliation | Apply an explicit correction only within its scope. Preserve unresolved disagreements. Reject obsolete or proposed values as current. |
| Logical composition | Test each lookup, comparison, calculation and conditional rule on its own and through the final answer. Vary each premise across the decision boundary. |
| Uncertainty | Distinguish incomplete retrieval, unsupported language, missing information, ties, conflicting claims and explicit uncertainty. Give the supported part of a partial answer. |
| Independent verification | Derive the result from identified evidence without consulting the draft. Reject a wrong candidate even when two models or two wordings agree. |
| Memory and retrieval coordination | Protect user corrections against stale assistant text and unrelated documents. Test with memory and retrieval together, including reloads and truncated evidence. |
| Answer integrity | Check the complete natural response through EOG. Prevent an unsupported opening, addition or correction from leaking into a checked response or memory. |
| Delivery policy | Distinguish retaining a draft, replacing it, qualifying it and declining to verify. Keep the same final answer across CLI, JSON, stream and saved turn. Measure the waiting time on the phone. |

**Acceptance target for each declared scope:** 100/100 complete, supported answers on a frozen panel, including correct qualifications. A deferral on a supported case is a miss. Require zero unsupported approvals, zero lost correct answers, every paired change correct on both sides, and separate out-of-scope rejection tests. Publish coverage and weaknesses on unfamiliar language and unrelated tasks. A pass on a bounded panel leaves the broader P0 items open. Keep the feature opt-in until these checks also hold on independent transfer cases and actual phone delivery.

**Implementation under evaluation:** [opt-in source verification](research/cog-to-cogs/verification/README.md) exercises all nine requirements on a limited English grammar. `--verify shadow` preserves existing answers. `--verify strict` can replace them, qualify them or decline. The first two trials met the numerical target on host and Motorola within their declared scope. Their separate 16-case challenges withheld eight and four correct answers respectively. The [second trial](research/cog-to-cogs/coverage/README.md) checks documents outside the prompt and inventory constraints. A [further enumeration](research/cog-to-cogs/coverage/limits/README.md) exposed seven errors outside the panel, now covered by regression tests.

**Recorded results:** the [expanded reader](research/cog-to-cogs/transfer/README.md) recovered 11 of those 12 answers on unchanged evidence. The remaining case had no source. Adding a reference in a separate request established Lisbon. Both the historical mixed panel and a reserved set of movement stories and changes passed 100/100 and 50/50 pairs on the host and Motorola. The reader still declined 87 of 120 other mixed requests and all 5,928 answerable SQuAD development questions. [Reordering relevant and irrelevant records](research/cog-to-cogs/binding/README.md) also failed as a general repair.

**Current gate:** in the [release replay](research/cog-to-cogs/transfer/README.md#current-delivery-checks) the M4 and Motorola each matched 100/100 original answers and 50/50 pairs on verification, coverage and movement. The mixed panel matched 99/100 and 49/50 pairs. The two systems agreed on all 468 HTTP replies and all 460 saved V3 snapshots across the panels, controls and repeats. See [handset timings](PERFORMANCE.md#four-panel-release-replay).

Mixed case 86 does not identify the road to Vale. Strict mode defers without a citation. A separate bulletin naming Vale gets `yes`, citing that bulletin alone. The [reader regression](research/cog-to-cogs/transfer/test_repeat.py) checks the mixed and movement panels in both document orders, on first requests, repeats and repeats after `Thanks!`. The mixed target, independent review and general English coverage remain open. Verification stays opt-in.

**Regression checks:** `make check` runs the current reader on both earlier 100-case panels, then checks typed overlap, independent departure and fare qualifications, measurement ownership and missing-value markers. [Inventory enumeration](research/cog-to-cogs/coverage/limits/README.md#what-the-finite-check-establishes) asks for the total, the subgroup and both together. `make check-model` compares strict answers, citations and V3 bytes across the CLI, JSON and a streamed repeat after reload on the new delivery cases.

**Role and type checks:** report accepted supported inputs, withheld supported inputs and unsupported approvals separately. On [adapted external examples](research/cog-to-cogs/transfer/README.md#roles-and-tool-names), both guards selected 1,000/1,000 direct count statements and 0/1,000 reversals. On separate THINGS category labels the strict reader approved 86/214 tool combinations and 0/590 food combinations. These results cover fixed question and source forms. The THINGS result leaves 128 supported combinations unanswered.

Use a question with a known answer and vary the evidence. Score the original and each variant separately, then count how many sets pass together. Judge meaning across the whole reply. For example, awarding credit whenever “12 lamps” appears would pass [a reply that concludes there are 20](research/cog-to-cogs/README.md#the-failure-that-started-the-project).

| User need | What to change | What a successful answer does |
|---|---|---|
| Stay correct when an irrelevant detail changes | Reorder passages, paraphrase the same rule or change an unrelated quantity. | Preserves the supported conclusion and all required qualifications. Equivalent wording is acceptable. |
| Adapt when a relevant fact changes | Move one bus past the other, change an assignment or supply a correction. | Gives the new result and keeps unaffected facts correct. Require both sides to pass. |
| Apply the whole rule | Separate related facts across passages, vary overlap or ask for a total and a subgroup. | Answers every part using the correct subjects, units, time and scope, with no unsupported extra claims. |
| Handle uncertainty | Remove a necessary premise or add a credible conflicting source. | States what can still be established and identifies the gap or disagreement. Count a withheld reply separately from a correct qualification. |
| Work on unfamiliar inputs | Reserve new wording, values and tasks before development. Include cases outside the component’s scope. | Meets the declared criteria on the reserved cases. Report failures and deferrals by group, including forms the component cannot read. |

The [controlled schedule study](research/cog-to-cogs/relations/README.md#which-changes-did-the-answers-follow) illustrates why joint success matters. Test both orderings of the same two times, both requested relations and both destination assignments, then change how the same facts are listed. Check that a claimed departure time belongs to the requested bus. Two authentic times can be assigned to the wrong buses. Include a source that gives both times and explicitly leaves the assignment unknown.

The [red team](research/cog-to-cogs/challenge/README.md) found that both methods could agree even when a one-word correction reversed the answer. Keep the printed assignments fixed and vary the qualification: confirmed, reversed or unknown. Also move an unrelated time before and after the schedule and reverse the order of the options in the question. Record wrong answers accepted despite agreement and correct answers lost to deferral.

### Before changing default chat

1. **Specify the claim.** Define the supported inputs, what the component can see on a single request, the decision on missing evidence and the conditions for rejecting the approach. Freeze the cases, scoring, coverage and error criteria before collecting replies. Keep discovery cases separate from transfer tests.
2. **Measure the contribution.** Compare the model alone, the component alone and the combined system on the same evidence. Report correct, wrong, omitted and withheld answers, repairs and regressions. On deferrals, count useful drafts lost by withholding and errors released by fallback. A draft returned on deferral remains unverified.
3. **Challenge false confidence.** Include controls where both wordings are right, both are wrong, or only one is right. Inspect the full reply even if the first word is correct. Neither rank, token probability, agreement nor a successful save can substitute for factual review.
4. **Preserve the turn.** Check retrieval IDs and scores, prompt contents, selected IDs, end events, response bytes and V3 snapshots with observation on and off wherever exposed. For an intentional answer change, verify what the user receives and what memory records. Preserve natural completion, error recovery and the [HTTP contract](ARCHITECTURE.md#http-api).
5. **Measure delivery.** Separate first parsed text, complete stream, complete JSON and same-request time outside native execution. Record additional generation, checking and startup costs separately. Verify on the target handset before making a device claim.

For verification, test one index where an unrelated sixth passage can be excluded, one where a conflicting sixth passage must veto a positive answer, and one too large for the entire checked snapshot. Require the ordinary top five scores and IDs to remain identical. Test empty groups, overlapping groups, impossible totals and corrections with no original counts for the requested unit. Include absent counts, groups known to be nonempty, and cases with several feasible answers. See the [second protocol](research/cog-to-cogs/coverage/PROTOCOL.md) and [partial-count regression](research/cog-to-cogs/coverage/limits/PROTOCOL.md).

The [single-request approval test](research/cog-to-cogs/MANIFOLD.md#synthesize--evaluation-contract) required zero incorrect or incomplete deliveries and retention of at least half the correct drafts. It also required one question to pass in three forms: the original, an irrelevant edit and a change to the required answer. The [check retained three of 61 correct drafts](research/cog-to-cogs/MANIFOLD_RESULTS.md#full-answer-accounting), accepted one error and passed no complete set of three. The [July](research/cog-to-cogs/july/PROTOCOL.md) and [bus](research/cog-to-cogs/orientation/PROTOCOL.md) studies each required every comparison to succeed. Both missed that requirement. These criteria belong to their respective trials. [Measured results and costs](PERFORMANCE.md#cog-to-cogs) explain why these approaches remain experimental.

## Native libraries and operations

- Exact vector search must match independent scores and IDs in order. Cover duplicates, deleted records, `k` larger than the graph beam, the full 65,535-slot ID space, and rejected overflow. The optional graph path must reach all nodes and retain at least 90% recall at each tested `k` and size in the seeded suite through 4,096 nodes. Larger graphs have separate measured results.
- Test the host's selected kernels and scalar fallback. Use ASan/UBSan on the host, and check Android binaries and the AArch64 ABI probe on physical hardware. A deliberately empty search implementation must fail the vector, projection and recall tests.
- Run Android inference as the ordinary ADB shell user with Android services running. Check required files and checkpoint SHA-256 digests before pushing. Verify device digests, tokenization and generation after deployment. Full deployment must also ingest and query a disposable index.
- Report speed by workload and hardware. Measure storage, session allocations and peak process RSS separately. There is no universal 64 KiB bound on a conversation: the 32 KiB graph arrays exclude strings, the term index, application storage and inference.
- Follow the [build and test procedure](README.md#quick-start). Record the source revision, pinned runtime, model digests, sample counts and timing boundaries for comparisons. A new model, different preprocessing or altered scoring requires fresh measurements.

## Scope limits

Automatic session merging, eviction, privileged boot configuration, GPU inference on Android, other phone models and the former custom 1.2B generation stack are outside this validation. Historical results remain in version history and the [archive](archive/README.md).
