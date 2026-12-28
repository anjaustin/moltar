# Native inference and retrieval

`moltar-agent` and `moltar-server` own one generation context each. Both call [chat.c](research/memory/chat.c) with the same session, retrieval and sampling interfaces. The HTTP server accepts up to 16 concurrent connections and serializes stateful operations. All clients of one server share the conversation and retrieval setting. Use separate processes, ports, session files and indices for independent users.

Defaults: two threads, a 3,072-token context and greedy generation. Replies run to the model's end-of-generation token. Remove the retired `-n` option from older launch commands. `--temp 0.4` restores the earlier sampling setting. Startup uses the selected index if populated. A malformed manifest or missing pair leaves retrieval required and causes a chat error. Use `--no-rag` to skip discovery or `--rag` to require retrieval even when the directory is empty. A later successful ingest enables retrieval. The runtime toggle is local to each process.

## A turn

1. Validate the message and check session capacity. With memory enabled, reject turn 257 before encoding, retrieval or generation.
2. Tokenize the system message, current user request and assistant prefix. `-c` sets the combined window for prompt and answer (512 to 131,072 positions). Use the smaller of that window and the runtime's per-sequence capacity. The prompt must fit in one batch and leave at least one position for generation. Previously reserved space can now fit additional whole passages or recalled turns. Both frontends accept 1 to 64 threads. The checkpoint and available memory can impose tighter limits. Role markers are tokenized separately. Text from messages, replies and documents stays literal, including lines beginning `Assistant:` and spellings such as `<|im_end|>`.
3. When retrieval is enabled, run a local [ColBERT query](research/colbert/README.md). The ranker returns the searched count, scores, IDs and verified text together. Require all `min(5, chunk count)` ranked results to be well-formed, unique and readable. Fit a whole prefix of those passages in rank order. Fail if the highest-ranked passage cannot fit.
4. Rank past exchanges by the new question. Pack whole exchanges in priority order using the remaining budget. Insert the chosen exchanges chronologically before the current user request. For a question with one matching statement and no passages, also quote the user's statement beside the question if space permits. This gives the model a direct source for a fact even when its earlier response was wrong.
5. Clear model memory and reset the sampler. Decode the prompt and sample until `llama_vocab_is_eog()` recognizes an end token. It consumes no decode position, so an exact fit can still finish successfully. If the model needs another position after the window fills, fail the turn. Moltar never drops context mid-answer. By default the interactive terminal and streaming HTTP clients display provisional text one or more complete UTF-8 characters at a time. [Checked departures](#departure-recovery) and [strict verification](#answer-verification) wait until completion. Decode, conversion, callback or storage errors abort the turn. The terminal reports errors on stderr. Ordinary `/api/chat` sends a single success or error response.
6. Commit the complete UTF-8 pair to working memory unless `--no-memory` was set. `stored` means the turn is in memory. A successful save confirms persistence. Normal exit saves changes if a path was configured.

The generation context requests CPU inference with embeddings disabled. The Linux prefetch hint covers the first 16 MiB of the generation model after retrieval. Prompt construction, sampler reset and model memory clearing run on each generating turn.

### Counts in retrieved text

For a question such as “How many switches does the Atlas board have?”, the [prompt builder](research/memory/group_count.h) can add a short total after the ranked passages. It treats a complete two-part product description such as “The Atlas board combines 6x blue switches with 4x green switches.” as a list of variants. It recognizes a limited set of alternatives such as colors, materials, sizes and part codes from the same family. “Red” and “illuminated” can describe the same switch, so the builder skips that sum. For a component described inside another product, it requires a second passage with the same component name, counts and labels. It adds the two counts from one description exactly once. A question about *blue switches* alone skips this rule.

For a component, the second description must also name the same kind of part. When both descriptions give a rating for a group, the ratings must match. The rule checks for competing counts before and after the component list, including zero, supported number words and oversized numerals. It skips recognized qualifiers such as “optional” or “shared”, warnings about overlap or an incomplete list, and retrieval windows crowded by duplicate passages when more documents exist. For a direct two-group claim alongside other passages, the note can show the addition to distinguish those numbers from nearby quantities. This heuristic assumes each listed variant is exclusive and the list is complete. Free-form descriptions can violate either assumption.

If the only two passages are a named product list and a separate sentence of the form “The total number of switches is 27.”, the builder can repeat that number as `Stated total: 27 switches.` It checks the requested unit and rejects a number smaller than either group. This prompt hint assumes the standalone total refers to the sole product in the two passages. It supplies no evidence to strict verification.

The note can use leftover space and space occupied by previous exchanges with the identical question. Those exchanges can otherwise reintroduce an old arithmetic error. When the equation is too long, chat tries the shorter total. If either form fits, chat omits the repeated exchanges from this prompt and keeps them in the saved session. If a ranked passage or the short total would be cut short, chat uses its ordinary prompt. Retrieval order, scores, evidence selection and abstention are unchanged.

This is a narrow English pattern. It cannot resolve arbitrary conflicts in prose, infer missing units or guarantee that the generator will use the result. The [stress tests](PERFORMANCE.md#stress-tests-after-828538d) score the decision to add a note separately from the generated answer.

### Answer notes

Both frontends enable **qualified count notes by default**. The [count parser](research/memory/count_context.h) handles some two-group product lists with different units, missing or optional parts, alternative quantities, possible overlap or disputed totals. For example, a list of four tan and two gray tiles and a report of 20 tiles give `Conflicting totals: 6 and 20 tiles.` Two descriptions of a component can also disagree about its type, parts or ratings. These rules run only when the existing short total is absent, all one to three indexed passages fit and every live user turn is a repeat of the same question or the history is empty.

`--answer-notes` also enables experimental [name lookup](research/memory/recall.c). With no passages, it can follow an explicit `Update:` or `Correction:` to a literal statement such as `Our parrot is named Juniper.` It uses live user turns in order. The first recorded name, most recently superseded name and current name can differ. Repeating a name does not advance the sequence. A recognized ambiguity, such as two different names without an explicit change, leaves selection to ordinary recall. `history_ids` identifies the exchange actually shown; the lookup can inspect other user turns to choose that exchange.

`--no-answer-notes` disables both additions and retains the basic equations and stated totals described above. If both flags are supplied, the last one wins.

In both cases the [prompt](research/memory/chat.c#L113-L137) contains the source text, literal request and a quoted conclusion. Chat asks the model to repeat the conclusion. If this would truncate a passage, the selected memory exchange or the conclusion, chat falls back to normal prompt construction. The assistant starts with no supplied answer tokens. Quotation marks, omissions and any other generated text reach the client and memory unchanged in ordinary mode. The [host replay](research/cog-to-cogs/reliability/README.md) includes cases where a correct conclusion lost information during generation.

### Departure recovery

After packing the prompt, [shared chat](research/memory/chat.c#L242-L270) checks one exact question: `When does bus 104 leave?` or `What time does bus 104 depart?` Either verb works with either opening. `now` before the question mark and `Answer only HH:MM.` afterward are optional. Case and ASCII whitespace are normalized. A notice can precede the question in the same message. Bus numbers have three or four digits, including any leading zeros. A time is `00:00` through `23:59`.

The [reader](research/memory/departure.h) requires complete sentences, at most five and 1,024 normalized bytes in total. It accepts literal `Bus 104 leaves at 19:24.` statements and [24 two-clock forms](research/memory/departure_forms.h). It selects a position in the requested bus's sentence using a withdrawal rule, six independent verified examples or six agreeing cached substitution votes. The latter can reflect a systematic model error. The table is compiled offline. Chat never adds lessons or imports activation vectors.

An inline notice sets the scope for this turn and replaces prior conversation as timetable evidence. A bare question uses only the user side of packed turns. Previous bare departure questions are ignored; a previous inline question contributes its notice. Any omitted live statement vetoes the result. Both paths also require all indexed passages to fit if retrieval is active. The reader uses the same snapshot as the prompt. Extra prose, unrelated chat, conditions and mixed updates can prevent an answer. A complete context without a numeric bus notice leaves generation in charge. Incomplete context for a recognized question yields a qualification.

The model runs to its usual stop. After successful UTF-8 validation, only the reader's answer goes to the client and memory. A stream carries one `delta` and a `done` record. The CLI logs `departure=…`; JSON and `done.result` add a `departure` string only on handled requests:

| `departure` | Meaning | Short reply |
|---|---|---|
| `literal`, `withdrawal`, `verified`, `consensus` | Source of the selected position | `HH:MM` |
| `unknown`, `conflict` | No matching route, or inconsistent literal reports | `UNKNOWN`, `CONFLICT` |
| `ambiguous`, `unsupported`, `insufficient`, `incomplete` | Multiple reports involving a change, unrecognized evidence, too few independent votes, or omitted context | `ABSTAIN` |

These are complete answers with `finish_reason: "stop"`. Disable the reader with `--no-departure-recovery`. `--verify` or `--evidence` takes precedence. See the [host comparison](research/cog-to-cogs/departures/README.md) for the exact scope and remaining risks.

### Where factual checks fit

[Cog to Cogs](COG_TO_COGS.md) studies which decisions can be verified independently of generation. The distinction matters at three points in [shared chat](research/memory/chat.c):

| Point in a turn | Current behavior | What the result establishes |
|---|---|---|
| [Select evidence](research/memory/chat.c#L288-L326) | Retrieval returns ranked passages. Optional `--evidence` modes can score support, select one passage or abstain. | `passage_ids` and `history_ids` identify context supplied to the model. A passage can contain the requested number in a different role, such as a proposed price. |
| [Build the prompt](research/memory/chat.c#L327-L426) | Counts can receive an equation, short total or qualification. `--answer-notes` adds name changes. | The model can still contradict or omit information in the prompt. |
| [Generate and store](research/memory/chat.c#L428-L485) | On a generating turn the sampler selects a token at a time. Chat validates completion and UTF-8 before adding the exchange to working memory. | `finish_reason: "stop"` records a natural end. `stored` reports a memory operation. Neither checks the factual content of the reply. |

The optional [evidence modes](#http-api) act **before** generation. Their margins score passages. The [research comparisons](research/cog-to-cogs/FINDINGS.md) inspect the model’s scores for competing next tokens on paired inputs. They need an additional input with a known relationship to the first. Ordinary requests supply no such pair. No alternate question, supplied answer prefix or modified network state enters the live session.

**Isolated schedule tests.** The [Motorola test server](research/cog-to-cogs/relations/fixed.c) replaces retrieval with two known passages while retaining the shared generator, HTTP framing and V3 session. A separate [activation experiment](research/cog-to-cogs/relations/splice.c) works only on prompt IDs and private inference contexts. A third [native diagnostic](research/cog-to-cogs/relations/join.c) consumes two completed time answers, checks the inventory of times and derives destinations. The [one-bit interface](research/cog-to-cogs/relations/MINIMUM.md) specifies how much a comparison must communicate to the route lookup when the premises are established. An inventory alone leaves the assignment of times to buses unchecked. None of these targets is linked into the regular server or agent.

In the [red-team test](research/cog-to-cogs/challenge/README.md#information-discarded), even the printed clause and four full replies could coincide across three incompatible outcomes. A reader must preserve the governing qualification or its effect on the set of admissible assignments. The experimental check operates on supplied passages only. It has no authority to replace a chat response.

**Experimental complete-answer check.** In a separate [host experiment](research/cog-to-cogs/REMEDY_RESULTS.md#delivery-and-session-persistence), the worker received the question, both ranked passages and the finished draft. It derived quantities and their scope from the sources, checked the claims and could retain the draft, replace it with a supported answer or defer. The [fallback trial](research/cog-to-cogs/NATURAL_RESULTS.md#transfer-whose-answer-was-right) delivered the original draft on deferral. Research deferral is a decision by the checker, distinct from the existing `--evidence guarded` behavior and from a model saying it lacks information.

To allow a complete rewrite under the current streaming contract, the checker must decide before releasing text or storing the turn. In the experiment, buffering kept the delivered text identical across the stream, JSON response and V3 session. It [delayed first text](PERFORMANCE.md#cost-of-checking-an-answer). Rewriting only `done` would contradict earlier deltas. The default server continues to stream provisional text; it exposes no general verification status. See [streaming replies](#streaming-replies) and [criteria for future changes](PRD.md#before-changing-default-chat).

### Answer verification

Both frontends accept `--verify shadow` or `--verify strict`. They reject combining either with `--evidence`. The [source reader](research/memory/facts.c) runs on the original passage bytes already in memory and the user side of each included exchange, after prompt packing. It never uses an earlier assistant answer, the group-count hint or model scores as evidence. The model sees the ordinary prompt. Its generation and stopping rules stay the same.

The checker requires every indexed passage to fit in one [ranker snapshot](research/colbert/rag_index.h). Verification asks for up to 16 records. Generation keeps its normal top five, all of which must fit in the prompt. For records 6–16 the reader must establish irrelevance, for example a kiln temperature on a cabin question. It also allows a byte-identical copy of an unconditional assignment for the requested person already in a visible cabin document. That exception does not apply to corrections, movement or other events. More than 16 indexed passages force deferral. The frontend uses this same snapshot throughout the turn. A short, malformed or corrupt ranker reply still fails retrieval.

The checker excludes complete prior requests in its grammar and standalone acknowledgments (`thanks`, `thank you`, `ok`, `okay`, `got it`, optionally followed by `.` or `!`) from the evidence count. This applies to both packed and omitted user turns. A recalled question does not add a second story to a movement problem. Citations keep the original passage and turn IDs. A statement with a question or acknowledgment appended still needs checking.

Other omitted user turns veto verification unless the checker recognizes a different person's cabin assignment or an assignment superseded by an included later update. Nothing outside the prompt can supply an answer. In the [supported grammar](research/cog-to-cogs/verification/README.md) a cabin update supersedes earlier user statements for that person. An incompatible document in the prompt still counts as a conflict. A correction to a departure must identify the bus and its old time in the same timetable.

A two-group inventory correction requires both original counts for the requested subject and unit. The reader declines if it cannot tell whether an independently stated positive intersection still applies. Every reported subgroup must fit every reported total, and every intersection must fit both groups, even when a separate figure is disputed. When the groups cover everything, the reader tests the feasible range of their union even if the intersection is unspecified. [“Some” establishes a minimum of one](research/cog-to-cogs/coverage/limits/README.md). For example, two disjoint groups of at least one member each are incompatible with a total of one. With a total of two, each must have one member.

After withdrawing both original counts, the reader applies the same constraints to the replacement figures. An exhaustive disjoint partition with a revised total of eight and three tall hats establishes five red hats. A conflicting total is disclosed even for a subgroup-only question; a separately established subgroup can still appear in the qualified answer.

The timetable reader handles a request for a bus's departure and fare field by field. A missing, ambiguous or disputed fare leaves the known departure in the answer. A bare `Fare: $3.` can accompany one identified service. When the evidence names several services, the reader reports the fare as undetermined. On its own the fare record establishes only a listed price.

[Relation rules](research/memory/relations.h) match whole questions and whole records. Repeated variables bind the same name, attribute, number or time across those matches. A rule can identify a contextual record that is unnecessary to the conclusion, or require a second premise. Source order does not decide a join. The grammar covers specified forms of comparisons, inventories, costs, units, dates and conditional statements. For example, it can compute change after a discount on a pair of notebooks. A matching question alone cannot supply a price.

The visitor badge and ribbon rules accept only listed colors and length units respectively. An affirmative road bulletin must identify the destination in the question. A generic “it reopened” cannot establish which road is open.

For log signatures and shifts, a premise about people applies only to a recognized class of individuals. A count of teams or companies needs a premise about that same unit. The scarf rule uses a single-fabric convention for its limited inventory vocabulary. Mixed attributes such as color and fabric leave the total unknown.

The checkout rule binds the signer to the person in the question. Before rendering either item it requires two distinct names from a closed tool vocabulary. The [dictionary portion](research/memory/wordnet_tools.h) consists of 114 identifiers whose noun senses all fall under WordNet 3.0 `tool.n.01`. The [checkout rule](research/memory/relations.h) adds 50 common workshop terms, including “hammer” and “saw”, which have other senses. The compiled lists need no model or dictionary files at runtime. They cannot distinguish every sense, establish the identity of two objects with the same name, or handle arbitrary multiword names. An unresolved pair yields `source`, `defer` and no citations.

The [movement reader](research/memory/movement.h) uses the sentence order of **one** complete story. It tracks up to 24 people and 24 objects. An object follows its carrier until a drop fixes its location. An immediate pronoun continuation refers to the preceding subject or pair, by the convention of the tested story language. The reader cannot infer an event order across retrieved documents. The [transfer tests](research/cog-to-cogs/transfer/README.md) distinguish this convention from ordinary English.

After EOG and UTF-8 validation, the checker compares the entire draft with its independently rendered answer. `keep` means byte equality. `replace` includes valid paraphrases as well as errors. `qualify` covers explicit uncertainty, missing information, ties and conflicts, including partial answers. `defer` means an unsupported question, unrecognized evidence or incomplete context. With `shadow`, these describe what the checker **would** do; the original draft streams and enters memory. With `strict`, only the final text reaches the callback and memory. A refusal is a complete turn. The streaming endpoint sends one `delta` followed by `done` on success. Wait for `done` to confirm storage.

Only these modes add `verification` to the JSON reply or the `done.result` object. For example:

```json
{"mode":"strict","decision":"replace","reason":"supported","passage_ids":[1,0],"history_ids":[]}
```

The nested ID arrays identify evidence considered by the rule, including competing claims, in the same order as their parent arrays. They can be smaller than the prompt's lists. They are empty on deferral. `reason` is one of `supported`, `unknown`, `missing`, `tie`, `conflict`, `question`, `source`, `incomplete`. The CLI logs the same object. Only the delivered text and user message are saved in V3. Ordinary chat has no verification field.

### Retrieval process lifetime

Each frontend lazily starts one [native ranker child](research/memory/rag_worker.c) on its first retrieval. The HTTP inference mutex serializes access. An anonymous Unix socket pair carries a sequence number and a bounded byte count in each direction, followed by the question or a `MOLTAR1` snapshot. There is no listening port for retrieval. The child does not inherit `MOLTAR_TOKEN`. It retains the encoder, clears model memory for each question, and reopens the index for every search. The two checkpoints may remain resident together between turns.

The frontend compares device, inode, size, modification time and change time for both the executable and encoder before reuse and after receiving a reply. A change before a question or EOF from an idle child starts a fresh worker. A failed exchange, invalid reply or change during a query fails that turn and discards the child. There is no automatic replay. The socket exchange has a 60-second deadline; a child that fails to exit on close is killed after a two-second grace period. These checks assume a trusted local installation. Stop the frontends before upgrading executables, shared libraries or models.

Disabling retrieval, starting ingestion and closing the frontend release the worker. Ingestion uses a separate document context for each input file. `--rag-per-query` runs the original one-shot snapshot protocol and releases the encoder after each question. External `llama-embedding` installations always use that path. The standalone tools remain usable independently.

The [standalone evidence library](research/evidence/README.md) accepts precomputed features or a synchronous provider. For opt-in evidence scoring, the [ColBERT adapter](research/colbert/evidence.h) hands the pinned encoder identity and real question-token matches to the aligned provider. The retriever returns signed margins in rank order. Both chat frontends use the shared decision policy in filter mode. The text-only classifier is available through the library and standalone CLI; chat never falls back to it when retrieval fails.

Guarded mode checks the original question and proposed passage after scoring. For counts, [guard.c](research/evidence/guard.c) retains the position of the integer, the counted phrase, auxiliaries and predicate. Object questions and containment use explicit word orders. For other measurements it checks the subject phrase, including intervening prepositions. A mass must measure the requested subject: the weight **on** a crate cannot establish the weight **of** the crate. Distance can exchange endpoints; a fare keeps its direction. These checks can veto the proposed passage. They never raise a score or promote a runner-up. See [role and type controls](research/cog-to-cogs/transfer/README.md#roles-and-tool-names) for measured coverage.

## Conversation recall

[recall.c](research/memory/recall.c) indexes user messages. A hash table maps terms to sets of turn IDs, using four 64-bit words per set. Loading a session rebuilds this table. Ranking sums `log(turns / document frequency)` for distinct matching question terms. A single-turn session uses unit weight. A small English function-word list, ASCII case folding and simple plural/verb folding reduce incidental matches. The selector suppresses matches that cover only a strict subset of a better match's terms.

Matching user statements take priority over prior questions (identified by `?`). For a single question, scoring terms stop at `?`, so formatting instructions do not retrieve unrelated facts. If the topic occurs in every turn and no statement has a distinguishing term, recall uses the latest statement. Without a matching statement, questions remain available for follow-ups.

Explicit `Update:` and `Correction:` prefixes can replace a statement repeated with one word changed after a shared subject. Before ranking, the newer statement inherits the older statement's relevance, even if the question mentions the old value. Explicit historical wording such as “previously” leaves earlier values eligible. A pronoun-led correction immediately following a single question can also be recalled when that question is repeated verbatim and no newer matching statement intervenes. A previous message containing multiple questions does not establish a unique antecedent. These rules affect prompt selection only. For reliable updates, repeat the subject and wording: `Update: Our parrot is named Rowan.` All original exchanges remain in the session.

Ordinary ties use the dot product of normalized 48-dimensional signed term vectors, then recency. At most four exchanges are selected. With no match the most recent valid exchange supplies follow-up context. This is lexical recall: ambiguous names, paraphrases, implicit corrections and languages without word separators can be difficult. Assistant text is retained for replay and excluded from the term index.

The session's [LCVDB](research/lcvdb/lcvdb.h) stores these vectors and their graph. Conversational selection uses the posting sets and vector scores directly. The random projection code remains a separate tested library. No generation hidden state or projection matrix is needed by chat.

### Vector search

`lcvdb_search` returns the exact top `min(k, live nodes)` by signed dot product, with lower IDs first on ties. It scans all slots, skips tombstones and uses the caller's buffers as a heap for `k > 128`. `lcvdb_search_graph` opts into approximate single-layer traversal with a beam of 128. It scans if the request is wider than the beam or traversal yielded too few candidates. See the [measured trade-off](PERFORMANCE.md#vector-search).

Each ID has a 64-byte topology record and a 64-byte vector slot. IDs run from 0 to 65,534; `0xffff` signals failure. A node has up to 16 neighbors. Insertion preserves both directions between consecutive IDs when pruning, including for duplicate vectors. Deletion leaves the slot occupied and available for traversal.

## Session format and recovery

Use `--session FILE` and an existing writable parent directory. Both programs reject an invalid startup file. With no path, memory is process-local. `--no-memory` disables recall, storage and session I/O.

The V3 layout on the tested little-endian 64-bit systems is:

| Section | Contents |
|---|---|
| 32-byte header | Magic `0x4d4f4c54`, version, turn count, node count, capacity and PRNG state as six `uint32` values, then `uint16` entry point, two bytes for rank and M, and a reserved `uint32` |
| Graph | All occupied topology records, then all occupied vector slots, each 64 bytes |
| Exchanges | Per turn: three `uint32` values for user byte length, reply byte length and validity, followed by the two UTF-8 fields without terminators |

Limits are 256 exchanges, 4,095 user bytes and 65,535 reply bytes. The context can impose a smaller limit. No silent eviction or byte truncation is performed. Legacy V1/V2 files are read using their original layouts. Moltar rebuilds the user vectors in memory and writes V3 after edits. Older releases cannot read V3. Back up the original first. Text already truncated in an older file and ambiguous `Assistant:` separators cannot be recovered automatically.

The writer pins the loaded file descriptor, takes a sidecar `FILE.lock`, compares the on-disk identity, size and modification time, then writes and syncs a temporary snapshot and renames it. Unchanged exits skip publication. These guarantees assume cooperating local writers and normal filesystem lock and rename semantics. Keep the lock file in place. A forced process kill can lose changes since the last save. The tests cover process interruption and conflicting writers; power loss is outside the test scope.

**On a save conflict:** the on-disk version remains authoritative. The current process keeps the unsaved conversation. To preserve it, exit normally **before** reloading. Check stderr for `FILE.conflict.XXXXXX` and a nonzero exit status. Verify both snapshots, keep copies and open the desired copy with `--session` under its own path. There is no automatic merge. A successful `/load` explicitly replaces local changes. A failed reload leaves them intact. If the directory itself is unwritable, restore write access and retry `/save` before exiting; the fallback file also needs writable storage.

For missing manifests, orphaned files or earlier float embeddings, see [index recovery](research/colbert/README.md#migration-and-recovery).

## HTTP API

The default is `http://127.0.0.1:8080/`. The root serves the embedded chat page. Use `--host` for an IPv4 address and `-p` for the port. Non-loopback binding requires `MOLTAR_TOKEN` or `--token`. Set `Authorization: Bearer …` for API calls when configured. Transport is plain HTTP. Prefer loopback with ADB forwarding. The server accepts same-origin browser requests.

| Method and path | Body or result |
|---|---|
| `GET /api/status` | `turns`, `memory`, `dirty`, `rag`, `rag_chunks`, `rag_status` (`disabled`, `empty`, `busy`, `failed`, `enabled`) |
| `GET /api/status?ticket=1` | Same status plus a [single-use chat ticket](#duplicate-submissions). |
| `POST /api/chat` | `{"message":"What does ADB stand for?"}` with optional `ticket` → `response`, `turn`, `stored`, `finish_reason` (`stop` or experimental `abstain`), `prompt_tokens`, `passages`, `passage_ids`, `history_turns`, `history_ids` and, when applicable, [`departure`](#departure-recovery) |
| `POST /api/chat/stream` | Same body. [Streaming replies](#streaming-replies) use newline-delimited JSON, with the complete chat result in the final `done` record. |
| `POST /api/ingest` | Exactly one of `{"text":"..."}` or `{"file":"report.txt"}`. Success enables retrieval and returns the total `chunks`. |
| `POST /api/rag` | `{"enabled":true}` or `{"enabled":false}`. Enabling with an empty, invalid or busy index returns 503 and leaves retrieval required. |
| `POST /api/save` | `{}` → `success`, `turns`; requires a session path |
| `POST /api/load` | `{}` reloads a clean session. With unsaved edits it returns 409. Only `{"confirm":true}` allows reload to discard those edits. |

POST bodies must be JSON objects matching the endpoint. Missing bodies, duplicate or unknown keys, `{"confirm":false}` and `{}` for `/api/rag` are rejected without changing state. The interactive CLI retains its explicit `/rag` toggle and `/load` command.

Passage and history IDs are zero-based and list the material actually included. `turn` is the count after a successful request. The inference mutex serializes chat, reload, ingestion and retrieval configuration. These operations acquire the session mutex second and release it during blocking searches and ingestion. Status and save take only the session mutex. A save during retrieval captures the last completed turn; a later successful turn marks memory dirty again.

Status snapshots session state and any ticket, then releases the session mutex before checking the index or writing the reply. Status and the retrieval toggle skip index reads when disabled. Status reports an exclusive writer with HTTP 200 and `rag_status:"busy"`. An enable request also checks the index without waiting on its file lock and returns 503 with the same status if busy. `rag_chunks` is zero on a disabled or busy status and says nothing about the number of stored passages in those states.

When the index is available, status checks the manifest and pairs and reports any previous retrieval failure. Only a query runs the encoder and checks all embedding contents. A successful query or ingestion clears the failure state.

`--evidence shadow|filter|guarded` adds an `evidence` object to successful chat responses. Its `candidates` are `[chunk_id, margin_in_thousandths]` in retrieval order; `passage_ids` lists the passages actually sent to the generator. `decision` is `bypass` (unscored), `observe` (score only), `defer` (uncertain), `select` (one document, no history) or `abstain` (`UNKNOWN` without decoding). Filtering uses the ordinary prompt on deferral.

Guarded mode checks the candidate texts before accepting a selection. The frontend also abstains when repeated text fills slots in a truncated result. On deferral it returns `UNKNOWN` without decoding, preserving `decision: "defer"` with `finish_reason: "abstain"`. Bypass still uses ordinary chat in every mode. A generator can independently say `UNKNOWN` with `finish_reason: "stop"`. See [evidence scoring](research/colbert/experiment/README.md) for scope and examples.

`--ingest-root DIR` permits file imports under an existing directory. The default is `ingest/` under `MOLTAR_RAG_BASE` or `/data/local/tmp/ingest`; a missing default disables file import. Inline text remains available. File imports are limited to regular files of 256 KiB or less. Inline text uses the 4,095-byte message limit. The entire HTTP request must fit in 65,535 bytes.

Common errors: `400` malformed input or missing configuration, `401` authentication required, `403` disallowed file or origin, `404` missing snapshot or endpoint, `409` full session, stale save or unavailable chat ticket, `413` input or prompt too large, `500` failed inference, ingestion or persistence, `503` unavailable retrieval or server capacity. A failed turn does not advance the session.

`422` means the model needed another context position before it could finish. Increase `-c` at launch or reduce the prompt. `507` means the reply exceeded the 65,535-byte text buffer shared by the API and V3, including when memory is disabled. Both return `stored:false`, using a terminal `error` event if streaming has begun. Discard any provisional text. The server no longer reports `length` as a successful finish.

### Duplicate submissions

A browser can repeat a POST if a reused connection closes before it receives any response headers. The first request may already have stored a turn. The web page requests a fresh ticket with its status check and sends it in the JSON body on **both** chat routes. It ignores out-of-order status replies. A deliberate second send of the same message uses a different ticket.

API clients can opt in:

1. Read `ticket` from `GET /api/status?ticket=1`. It is a string of 32 lowercase hexadecimal digits. Ordinary status reads leave tickets alone.
2. Include that string alongside `message` in the POST body. Preserve the same body if the transport retransmits the request. Requests without a ticket retain their original behavior: every valid POST can add a turn.
3. Malformed tickets return HTTP 400. The server consumes a valid ticket under the inference lock before attempting the turn, even if generation fails. A used, expired or unknown ticket returns HTTP 409 before inference. The server retains only the last 32 issued tickets and invalidates outstanding tickets on successful session reload or process restart. Normal authorization still applies.

A ticket allows at most one attempt. A 409 cannot tell you whether an earlier attempt succeeded. The server does not cache the lost answer. Check the conversation before deliberately sending again; the turn count alone can be ambiguous with other writers.

At capacity, the server can return `503 busy` before reading the POST body. Clients may see a write error even when the response is available. Read that response if possible. A write failure alone cannot tell you whether the server stored a turn.

### Streaming replies

The web page uses `fetch` with a streaming response body where supported. It falls back to `/api/chat` on older browsers. For a command-line client, `-N` disables curl's output buffering:

```sh
curl -N -H 'Content-Type: application/json' \
  -d '{"message":"What does ADB stand for?"}' \
  http://127.0.0.1:8080/api/chat/stream
```

Errors before output begins use the usual HTTP status and JSON error body. For HTTP 200, parse `application/x-ndjson` as UTF-8, one JSON object per LF. A read can include several records or part of one. The server waits for complete UTF-8 characters, so a delta can span model tokens.

1. Append `text` from each `{"type":"delta","text":"Android"}` to the provisional reply. There can be zero or more deltas.
2. On `{"type":"done","result":{…}}`, `result` is the entire `/api/chat` object, including the same text in `response`. Replace or verify the assembled text; appending the final response would duplicate it. `stored` refers to working memory. Use `/api/save` to confirm a disk write.
3. On a terminal `{"type":"error","status":500,"error":"inference or turn storage failed","stored":false}`, discard the provisional text. A failed decode or failed delta write aborts before turn storage. The stream has a cumulative one-second wait budget for a slow reader.

If the connection ends without a terminal record, the outcome is unknown: the last write can fail after a complete turn was stored. Even a `503 busy` can be the response to a browser retry after a successful first attempt. The page refreshes the turn count and leaves resubmission to the user. [Single-use tickets](#duplicate-submissions) cover retransmissions by the browser itself.

Both browser paths require HTTP 200 for success. They check UTF-8, turn and source IDs, evidence metadata and the complete response. They reject duplicate JSON keys and contradictory success and error fields. Streaming discards provisional text on malformed records, text mismatches or missing or repeated terminal records.

### Connection reuse

For sequential HTTP/1.1 calls, send `Connection: keep-alive` explicitly and `Content-Length` for POST. `GET /api/status` and both chat routes can reuse the connection and its worker thread. Check the response `Connection` header on every call. A persistent stream uses HTTP chunked transfer encoding; a closing stream ends at EOF. Other responses use `Content-Length`. HTTP/1.0, requests without explicit keep-alive and other routes close after one response. Request transfer encoding and pipelining are unsupported.

Each new request is parsed and authorized independently. Up to eight of the 16 connections can be persistent, for at most 32 requests each and five seconds idle between requests. Idle sockets release the inference mutex. Access to the shared conversation stays serialized.
