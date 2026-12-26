# Moltar and determinism · NODES

The current CLI and HTTP paths converge in [`chat_turn`](../research/memory/chat.c#L227). A turn has two inputs beyond the message: what has been committed, and the configuration under which it will run.

| Node | Current function | Dependency or tension |
|---|---|---|
| 1. Order and state | [HTTP serialization](../research/memory/moltar-server.c#L603), session, RAG toggle and index | Lock acquisition orders concurrent turns. Replaying the same set of requests can produce a different sequence. |
| 2. Representation | [Tokenization and query rows](../research/colbert/native_encoder.h#L59) | Search uses 32 rows. The scorer excludes the tag, padding and text after `?` from its alignment statistics; those words can still affect encoded representations. Truncated or multiple questions can bypass scoring. |
| 3. Document memory | [Index publication and verification](../research/colbert/README.md#encoding-and-storage) | Text and vector pairs have integrity checks. Chunk IDs are local to an index. Integrity and a complete account of a subject are different properties. |
| 4. Conversation memory | [Term postings and 48-dimensional vectors](../research/memory/recall.c#L107) | Recall scores user text, then packs whole exchanges including previous assistant replies. A relevant old response can be false. The optional graph search is separate from this chat path. |
| 5. Discovery | [Cosine MaxSim](../research/colbert/colbert.c#L133) over quantized rows and [ranking](../research/colbert/moltar_rag.c#L99) | Int8 dot products coexist with floating normalization and embeddings. An exact top five by this score can omit decisive evidence. |
| 6. Support | [18 features](../research/evidence/features.c) and a [fused linear margin](../research/evidence/score.c) | The score describes a question/passage pair. It contains no binding between a particular source span, value and requested relation. |
| 7. Routing | [Candidate selection and prompt construction](../research/memory/chat.c#L151) | Fixed integer comparisons act on node 6. `select` skips history. `defer` and `bypass` admit ordinary context. Tied margins inherit retrieval order. |
| 8. Expression | [Decoding or abstention](../research/memory/chat.c#L227) | Greedy decoding depends on computed logits. A fixed string for abstention is reproducible. A selected document still permits a generated refusal or extraneous claim. |
| 9. Commit and feedback | [Session storage](../research/memory/session.c#L322) and [save](../research/memory/session.c#L113) | A stored turn can affect node 4 immediately. Saving to disk is a separate event. The current turn record lacks the complete decision inputs. |

## Design choices raised by the map

1. **Nodes 2, 5, 6 → 7:** replay a captured candidate list, standardize every numerical kernel, or make the authoritative decision independent of the candidate ordering?
2. **Nodes 3, 4, 6 → 8:** allow the generator to bind the value, copy a detected number, or require a scoped fact with a verifiable origin?
3. **Nodes 1, 4, 9 → 1:** use recency, explicit replacement, or a reported conflict when evidence changes? Which state is recoverable after interruption?

These choices interact. A perfectly repeatable answer can be attached to the wrong subject, then repeated in later context. A better retrieval score alone cannot resolve that failure.

[Design alternatives →](moltar_reflect.md)
