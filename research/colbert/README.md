# ColBERT retrieval

Moltar embeds the current question and scores each stored passage. The agent and server use up to five ranked passages that fit the generation budget. Both enable retrieval on startup with a populated index and after successful ingestion. With retrieval enabled, a missing or incompatible index, unavailable encoder, failed search or incomplete result list stops the turn. `--no-rag` skips startup detection. `--rag` requires an index from the first turn.

## Host

Follow the [build instructions and checkpoint links](../../README.md#host). Run from the repository root. Use a new directory for the first import; repeating ingestion appends documents.

```bash
R=research/colbert/moltar_rag_native
C="$PWD/data/LFM2-ColBERT-350M-Q4_0.gguf"
index=$(mktemp -d)
for source in research/colbert/demo/*.txt; do
    "$R" ingest "$source" "$index" native "$C" || exit 1
done
printf '%s\n' 'What does ADB stand for?' > "$index/question.txt"
"$R" query "$index/question.txt" "$index" native "$C" 5
research/memory/moltar-agent data/LFM2-350M-Q4_0.gguf --rag --rag-index "$index"
```

The [demo](demo/moltar.txt) uses published measurements with Android services running. The five files in `knowledge/` are a separate frozen benchmark corpus. Several passages describe earlier experiments, models and device configurations. Keep the two indices separate. See [measurements](../../PERFORMANCE.md) for sample counts and workload boundaries.

`ingest` prints `id|stored_token_count|text_bytes`. `query` prints `rank|score|id` in descending order, with lower IDs first on ties. IDs start at zero. Scores are summed cosine MaxSim in millionths. The search time on stderr excludes query encoding and process startup. Set `MOLTAR_VERBOSE=1` for backend logs and `LLAMA_ARG_N_GPU_LAYERS=0` to request CPU encoding on the linked build.

The linked binary also accepts `evidence` with the same arguments as `query`. It appends a fourth field: the signed support margin in thousandths, or `-2147483648` for an unsupported question type. This requires the pinned ColBERT model and keeps the original ranking. [Training and evaluation](experiment/README.md) are separate from index creation.

The chat programs normally start a private native worker and reuse its query encoder. The `--rag-per-query` frontend option instead requests `--snapshot` after `top_k` on each invocation. Both paths pin the directory afresh, read the committed count under the reader lock and search that immutable prefix. The ranker checks each returned pair against the fingerprint used in ranking. The private response starts with `MOLTAR1|count` and appends a byte length to each ranking line, followed by the exact passage bytes and a newline. The frontend uses that count for completeness and duplicate checks. Deploy the programs together; ordinary `query` and `evidence` output stays unchanged.

[Answer verification](../../ARCHITECTURE.md#answer-verification) requests up to 16 records in this same snapshot. Only the first five can enter the prompt. The other records can block verification if they could change the answer. The frontend checks order, uniqueness, length and UTF-8 across the entire response. `--evidence` and ordinary chat still request five.

On the pinned CPU encoder, the runtime builds separate output projections for vocabulary logits and 128-component token embeddings. [The encoder](native_encoder.h) identifies the unused vocabulary projection by the checkpoint fingerprint, operation, sources, shape, output flags and buffer type. Its evaluation callback suppresses that multiplication and zeroes the logits buffer before libllama copies it. This is specific to the pinned graph. Unrecognized graphs and GPU configurations keep normal evaluation. Generation uses a separate context with the full vocabulary projection.

`make check-model` compares CPU embeddings byte for byte with a complete graph, both before masking and quantization and after conversion to int8. It compares worker snapshots with independent one-shot searches, including multiline text and repeated questions. The fixed evidence-margin fixture runs on CPU; numerical results can vary across backends. Rerun these checks when updating the runtime or checkpoint.

The [evidence library](../evidence/README.md) can also score prepared features or evaluate raw text with a separate lexical classifier. The native retriever and its training tool share the [ColBERT feature provider](evidence.h).

## Android

After the [Android quick start](../../README.md#android), use the same `MOLTAR_DEVICE_DIR`. This example assumes a new index:

```bash
ADB=./tools/android/adb
"$ADB" push research/colbert/demo "$MOLTAR_DEVICE_DIR/rag_knowledge"
"$ADB" shell "cd '$MOLTAR_DEVICE_DIR' && MOLTAR_RAG_BASE='$MOLTAR_DEVICE_DIR' \
    sh moltar_rag.sh ingest rag_knowledge"
./run_lfm_mt6855v.sh chat --prompt 'What does ADB stand for?'
```

`moltar_rag.sh query` sends a single literal question to the deployed agent with `--rag --no-memory`. On standalone installations without the agent it reads the same ranker snapshot and calls upstream `llama-cli` with a 4,096-token context. A directory import commits each `.txt` file separately. When switching between the demo, CLI and server, point all three at the same base and use its `rag_index/` directory.

## Encoding and storage

- The linked executable loads the model once per invocation, reuses its context across chunks and clears model memory between sequences. The parent chat process keeps the generation model loaded. Configure paths using `MOLTAR_RAG_BASE`, `--rag-index` and `TMPDIR`. The runtime prefers `moltar_rag_native` when present.
- `make -C research/colbert all` also builds `moltar_rag`, which calls upstream executables. Replace `native` in the command arguments with the path to `llama-embedding`, with `llama-tokenize` beside it. Build both targets from the pinned submodule. This version uses a per-request workspace and disables line splitting with a separator absent from the text.
- The [model-card protocol](https://huggingface.co/LiquidAI/LFM2-ColBERT-350M-GGUF/blob/fb69df0f183f45d48f8775bd4170e9f0522c9f6e/README.md) uses `[Q] ` and `[D] ` prefixes. Queries use the first 32 tokens, padded with `<|im_end|>` if shorter. Documents retain at most 512 input tokens, then filter token IDs for standalone ASCII punctuation. Internal newlines belong to a single sequence.
- Input files must be nonempty UTF-8 regular files without NUL, at most 256 KiB each. The chunker uses paragraphs, a 1,600-byte ceiling and UTF-8 boundaries. It skips fragments containing only ASCII control bytes or Unicode whitespace. If tokenization exceeds 512 tokens, it retries without trailing padding before splitting again. An import with no usable text fails without publishing a chunk. The directory holds at most 4,096 pairs. The `query` command accepts up to 4,096 input bytes.
- Each `chunk_N.emb` starts with a 24-byte little-endian header: `MCB1`, `uint32` row count, `uint64` model fingerprint and `uint64` fingerprint of the paired text and vector bytes. Each row is 128 signed bytes. `MCB1` identifies this preprocessing and scoring format. The fingerprints check accidental mismatches; verify a downloaded GGUF with SHA-256 separately.
- `colbert_cosine_maxsim` normalizes each quantized row before the maximum, removing the different per-row quantization scales. A zero vector contributes zero similarity. Both disk and in-memory search use this scorer. `colbert_maxsim_i8` remains a raw integer primitive for callers with common scales.

## Migration and recovery

1. Stop writers. Keep a copy of the complete old index, including the manifest, text, embeddings and any `.ingest-*` staging directories. Never infer the committed count from the largest filename.
2. Prefer reimporting the original documents into a new empty directory. Earlier builds could publish whitespace-only fragments after splitting dense input. These are rejected on read and append. If only `chunk_N.txt` survives, review the files first. Import each confirmed nonblank passage once in numeric ID order. A file left by an interrupted publication may be uncommitted. Treat any missing source as a gap to resolve before switching.
3. Compare the new manifest and text with your reviewed sources. Run known questions and inspect the returned `chunk_N.txt` files. Switch `--rag-index` only after validation. Retain the old directory for rollback.

Writers hold `.ingest.lock`, validate a contiguous set of complete pairs and verify every existing embedding against the model and text. Each file is staged privately and published without replacing occupied chunk paths. The manifest is renamed last. A failed publication rolls back its own links. An interruption after some links become visible can leave orphans: normal queries and writes then fail until recovery. An abandoned private staging directory alone does not change the committed set.

The low-level `moltar_rag search QUERY.emb INDEX COUNT K` diagnostic accepts raw float query rows and can read older float documents. Its caller supplies the count and assumes responsibility for model compatibility. Normal `query` and `ingest` reject old embeddings. Re-encode them to recover multiline context.

## Verification

`make -C research/colbert test` includes synthetic ranking, quantization, capacity and publication fault tests. The [real-model suite](../../README.md#real-model-tests) reports 20 exploratory and 32 prespecified questions separately, eight questions on a separate corpus, and four swapped-room probes. These are passage rankings. See [performance](../../PERFORMANCE.md) for limitations and answer-level checks.
