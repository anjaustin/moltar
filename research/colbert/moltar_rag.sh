#!/system/bin/sh
#
# moltar_rag.sh — On-device RAG pipeline using ColBERT + LFM2
#
# Usage:
#   moltar_rag.sh ingest <file|dir>     — Index one file or all .txt files in a directory
#   moltar_rag.sh query "your question" — Answer using RAG
#   moltar_rag.sh demo                  — Run demo with built-in questions
#
# Paths (all on device at /data/local/tmp/)

BASE=${MOLTAR_RAG_BASE:-/data/local/tmp}
COLBERT_MODEL=$BASE/LFM2-ColBERT-350M-Q4_0.gguf
LLM_MODEL=$BASE/LFM2-1.2B-Q4_0.gguf
EMBEDDING_BIN=$BASE/llama-embedding
LLM_BIN=$BASE/llama-cli
RAG_BIN=$BASE/moltar_rag
INDEX_DIR=$BASE/rag_index
export LD_LIBRARY_PATH=$BASE

# ColBERT settings
COLBERT_CTX=1024
COLBERT_THREADS=2

# LLM settings
LLM_THREADS=2
LLM_TOKENS=256

# ── Helpers ──

log() { echo "[moltar] $*"; }
die() { echo "[moltar] ERROR: $*" >&2; exit 1; }

get_embeddings() {
    # Run llama-embedding and capture the raw embedding output
    # Input: path to a private query file
    # Output: embedding floats to stdout (parsed)
    # Run embedding with pooling=none for per-token embeddings
    # Use raw format: one line per token, 128 space-separated floats
    taskset c0 "$EMBEDDING_BIN" \
        -m "$COLBERT_MODEL" \
        -c "$COLBERT_CTX" \
        -f "$1" \
        --pooling none \
        --embd-normalize -1 \
        --embd-output-format raw \
        -t $COLBERT_THREADS \
        --no-warmup \
        2>/dev/null
}

# ── Ingest Command ──

cmd_ingest() {
    local source="$1"
    if [ -f "$source" ]; then
        "$RAG_BIN" ingest "$source" "$INDEX_DIR" "$EMBEDDING_BIN" "$COLBERT_MODEL" ||
            die "Ingestion failed for $source"
        return
    fi
    [ -d "$source" ] || die "File or directory not found: $source"
    local found=0
    for f in "$source"/*.txt; do
        [ -f "$f" ] || continue
        found=1
        "$RAG_BIN" ingest "$f" "$INDEX_DIR" "$EMBEDDING_BIN" "$COLBERT_MODEL" ||
            die "Ingestion failed for $f"
    done
    [ "$found" -eq 1 ] || die "No .txt files in $source"
}

# ── Query Command ──

cmd_query() (
    local query="$1"
    [ -n "$query" ] || die "No query provided"
    [ -f "$INDEX_DIR/manifest.txt" ] || die "No index found. Run: moltar_rag.sh ingest <dir>"

    local n_chunks=$(cat "$INDEX_DIR/manifest.txt")
    log "Query: $query"
    log "Searching $n_chunks chunks..."

    work=$(mktemp -d "$BASE/rag-cli.XXXXXX") || die "Cannot create query workspace"
    trap 'rm -f "$work/query.txt" "$work/query.emb" "$work/results.txt" "$work/llm.txt"; rmdir "$work"' 0
    printf '%s\n' "$query" > "$work/query.txt" || die "Cannot write query"
    get_embeddings "$work/query.txt" > "$work/query.emb" || die "Embedding failed"
    local n_qtok=$(wc -l < "$work/query.emb")
    log "Query embedded: $n_qtok tokens"

    # Step 2: MaxSim search — use the C binary
    taskset c0 "$RAG_BIN" search \
        "$work/query.emb" \
        "$INDEX_DIR" \
        "$n_chunks" \
        3 > "$work/results.txt" || die "Search failed"

    log "Search results:"
    cat "$work/results.txt"

    # Step 3: Collect context from top results
    local context=""
    while IFS='|' read -r rank score cid; do
        case "$cid" in ''|*[!0-9]*) die "Invalid search result";; esac
        local chunk_text
        chunk_text=$(cat "$INDEX_DIR/chunk_${cid}.txt") || die "Cannot read chunk $cid"
        context="${context}${chunk_text}

"
        log "  Rank $rank (score=$score): chunk $cid"
    done < "$work/results.txt"

    # Step 4: Build prompt and generate
    # Use -sys for system prompt and -p for user query
    # llama-cli applies chat template automatically (ChatML for LFM2)
    local sys_prompt="Answer the question using only the provided context. Be concise and accurate. Context: ${context}"

    log "Generating response..."
    local llm_out=$work/llm.txt
    taskset c0 "$LLM_BIN" \
        -m "$LLM_MODEL" \
        -c 2048 \
        -sys "$sys_prompt" \
        -p "$query" \
        -n $LLM_TOKENS \
        -t $LLM_THREADS \
        --no-warmup \
        --no-display-prompt \
        --single-turn \
        --simple-io \
        2>/dev/null > "$llm_out" || die "Generation failed"

    # Extract generated text: skip banner/UI lines, stop before stats
    local in_response=0
    while IFS= read -r line; do
        case "$line" in
            "> "*) in_response=1; continue ;;
            "[ Prompt:"*) break ;;
            "Loading model"*|"build "*|"model "*|"modalities"*) continue ;;
            "available commands:"*|"  /"*) continue ;;
            *"▄▄"*|*"██"*|*"▀▀"*|*"████"*) continue ;;
            "Exiting..."*) break ;;
            "")
                if [ $in_response -eq 1 ]; then echo ""; fi
                continue ;;
            *)
                if [ $in_response -eq 1 ]; then echo "$line"; fi
                ;;
        esac
    done < "$llm_out"

    echo ""
    log "Done."
)

# ── Demo Command ──

cmd_demo() {
    log "=== Moltar RAG Demo ==="
    log ""

    # Check prerequisites
    [ -f "$COLBERT_MODEL" ] || die "ColBERT model not found: $COLBERT_MODEL"
    [ -f "$LLM_MODEL" ] || die "LLM model not found: $LLM_MODEL"
    [ -f "$EMBEDDING_BIN" ] || die "llama-embedding not found: $EMBEDDING_BIN"
    [ -f "$LLM_BIN" ] || die "llama-cli not found: $LLM_BIN"

    # Check for index
    if [ ! -f "$INDEX_DIR/manifest.txt" ]; then
        log "No index found. Ingesting knowledge base..."
        cmd_ingest "$BASE/rag_knowledge"
    fi

    log ""
    log "=== Query 1 ==="
    cmd_query "How fast is LLM inference on the Moto G Power?"

    log ""
    log "=== Query 2 ==="
    cmd_query "What is the ColBERT embedding model?"

    log ""
    log "=== Query 3 ==="
    cmd_query "Why did stopping Android framework improve performance?"
}

# ── Main ──

case "$1" in
    ingest) cmd_ingest "$2" ;;
    query)  cmd_query "$2" ;;
    demo)   cmd_demo ;;
    *)
        echo "Usage: $0 {ingest <file|dir>|query \"question\"|demo}"
        exit 1
        ;;
esac
