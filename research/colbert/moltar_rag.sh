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
export MOLTAR_RAG_BASE="$BASE"
COLBERT_MODEL=$BASE/LFM2-ColBERT-350M-Q4_0.gguf
LLM_MODEL=${MOLTAR_LLM_MODEL:-$BASE/LFM2-350M-Q4_0.gguf}
EMBEDDING_BIN=$BASE/llama-embedding
LLM_BIN=$BASE/llama-cli
RAG_BIN=$BASE/moltar_rag
if [ -x "$BASE/moltar_rag_native" ]; then
    RAG_BIN=$BASE/moltar_rag_native
    EMBEDDING_BIN=native
fi
INDEX_DIR=$BASE/rag_index
export LD_LIBRARY_PATH=$BASE${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

export TMPDIR=${TMPDIR:-$BASE}

# LLM settings
LLM_THREADS=2
LLM_TOKENS=256

# ── Helpers ──

log() { echo "[moltar] $*"; }
die() { echo "[moltar] ERROR: $*" >&2; exit 1; }
run_tool() {
    if [ -x /system/bin/taskset ]; then
        /system/bin/taskset c0 "$@"
    else
        "$@"
    fi
}

# ── Ingest Command ──

cmd_ingest() {
    local source="$1"
    if [ -f "$source" ]; then
        run_tool "$RAG_BIN" ingest "$source" "$INDEX_DIR" "$EMBEDDING_BIN" "$COLBERT_MODEL" ||
            die "Ingestion failed for $source"
        return
    fi
    [ -d "$source" ] || die "File or directory not found: $source"
    local found=0
    for f in "$source"/*.txt; do
        [ -f "$f" ] || continue
        found=1
        run_tool "$RAG_BIN" ingest "$f" "$INDEX_DIR" "$EMBEDDING_BIN" "$COLBERT_MODEL" ||
            die "Ingestion failed for $f"
    done
    [ "$found" -eq 1 ] || die "No .txt files in $source"
}

# ── Query Command ──

cmd_query() (
    local query="$1"
    [ -n "$query" ] || die "No query provided"
    # Production deployments share prompt budgeting and retrieval with chat.
    # Pass one literal message, even for newlines or text starting with "/".
    if [ -x "$BASE/moltar-agent" ]; then
        run_tool "$BASE/moltar-agent" "$LLM_MODEL" --rag --no-memory --prompt "$query"
        exit $?
    fi
    # Standalone installations with only upstream generation tools.
    [ -f "$INDEX_DIR/manifest.txt" ] || die "No index found. Run: moltar_rag.sh ingest <dir>"

    local n_chunks
    n_chunks=$(cat "$INDEX_DIR/manifest.txt") || die "Cannot read manifest"
    case "$n_chunks" in ''|*[!0-9]*) die "Invalid manifest";; esac
    [ "$n_chunks" -gt 0 ] && [ "$n_chunks" -le 4096 ] || die "Empty or invalid index"
    log "Query: $query"
    log "Searching $n_chunks chunks..."

    work=$(mktemp -d "$TMPDIR/rag-cli.XXXXXX") || die "Cannot create query workspace"
    trap 'rm -f "$work/query.txt" "$work/results.txt" "$work/llm.txt"; rmdir "$work"' 0
    printf '%s' "$query" > "$work/query.txt" || die "Cannot write query"
    run_tool "$RAG_BIN" query "$work/query.txt" "$INDEX_DIR" \
        "$EMBEDDING_BIN" "$COLBERT_MODEL" 5 > "$work/results.txt" || die "Search failed"

    # Require a complete ordered list before starting the generator.
    awk -F'|' -v n="$n_chunks" '
        NF != 3 || $1 !~ /^[0-9]+$/ || $2 !~ /^-?[0-9]+$/ || $3 !~ /^[0-9]+$/ ||
        $1 + 0 != NR || $2 + 0 < -2147483648 || $2 + 0 > 2147483647 ||
        $3 + 0 >= n || seen[$3 + 0]++ ||
        (NR > 1 && ($2 + 0 > score || ($2 + 0 == score && $3 + 0 < id))) { exit 1 }
        { score = $2 + 0; id = $3 + 0 }
        END { if (NR != (n < 5 ? n : 5)) exit 1 }
    ' "$work/results.txt" || die "Invalid or incomplete search results"
    log "Search results:"
    cat "$work/results.txt"

    # Collect context from the top results.
    local context="" loaded=0 expected=5
    if [ "$n_chunks" -lt 5 ]; then expected=$n_chunks; fi
    while IFS='|' read -r rank score cid; do
        case "$cid" in ''|*[!0-9]*) die "Invalid search result";; esac
        local chunk_text
        chunk_text=$(cat "$INDEX_DIR/chunk_${cid}.txt") || die "Cannot read chunk $cid"
        [ -n "$chunk_text" ] || die "Empty chunk $cid"
        context="${context}${chunk_text}

"
        log "  Rank $rank (score=$score): chunk $cid"
        loaded=$((loaded + 1))
    done < "$work/results.txt"

    # awk counts an unterminated last record; shell read requires its newline.
    [ "$loaded" -eq "$expected" ] || die "Invalid or incomplete search results"
    # Build prompt and generate
    # Use -sys for system prompt and -p for user query
    # llama-cli applies chat template automatically (ChatML for LFM2)
    local sys_prompt="Answer the question using only the provided context. Be concise and accurate. Context: ${context}"

    log "Generating response..."
    local llm_out=$work/llm.txt
    run_tool "$LLM_BIN" \
        -m "$LLM_MODEL" \
        -c 4096 \
        --temp 0 \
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
    local in_response=0 answered=0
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
                if [ $in_response -eq 1 ]; then printf '%s\n' "$line"; answered=1; fi
                ;;
        esac
    done < "$llm_out"
    [ "$answered" -eq 1 ] || die "No generated text"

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
    if [ "$EMBEDDING_BIN" != native ]; then
        [ -x "$EMBEDDING_BIN" ] || die "llama-embedding not found: $EMBEDDING_BIN"
        [ -x "$BASE/llama-tokenize" ] || die "llama-tokenize not found in $BASE"
    fi
    [ -x "$BASE/moltar-agent" ] || [ -x "$LLM_BIN" ] || die "Missing moltar-agent and llama-cli"

    # Check for index
    if [ ! -f "$INDEX_DIR/manifest.txt" ]; then
        log "No index found. Ingesting knowledge base..."
        cmd_ingest "$BASE/rag_knowledge"
    fi

    log ""
    log "=== Query 1 ==="
    cmd_query "How fast is LLM inference on the Moto G Power?" || return 1

    log ""
    log "=== Query 2 ==="
    cmd_query "What is the ColBERT embedding model?" || return 1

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
