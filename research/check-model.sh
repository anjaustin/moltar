#!/usr/bin/env bash
# Keep regression corpora, conversations and tools separate from user data.
set -euo pipefail
cd "$(dirname "$0")/.."
data=${MOLTAR_DATA_DIR:-"$PWD/data"}
generation="$data/LFM2-350M-Q4_0.gguf"
encoder="$data/LFM2-ColBERT-350M-Q4_0.gguf"
for model in "$generation" "$encoder"; do
    if [[ ! -s $model ]]; then echo "Missing or empty $model" >&2; exit 1; fi
done
source research/checkpoints.sh
verify_checkpoint "$generation" "$generation_sha256"
verify_checkpoint "$encoder" "$colbert_sha256"
tools=$(mktemp -d "${TMPDIR:-/tmp}/moltar-model.XXXXXXXX")
trap 'rm -rf "$tools"' EXIT
ln -s "$PWD/research/colbert/moltar_rag_native" "$tools/"
ln -s "$(cd "$data" && pwd)/${encoder##*/}" "$tools/"
export MOLTAR_RAG_BASE="$tools"
# The published rankings and prompt fixtures use the CPU encoder. GPU
# rounding can reverse close scores, including the fifth-place cabin.
export LLAMA_ARG_N_GPU_LAYERS="${LLAMA_ARG_N_GPU_LAYERS:-0}"
make -C research/colbert OUT="$tools" "$tools/test_encoder"
"$tools/test_encoder" "$encoder"
make -C research/memory check-model MODEL="$(cd "$data" && pwd)/${generation##*/}"
python3 research/colbert/test_retrieval.py \
    --rag "$tools/moltar_rag_native" --embed native --model "$encoder"
