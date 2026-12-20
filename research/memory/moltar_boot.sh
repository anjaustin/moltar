#!/system/bin/sh
# Foreground launcher for a shell or service manager with access to the files.
# Leave Android services, CPU governors and any existing server alone.
set -eu
base=${MOLTAR_RAG_BASE:-/data/local/tmp}
export MOLTAR_RAG_BASE="$base"
export LD_LIBRARY_PATH="$base${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
model=${MOLTAR_LLM_MODEL:-$base/LFM2-350M-Q4_0.gguf}
session=${MOLTAR_SESSION:-$base/session.bin}
if [ ! -x "$base/moltar-server" ] || [ ! -s "$model" ]; then
    echo "Missing moltar-server or generation model in $base" >&2
    exit 1
fi
# A populated index is used automatically. Pass --rag to require one.
exec taskset c0 "$base/moltar-server" "$model" -t 2 -c 3072 -p 8080 --session "$session" "$@"
