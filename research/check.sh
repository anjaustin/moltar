#!/usr/bin/env bash
# Run from any directory. All products and fixtures live in a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/moltar-check.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work"
unset MOLTAR_MODEL MOLTAR_DEVICE_DIR
for script in ./*.sh research/check*.sh; do bash -n "$script"; done
for script in research/{memory/moltar_boot,colbert/moltar_rag}.sh; do sh -n "$script"; done

# Missing prerequisites must fail before ADB is called.
mkdir -p "$work/fake/bin" "$work/data"
cat > "$work/adb" <<'EOF'
#!/bin/sh
touch "$TMPDIR/called"
exit 1
EOF
chmod +x "$work/adb"
for name in llama-bench llama-cli llama-embedding llama-tokenize moltar-agent moltar-server moltar_rag_native libllama.so libggml.so \
    libggml-base.so libggml-cpu.so libmtmd.so libc++_shared.so; do
    if LLAMA_BUILD_DIR="$work/fake" MOLTAR_DATA_DIR="$work/data" ADB="$work/adb" \
        bash deploy_to_device.sh >"$work/preflight" 2>&1; then exit 1; fi
    grep -Fq "Missing or empty $work/fake/bin/$name;" "$work/preflight"
    printf x > "$work/fake/bin/$name"
done
for name in LFM2-350M-Q4_0.gguf LFM2-ColBERT-350M-Q4_0.gguf; do
    for mode in missing empty; do
        if [[ $mode == empty ]]; then touch "$work/data/$name"; fi
        if LLAMA_BUILD_DIR="$work/fake" MOLTAR_DATA_DIR="$work/data" ADB="$work/adb" \
            bash deploy_to_device.sh >"$work/preflight" 2>&1; then exit 1; fi
        grep -Fq "Missing or empty $work/data/$name" "$work/preflight"
    done
    printf x > "$work/data/$name"
done
test ! -e "$work/called"
echo 'PASS: deployment stopped before ADB for missing tools, libraries and checkpoints'

# Capture selections without accessing a device. No user data should be pushed.
cat > "$work/adb" <<'EOF'
#!/bin/sh
echo "$*" >> "$TMPDIR/commands"
if [ "$1" = get-state ]; then echo device; fi
if [ "$1" = shell ]; then
    case "$2" in
        getprop) cat >/dev/null ;;
        *moltar-agent*) cat > "$TMPDIR/chat-input" ;;
    esac
fi
EOF
touch "$work/data/chat.bin" "$work/data/unrelated.gguf"
deploy() {
    LLAMA_BUILD_DIR="$work/fake" MOLTAR_DATA_DIR="$work/data" ADB="$work/adb" \
        bash deploy_to_device.sh "$@" >"$work/deploy"
}
deploy
for name in moltar-agent moltar-server moltar_rag_native moltar_boot.sh moltar_rag.sh \
            LFM2-350M-Q4_0.gguf LFM2-ColBERT-350M-Q4_0.gguf; do
    grep -q "^push .*/$name " "$work/commands"
done
if grep -Eq 'chat.bin|unrelated.gguf' "$work/commands"; then exit 1; fi
rm "$work/data/LFM2-ColBERT-350M-Q4_0.gguf" "$work/commands"
deploy --generation-only
if grep -q 'ColBERT' "$work/commands"; then exit 1; fi
for mode in default chat server cli; do
    args=()
    if [[ $mode != default ]]; then args=("$mode" q8); fi
    ADB="$work/adb" MOLTAR_DEVICE_DIR=/data/local/tmp/test bash run_lfm_mt6855v.sh \
        ${args[@]+"${args[@]}"} >"$work/run" <<<"preserve this input"
    tail -1 "$work/commands" >"$work/last"
    grep -Fq "MOLTAR_RAG_BASE='/data/local/tmp/test'" "$work/last"
    if [[ $mode == default || $mode == chat ]]; then grep -qx 'preserve this input' "$work/chat-input"; fi
    case $mode in
        default) grep -q 'moltar-agent.*Q4_0.gguf.*chat.bin' "$work/last" ;;
        chat) grep -q 'moltar-agent.*Q8_0.gguf.*chat.bin' "$work/last" ;;
        server) grep -q 'moltar-server.*Q8_0.gguf.*session.bin' "$work/last" ;;
        cli) grep -q 'llama-cli.*Q8_0.gguf' "$work/last" ;;
    esac
done
echo 'PASS: default deployment, generation-only mode and Android frontend selection'

# The standalone shell demo also has to reject incomplete search output.
base="$work/demo"
mkdir -p "$base/rag_index"
printf '2\n' > "$base/rag_index/manifest.txt"
printf 'first\n' > "$base/rag_index/chunk_0.txt"
printf 'second\n' > "$base/rag_index/chunk_1.txt"
printf '#!/bin/sh\ncat "$MOLTAR_RAG_BASE/hits"\n' > "$base/moltar_rag_native"
printf '#!/bin/sh\ntouch "$TMPDIR/called"\necho "> query"\necho "answer"\n' > "$base/llama-cli"
chmod +x "$base/moltar_rag_native" "$base/llama-cli"
for rows in '1|1|0\n' '1|2|0\n2|1|0\n' '1|1|0\n2|2|1\n' '1|2|0\n2|1|1\n3|0|2\n' \
            '1|2|0\n2|1|1' '1|4294967297|0\n2|1|1\n'; do
    printf '%b' "$rows" > "$base/hits"
    if MOLTAR_RAG_BASE="$base" sh research/colbert/moltar_rag.sh query question >"$work/demo.log" 2>&1; then
        exit 1
    fi
    grep -Fq 'Invalid or incomplete search results' "$work/demo.log"
    test ! -e "$work/called"
done
printf '1|2|0\n2|1|1\n' > "$base/hits"
MOLTAR_RAG_BASE="$base" sh research/colbert/moltar_rag.sh query question >"$work/demo.log"
grep -qx 'answer' "$work/demo.log"
printf '#!/bin/sh\nprintf "%%s\\n" "$@"\n' > "$base/moltar-agent"
chmod +x "$base/moltar-agent"
MOLTAR_RAG_BASE="$base" sh research/colbert/moltar_rag.sh query '/learn literal' >"$work/demo.log"
grep -qx -- '--prompt' "$work/demo.log"
grep -qx '/learn literal' "$work/demo.log"
echo 'PASS: shell demo requires complete ranked results before generation'

make -C research/evidence TARGET=host OUT="$work/evidence" test
python3 -B research/colbert/experiment/test_standalone.py "$work/evidence"
for mode in native scalar; do
    flags=(TARGET=host)
    if [[ $mode == scalar ]]; then flags+=(ARM64= HAS_SDOT= ELF_ARM64=); fi
    make -C research/lcvdb "${flags[@]}" OUT="$work/$mode/lcvdb" test recall
    make -C research/colbert "${flags[@]}" OUT="$work/$mode/colbert" test
    make -C research/memory "${flags[@]}" OUT="$work/$mode/memory" test
    echo "PASS: $mode"
done
