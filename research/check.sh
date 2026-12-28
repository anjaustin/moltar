#!/usr/bin/env bash
# Run from any directory. All products and fixtures live in a fresh directory.
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d "${TMPDIR:-/tmp}/moltar-check.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work"
unset MOLTAR_MODEL MOLTAR_MODEL_SHA256 MOLTAR_DEVICE_DIR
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
deploy() {
    LLAMA_BUILD_DIR="$work/fake" MOLTAR_DATA_DIR="$work/data" ADB="$work/adb" \
        bash deploy_to_device.sh "$@" >"$work/deploy" 2>&1
}
if deploy; then exit 1; fi
grep -q 'SHA-256 mismatch.*LFM2-350M-Q4_0' "$work/deploy"
cp "$work/data/LFM2-350M-Q4_0.gguf" "$work/data/LFM2-350M-test.gguf"
if MOLTAR_MODEL=LFM2-350M-test.gguf deploy; then exit 1; fi
grep -q 'MOLTAR_MODEL_SHA256' "$work/deploy"
# Give only the alternate generation fixture its real digest. The placeholder
# encoder must still fail the pinned check, before any host/device interaction.
if MOLTAR_MODEL=LFM2-350M-test.gguf \
   MOLTAR_MODEL_SHA256=2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881 deploy; then exit 1; fi
grep -q 'SHA-256 mismatch.*LFM2-ColBERT' "$work/deploy"
test ! -e "$work/called"
echo 'PASS: deployment stopped before ADB for missing inputs and wrong checkpoint hashes'

# Capture selections without accessing a device. No user data should be pushed.
source research/checkpoints.sh
export generation_sha256 colbert_sha256
cat > "$work/fake/sha256sum" <<'EOF'
#!/bin/sh
case "$1" in
    *LFM2-350M-Q4_0.gguf) echo "$generation_sha256  $1" ;;
    *LFM2-ColBERT-350M-Q4_0.gguf) echo "$colbert_sha256  $1" ;;
    *) exit 1 ;;
esac
EOF
chmod +x "$work/fake/sha256sum"
cat > "$work/adb" <<'EOF'
#!/bin/sh
echo "$*" >> "$TMPDIR/commands"
if [ "$1" = get-state ]; then echo device; fi
if [ "$1" = shell ]; then
    case "$2" in
        getprop) cat >/dev/null ;;
        sha256sum*) if [ -n "$BAD_TRANSFER" ]; then echo "bad  transfer"
                    else sha256sum "$(echo "$2" | cut -d "'" -f2)"; fi ;;
        *'sh -s') cat > "$TMPDIR/smoke" ;;
        *moltar-agent*) cat > "$TMPDIR/chat-input" ;;
    esac
fi
EOF
touch "$work/data/chat.bin" "$work/data/unrelated.gguf"
if PATH="$work/fake:$PATH" BAD_TRANSFER=1 deploy; then exit 1; fi
grep -q 'Device SHA-256 mismatch' "$work/deploy"
test ! -e "$work/smoke"
rm "$work/commands"
PATH="$work/fake:$PATH" deploy
sh -n "$work/smoke"
grep -q 'moltar_rag_native ingest' "$work/smoke"
grep -q 'moltar_rag_native query' "$work/smoke"
grep -q 'moltar-agent .*MOLTAR_SMOKE_MODEL' "$work/smoke"
if grep -E 'moltar-agent .* -n |--rag-index .* -n ' "$work/commands" "$work/smoke"; then exit 1; fi
grep -q 'MOLTAR_SMOKE_MODEL=.*LFM2-350M-Q4_0.gguf' "$work/commands"
for name in moltar-agent moltar-server moltar_rag_native moltar_boot.sh moltar_rag.sh \
            LFM2-350M-Q4_0.gguf LFM2-ColBERT-350M-Q4_0.gguf; do
    grep -q "^push .*/$name " "$work/commands"
done
if grep -Eq 'chat.bin|unrelated.gguf' "$work/commands"; then exit 1; fi
rm "$work/data/LFM2-ColBERT-350M-Q4_0.gguf" "$work/commands" "$work/smoke"
PATH="$work/fake:$PATH" deploy --generation-only
test ! -e "$work/smoke"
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
# Simulate an index switch: the live directory no longer describes the hits.
printf '1\n' > "$base/rag_index/manifest.txt"
printf 'stale\n' > "$base/rag_index/chunk_0.txt"
printf '#!/bin/sh\ncat "$MOLTAR_RAG_BASE/hits"\n' > "$base/moltar_rag_native"
cat > "$base/llama-cli" <<'EOF'
#!/bin/sh
printf '%s\n' "$@" > "$TMPDIR/called"
echo "> query"
echo "answer"
EOF
chmod +x "$base/moltar_rag_native" "$base/llama-cli"
for rows in '1|1|0|1\nx\n' '1|2|0|1\nx\n2|1|0|1\ny\n' '1|1|0|1\nx\n2|2|1|1\ny\n' \
            '1|2|0|1\nx\n2|1|1|1\ny\n3|0|2|1\nz\n' '1|2|0|1\nx\n2|1|1|1\ny' \
            '1|4294967297|0|1\nx\n2|1|1|1\ny\n' '1|2|0|1\nx\n2|1|1|2\ny\n' \
            '1|2|0|1\nx\n2|1|1|1\n \n' '1|2|0|1\nx\n2|1|2|1\ny\n'; do
    printf 'MOLTAR1|2\n%b' "$rows" > "$base/hits"
    if MOLTAR_RAG_BASE="$base" sh research/colbert/moltar_rag.sh query question >"$work/demo.log" 2>&1; then
        exit 1
    fi
    grep -Fq 'Invalid or incomplete search results' "$work/demo.log"
    test ! -e "$work/called"
done
printf 'MOLTAR1|2\n1|2|0|11\nfirst\n|木|\n2|1|1|7\nsecond\n\n' > "$base/hits"
MOLTAR_RAG_BASE="$base" sh research/colbert/moltar_rag.sh query question >"$work/demo.log"
grep -qx 'answer' "$work/demo.log"
grep -Fq 'first' "$work/called"
grep -Fxq '|木|' "$work/called"
grep -Fxq 'second' "$work/called"
if grep -Fxq -- '-n' "$work/called"; then exit 1; fi
if grep -q 'stale' "$work/called"; then exit 1; fi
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

# Model-free Python research suites, including the live C reader panel.
python3 -IBS research/cog-to-cogs/departures/check_reader.py "$work/native/memory/test_departure"
python3 -IBS research/cog-to-cogs/departures/repeat.py
python3 -IBS research/cog-to-cogs/departures/audit.py
python3 -IBS research/cog-to-cogs/reliability/recount.py --tools "$work/native/memory"
mkdir -p "$work/verification"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
    OUT="$work/verification" "$work/verification/fact-tool"
for suite in research/cog-to-cogs research/cog-to-cogs/adaptation research/cog-to-cogs/adaptation/guided \
    research/cog-to-cogs/adaptation/isolation research/cog-to-cogs/adaptation/isolation_redteam \
    research/cog-to-cogs/adaptation/fields research/cog-to-cogs/adaptation/diagnosis \
    research/cog-to-cogs/adaptation/selection research/cog-to-cogs/adaptation/access \
    research/cog-to-cogs/adaptation/experience \
    research/cog-to-cogs/adaptation/experience/recovery \
    research/cog-to-cogs/bedrock research/cog-to-cogs/binding \
    research/cog-to-cogs/bsuite_redteam research/cog-to-cogs/challenge research/cog-to-cogs/correction \
    research/cog-to-cogs/coverage research/cog-to-cogs/deep_sea research/cog-to-cogs/generation \
    research/cog-to-cogs/july research/cog-to-cogs/june research/cog-to-cogs/language \
    research/cog-to-cogs/memory_len research/cog-to-cogs/orientation research/cog-to-cogs/pathways \
    research/cog-to-cogs/predictive_audit research/cog-to-cogs/relations research/cog-to-cogs/retention \
    research/cog-to-cogs/semantic research/cog-to-cogs/semantic/context research/cog-to-cogs/semantic/feedback \
    research/cog-to-cogs/semantic/fidelity research/cog-to-cogs/semantic/identity \
    research/cog-to-cogs/semantic/redteam research/cog-to-cogs/slots research/cog-to-cogs/transfer \
    research/cog-to-cogs/verification; do
    # The archived semantic readers use the pre-C23 strchr signature.
    # CPPFLAGS also reaches tests that set their own sanitizer CFLAGS.
    cppflags=${CPPFLAGS:-}
    case $suite in
        research/cog-to-cogs/semantic|research/cog-to-cogs/semantic/*) cppflags+=" -std=gnu17" ;;
    esac
    CPPFLAGS="$cppflags" MOLTAR_FACT_TOOL="$work/verification/fact-tool" \
        python3 -IB -m unittest discover -s "$suite"
done
echo 'PASS: model-free Python research suites'
