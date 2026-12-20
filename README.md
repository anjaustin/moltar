# Moltar

Moltar runs native inference and retrieval on a $99 phone. The CLI agent and HTTP server combine LFM2 generation, LCVDB conversation memory, ColBERT document retrieval and persistent sessions. The primary target is the Motorola Moto G Power 5G (2023).

[Quick start](#quick-start) · [Retrieval guide](research/colbert/README.md) · [HTTP API](ARCHITECTURE.md#moltar-server-moltar-serverc) · [Research archive](archive/README.md)

## Results

**LLM inference** — the pinned upstream build averaged **58.62 ± 1.59 tokens/s** for LFM2-350M Q4_0 (`tg32`, two Cortex-A78 cores, Android running). [Performance](PERFORMANCE.md) records the benchmark command and the earlier custom-fork results.

**Semantic working memory** — single-layer graph search with NEON int8 dot products. Recall is from the checked-in suite; latency and QPS are historical device measurements.

| N nodes | Search latency | QPS | Recall@5 | Working set |
|---------|---------------|-----|----------|-------------|
| 256 | 23.4 us | 43K | **100%** | 32 KB (L1D) |
| 512 | 27.2 us | 37K | **100%** | 64 KB (L1D/L2) |
| 1024 | 27.1 us | 37K | 92.8% | 128 KB (L2) |

**On-device RAG** — ColBERT ingestion, retrieval, LFM2 generation, and session save were verified through the HTTP server on the phone. The CLI uses the same index and prompt builder.

**Three-layer memory architecture**:

```
+----------------------------------------------------------+
|  LCVDB (Working Memory)                                   |
|  Conversation turns, entities, agent state                |
+----------------------------------------------------------+
|  ColBERT (Knowledge Memory)                              |
|  Document retrieval, persistent knowledge base            |
+----------------------------------------------------------+
|  LFM2 (Generation)                                       |
|  Prompt with merged working + knowledge context           |
+----------------------------------------------------------+
```

## Hardware

**Device**: Motorola Moto G Power 5G 2023 (codename `devonn`, SKU `XT2311-4`)

- **SoC**: MediaTek MT6855V / Dimensity 930
- **CPU**: 2x Cortex-A78 @ 2.2 GHz + 6x Cortex-A55
- **ISA**: ARMv8.2-a with DOTPROD, FP16, NEON (no I8MM, no SVE)
- **RAM**: 3.51 GiB visible to the kernel on the tested unit (`MemTotal: 3683980 kB`)
- **Cache**: L1D 64 KB/core, L2 256 KB/A78, L3 ~1 MB shared
- **GPU**: PowerVR BXM-8-256 — OpenCL 3.0, 128-wide SIMD

The tested phone runs Android 14 with a 5.10.205 kernel. The current build, retrieval, and inference workflow ran as the ordinary ADB shell user with Android running.

## Repository Structure

| Path | Purpose |
|------|---------|
| [research/llama.cpp](research/llama.cpp) | Pinned upstream inference and embedding runtime |
| [research/memory](research/memory) | `moltar-agent`, `moltar-server`, prompt assembly, projection and session storage |
| [research/colbert](research/colbert) | Document ingestion, MaxSim search, `moltar_rag` and sample knowledge |
| [research/lcvdb](research/lcvdb) | Working-memory graph, scalar and NEON distance kernels, tests and benchmarks |
| [research/toolchain.mk](research/toolchain.mk) | Shared host and cross-compilation settings |
| [tools/android](tools/android) | Android Platform-Tools wrappers |

Cellular computing continues in [Spacio Ghosto](https://github.com/anjaustin/spacio-ghosto). The [archive](archive/README.md) holds the original experiments, captures and earlier prototypes. All builds and tests below run independently of it.

## Quick Start

### Native Tests

Run from the repository root with Make and a C compiler. These tests need no models or Android device.

```bash
make -C research/lcvdb test recall
make -C research/colbert test
make -C research/memory test
```

### Native Agent and Server

Initialize the pinned llama.cpp submodule before building for the host or Android. For a host build:

```bash
git submodule update --init -- research/llama.cpp
cmake -S research/llama.cpp -B research/llama.cpp/build
cmake --build research/llama.cpp/build --target llama
make -C research/memory agent server
make -C research/colbert
```

### Conversational Agent (Full System)

For Android, install Platform-Tools on `PATH` or set `ANDROID_PLATFORM_TOOLS` to their directory. The `tools/android/adb` and `tools/android/fastboot` wrappers use that installation. Supply your own GGUF checkpoints.

```bash
# Put the LFM2-350M-Q4_0.gguf model in data/ before deploying. Set ANDROID_NDK
# to the installed NDK directory (the default is /opt/android-ndk-r27c).
./rebuild_llama_mt6855v.sh
./deploy_to_device.sh
make -C research/memory TARGET=android agent server
./tools/android/adb push research/memory/build/android/moltar-agent /data/local/tmp/

./tools/android/adb shell 'cd /data/local/tmp && LD_LIBRARY_PATH=. taskset c0 \
  ./moltar-agent LFM2-350M-Q4_0.gguf -t 2 -c 2048 --session session.bin'
```

For RAG, build `make -C research/colbert TARGET=android`, deploy `moltar_rag` and the ColBERT GGUF, then add `--rag` or use `/ingest`. See [the RAG guide](research/colbert/README.md) for model and index setup.

### LLM Inference Only

```bash
./run_lfm_mt6855v.sh cli q4 -p 'Hello' --single-turn
./run_lfm_mt6855v.sh bench q4
```

For Android test executables, use `TARGET=android` and run the outputs from `build/android/` via ADB.

## Documentation

| Document | What it covers |
|----------|---------------|
| [PRD.md](PRD.md) | Current state, next steps, acceptance criteria |
| [PERFORMANCE.md](PERFORMANCE.md) | All benchmark data with methodology |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: kernels, VDB, RAG, memory layers |
| [CHANGELOG.md](CHANGELOG.md) | Commit-level history of what changed |
| [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) | MT6855V specs, cache hierarchy, ISA details |
