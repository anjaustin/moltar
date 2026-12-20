# Moltar

Embedded AI inference on a $99 phone. Three-layer memory (LCVDB working memory + ColBERT knowledge retrieval + LFM2 generation) and persistent sessions, targeting the Motorola Moto G Power 5G (2023).

Initialize the public llama.cpp baseline with `git submodule update --init -- research/llama.cpp`. The earlier optimized fork revision (`d19f30bd`) is unavailable from the configured upstream; its benchmark results are historical.

Android Platform-Tools are installed separately. Place them on `PATH` or set `ANDROID_PLATFORM_TOOLS` to their directory. Existing `tools/android/adb` and `tools/android/fastboot` commands use that installation. Firmware images, model checkpoints, and the optional Qdrant binary are local artifacts; the files from before this cleanup remain in commit `43cb9a4`.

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
- **Camera AIE 2.0**: [two programmable convolution stages](research/aie_file_input/README.md) within the factory detector schedule. A [seven-job follow-up](research/aie_file_input/red_team.md) verified predicted coefficient and input changes against kernel traces and complete feature maps. The direct experiments used existing root access; the captures replay offline.

The tested phone runs Android 14 with a 5.10.205 kernel. The current build, retrieval, and inference workflow ran as the ordinary ADB shell user with Android running.

## Cellular computing and Spacio Ghosto

[Spacio Ghosto](https://github.com/anjaustin/spacio-ghosto) grew out of Moltar’s [experiments with pulses and persistent switches](reports/Computing%20with%20cellular%20routing.md). On 20 December 2026, we extracted the architecture into a standalone project. The extraction preserved all 167 files in `research/aie_file_input/` and the four `research/ca_*/` directories byte for byte.

The standalone project now has a [native C runtime](https://github.com/anjaustin/spacio-ghosto/blob/main/RUNTIME.md) with ARM64 NEON, a scalar reference, OpenCL, and a MediaTek AIE model and transport. Its [CLI and C examples](https://github.com/anjaustin/spacio-ghosto/blob/main/USAGE.md) cover learning, recovery and answering after a restart. The [verification record](https://github.com/anjaustin/spacio-ghosto/blob/main/journal/native_turbo.md) distinguishes new Apple M4 measurements from the original Moto captures. Run `make check` in the Spacio Ghosto checkout to reproduce the native tests and offline comparisons.

Two Moltar commits document the lineage:

- **[Routing and hardware experiments · `1aec399`](https://github.com/anjaustin/moltar/commit/1aec399ea7ac83e155ff7a976fb57caf0716939b)** — [Cellular routing](research/ca_routing/README.md) produced a nine-cell programmable gate, a connected adder and learning circuits. [On the Moto](journal/ca_physical_synth.md), the MediaTek AIE ran a prepared learning example and query in five frames at two logical ticks per frame. The host copied measured bits between frames. The PowerVR GPU ran feedback and parity learning in separate dispatches. [Proofs and offline replay](journal/ca_physical_turbo.md).
- **[Spacio Ghosto source snapshot · `090bebb`](https://github.com/anjaustin/moltar/tree/090bebbf3a407e14bad2e50ebe7cebebf98599da)** — Added [applications](research/ca_applications/README.md), the [learning and computational activity study](reports/Learning%20and%20computational%20activity.md) and [red-team corrections](journal/ca_redteam_synth.md). Moltar retains the [original Moto CPU captures](research/ca_work/README.md#captures) and [adversarial experiments](research/ca_redteam/README.md) for offline reproduction.

Follow-up experiments: [What does one site actually do?](journal/ca_changes_synth.md) · [Can memory change a decision without changing the evidence?](journal/ca_prior_synth.md) · [A corrected result stays frozen](journal/ca_frozen_synth.md) · [When can a frozen answer change?](journal/ca_proofs_synth.md)

## Repository Structure

```
moltar/
├── research/
│   ├── aie_file_input/         # Camera-independent AIE client, captures and replay tests
│   ├── ca_routing/             # Cellular routing, learning, Lean proofs and Moto captures
│   ├── ca_applications/        # Voting, calibration, imaging and other cellular examples
│   ├── ca_work/                # Learning costs, recovery and Moto CPU measurements
│   ├── ca_redteam/             # Fault injections, timing controls and counterexamples
│   ├── llama.cpp/              # Pinned upstream build baseline
│   │   └── ggml/src/ggml-cpu/
│   │       ├── repack.h        # Row-scaled Q4_0/Q8_0 block structs
│   │       ├── repack.cpp      # Repack functions, tensor traits, forward_mul_mat
│   │       └── arch/arm/
│   │           └── repack.cpp  # NEON DOTPROD GEMV/GEMM kernels
│   ├── memory/                 # Memory integration layer + agent
│   │   ├── moltar-agent.c      # Three-layer memory agent (main program)
│   │   ├── project.c/h        # Rademacher random projection (2048D -> 48D)
│   │   ├── test_project.c     # Projection + LCVDB integration tests
│   │   └── Makefile
│   ├── colbert/                # ColBERT RAG pipeline
│   │   ├── colbert.h/c        # 128D int8 token embeddings, MaxSim scoring
│   │   ├── maxsim_neon.S      # NEON SDOT assembly for MaxSim
│   │   ├── moltar_rag.c       # Variance-weighted MaxSim search binary
│   │   ├── moltar_rag.sh      # RAG orchestrator (ingest, query, demo)
│   │   ├── test_colbert.c     # Correctness tests + benchmark
│   │   └── knowledge/         # Sample knowledge base
│   └── lcvdb/                  # L-Cache VDB (semantic working memory)
│       ├── lcvdb.h             # Split storage structs + API
│       ├── distance.S          # NEON int8 dot products (overflow-safe)
│       ├── init_ref.c          # C reference init
│       ├── build_ref.c         # Single-layer graph insert with diversity pruning
│       ├── search_ref.c        # C reference beam search (uses NEON dot products)
│       ├── test_lcvdb.c        # Correctness tests
│       ├── test_recall.c       # Recall benchmark
│       ├── test_bench.c        # Performance benchmark
│       └── Makefile
├── PRD.md                      # Product requirements + next steps
├── PERFORMANCE.md              # Detailed benchmark data
├── ARCHITECTURE.md             # System design
└── CHANGELOG.md                # What changed and when
```

## Quick Start

### Conversational Agent (Full System)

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

### Native Tests

```bash
make -C research/lcvdb test recall
make -C research/colbert test
make -C research/memory test
```

For native agent/server builds, build the submodule with `cmake -S research/llama.cpp -B research/llama.cpp/build` and `cmake --build research/llama.cpp/build --target llama`, then run `make -C research/memory agent server`. For Android test executables, use `TARGET=android` and run them via ADB from `build/android/` output.

## Key Discoveries

1. **Android services compete for bandwidth** — Earlier experiments measured higher memory bandwidth with Android services stopped. See [historical results](PERFORMANCE.md).

2. **Row-scaled quantization** — The earlier fork experimented with cache-line-aligned Q4_0/Q8_0 blocks, integer SDOT accumulation, and power-of-two activation scaling.

3. **Split storage for VDB** — Separating topology (64 bytes/node, M=16) from vectors (64 bytes/node) keeps the graph structure in L1D cache during traversal. At N=256, total working set is 32 KB.

4. **Variance-weighted mean-centered MaxSim** — Standard ColBERT MaxSim fails on small corpora because common tokens dominate. Mean-centering per query token and weighting by cross-chunk score variance acts as learned IDF, eliminating common-token noise.

5. **Three-layer memory with session persistence** — LCVDB working memory (23 us), ColBERT knowledge retrieval (~1 s), and LFM2 generation (21 tok/s) compose into a single agent that maintains conversational state across restarts via binary session files.

6. **Activation quant cache bug** — A cache keyed on buffer pointers produced stale data due to allocator address reuse, causing gibberish output. Removed entirely; benchmarks corrected by 2-4%.

## Documentation

| Document | What it covers |
|----------|---------------|
| [PRD.md](PRD.md) | Current state, next steps, acceptance criteria |
| [PERFORMANCE.md](PERFORMANCE.md) | All benchmark data with methodology |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System design: kernels, VDB, RAG, memory layers |
| [CHANGELOG.md](CHANGELOG.md) | Commit-level history of what changed |
| [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) | MT6855V specs, cache hierarchy, ISA details |
