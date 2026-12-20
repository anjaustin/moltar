# Documentation Inventory

Use the [docs index](INDEX.md) to find the checked-in guides. The table below distinguishes the supported workflow from historical research and local generated files.

| Topic | Where it is documented |
|-------|------------------------|
| Setup, Android NDK builds, native tests | [README quick start](../../README.md#quick-start) |
| Inference and retrieval architecture | [Architecture](../../ARCHITECTURE.md) |
| HTTP endpoints, bearer authentication, and file ingestion | [Moltar server](../../ARCHITECTURE.md#moltar-server-moltar-serverc) |
| ColBERT models, index limits, and CLI | [ColBERT RAG guide](../../research/colbert/README.md) |
| Tested hardware and software | [Hardware compatibility](../../HARDWARE_COMPATIBILITY.md) |
| Measured baseline and historical benchmark results | [Performance](../../PERFORMANCE.md) |
| Research methodology | [Methodology](methodology/RESEARCH_METHODOLOGY.md) |
| Troubleshooting earlier device deployments | [Troubleshooting guide](TROUBLESHOOTING_GUIDE.md) |

There are no separate checked-in `QUICK_START.md`, `INSTALL.md`, `API.md`, `MODEL_GUIDE.md`, `SECURITY.md`, or `CONTRIBUTING.md` files. The legacy setup scripts can generate local documents; those are separate from the checked-in guides.

## Verification

- Native tests ran on Apple silicon; the Android NDK builds and AArch64 ABI test ran on the Moto G Power 5G (2023).
- The public llama.cpp baseline built on macOS and for Android. Both platforms ran LFM2 generation, ColBERT search, HTTP ingestion and chat, and session save. Legacy session migration and invalid-file handling were checked separately.
- The RAG index was tested with a 600-chunk fixture, failed and concurrent appends, and a real embedding model.
- The LCVDB recall values refer to the checked-in synthetic suite. Older device binaries with additional LCVDB tests and the original optimized llama.cpp fork are historical artifacts.
