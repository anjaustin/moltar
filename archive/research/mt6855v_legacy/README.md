# Archived MT6855V matvec experiments

The shift-register and SDOT prototypes are research records, excluded from the build and deployment workflow.

- The AArch64 sources contain invalid instruction forms, and the shift-register integration script generates invalid C.
- The shift-register wrapper unloads its shared library while retaining a function pointer. The SDOT stand-ins simulate hardware detection and performance results.
- The retired `test_mt6855v_asm` measured matrix output elements per second. Its output does not measure model generation tokens per second.

Use the top-level llama.cpp build workflow and `llama-bench` for model throughput measurements.
