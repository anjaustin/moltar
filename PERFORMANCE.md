# Native measurements

These results compare the native remediation build with [`cc30e69`](https://github.com/anjaustin/moltar/tree/cc30e69016027a9bafcb2e1233fc6d954c2ddbf6). Both used llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011` and the [same two Q4_0 checkpoints](README.md#checkpoints). The measurements preceded the launcher changes and automatic index discovery. The tables identify the hardware, workload and timing boundary. Counts refer to the named fixtures.

| System | Configuration |
|---|---|
| Host | Apple M4, Darwin arm64, Apple Clang 21, CMake 3.31.6. Generation on CPU. ColBERT on CPU or Metal; backend logs confirmed 0/17 or 17/17 layers offloaded. |
| Phone | [Moto G Power 5G (2023)](HARDWARE_COMPATIBILITY.md), Android 14, NDK r27c targeting API 33. ADB shell UID 2000, `taskset c0` (CPUs 6–7), Android running, governors unchanged. |

## Inference

Three handset `llama-bench` runs, five samples per workload per run. The figures pool the 15 reported tokens/s samples and use sample standard deviation. Android thermal status was 0 before and after each run. No sustained thermal test was performed.

| Workload | Mean tokens/s | Sample SD |
|---|---:|---:|
| `pp128` prompt processing | 231.096 | 2.170 |
| `tg32` token generation | 64.641 | 0.152 |

To repeat after [deployment](README.md#android):

```bash
for i in 1 2 3; do
    ./tools/android/adb shell "cd '$MOLTAR_DEVICE_DIR' && LD_LIBRARY_PATH=. taskset c0 \
        ./llama-bench -m LFM2-350M-Q4_0.gguf -t 2 -fa 1 -p 128 -n 32 -r 5 -o json" \
        > "bench-$i.json"
done
```

**End-to-end chat latency:** with the generation model loaded, 11 HTTP requests over ADB forwarding took a median **4.133 s** (range 3.469–4.523 s). These were every third prespecified question starting at index zero, `--no-memory --rag -c 3072 -n 32 --temp 0 -t 2`. Each response included all five expected passage IDs in order. Prompts were 551–678 tokens. Five replies stopped at end of generation; six reached the 32-token limit. Timing includes the HTTP round trip, a new retrieval process per question, query encoding, search, prompt processing and generation.

### Peak process memory

Each cell is the median of three interleaved runs. Input was the indicated number of space-separated `x` words followed by `quit`, with `-c 4096 -n 1 --temp 0`, retrieval off. Host: `/usr/bin/time -l`, three threads. Phone: `/system/bin/time -v`, two threads. Standard output matched within each comparison. Generation no longer requests per-token embeddings.

| Platform | Conversation memory | Words | Published peak MiB | Current peak MiB |
|---|---|---:|---:|---:|
| Host | off | 10 | 564.30 | 536.61 |
| Host | off | 491 | 804.02 | 567.06 |
| Host | on | 10 | 564.42 | 536.59 |
| Host | on | 491 | 794.53 | 567.06 |
| Phone | off | 10 | 527.80 | 500.02 |
| Phone | off | 491 | 757.75 | 530.79 |

**Session allocations:** the 256-turn structured replay used 39,168 fixed bytes, 15,334 bytes for strings including terminators and 5,120 bytes for the term table on both systems. The subtotal was **59,622 bytes**, excluding allocator overhead and inference buffers. The saved V3 file was 50,694 bytes. The published fixed structures alone occupied 656,456 bytes. Strings and term storage vary with input. The graph arrays account for 32 KiB of the fixed allocation.

## Conversation recall and answers

The original cabin experiment starts each question from the same 16-turn snapshot. Each user statement gives a person's name and cabin. A prompt hit means the requested original exchange was present. An answer hit means the expected cabin name appeared as a word in the generated reply. The host used greedy decoding, `-c 2048 -t 3`, eight tokens per fact and 24 per question.

| Host, original questions | Exchange included | Expected name generated |
|---|---:|---:|
| Published | 4/16 | 2/16 |
| Current | 16/16 | 16/16 |

The [chat regression test](research/memory/test_chat.py) also selected 8/8 additional facts and produced 8/8 expected terms. A further development set on host and phone selected 12/12 conversation facts and produced 12/12 expected terms. On the separate eight-document retrieval fixture, all eight answers contained the target; the telescope answer also discussed a night bus. These cases informed prompt development.

For the original 256-turn structured fixture, the selector put the designated turn first and included it **9/10** times on both systems. The miss was “Whose cat is black and white?” Sixteen statements assigned such a cat to different people. The selector returned four of those statements, omitting the designated one. Median selection time across six blocks of 2,000 queries was 921 ns on the host and 1,434 ns on the phone. This excludes prompt construction and generation.

**Additional check after the prompt was fixed:** ten new facts were loaded into a conversation, then separately into a ten-document index. Each conversation question started from the same saved state. Retrieval questions ran with memory off. Both systems gave the same results:

| Path | Target first | Target included | Answer contained target |
|---|---:|---:|---:|
| Conversation | 10/10 | 10/10 | 10/10 |
| ColBERT | 9/10 | 10/10 | 10/10 |

The north-greenhouse question ranked the south greenhouse first, then the north greenhouse. The answer correctly named orchids. The passport answer said “Passports are kept in a gray tin inside a bakery.” The source supported “gray tin” only. **Target matches overstate factual accuracy.** The model can combine unrelated details even when the right passage ranks first.

## Document retrieval

The five [frozen knowledge files](research/colbert/knowledge) total 24,030 bytes and produce 50 chunks. The 32 follow-up targets were assigned before the original scoring run. The 20 exploratory labels were assigned after inspecting earlier results. The sets share the corpus. A hit means a designated chunk ID appears at the stated rank or within the first five.

| Implementation | Prespecified first | Prespecified top five | Exploratory first | Exploratory top five |
|---|---:|---:|---:|---:|
| Published CPU | 6/32 | 19/32 | 0/20 | 10/20 |
| Published Metal | 8/32 | 19/32 | 1/20 | 10/20 |
| Linked CPU, linked Metal, Android CPU, standalone scalar host (each) | 30/32 | 32/32 | 17/20 | 20/20 |

Each current implementation agreed with the original CPU float model-card MaxSim reference on **52/52 first choices**. The two prespecified misses asked about HNSW organization and the expansion of ColBERT. The designated chunks ranked second and third respectively. All four builds placed the intended document first on 8/8 additional questions on a separate corpus.

The published scorer reversed the order of an exact and a near match in a two-vector unit test. The corrected cosine scorer ranks the exact match first. The full retrieval comparison also changes preprocessing, query padding, punctuation handling, multiline encoding and aggregation. It does not isolate the effect of quantization. In the swapped-room test all four previously tied queries had distinct scores. CPU and Android preferred documents `0,0,1,1`; Metal preferred `0,1,1,1`. The last statement, “The blue team meets in Cedar,” corresponds to document 0. The first two questions alone do not specify which of the two alternative assignments is true.

### Storage and search latency

| Host warm-cache probe | Published | Current |
|---|---:|---:|
| Embedding files only | 7,262,454 bytes | 638,128 bytes |
| Stored token rows | 5,412 | 4,976 |
| Read and prepare | 16.574 ms | 3.161 ms |
| Full search | 16.659 ms | 3.417 ms |

The controlled comparison uses the same seven-row float query (“What does taskset do?”) and each build's own index. It alternates the read and full paths over 26 pairs and reports medians after discarding two warmup pairs. All 26 full outputs agreed with the corresponding executable for that build. The new read path checks the text and vector fingerprints. The diagnostic excludes process startup and query encoding. Normal `query` uses 32 rows.

| Normal `query`, medians over 52 questions | Search alone | Wall time |
|---|---:|---:|
| Host, linked CPU | 3.726 ms | 610.018 ms |
| Host, linked Metal | 4.139 ms | 618.187 ms |
| Host, standalone CPU and scalar scorer | 3.591 ms | 1,132.864 ms |
| Phone, linked CPU | 3.318 ms | 901.935 ms |

Search spans reading, checking, scoring and sorting the chunks. Wall time includes new processes, model loading, fingerprinting and encoding. The phone measurement also includes pushing the query file and invoking ADB. It excludes generation.

## Vector search

The seeded [recall suite](research/lcvdb/test_recall.c) compares ordered IDs and scores with a brute-force reference for 50 queries per `k` at `k=1,5,10` and eight sizes from 32 through 4,096 nodes. The default exact search matched every reference result. At 1,024, 2,048 and 4,096 nodes the optional graph found 250/250, 248/250 and 243/250 top-five neighbors. A separate test covers all 65,535 available IDs, deletions, ties, overflow and requests wider than the graph beam.

On the phone, the seeded `test_bench` mean at `k=5` fell from **21,452 to 1,669 ns** at 256 vectors (100,000 timed searches), and from **24,922 to 5,386 ns** at 1,024 vectors (10,000 searches). Each used 2,000 warmups. The published default was approximate.

All 256 nodes of the structured session were reachable. Graph traversal matched 762/762 available nonself top-three scores as the graph grew and 768/768 on the completed graph. With ties, matching scores can represent different IDs. For `k=4` on the completed graph the median of eight alternating blocks of 16,384 searches was 1.336 µs exact versus 27.643 µs graph on the phone, and 0.886 µs versus 19.353 µs on the host.

An independent size sweep used 256 seeded queries, `k=5`, and six alternating blocks of 1,024 searches per method and size. Times below are median microseconds per search. Both platforms produced the same graph hit counts against exact search.

| Nodes | Host exact | Host graph | Phone exact | Phone graph | Graph hits / 1,280 |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 3.301 | 43.401 | 10.150 | 137.656 | 1,271 |
| 4,096 | 6.144 | 48.729 | 19.602 | 160.027 | 1,223 |
| 8,192 | 11.853 | 51.941 | 53.638 | 198.897 | 1,139 |
| 16,384 | 30.574 | 66.985 | 86.046 | 263.563 | 1,050 |
| 32,768 | 46.739 | 58.078 | 228.468 | 307.485 | 884 |
| 49,152 | 69.888 | 60.230 | 371.172 | 321.212 | 792 |
| 65,535 | 91.724 | 60.723 | 511.003 | 330.842 | 733 |

Exact search was faster at every measured size through 32,768 nodes. Graph traversal was faster at the two largest sizes and missed hundreds of neighbors. Callers choose approximation explicitly. Conversation ranking uses the [user-term index](ARCHITECTURE.md#conversation-recall).

## Reproduction and scope

Run the [model-free checks](README.md#quick-start) and [real-model tests](README.md#real-model-tests). Use `make -C research/lcvdb bench` for the host microbenchmark. For physical vector tests, build `make -C research/lcvdb TARGET=android all build/android/test_abi`, push the four `test_*` executables into the private deployment directory and run each with `taskset c0`. The [acceptance checks](PRD.md) describe failure cases and ranking thresholds. The remediation evidence bundle includes the extra replay probes, raw outputs and baseline data.

Measurements apply to these builds, workloads and devices. Prior custom-runtime, privileged Android and 1.2B numbers have separate conditions and were excluded.
