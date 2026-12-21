# Native measurements

The [encoder comparison](#reusing-the-colbert-encoder) uses `5613562` as its baseline. The [December 2026 retest](#december-2026-audit-and-retest) compares the changes since `5867a15` with that revision. Earlier measurements compare the native remediation build with [`cc30e69`](https://github.com/anjaustin/moltar/tree/cc30e69016027a9bafcb2e1233fc6d954c2ddbf6) and precede the launcher changes and automatic index discovery. All three studies used llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011` and the [same two Q4_0 checkpoints](README.md#checkpoints). Counts refer to the named fixtures.

| System | Configuration |
|---|---|
| Host | Apple M4, Darwin arm64, Apple Clang 21, CMake 3.31.6. Generation on CPU. ColBERT on CPU or Metal; backend logs confirmed 0/17 or 17/17 layers offloaded. |
| Phone | [Moto G Power 5G (2023)](HARDWARE_COMPATIBILITY.md), Android 14, NDK r27c targeting API 33. ADB shell UID 2000, `taskset c0` (CPUs 6–7), Android running, governors unchanged. |

## Reusing the ColBERT encoder

We rebuilt [`5613562`](https://github.com/anjaustin/moltar/tree/5613562698a7171ab50c7bcbdf697ccc9ff3402c) and the new code for the phone above. The baseline Moltar executables matched the earlier Android release byte for byte. Both builds used the same freshly built shared libraries. The new chat path keeps the query encoder in a private process. The pinned CPU encoder also skips its unused vocabulary projection for queries and documents. The generator still processes the full prompt.

**Mean warm HTTP latency fell by 927.94 ms (19.66%).** The new build finished sooner in all 22 matched pairs. All 22 complete JSON replies matched, with five passages and 551–678 prompt tokens. These are measurements on one phone and 11 distinct questions, each asked in two orders.

| Requests | Pairs | Reference mean | New mean | Time saved |
|---|---:|---:|---:|---:|
| First after server startup | 2 | 5,010.40 ms | 4,808.06 ms | 4.04% |
| Warm | 20 | 4,720.31 ms | 3,792.37 ms | 19.66% |
| All | 22 | 4,746.68 ms | 3,884.70 ms | 18.16% |

Warm means were 4,732.80 → 3,808.67 ms in forward order and 4,707.82 → 3,776.06 ms in reverse order. Individual warm pairs saved 880.91–1,042.99 ms. With two first-request pairs, the startup measurement has much less coverage.

**Memory cost.** After each response the new server averaged 515.21 MiB resident and its worker 402.97 MiB, including 194.15 MiB anonymous and 208.45 MiB file-backed. The sum was 918.17 MiB; the reference server averaged 512.84 MiB after its one-shot child exited. These Linux `/proc` readings can count shared pages twice and exclude transient peaks. Use `--rag-per-query` to release ColBERT between questions. Turning retrieval off, ingesting a file or exiting the frontend also releases the worker.

In a separate run, one Android worker processed 52 questions three times in different orders. All 156 snapshots matched the expected scores, margins, IDs and passage bytes. Worker RSS was 412,460 KiB after the first query and 412,648 KiB at each of the five observations from query 52 through 156.

### Workload

Ingest the five files in `research/colbert/knowledge/` in filename order into a fresh index. Start each server with `-t 2 -c 3072 -n 32 --temp 0 --rag --no-memory` and that index. After `GET /api/status` reports 50 chunks, send the messages in `FOLLOWUP[::3]` from [test_retrieval.py](research/colbert/test_retrieval.py), one at a time. Time each `POST /api/chat` from request submission through the complete response over an ADB forward to loopback. Each request uses a fresh HTTP connection. Check complete JSON responses, including passage IDs and prompt lengths, against the same questions on the reference build.

The first two blocks use the reference and then the new build. Reverse both the build order and question order for the next two blocks. Each block starts a new server. “First” includes loading the query encoder with the generator already loaded. The system page cache remains intact. “Warm” covers the other ten requests per block; the reference still starts a new encoder for each.

The phone was locked, unplugged and dozing with the display off, battery saver off and thermal status 0. Battery temperature was 25–26 °C. We paused between blocks when the phone was in use and excluded interrupted runs. Each included block had unchanged last-wake and last-sleep timestamps throughout.

<details>
<summary>Repeat one HTTP block from the repository root</summary>

Run `make check` and `LLAMA_ARG_N_GPU_LAYERS=0 make check-model` for local CPU acceptance. For the phone, use `make android` and the [Android installation instructions](README.md#android) for each revision in a separate test directory. Use the same index and shared libraries for both. Forward a local port to the isolated server's loopback port and export `PORT` and its `MOLTAR_TOKEN`. Use `ORDER=reverse` for the last two blocks. This client logs each complete response and elapsed time in nanoseconds. Verify phone state separately before and after each request.

```sh
ORDER=forward python3 -B - <<'PY'
import http.client, json, os, time
from research.colbert.test_retrieval import FOLLOWUP

def request(path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", int(os.environ["PORT"]), timeout=75)
    headers = {"Authorization": "Bearer " + os.environ["MOLTAR_TOKEN"],
               "Content-Type": "application/json", "Connection": "close"}
    start = time.perf_counter_ns()
    c.request("GET" if body is None else "POST", "/api/" + path, body, headers)
    response = c.getresponse()
    data = response.read()
    elapsed = time.perf_counter_ns() - start
    c.close()
    assert response.status == 200, (response.status, data)
    return json.loads(data), elapsed

status, _ = request("status")
assert status["rag"] and status["rag_chunks"] == 50 and not status["memory"]
questions = FOLLOWUP[::3]
if os.environ["ORDER"] == "reverse":
    questions.reverse()
for _, message in questions:
    reply, ns = request("chat", json.dumps({"message": message}).encode())
    assert reply["passages"] == 5
    print(json.dumps(dict(message=message, reply=reply, http_ns=ns)))
PY
```

</details>

### Where the time went

In the earlier 11-question profile of `5613562`, each retrieval spent an average of 475.27 ms loading ColBERT, 143.82 ms fingerprinting it and 77.77 ms closing it. Searching all 50 chunks took 3.70 ms. Keeping the encoder loaded avoids repeating the first three operations while retaining the complete search. In a separate trial with just that change, warm HTTP time fell from 4,664.89 to 3,939.72 ms across ten questions.

A trace of the original CPU graph showed that it also computed vocabulary logits for all 32 query tokens. That multiplication averaged 173.34 ms per query. The dense projection supplying the token embeddings averaged 0.14 ms. The [optimized encoder](research/colbert/native_encoder.h) skips the vocabulary multiplication only when the checkpoint and CPU graph match its guards. Generation still computes logits normally.

We timed the phases separately in two instrumented builds, one forward block each. Both processed 6,712 prompt tokens and generated 293 tokens over 11 requests. The first retrieval took 1,046.82 ms on the reference and 811.79 ms on the new build. The remaining ten requests gave these means:

| Warm phase | Reference | New |
|---|---:|---:|
| Retrieval, including transport and snapshot parsing | 1,053.46 ms | 151.61 ms |
| Other prompt construction | 2.34 ms | 2.72 ms |
| Sampler reset, model memory clearing and prompt inference | 3,068.07 ms | 3,040.33 ms |
| Sampling and reply generation | 622.82 ms | 622.24 ms |
| Full HTTP round trip | 4,756.15 ms | 3,825.93 ms |

Warm retrieval took **85.61% less time**. Reset and prompt inference now account for 79.47% of measured warm HTTP time. The HTTP total includes work outside the phase timers. The four-block comparison above used uninstrumented release binaries.

We also repeated questions 1, 3, 6, 8 and 10 with `--rag-per-query`, with `--no-rag` and with `-n 512` in separate runs. All 15 replies matched the reference at the corresponding settings. The one-shot and retrieval-disabled runs left no worker after any reply.

### Retrieval and answer checks

The five separate ingestion calls took **60.85 s → 33.33 s** (45.23% less elapsed time) in one run per build, including ADB overhead. All 50 text files, 50 embedding files (638,128 bytes) and the manifest matched by SHA-256. The linked CPU test compared floating-point token embeddings and quantized bytes against the complete graph on both host and phone.

The phone reproduced every ordered ID and score on the 60 retrieval questions, including a second pass in reverse order with evidence enabled. All 300 returned passage hashes matched the source files on each pass. Four questions qualified for evidence scoring; the 20 margins matched independent runs of the original ranker. The target ranked first on 17/20 exploratory, 30/32 prespecified and 8/8 separate-corpus questions. All targets appeared in the top five.

The host reproduced all 64 rankings and scores on each backend, including four multiline cases. During concurrent publication and directory changes, 25 worker snapshots matched independent baseline snapshots, including text and evidence margins. All 300 historical challenge and transfer HTTP bodies matched across ordinary, shadow and filter modes. The reference, worker and `--rag-per-query` paths wrote byte-identical V3 files for 16 three-turn conversations across four evidence settings. These checks preserve the [existing answer-quality limitations](#retrieval-and-chat).

The CPU and Metal encoder backends produced different numerical margins even on the baseline. The unpunctuated Junco battery fixture gave 4,271 on CPU and 4,328 on Metal, with each unchanged by the new code. The regression test pins the reference margin to CPU while also exercising rankings on the selected backend.

### Failure and recovery

The release server on Android handled 27 requests in a separate session. A stopped ranker, a missing checkpoint and a corrupted passage each returned HTTP 503 with `stored:false`. The stopped ranker took 62.34 s to fail, including the 60 s exchange deadline and shutdown grace period. The test also replaced the executable, killed an idle child, toggled retrieval, ingested another passage and submitted two simultaneous questions. The saved V3 session contained the ten successful exchanges in turn order. The child inherited neither the bearer token nor the server's listening socket.

On macOS we killed the agent after two turns with only the first saved. The idle ranker exited when the socket closed. Restarting the agent loaded the one saved turn and left the session bytes intact.

Sending a kill signal does not establish that a worker has exited. A separate diagnostic build recorded 18 exchanges where the socket already showed EOF before the next question. All 18 started a new child and succeeded. In eight more trials the socket accepted the question before the connection broke. All eight returned 503 without retrying. This avoids replay against a potentially different index.

### Generation experiments

The release keeps five passages when they fit, clears the generation state each turn and uses the original sampler, thread and batch settings. Three experiments illustrate why we checked the model's next-token scores as well as answer text:

- One-passage prompts reduced mean prompt processing time from 2,975 ms to 887 ms on the original 11-question profile, but changed ten answer texts.
- Restoring a 44-token system prefix on the phone preserved all five trial replies. A direct comparison found different final logits at 13 of 26 tested prompt lengths, including 513 tokens.
- Increasing the physical batch size from 512 to 768 or 1,024 preserved all 65,536 final logits for three full prompts (581, 551 and 671 tokens). For the first 513 tokens of those same prompts, 65,536, 65,535 and 65,536 logits differed, respectively, on both host CPU and phone. Repeating the test with the original batch size of 512 reproduced all logits in all six cases on both platforms.

A separate thread-pool trial on the earlier build averaged 3,742.92 ms warm versus 3,743.59 ms with the original scheduling, four requests per configuration. That single comparison did not establish a repeatable gain.

## December 2026 audit and retest

On December 21 we rebuilt [`5867a15`](https://github.com/anjaustin/moltar/tree/5867a15affd6bf5049675412ce19b51108a7880c) and tested the updated code on the systems above. The following results are separate from the original [inference](#inference), [recall](#conversation-recall-and-answers) and [retrieval](#document-retrieval) comparisons.

### Continuing conversations

The [chat test](research/memory/test_chat.py) keeps the entire session across restarts. It saves eight facts, asks about them twice, saves eight `Update:` statements and asks again. One session requests one-word replies; the other uses the plain questions. Each round below combines the two sets of eight. The audit replay used greedy decoding, two threads, a 2,048-token context, eight tokens per statement and 24 per question, with document retrieval off.

| Round | Original host: source included | Updated host and phone, each: source included | Original host: target mentioned | Updated host and phone, each: target mentioned |
|---|---:|---:|---:|---:|
| First | 15/16 | 16/16 | 13/16 | 16/16 |
| Repeat | 2/16 | 16/16 | 5/16 | 16/16 |
| After update | 2/16 | 16/16 | 2/16 | 16/16 |

The updated builds selected only the requested source on all 48 questions. No updated reply repeated the old value. Both builds gave the bare target on 22 of 24 one-word requests. The other two replies said “In the pantry”. With five unrelated passages present, the separate 16-cabin control still recalled 16/16 sources and generated 15/16 names: the model replied “Vela” for Ben instead of “Ash”.

A separate host test filled 16 sessions with 64 statements, 64 questions, 64 revisions and 64 repeated questions, shuffling each round independently. It reopened each session after every round and queried all 64 subjects. The original selector returned the designated source alone on 1,024 of 4,096 lookups; the updated selector did so on 4,096 of 4,096. All 16 final V3 files matched across builds byte for byte. This test stored a fixed acknowledgment and measured selection alone.

### Recall time and memory

We timed `recall_turns()` on two 256-turn sessions. One contained 256 project milestones. The other contained 128 milestones followed by the 128 questions used for lookup. Each block cycled through the questions 32 times. We alternated the two builds in four pairs, reversing order after each pair. Each run used one warmup block and ten measured blocks. The table shows median time per lookup across 40 blocks of 4,096 lookups, excluding prompt construction and generation.

| Platform | Statements: original | Statements: updated | Mixed: original | Mixed: updated |
|---|---:|---:|---:|---:|
| Host | 452.15 ns | 420.29 ns | 578.25 ns | 481.57 ns |
| Phone | 869.70 ns | 738.35 ns | 1,096.42 ns | 865.39 ns |

On both platforms, both selectors returned the intended statement alone on 4,096/4,096 lookups per statement-only block. With prior questions present, the original returned it alone on 0/4,096 and the updated selector on 4,096/4,096. The fixed session allocation was 39,168 bytes in both builds. The term table occupied 40,960 bytes for statements alone and 20,480 bytes for the mixed session, excluding strings.

We also repeated the [peak memory test](#peak-process-memory) using three runs per cell. The table gives median peak process RSS in MiB. Standard output matched the audit for all 18 runs.

| Platform | Memory | Audit, 10 words | Updated, 10 words | Audit, 491 words | Updated, 491 words |
|---|---|---:|---:|---:|---:|
| Host | Off | 537.75 | 536.61 | 567.83 | 567.09 |
| Host | On | 537.34 | 536.66 | 568.41 | 567.05 |
| Phone | Off | 500.69 | 500.50 | 531.31 | 531.32 |

### Guarded prices

The original guard selected a USD passage for **56/60** requests specifying `€` or `£`. The updated guard selected it for **0/60**. Spelled-out requests for euros or pounds stayed at **0/60**. The 120 aligned margins matched exactly. These fixtures combine six subjects, five question forms and four units or spellings. Each source reports `$12`. The [guard](research/evidence/README.md#guarded-decisions) can reject a unit mismatch; it cannot convert the price.

For the historical challenge and transfer sets, all 300 HTTP response bodies matched the audit across ordinary chat, shadow and filter modes. Exact answers remained 32/60 ordinary and 50/60 filtered on the challenge, 13/24 ordinary and 15/24 filtered on transfer. Of the 12 transfer questions with supporting text, filtering answered only three exactly.

### Handset throughput

All runs used the [command below](#inference). Values are means ± sample standard deviations in tokens/s. The first two series used three runs of five samples each. For the paired comparison we alternated the two builds in four pairs of five-sample runs, reversing the order after each pair.

| Series | Samples per workload | `pp128` | `tg32` |
|---|---:|---:|---:|
| Original audit | 15 | 231.361 ± 1.832 | 64.028 ± 0.323 |
| Updated build, first series | 15 | 210.827 ± 0.611 | 46.415 ± 0.339 |
| Paired, rebuilt original | 20 | 213.851 ± 0.823 | 46.590 ± 0.224 |
| Paired, updated build | 20 | 214.565 ± 0.549 | 46.601 ± 0.102 |

Both paired builds ran below the earlier audit result. At the paired run boundaries, Android reported thermal status 0, `Dozing`, battery saver off and the `sugov_ext` governor. The original was rebuilt from source archives without Git metadata. Its three Moltar executables matched the audit binaries byte for byte; `llama-bench` and `libllama.so` differed in file digest. The cause of the change between series remains unresolved. `llama-bench` exercises the upstream runtime; it does not run Moltar's session selection or retrieval.

In four additional runs, CPU 6's `time_in_state` counter recorded 3,182 of 3,205 ticks at 2,200 MHz. This covers the entire benchmark process, including startup and both workloads. The earlier audit did not capture these counters.

### Retrieval and chat

The rebuilt host and handset agreed with the audit on all 60 ordered top-five lists: 32 prespecified, 20 exploratory and eight separate-corpus questions. The target ranked first on 30/32, 17/20 and 8/8 respectively. All targets appeared in the first five. Of 300 reported scores, 27 differed between host and phone, by at most 5,229 millionths. The 50 frozen-corpus embedding files occupied 638,128 bytes. The phone's median over the 52 frozen queries was 1.172 s, including ADB invocation, model loading, encoding and ranking, excluding writing the question and generating a reply.

The loaded HTTP server handled every third prespecified question starting at zero, with `--no-memory --rag -c 3072 -n 32 --temp 0 -t 2`. Median round-trip time for the 11 requests was 4.180 s. In a separate comparison we repeated those 11 requests in each of four blocks, starting a fresh server per block:

| Build | Block medians, in order for that build | Pooled median, 22 requests |
|---|---:|---:|
| Original (blocks 1, 4) | 4.828 s, 4.827 s | 4.828 s |
| Updated (blocks 2, 3) | 4.832 s, 4.828 s | 4.830 s |

All 44 responses matched the corresponding audit response, including passage IDs and generated text. Six of 11 replies in each block reached the 32-token limit. The phone changed from `Dozing` to `Awake` during the retrieval and 11-request phase, then back to `Dozing` during block 1. The remaining blocks began and ended in `Dozing`. These are observations at phase boundaries; they do not establish what caused the timing differences.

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
