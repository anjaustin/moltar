# Moltar

Moltar runs a local chat agent and HTTP server on the Motorola Moto G Power 5G (2023). Both use the pinned [llama.cpp](research/llama.cpp) runtime, recall prior exchanges by the current question, and can retrieve passages from a local ColBERT index. The host build runs the same C code.

[Measurements](PERFORMANCE.md) · [Architecture and HTTP API](ARCHITECTURE.md) · [Retrieval and recovery](research/colbert/README.md) · [Acceptance criteria](PRD.md) · [Hardware](HARDWARE_COMPATIBILITY.md)

On the tested Moto (`devonn`, Android 14, UID 2000), the designated passage ranked first **30/32** times and appeared in the first five **32/32** times. With two threads and Android running, the original published `llama-bench tg32` result was **64.64 tokens/s**. A [later paired test](PERFORMANCE.md#december-2026-audit-and-retest) measured **46.59** on the reference build and **46.60** on the updated build. See [Performance](PERFORMANCE.md) for the test conditions, generated answers and misses.

Cellular computing continues in [Spacio Ghosto](https://github.com/anjaustin/spacio-ghosto). [Historical experiments](archive/README.md) are outside the build and test paths. Git history was rewritten on 2026-12-26 to strip firmware, checkpoint, and Qdrant blobs and redact device identifiers across all commits; see [history rewrite and provenance](HISTORY_REWRITE.md) for the commit map and frozen-record notes.

## Can I rely on the answer?

**Moltar can quote the right rule and still give the wrong answer.** Given a tour schedule with Welsh on even dates and English on odd dates, it [repeated both assignments and chose Welsh for 15 June](research/cog-to-cogs/bedrock/observed/questions.jsonl#L43). Its internal scores sometimes [distinguish cases that get the same reply](research/cog-to-cogs/FINDINGS.md#two-examples), but they can also favor the wrong choice. For decisions that depend on a calculation, comparison or qualification, check the source and the conclusion.

[Cog to Cogs](COG_TO_COGS.md) explores how to improve reliability on the same phone with the same 350M model. In [two-bus tests](research/cog-to-cogs/relations/README.md), the model could report departure times correctly yet give the wrong order. In a [red-team test on the phone](research/cog-to-cogs/challenge/README.md), changing “correct” to “reversed” could leave both the model and a separate comparison agreeing on the wrong answer. Ordinary chat now handles a [limited set of bus departure notices](#departure-times) directly. Ordering buses and interpreting arbitrary corrections remain open problems. See the [measurements](PERFORMANCE.md#cog-to-cogs) and [research log](research/cog-to-cogs/README.md#research-log).

## Quick start

From the repository root, run model-free tests with Bash, Make, a C compiler and Python 3:

```bash
make check
```

This builds in a disposable directory, tests the host and scalar kernels, simulates index failures, checks deployment prerequisites, and runs the model-free Python research suites. It checks the current C reader on the first two frozen panels and the [mixed and movement questions](research/cog-to-cogs/transfer/REPRODUCE.md), including repeats and both passage orders. To add host sanitizers:

```bash
CFLAGS='-O1 -g -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all' make check
```

### Standalone evidence scoring

Run `make evidence` to build the [C library and CLI](research/evidence/README.md) independently of llama.cpp and the checkpoints. The lexical provider accepts a question and up to five passages on the command line. The original 18-feature scorer accepts compatible alignments or precomputed vectors. Both are experimental.

```sh
research/evidence/build/host/moltar-evidence --lexical 'How much is the pass?' \
    'The pass is valid on Friday.' 'The pass costs 12 dollars.'
```

### Checkpoints

Put both files in `data/` for the full installation. Generation alone needs only the first checkpoint. These are the tested revisions and SHA-256 digests:

| GGUF | SHA-256 |
|---|---|
| [LFM2-350M-Q4_0.gguf](https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/8fdc9d526b7ed346b19257551b05816c7912ecc2/LFM2-350M-Q4_0.gguf) | `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796` |
| [LFM2-ColBERT-350M-Q4_0.gguf](https://huggingface.co/LiquidAI/LFM2-ColBERT-350M-GGUF/resolve/fb69df0f183f45d48f8775bd4170e9f0522c9f6e/LFM2-ColBERT-350M-Q4_0.gguf) | `82e64c8fbd047a5ac7187be5f7d11bddc122c190a7bfcbd8bbfece42bc8fa5e7` |

```bash
shasum -a 256 data/*.gguf
git submodule update --init -- research/llama.cpp
```

### Host

With CMake and a C/C++ toolchain installed, `make` builds the pinned runtime, linked ColBERT encoder, chat agent and HTTP server. The launch targets include that build step.

```bash
make
make chat
```

Try `/learn The tulips in the test garden are blue.`, then `What color are the tulips in the test garden?`. A successful `/learn` or `/ingest FILE` enables retrieval. `/rag` toggles it; `/rag status` shows the index. `/memory`, `/save`, `/load` and `quit` manage the session. **A successful `/load` discards unsaved local edits.** `make chat` uses `data/chat.bin`. For the web UI at `http://127.0.0.1:8080/`, run `make server` (separate `data/server.bin`).

Both frontends start with greedy decoding (`--temp 0`), conversation memory, and retrieval when an index is populated. An empty or absent index starts with retrieval off. A broken index produces an error on chat. Pass `--rag` to require retrieval even if the index is missing, or `--no-rag` to start without it. Use the executables directly for custom options:

```bash
G="$PWD/data/LFM2-350M-Q4_0.gguf"
research/memory/moltar-agent "$G" --prompt "What color are the tulips in the test garden?"
research/memory/moltar-server "$G" --session data/other.bin --no-rag --temp 0.4
```

`--prompt` sends one literal message and exits. Without `--session FILE`, the executables keep conversation history only for the running process. The default host paths assume the repository root as the current directory. Both frontends share `data/rag_index`. For a separate installation set `MOLTAR_RAG_BASE` to the directory containing `moltar_rag_native` and the ColBERT GGUF. `--rag-index DIR` overrides just the index location.

For a memory-only conversation, use `--no-rag` if the index contains unrelated documents. In the [cabin test](research/cog-to-cogs/NATURAL_RESULTS.md#when-unrelated-documents-compete-with-memory), Moltar recalled every source but answered three questions with an unrelated name from the index.

The agent and server let the model finish naturally. Remove `-n` from older commands. The prompt and reply share `-c` (3,072 positions by default). If the model needs another position after the window fills or the reply exceeds 65,535 bytes, the turn [fails without being stored](ARCHITECTURE.md#a-turn).

The web chat shows the reply as it arrives. In an [earlier Motorola streaming test](PERFORMANCE.md#streaming-http), the first text arrived 970 ms earlier on average with the then-default response budget. API clients can keep using `POST /api/chat` for one JSON response or send the same body to [`POST /api/chat/stream`](ARCHITECTURE.md#streaming-replies) for incremental text. Wait for `done` before treating the answer as complete. Both chat endpoints and status support [HTTP connection reuse](ARCHITECTURE.md#connection-reuse).

The web page uses [single-use tickets](ARCHITECTURE.md#duplicate-submissions) so a browser retry cannot store the same submission twice. API clients can opt in on either chat route. If a reply is interrupted, check the turn count before sending again.

**Answer notes:** Both frontends now help the model distinguish fitted, optional and disputed counts by default. The [count rules](ARCHITECTURE.md#answer-notes) require a small, complete set of retrieved passages and either empty history or repeats of the same question. The model writes the reply and can still omit a qualification.

* `--no-answer-notes` restores the previous prompts, including basic arithmetic hints.
* `--answer-notes` keeps count notes and adds experimental recall of name changes. In the [host tests](research/cog-to-cogs/reliability/README.md), this helped with previous names but lost two correct answers about current names.

#### Departure times

In ordinary chat or the web UI, try this with an empty index:

> Bus 104 had 18:24 replaced by 19:24. When does bus 104 leave now?

Moltar replies **Bus 104 leaves at 19:24.** Exchange the times and it returns **18:24**. You can also ask about a notice in memory or a small retrieved timetable. Append `Answer only HH:MM.` for a bare time.

The [native reader](research/cog-to-cogs/departures/README.md) recognizes three- or four-digit bus numbers, 24-hour times and 24 fixed ways to describe a change. It reads the current notice and can report a missing route, conflict or insufficient evidence. A handled turn waits for the model to finish and sends only the reader's answer. Use `--no-departure-recovery` on either frontend for the original generated replies. Count notes are independent. Explicit `--verify` and `--evidence` modes keep their own behavior.

#### Experimental answer verification

Add `--verify shadow` to inspect the decision while keeping the model’s original answer. `--verify strict` waits for natural completion and sends only the checked answer, a qualification or a refusal. It handles a [limited set of English questions and source forms](research/cog-to-cogs/transfer/README.md), including short movement stories. It withheld every answer on a separate test of questions about Wikipedia paragraphs. Only five passages can enter the prompt. The checker [inspects up to 16](ARCHITECTURE.md#answer-verification) and declines if any extra passage could change the answer. Use it separately from `--evidence`. Update both the ranker and your chat frontend before trying it.

For example, try an isolated conversation with no saved history or documents:

```bash
printf '%s\n' 'Mia is staying in the Pine cabin.' 'Update: Mia is staying in the Elm cabin.' \
  'Which cabin is Mia staying in?' quit |
  research/memory/moltar-agent data/LFM2-350M-Q4_0.gguf --no-rag --verify strict
```

The first two messages are statements. Strict mode declines to answer them and records the user text in memory. The third message asks for a fact. The checker uses the update and returns “Mia is staying in the Elm cabin.” The CLI writes its decision and evidence IDs to stderr. HTTP includes them in the [verification object](ARCHITECTURE.md#answer-verification).

Keep the default two threads on the Motorola when running on CPUs 6–7. In [four matched cabin tests](PERFORMANCE.md#two-threads-on-the-motorola), three threads took longer every time and produced identical tokens and saved answers.

**Experimental evidence scoring:** With a populated index and the pinned ColBERT checkpoint, add `--evidence shadow` to either frontend to inspect support scores for English questions about quantities. The original `--evidence filter` can select one passage, defer to ordinary chat or answer `UNKNOWN`. It picked one side of all 12 initial conflicts in the [red-team study](research/colbert/experiment/REDTEAM.md). The optional `--evidence guarded` checks the text and returns `UNKNOWN` on deferral. It misses many valid answers and still picked a side in 4/12 differently worded conflicts. See the [experiment and reproduction commands](research/colbert/experiment/README.md).

The first retrieval starts a private ranker that keeps ColBERT loaded for later questions. Each question still searches the current index. In the [Motorola test](PERFORMANCE.md#reusing-the-colbert-encoder), mean warm latency fell from 4.72 to 3.79 seconds, and the worker kept 403 MiB resident on average. Use `--rag-per-query` on either frontend to release that memory between turns or to use a one-shot snapshot wrapper. Turning retrieval off also [releases the ranker](ARCHITECTURE.md#retrieval-process-lifetime).

**Upgrading:** stop both frontends and deploy them together with the matching retriever. The default native path requires the worker protocol. Existing valid int8 indices need no migration for encoder reuse. Back up sessions before the first edit. V1 and V2 load in memory; subsequent changes save as V3. If another writer changes the file, read [session recovery](ARCHITECTURE.md#session-format-and-recovery) before reloading. Rebuild older float indices or indices with whitespace-only chunks in a **new directory** before using `--rag` or appending. See [index migration and recovery](research/colbert/README.md#migration-and-recovery).

### Android

Use a compatible NDK host, CMake, NDK r27c (`ANDROID_NDK`, default `/opt/android-ndk-r27c`) and Android Platform-Tools on `PATH` or in `ANDROID_PLATFORM_TOOLS`. Initialize the submodule and verify the checkpoints as above. This example creates a separate directory on the connected device. Keep the printed path for subsequent shells. If you set `LLAMA_BUILD_DIR` to a custom build directory, export it for both build and deployment.

```bash
ADB=./tools/android/adb
export MOLTAR_DEVICE_DIR="$("$ADB" shell 'mktemp -d /data/local/tmp/moltar.XXXXXXXX' | tr -d '\r')"
test -n "$MOLTAR_DEVICE_DIR" || exit 1
echo "$MOLTAR_DEVICE_DIR"
make android
./deploy_to_device.sh
./run_lfm_mt6855v.sh
```

Deployment checks all binaries, libraries, scripts and both checkpoint SHA-256 digests before contacting ADB. It checks the digests again on the phone, runs tokenization and generation, and tests standalone retrieval plus two agent turns against a temporary index. It leaves existing sessions and indices in place. `./deploy_to_device.sh --generation-only` skips the ColBERT checkpoint and retrieval smoke test. To ignore an existing index use `./run_lfm_mt6855v.sh chat --no-rag`. Without `MOLTAR_DEVICE_DIR` the scripts use `/data/local/tmp`.

For an alternate `LFM2-350M-*.gguf`, export `MOLTAR_MODEL` for deployment and launch. Deployment also requires `MOLTAR_MODEL_SHA256` with the alternate file's trusted lowercase digest. The two default checkpoint names always use the pinned digests above.

The runner starts Moltar chat by default, saves to `chat.bin` and uses the device's `rag_index/`. `./run_lfm_mt6855v.sh chat --prompt "Hello"` sends one message. For upstream benchmarking or direct inference use `./run_lfm_mt6855v.sh bench q4` or `./run_lfm_mt6855v.sh cli q4 -p Hello --single-turn`.

For Android retrieval, follow the [RAG guide](research/colbert/README.md#android). For the server, keep this foreground command running:

```bash
"$ADB" forward tcp:8080 tcp:8080
./run_lfm_mt6855v.sh server
```

Connect through `http://127.0.0.1:8080/`. The server uses `session.bin` and shares the knowledge index with chat. The launcher leaves Android services running. SIGTERM and SIGINT on the device allow the server to finish pending work and save changes. POST `{}` to `/api/save` before disconnecting ADB. Reloading over unsaved edits requires explicit [HTTP confirmation](ARCHITECTURE.md#http-api). Remove the forward with `./tools/android/adb forward --remove tcp:8080` when finished.

### Real-model tests

With both checkpoints in `data/` (or `MOLTAR_DATA_DIR`), run the full host chat, persistence and document retrieval tests:

```bash
make check-model
```

The tests verify both checkpoint digests and create their own sessions and indices. The test script defaults to `LLAMA_ARG_N_GPU_LAYERS=0` to reproduce the CPU rankings. GPU offload can reverse close scores, including the cabin used to test the five-passage cutoff. This setting only affects the test process.

The chat suite checks source IDs and answer terms separately on restored snapshots and across 48 questions in two continuing sessions. It also tests [group totals](ARCHITECTURE.md#counts-in-retrieved-text), [guarded currency and temperature requests](research/evidence/README.md#guarded-decisions), [tool names and reversed relationships](research/cog-to-cogs/transfer/README.md#roles-and-tool-names) and index updates during retrieval. The retrieval suite prints each ranking as JSON. For individual model-free suites run `make -C research/lcvdb test recall`, `make -C research/colbert test` and `make -C research/memory test`. See the [changelog](CHANGELOG.md) for earlier builds.

The strict reader includes a small dictionary derived from WordNet 3.0, copyright 2006 by Princeton University. Retain the [WordNet notice and license](research/memory/wordnet_tools.h) when distributing it.

For the optional browser regression, install Playwright for Python and its Chromium browser. After `make check-model`, run:

```bash
LLAMA_ARG_N_GPU_LAYERS=0 python3 research/memory/test_chat.py --bin research/memory \
  --model "${MOLTAR_DATA_DIR:-data}/LFM2-350M-Q4_0.gguf" --browser
```

Add `--stress` to send 528 requests in batches of 16 against a disposable session. Each ticket goes to both chat routes at once. The test counts conflicts and busy responses separately, requires one winner per ticket until the session fills, compares each snapshot with the accepted replies and verifies all 256 turns after restart. You can use `--stress` independently of `--browser`.

The [stress test results](PERFORMANCE.md#stress-tests-after-828538d) also cover lost response headers, malformed streams, concurrent saves and reloads, and cases where the model gave the wrong answer even with the right passages.
