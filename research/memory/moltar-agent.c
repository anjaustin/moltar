/* Interactive frontend. Inference, retrieval and persistence are shared with HTTP. */
#include "chat.h"
#include "utf8.h"

static session_t memory;

static int usage(const char *program) {
    fprintf(stderr,
        "Usage: %s <model.gguf> [options]\n"
        "  -t N           threads (2)\n"
        "  -c N           context size (3072)\n"
        "  --temp F       temperature (0, greedy)\n"
        "  --top-k N      top-k sampling (40)\n"
        "  --top-p F      top-p sampling (0.9)\n"
        "  --no-memory    disable turn storage and recall\n"
        "  --no-think     suppress the thinking block\n"
        "  --rag          require retrieval even for an empty index\n"
        "  --no-rag       skip automatic retrieval at startup\n"
        "  --rag-per-query  release the native encoder after each query\n"
        "  --rag-index D  index directory\n"
        "  --answer-notes  add experimental name history to default count notes\n"
        "  --no-answer-notes  disable both; keep basic arithmetic hints\n"
        "  --no-departure-recovery  use ordinary generation for bus times\n"
        "  --evidence shadow|filter|guarded  experimental document support for quantities\n"
        "  --verify shadow|strict  observe or enforce bounded source checks after generation\n"
        "  --prompt TEXT  answer one literal message and exit\n"
        "  --session F    load F and save changes on normal exit\n"
        "Commands: /memory, /rag, /rag status, /save, /load, /ingest FILE, /learn TEXT, quit\n",
        program);
    return 1;
}

/* Consume one complete input line even on overflow. */
static int read_input(char *buf, size_t capacity) {
    size_t len = 0;
    int c, invalid = 0;
    while ((c = getchar()) != EOF && c != '\n') {
        if (len == capacity - 1 || c == '\0') invalid = 1;
        else buf[len++] = (char)c;
    }
    if (c == EOF && !len && !invalid) return 0;
    while (len && buf[len-1] == '\r') len--;
    buf[len] = 0;
    return invalid || !utf8_valid(buf) ? -1 : 1;
}

static int learn(rag_config_t *rag, const char *arg, int file) {
    while (*arg == ' ') ++arg;
    if (!*arg) return -1;
    if (file) return rag_ingest(rag, arg);
    char dir[PATH_MAX], path[PATH_MAX+16];
    if (rag_temp_directory(dir)) return -1;
    snprintf(path, sizeof(path), "%s/learn.txt", dir);
    int status = rag_write_text(path, arg);
    if (!status) status = rag_ingest(rag, path);
    unlink(path);
    rmdir(dir);
    return status;
}

static void log_evidence(const chat_t *chat, const chat_reply *reply) {
    if (reply->departure) fprintf(stderr, "[moltar] departure=%s\n", reply->departure);
    if (chat->verify) {
        char json[256];
        chat_verification(chat, reply, json);
        fprintf(stderr, "[moltar] verification=%s\n", json);
    }
    if (chat->rag->evidence) {
        char json[256];
        chat_evidence(chat, reply, json);
        fprintf(stderr, "[moltar] evidence=%s\n", json);
    }
}

/* Token pieces can end inside a character. Keep the unfinished bytes in
 * chat_reply until the next decode, even if this is the last token. */
static int print_delta(void *context, const char *text, size_t length) {
    size_t *sent = context, end = *sent;
    while (end < length) {
        size_t n = utf8_length((const unsigned char *)text + end);
        if (!n) break;
        end += n;
    }
    if (end == *sent) return 0;
    if (!*sent && fputs("Moltar: ", stdout) == EOF) return -1;
    size_t bytes = end - *sent;
    if (fwrite(text + *sent, 1, bytes, stdout) != bytes || fflush(stdout)) return -1;
    *sent = end;
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return usage(argv[0]);
    rag_config_t rag;
    if (rag_config_init(&rag)) return usage(argv[0]);
    chat_t chat = {.model_path = argv[1], .memory = &memory, .rag = &rag};
    int threads = 2, context = 3072, top_k = 40;
    float temp = DEFAULT_TEMPERATURE, top_p = 0.9f;
    const char *path = NULL, *prompt = NULL;
    for (int i = 2; i < argc; ++i) {
        const char *opt = argv[i];
        if (!strcmp(opt, "--no-memory")) chat.memory = NULL;
        else if (!strcmp(opt, "--no-think")) chat.no_think = 1;
        else if (!strcmp(opt, "--answer-notes")) chat.answer_notes = NOTES_ALL;
        else if (!strcmp(opt, "--no-answer-notes")) chat.answer_notes = NOTES_OFF;
        else if (!strcmp(opt, "--no-departure-recovery")) chat.no_departure_recovery = 1;
        else if (!strcmp(opt, "--rag")) rag.enabled = 1;
        else if (!strcmp(opt, "--no-rag")) rag.enabled = 0;
        else if (!strcmp(opt, "--rag-per-query")) rag.per_query = 1;
        else if (++i == argc) return usage(argv[0]);
        else if (!strcmp(opt, "-t")) threads = chat_integer(argv[i]);
        else if (!strcmp(opt, "-c")) context = chat_integer(argv[i]);
        else if (!strcmp(opt, "--temp")) temp = chat_real(argv[i]);
        else if (!strcmp(opt, "--top-k")) top_k = chat_integer(argv[i]);
        else if (!strcmp(opt, "--top-p")) top_p = chat_real(argv[i]);
        else if (!strcmp(opt, "--verify")) {
            if (verify_parse(argv[i], &chat.verify)) return usage(argv[0]);
        } else if (!strcmp(opt, "--evidence")) {
            if (parse_evidence(argv[i], &rag.evidence)) return usage(argv[0]);
        } else if (!strcmp(opt, "--session") && *argv[i]) path = argv[i];
        else if (!strcmp(opt, "--prompt") && *argv[i]) prompt = argv[i];
        else if (!strcmp(opt, "--rag-index") && *argv[i] && strlen(argv[i]) < sizeof(rag.index_dir))
            strcpy(rag.index_dir, argv[i]);
        else return usage(argv[0]);
    }
    session_init(&memory, chat.memory ? path : NULL);
    if (memory.path && session_load(&memory) == SESSION_INVALID) {
        fprintf(stderr, "[moltar] Cannot read session %s\n", path);
        return 1;
    }
    rag_start(&rag);
    if (chat_init(&chat, context, threads, temp, top_k, top_p)) {
        session_destroy(&memory);
        return 1;
    }
    if (!prompt) fprintf(stderr, "[moltar] Ready. Type your message (Ctrl-D or 'quit' to exit).\n");
    fprintf(stderr, "[moltar] Memory: %s | RAG: %s | Session: %s | Threads: %d | Temp: %.1f\n",
            chat.memory ? "ON" : "OFF", rag.enabled ? "ON" : "OFF",
            memory.path ? path : "none", threads, temp);
    int failed = 0;
    if (prompt) {
        chat_reply reply;
        int error = chat_turn(&chat, prompt, &reply, NULL);
        if (error) {
            fprintf(stderr, "[moltar] ERROR: %s; turn not stored\n", chat_error(error));
            failed = 1;
        } else {
            if (puts(reply.text) == EOF || fflush(stdout)) failed = 1;
            log_evidence(&chat, &reply);
        }
    }
    char input[MAX_USER_BYTES + 1];
    while (!prompt) {
        fputs("\nYou: ", stdout);
        fflush(stdout);
        int status = read_input(input, sizeof(input));
        if (!status) break;
        if (status < 0) {
            fprintf(stderr, "ERROR: expected UTF-8 up to %d bytes without NUL\n", MAX_USER_BYTES);
            failed = 1;
            continue;
        }
        if (!*input) continue;
        if (!strcmp(input, "quit") || !strcmp(input, "exit")) break;
        if (!strcmp(input, "/memory")) {
            printf("Working memory: %u turns stored (%s)\n", memory.db.node_count,
                   chat.memory ? "enabled" : "disabled");
        } else if (!strcmp(input, "/rag") || !strcmp(input, "/rag status")) {
            if (!strcmp(input, "/rag")) rag.enabled = !rag.enabled;
            if (!rag.enabled) rag_stop(&rag);
            rag.n_chunks = rag_load_manifest(&rag);
            printf("RAG: %s\n  Index: %s (%d chunks)\n  ColBERT: %s\n  Top-K: %d\n",
                   !rag.enabled ? "OFF" : rag.n_chunks < 0 || rag.failed ? "FAILED" :
                   rag.n_chunks == 0 ? "EMPTY" : "ON", rag.index_dir,
                   rag.n_chunks < 0 ? 0 : rag.n_chunks, rag.colbert_model, rag.top_k);
        } else if (!strcmp(input, "/save") || !strcmp(input, "/load")) {
            int save = !strcmp(input, "/save");
            int result = save ? session_save(&memory) : session_load(&memory);
            if (result) {
                fprintf(stderr, "ERROR: %s: %s\n", input, !memory.path ? "no session configured" :
                        result == SESSION_CONFLICT ? "session changed on disk" : "session I/O failed");
                failed = 1;
            } else {
                printf("Session %s: %u turns, %s\n", save ? "saved" : "loaded", memory.db.node_count, path);
            }
        } else if (!strncmp(input, "/ingest ", 8) || !strncmp(input, "/learn ", 7)) {
            int file = input[1] == 'i';
            const char *arg = strchr(input, ' ');
            if (!arg || learn(&rag, arg + 1, file) ||
                (rag.n_chunks = rag_load_manifest(&rag)) <= 0) {
                fprintf(stderr, "ERROR: ingestion failed\n");
                failed = 1;
            } else {
                rag.enabled = 1;
                rag.failed = 0;
                printf("%s. Index now has %d chunks.\n", file ? "Ingestion complete" : "Learned", rag.n_chunks);
                rag_prefetch_model(chat.model_path);
            }
        } else {
            chat_reply reply;
            size_t sent = 0;
            int error = chat_stream(&chat, input, &reply, print_delta, &sent);
            if (sent) putchar('\n');
            else if (!error) puts("Moltar: ");
            if (error) {
                fprintf(stderr, "\n[moltar] ERROR: %s; turn not stored\n", chat_error(error));
                failed = 1;
                continue;
            }
            fprintf(stderr, "[moltar] Turn %u %s (%d tokens, %d generated, %s); passages=%d; history=",
                    memory.db.node_count, chat.memory ? "stored" : "memory disabled", reply.prompt_tokens,
                    reply.generated, reply.abstained ? "abstain" : "stop",
                    reply.passages);
            for (int i = 0; i < reply.history_count; ++i)
                fprintf(stderr, "%s%d", i ? "," : "", reply.history[i]);
            if (reply.passages) {
                fputs("; chunks=", stderr);
                for (int i = 0; i < reply.passages; ++i)
                    fprintf(stderr, "%s%d", i ? "," : "", reply.passage_ids[i]);
            }
            fputc('\n', stderr);
            log_evidence(&chat, &reply);
        }
    }
    fprintf(stderr, "\n[moltar] Session: %u turns\n", memory.db.node_count);
    if (session_finish(&memory)) failed = 1;
    chat_close(&chat);
    return failed || ferror(stdin);
}
