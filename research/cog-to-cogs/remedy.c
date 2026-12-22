/* First-turn loopback experiment. Use the real generator, JSON writer and
 * session implementation. Only the worker arm holds text until adjudication. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include "../memory/group_count.h"
#include "../memory/http_stream.h"
#include <assert.h>
#include <inttypes.h>

enum { BUDGET = 96, CONTEXT = 3072 };
static struct {
    int fd, started, docs, count, prompts, status, stopped;
    llama_token ids[BUDGET], prompt[CONTEXT];
    char passages[2][RAG_MAX_CHUNK_BYTES + 1], draft[MAX_ANSWER_BYTES + 1], decision;
    chat_progress_fn delta;
    void *context;
    uint64_t elapsed, first, writes, worker;
} run = {.fd = -1};

static uint64_t tick(void) {
    struct timespec ts;
    int rc = clock_gettime(CLOCK_MONOTONIC, &ts);
    assert(!rc);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static int record_context(const char *input, const char *const *docs, int n, count_note *out) {
    (void)input;
    (void)out;
    if (n == 2) {
        for (int i = 0; i < n; i++) {
            if (strlen(docs[i]) > RAG_MAX_CHUNK_BYTES) return 0;
            strcpy(run.passages[i], docs[i]);
        }
        run.docs = n;
    }
    return 0; /* Same no-note prompt as the greedy control in trace.c. */
}

static llama_token record_token(struct llama_sampler *s, struct llama_context *ctx, int i) {
    assert(run.count < BUDGET && llama_sampler_chain_n(s) == 1);
    llama_token token = llama_sampler_sample(s, ctx, i);
    run.ids[run.count++] = token;
    return token;
}

#define group_count record_context
#define llama_sampler_sample record_token
#include "../memory/chat.c"
#undef llama_sampler_sample
#undef group_count

static int send_bytes(const void *data, size_t length) {
    const char *p = data;
    while (length) {
        ssize_t n = send(run.fd, p, length, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        length -= n;
    }
    return 0;
}

static int receive_bytes(void *data, size_t length) {
    char *p = data;
    while (length) {
        ssize_t n = recv(run.fd, p, length, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        length -= n;
    }
    return 0;
}

static int review(const char *question, char *answer) {
    const char *fields[] = {question, run.passages[0], run.passages[1], run.draft};
    for (int i = 0; i < 4; i++) {
        uint32_t n = (uint32_t)strlen(fields[i]);
        if (!n || n > 65535 || send_bytes(&n, sizeof(n)) || send_bytes(fields[i], n)) return -1;
    }
    char action;
    if (receive_bytes(&action, 1)) return -1;
    if (action == 'R') {
        uint32_t n;
        if (receive_bytes(&n, sizeof(n)) || !n || n > MAX_ANSWER_BYTES ||
            receive_bytes(answer, n) || memchr(answer, 0, n)) return -1;
        answer[n] = '\0';
        if (!utf8_valid(answer)) return -1;
    } else if (action != 'K' && action != 'D') {
        return -1;
    }
    run.decision = action;
    return 0;
}

static int emit_delta(void *unused, const char *text, size_t length) {
    (void)unused;
    uint64_t start = tick();
    int rc = run.delta(run.context, text, length);
    run.writes += tick() - start;
    if (!run.first && ((http_stream *)run.context)->sent) run.first = start;
    return rc;
}

static int measured(chat_t *c, const char *input, chat_reply *out, chat_progress_fn fn, void *arg) {
    if (run.started || !c->memory || c->memory->db.node_count || c->predict != BUDGET ||
        c->limit != CONTEXT - BUDGET || c->rag->evidence) return 500;
    run.started = 1;
    run.delta = fn;
    run.context = arg;
    uint64_t start = tick();
    /* Empty session only: there is no history to pack. The worker arm cannot
     * add the draft, even transiently. Restore ownership on every return. */
    session_t *session = c->memory;
    int pending = run.fd >= 0;
    if (pending) c->memory = NULL;
    int rc = chat_stream(c, input, out, !pending && fn ? emit_delta : NULL, NULL);
    c->memory = session;
    if (rc || run.docs != 2 || out->passages != 2 || out->history_count ||
        out->prompt_tokens > CONTEXT || run.count != out->generated + out->stopped) return 500;
    run.stopped = out->stopped;
    run.prompts = out->prompt_tokens;
    memcpy(run.prompt, c->tokens, run.prompts * sizeof(*c->tokens));
    strcpy(run.draft, out->text);
    if (pending) {
        uint64_t before = tick();
        int err = review(input, out->text);
        run.worker = tick() - before;
        if (err) rc = 500;
        if (!rc && fn && emit_delta(NULL, out->text, strlen(out->text))) rc = 500;
        if (!rc && session_add_turn(session, input, out->text)) rc = 500;
    }
    run.elapsed = tick() - start;
    if (run.first) run.first -= start;
    run.status = rc;
    return rc;
}

static int measured_turn(chat_t *c, const char *input, chat_reply *out, FILE *file) {
    assert(!file);
    return measured(c, input, out, NULL, NULL);
}

#define chat_stream measured
#define chat_turn measured_turn
#define main server_main
#include "../memory/moltar-server.c"
#undef main
#undef chat_turn
#undef chat_stream

static void print_tokens(const llama_token *ids, int n) {
    fputc('[', stderr);
    for (int i = 0; i < n; ++i) fprintf(stderr, "%s%d", i ? "," : "", ids[i]);
    fputc(']', stderr);
}

int main(int argc, char **argv) {
    const char *fd = getenv("COG_REVIEW_FD");
    if (fd) {
        run.fd = chat_integer(fd);
        struct timeval timeout = {.tv_sec = 10};
        if (run.fd < 3 || fcntl(run.fd, F_SETFD, FD_CLOEXEC) ||
            setsockopt(run.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(run.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout))) return 2;
    }
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--host")) return 2;
    int rc = server_main(argc, argv);
    if (run.fd >= 0) close(run.fd);
    if (rc || !run.elapsed) return 1;
    fprintf(stderr, "\nREMEDY {\"native_ns\":%" PRIu64 ",\"native_first_ns\":%" PRIu64
            ",\"writes_ns\":%" PRIu64 ",\"decision_ns\":%" PRIu64 ",\"decision\":\"%c\","
            "\"status\":%d,\"stop\":%d,\"ids\":", run.elapsed, run.first, run.writes,
            run.worker, run.decision ? run.decision : '-', run.status, run.stopped);
    print_tokens(run.ids, run.count);
    fputs(",\"prompt\":", stderr);
    print_tokens(run.prompt, run.prompts);
    fputs(",\"draft_hex\":\"", stderr);
    for (const unsigned char *p = (const unsigned char *)run.draft; *p; ++p) fprintf(stderr, "%02x", *p);
    fputs("\"}\n", stderr);
    return 0;
}
