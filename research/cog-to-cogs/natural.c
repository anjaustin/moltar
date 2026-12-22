/* One fresh first turn per loopback server. Record selections through EOG,
 * optionally inspect the logits, optionally check the completed draft. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include "../memory/group_count.h"
#include "../memory/http_stream.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>

static struct {
    int count, inspect, capacity, documents, fd;
    llama_token *ids;
    char docs[2][RAG_MAX_CHUNK_BYTES + 1], draft[MAX_ANSWER_BYTES + 1];
    char decision;
    chat_progress_fn send;
    void *context;
    uint64_t start, elapsed, first, writes, review;
    int status;
    chat_reply result;
} trial = {.fd = -1, .decision = '-'};

static uint64_t tick(void) {
    struct timespec ts;
    assert(!clock_gettime(CLOCK_MONOTONIC, &ts));
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static llama_token sample(struct llama_sampler *s, struct llama_context *ctx, int idx) {
    assert(trial.count < trial.capacity && llama_sampler_chain_n(s) == 1);
    int best = 0;
    if (trial.inspect) {
        const float *logits = llama_get_logits_ith(ctx, idx);
        int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        for (int i = 0; i < n; ++i) {
            assert(isfinite(logits[i]));
            if (logits[i] > logits[best]) best = i;
        }
    }
    llama_token t = llama_sampler_sample(s, ctx, idx);
    assert(!trial.inspect || best == t);
    trial.ids[trial.count++] = t;
    return t;
}

static int passages(const char *q, const char *const *docs, int n, count_note *note) {
    assert(n == 2 && !trial.documents);
    for (int i = 0; i < n; ++i) {
        assert(strlen(docs[i]) <= RAG_MAX_CHUNK_BYTES);
        strcpy(trial.docs[i], docs[i]);
    }
    trial.documents = n;
    /* The study excludes arithmetic hints. Detect rather than suppress one. */
    assert(!group_count(q, docs, n, note));
    return 0;
}

#define llama_sampler_sample sample
#define group_count passages
#include "../memory/chat.c"
#undef group_count
#undef llama_sampler_sample

/* The unchanged worker reads four length-prefixed UTF-8 fields. */
static int review(const char *q, char *answer) {
    const char *fields[] = {q, trial.docs[0], trial.docs[1], trial.draft};
    for (int i = 0; i < 4; ++i) {
        uint32_t n = (uint32_t)strlen(fields[i]);
        if (!n || send(trial.fd, &n, sizeof(n), 0) != sizeof(n) ||
            send(trial.fd, fields[i], n, 0) != (ssize_t)n) return 500;
    }
    char action;
    if (recv(trial.fd, &action, 1, MSG_WAITALL) != 1) return 500;
    if (action == 'R') {
        uint32_t n;
        if (recv(trial.fd, &n, sizeof(n), MSG_WAITALL) != sizeof(n) ||
            !n || n > MAX_ANSWER_BYTES ||
            recv(trial.fd, answer, n, MSG_WAITALL) != (ssize_t)n || memchr(answer, 0, n)) return 500;
        answer[n] = 0;
        if (!utf8_valid(answer)) return 500;
    } else if (action != 'K' && action != 'D') return 500;
    trial.decision = action;
    return 0;
}

static int delta(void *unused, const char *text, size_t len) {
    (void)unused;
    uint64_t start = tick();
    int rc = trial.send(trial.context, text, len);
    trial.writes += tick() - start;
    if (!trial.first && ((http_stream *)trial.context)->sent) trial.first = start;
    return rc;
}

static void ids(const int32_t *a, int n) {
    putchar('[');
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", a[i]);
    putchar(']');
}

static void hex(const char *data, size_t len) {
    for (size_t i = 0; i < len; ++i) printf("%02x", (unsigned char)data[i]);
}

/* Write to a private regular file at shutdown, outside the entire POST. */
static void record(chat_t *c, chat_reply *out, uint64_t start, uint64_t elapsed, int status) {
    printf("{\"native_ns\":%" PRIu64 ",\"native_first_ns\":%" PRIu64
           ",\"writes_ns\":%" PRIu64 ",\"decision_ns\":%" PRIu64 ",\"decision\":\"%c\","
           "\"status\":%d,\"stop\":%d,\"inspect\":%d,\"ids\":",
           elapsed, trial.first ? trial.first-start : 0, trial.writes, trial.review,
           trial.decision, status, out->stopped, trial.inspect);
    ids(trial.ids, trial.count);
    printf(",\"prompt\":");
    ids(c->tokens, out->prompt_tokens);
    printf(",\"passages\":");
    ids(out->passage_ids, out->passages);
    printf(",\"prompt_hex\":\"");
    char buf[MAX_ANSWER_BYTES + 1];
    for (int i = 0; i < out->prompt_tokens; ++i) {
        int n = llama_token_to_piece(c->vocab, c->tokens[i], buf, sizeof(buf), 0, true);
        assert(n >= 0);
        hex(buf, n);
    }
    printf("\",\"draft_hex\":\"");
    hex(trial.draft, strlen(trial.draft));
    printf("\",\"ends\":[");
    size_t used = 0, bytes = strlen(trial.draft);
    for (int i = 0; i < trial.count; ++i) {
        int last = i == trial.count-1;
        assert(llama_vocab_is_eog(c->vocab, trial.ids[i]) == last);
        if (last) break;
        int n = llama_token_to_piece(c->vocab, trial.ids[i], buf, sizeof(buf), 0, true);
        assert(n >= 0 && used+n <= bytes && !memcmp(buf, trial.draft+used, n));
        used += n;
        printf("%s%zu", i ? "," : "", used);
    }
    assert(used == bytes);
    puts("]}");
}

static int measured(chat_t *c, const char *q, chat_reply *out, chat_progress_fn fn, void *arg) {
    if (trial.ids || !c->memory || c->memory->db.node_count || c->rag->evidence) return 500;
    /* The prompt occupies at least one position. The last sample can be EOG
     * even with no space left for another decode. */
    trial.capacity = c->context;
    trial.ids = calloc(trial.capacity, sizeof(*trial.ids));
    if (!trial.ids) return 500;
    trial.send = fn;
    trial.context = arg;
    session_t *session = c->memory;
    int buffered = trial.fd >= 0;
    uint64_t start = tick();
    if (buffered) c->memory = NULL;
    int rc = chat_stream(c, q, out, fn && !buffered ? delta : NULL, NULL);
    c->memory = session;
    if (rc) return rc;
    assert(out->stopped && trial.count == out->generated + 1 && !out->history_count);
    assert(out->passages == trial.documents && (!buffered || trial.documents == 2));
    strcpy(trial.draft, out->text);
    if (buffered) {
        uint64_t before = tick();
        rc = review(q, out->text);
        trial.review = tick() - before;
        if (!rc && fn && delta(NULL, out->text, strlen(out->text))) rc = 500;
        if (!rc && session_add_turn(session, q, out->text)) rc = 500;
    }
    trial.elapsed = tick()-start;
    trial.start = start;
    trial.status = rc;
    trial.result = *out;
    return rc;
}

static int measured_turn(chat_t *c, const char *q, chat_reply *out, FILE *file) {
    assert(!file);
    return measured(c, q, out, NULL, NULL);
}

static void finish(chat_t *c) {
    if (trial.elapsed) record(c, &trial.result, trial.start, trial.elapsed, trial.status);
    chat_close(c);
}

#define chat_close finish
#define chat_stream measured
#define chat_turn measured_turn
#define main server_main
#include "../memory/moltar-server.c"
#undef main

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) if (!strcmp(argv[i], "--host")) return 2;
    trial.inspect = getenv("COG_INSPECT") != NULL;
    const char *fd = getenv("COG_REVIEW_FD");
    if (fd) {
        trial.fd = chat_integer(fd);
        struct timeval timeout = {.tv_sec = 10};
        if (trial.fd < 3 || fcntl(trial.fd, F_SETFD, FD_CLOEXEC) ||
            setsockopt(trial.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(trial.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout))) return 2;
    }
    int rc = server_main(argc, argv);
    if (trial.fd >= 0) close(trial.fd);
    free(trial.ids);
    return rc || ferror(stdout);
}
