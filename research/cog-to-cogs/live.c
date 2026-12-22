/* One first-turn measurement per loopback server. The Python verifier
 * receives the real retrieved passages and each candidate as it arrives.
 * No expected answer, prefix length or future token enters this process. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include "../memory/group_count.h"
#include "../memory/http_stream.h"
#include <assert.h>
#include <inttypes.h>
#include <sys/resource.h>

enum { BUDGET = 96, CONTEXT = 3072 };

/* The server serializes chat calls. Retain a single trace and emit it
 * after shutdown so printing a prompt cannot delay the HTTP response. */
static struct {
    int fd, verb, started, accepted, changed, count, n_prompt, n_docs;
    llama_token opening[32], replacement, ids[BUDGET], prompt[CONTEXT];
    int n_opening;
    const char *question;
    char docs[2][RAG_MAX_CHUNK_BYTES+1];
    chat_t *model;
    chat_progress_fn delta;
    void *arg;
    uint64_t first, writes, decisions, elapsed, rss;
    size_t held;
} trial = {.fd = -1, .changed = -1};

static uint64_t tick(void) {
    struct timespec ts;
    int rc = clock_gettime(CLOCK_MONOTONIC, &ts);
    assert(!rc);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

/* Disable the arithmetic note in both arms, just as in trace.c. */
static int contexts(const char *input, const char *const *docs, int n, count_note *out) {
    (void)out;
    assert(n == 2 && !strcmp(input, trial.question));
    for (int i = 0; i < n; ++i) {
        assert(strlen(docs[i]) <= RAG_MAX_CHUNK_BYTES);
        strcpy(trial.docs[i], docs[i]);
    }
    trial.n_docs = n;
    return 0;
}

static void opening(const struct llama_vocab *v, const char *q) {
    const char *name = strstr(q, " does the ");
    assert(name);
    name += strlen(" does the ");
    const char *end = strstr(name, " have");
    assert(end && end > name && end-name < 48);
    llama_token other[32];
    char text[96];
    int n = snprintf(text, sizeof(text), "The %.*s has", (int)(end-name), name);
    int k = llama_tokenize(v, text, n, trial.opening, 32, false, false);
    n = snprintf(text, sizeof(text), "The %.*s contains", (int)(end-name), name);
    int m = llama_tokenize(v, text, n, other, 32, false, false);
    assert(k > 1 && k <= 32 && m == k);
    assert(!memcmp(trial.opening, other, (k-1)*sizeof(*other)));
    trial.n_opening = k;
    trial.replacement = other[k-1];
}

static llama_token select_token(struct llama_sampler *sampler, struct llama_context *ctx, int idx) {
    assert(trial.count < BUDGET && llama_sampler_chain_n(sampler) == 1);
    int j = trial.count++;
    trial.ids[j] = llama_sampler_sample(sampler, ctx, idx);
    if (trial.verb && trial.count == trial.n_opening &&
        !memcmp(trial.ids, trial.opening, trial.count*sizeof(*trial.ids))) {
        trial.changed = j;
        trial.ids[j] = trial.replacement;
    }
    return trial.ids[j];
}

#define group_count contexts
#define llama_sampler_sample select_token
#include "../memory/chat.c"
#undef llama_sampler_sample
#undef group_count

/* A private local socket, four length-prefixed UTF-8 fields, one bit back. */
static int send_all(const void *data, size_t length) {
    const char *p = data;
    while (length) {
        ssize_t n = send(trial.fd, p, length, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        length -= n;
    }
    return 0;
}

static int decide(const char *text) {
    const char *fields[] = {trial.question, trial.docs[0], trial.docs[1], text};
    assert(trial.n_docs == 2);
    for (int i = 0; i < 4; i++) {
        uint32_t n = (uint32_t)strlen(fields[i]);
        if (send_all(&n, sizeof(n)) || send_all(fields[i], n)) return -1;
    }
    char result;
    ssize_t n;
    do { n = recv(trial.fd, &result, 1, 0); } while (n < 0 && errno == EINTR);
    if (n != 1 || (result != '0' && result != '1')) return -1;
    return result == '1';
}

static int on_piece(void *arg, const char *text, size_t used) {
    (void)arg;
    assert(used && !trial.accepted);
    if (trial.delta) {
        uint64_t start = tick();
        int rc = trial.delta(trial.arg, text, used);
        trial.writes += tick()-start;
        if (rc) return rc;
        size_t sent = ((http_stream *)trial.arg)->sent;
        assert(sent <= used);
        if (sent && !trial.first) trial.first = start;
        if (used-sent > trial.held) trial.held = used-sent;
    }
    if (trial.fd >= 0 && strchr(".?!", text[used-1])) {
        uint64_t start = tick();
        int stop = decide(text);
        trial.decisions += tick()-start;
        if (stop < 0) return -1;
        if (stop) {
            /* The current token has already been decoded and delivered.
             * End the original loop before it can sample another token. */
            trial.accepted = 1;
            trial.model->predict = trial.count;
        }
    }
    return 0;
}

static int live_stream(chat_t *c, const char *q, chat_reply *reply, chat_progress_fn fn, void *arg) {
    if (trial.started || c->predict != BUDGET || c->limit > CONTEXT) return 500;
    trial.started = 1;
    trial.model = c;
    trial.question = q;
    trial.delta = fn;
    trial.arg = arg;
    uint64_t start = tick();
    opening(c->vocab, q);
    int rc = chat_stream(c, q, reply, on_piece, NULL);
    c->predict = BUDGET;
    if (trial.accepted) reply->stopped = 1;
    trial.elapsed = tick()-start;
    if (trial.first) trial.first -= start;
    if (rc) return rc;
    assert(reply->passages == 2 && reply->prompt_tokens <= CONTEXT);
    assert(trial.count == reply->generated + (reply->stopped && !trial.accepted));
    trial.n_prompt = reply->prompt_tokens;
    memcpy(trial.prompt, c->tokens, trial.n_prompt*sizeof(*c->tokens));
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage)) return 500;
    trial.rss = usage.ru_maxrss;
#ifndef __APPLE__
    trial.rss *= 1024;
#endif
    return 0;
}

static int live_turn(chat_t *c, const char *q, chat_reply *reply, FILE *output) {
    assert(!output);
    return live_stream(c, q, reply, NULL, NULL);
}

#define chat_stream live_stream
#define chat_turn live_turn
#define main server_main
#include "../memory/moltar-server.c"
#undef main
#undef chat_turn
#undef chat_stream

static void print_ids(const llama_token *ids, int n) {
    fputc('[', stderr);
    for (int i = 0; i < n; i++) fprintf(stderr, "%s%d", i ? "," : "", ids[i]);
    fputc(']', stderr);
}

int main(int argc, char **argv) {
    const char *fd = getenv("COG_FD");
    const char *arm = getenv("COG_VERB");
    if (!arm || (strcmp(arm, "0") && strcmp(arm, "1"))) return 2;
    trial.verb = *arm == '1';
    if (fd) {
        trial.fd = chat_integer(fd);
        struct timeval timeout = {.tv_sec = 10};
        if (trial.fd < 3 || fcntl(trial.fd, F_SETFD, FD_CLOEXEC) ||
            setsockopt(trial.fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(trial.fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout))) return 2;
    }
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--host")) return 2;
    int rc = server_main(argc, argv);
    if (trial.fd >= 0) close(trial.fd);
    if (rc || !trial.n_prompt) return 1;
    fprintf(stderr, "\nLIVE {\"native_ns\":%" PRIu64 ",\"native_first_ns\":%" PRIu64
            ",\"writes_ns\":%" PRIu64 ",\"decision_ns\":%" PRIu64 ",\"rss_bytes\":%" PRIu64
            ",\"held_bytes\":%zu,\"accepted\":%d,\"changed_at\":%d,\"ids\":",
            trial.elapsed, trial.first, trial.writes, trial.decisions, trial.rss,
            trial.held, trial.accepted, trial.changed);
    print_ids(trial.ids, trial.count);
    fputs(",\"prompt\":", stderr);
    print_ids(trial.prompt, trial.n_prompt);
    fputs("}\n", stderr);
    return 0;
}
