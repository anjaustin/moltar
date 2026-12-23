/* Single request per test process. Time the real HTTP chat, grab the draft
 * before delivery, dump the trace on exit, outside the measured POST. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../../memory/chat.h"
#include <assert.h>
#include <inttypes.h>
#include <sys/resource.h>
#include <time.h>

static uint64_t tick(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static struct {
    uint64_t total, retrieval, reading, compare, writes, first;
    int count, length;
    llama_token *ids, *prompt;
    char raw[MAX_ANSWER_BYTES+1];
    chat_progress_fn progress;
    void *user;
} run;

static llama_token sampled(struct llama_sampler *s, struct llama_context *ctx, int i) {
    assert(llama_sampler_chain_n(s) == 1 && run.count < (int)llama_n_ctx(ctx));
    return run.ids[run.count++] = llama_sampler_sample(s, ctx, i);
}

static int retrieve(rag_config_t *cfg, const char *q, rag_hits_t *hits, const char *model) {
    uint64_t start = tick();
    int rc = rag_retrieve(cfg, q, hits, model);
    run.retrieval = tick()-start;
    return rc;
}

static void read_facts(const char *q, const fact_source *s, int n, int complete, fact_result *r) {
    uint64_t start = tick();
    fact_check(q, s, n, complete, r);
    run.reading = tick()-start;
}

static const char *decide(const fact_result *r, const char *draft) {
    uint64_t start = tick();
    const char *action = fact_decision(r, draft);
    run.compare = tick()-start;
    strcpy(run.raw, draft);
    return action;
}

#define llama_sampler_sample sampled
#define rag_retrieve retrieve
#define fact_check read_facts
#define fact_decision decide
#include "../../memory/chat.c"
#undef fact_decision
#undef fact_check
#undef rag_retrieve
#undef llama_sampler_sample

static int send_text(void *user, const char *s, size_t n) {
    (void)user;
    uint64_t start = tick();
    if (!run.first && n && utf8_length((const unsigned char *)s)) run.first = start;
    int rc = run.progress(run.user, s, n);
    run.writes += tick()-start;
    return rc;
}

static void save_trace(void) {
    struct rusage usage;
    assert(!getrusage(RUSAGE_SELF, &usage));
    uint64_t rss = usage.ru_maxrss;
#ifndef __APPLE__
    rss *= 1024;
#endif
    printf("{\"native_ns\":%" PRIu64 ",\"retrieve_ns\":%" PRIu64 ",\"read_ns\":%" PRIu64
           ",\"compare_ns\":%" PRIu64 ",\"write_ns\":%" PRIu64 ",\"first_ns\":%" PRIu64
           ",\"rss_bytes\":%" PRIu64 ",\"reply_bytes\":%zu,\"draft\":\"",
           run.total, run.retrieval, run.reading, run.compare, run.writes, run.first, rss, sizeof(chat_reply));
    for (const unsigned char *p = (const unsigned char *)run.raw; *p; ++p) printf("%02x", *p);
    printf("\",\"ids\":[");
    for (int i = 0; i < run.count; ++i) printf("%s%d", i ? "," : "", run.ids[i]);
    printf("],\"prompt\":[");
    for (int i = 0; i < run.length; ++i) printf("%s%d", i ? "," : "", run.prompt[i]);
    puts("]}");
    free(run.ids);
    free(run.prompt);
}

static int measure(chat_t *c, const char *q, chat_reply *r, chat_progress_fn fn, void *arg) {
    assert(!run.ids);
    run.ids = calloc(llama_n_ctx(c->ctx), sizeof(llama_token));
    assert(run.ids);
    run.progress = fn;
    run.user = arg;
    uint64_t start = tick();
    int rc = fn ? chat_stream(c, q, r, send_text, NULL) : chat_turn(c, q, r, NULL);
    run.total = tick()-start;
    if (run.first) run.first -= start;
    if (rc) return rc;
    if (!c->verify) strcpy(run.raw, r->text);
    assert(r->stopped && run.count == r->generated+1);
    for (int i = 0; i < run.count; ++i)
        assert(llama_vocab_is_eog(c->vocab, run.ids[i]) == (i == run.count-1));
    run.length = r->prompt_tokens;
    size_t bytes = run.length*sizeof(llama_token);
    run.prompt = malloc(bytes);
    assert(run.prompt);
    memcpy(run.prompt, c->tokens, bytes);
    assert(!atexit(save_trace));
    return 0;
}

#define chat_stream(c,q,r,f,a) measure(c,q,r,f,a)
#define chat_turn(c,q,r,f) measure(c,q,r,NULL,NULL)
#include "../../memory/moltar-server.c"
