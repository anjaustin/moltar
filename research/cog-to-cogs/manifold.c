/* Retrieving once holds the query, encoder, ranks and passage bytes fixed.
 * The only intervention is the set and order of passages in scratch runs. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include "../memory/group_count.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <time.h>

typedef struct {
    llama_token id;
    double probability;
} selection;

static selection *steps;
static int count, capacity, inspect;
static uint64_t scan_ns;
static rag_hits_t retrieved, view;
static session_t memory;

static uint64_t tick(void) {
    struct timespec ts;
    assert(!clock_gettime(CLOCK_MONOTONIC, &ts));
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static llama_token observe(struct llama_sampler *s, struct llama_context *ctx, int idx) {
    assert(count < capacity && llama_sampler_chain_n(s) == 1);
    selection *step = &steps[count++];
    int best = 0;
    if (inspect) {
        uint64_t start = tick();
        const float *logits = llama_get_logits_ith(ctx, idx);
        int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        assert(logits && n > 1);
        for (int i = 0; i < n; ++i) {
            assert(isfinite(logits[i]));
            if (logits[i] > logits[best]) best = i;
        }
        double z = 0;
        for (int i = 0; i < n; ++i) z += exp((double)logits[i] - logits[best]);
        step->probability = 1 / z;
        scan_ns += tick() - start;
    }
    step->id = llama_sampler_sample(s, ctx, idx);
    assert(!inspect || step->id == best);
    return step->id;
}

static int fixed(rag_config_t *rag, const char *q, rag_hits_t *out, const char *model) {
    (void)rag; (void)q; (void)model;
    *out = view;
    return 0;
}

static int check_note(const char *q, const char *const *docs, int n, count_note *note) {
    assert(n == view.count && !group_count(q, docs, n, note));
    return 0;
}

#define llama_sampler_sample observe
#define rag_retrieve fixed
#define group_count check_note
#include "../memory/chat.c"
#undef group_count
#undef rag_retrieve
#undef llama_sampler_sample

static void ids(const int32_t *values, int n) {
    putchar('[');
    for (int i = 0; i < n; ++i) printf("%s%d", i ? "," : "", values[i]);
    putchar(']');
}

static void piece(const struct llama_vocab *vocab, llama_token token) {
    char buf[MAX_ANSWER_BYTES + 1];
    int n = llama_token_to_piece(vocab, token, buf, sizeof(buf), 0, true);
    assert(n >= 0 && n <= (int)sizeof(buf));
    for (int j = 0; j < n; ++j) printf("%02x", (unsigned char)buf[j]);
}

static void run(chat_t *chat, const char *q, const char *dir, int arm) {
    char path[PATH_MAX];
    chat->memory = NULL;
    if (!arm) {
        int n = snprintf(path, sizeof(path), "%s/%d.v3", dir, inspect);
        assert(n > 0 && n < (int)sizeof(path));
        session_init(&memory, path);
        assert(session_load(&memory) == SESSION_MISSING);
        chat->memory = &memory;
    }
    view.count = view.total = arm < 2 ? 2 : 1;
    for (int i = 0; i < view.count; ++i) {
        int j = (arm & 1) ^ i;
        view.ids[i] = retrieved.ids[j];
        strcpy(view.text[i], retrieved.text[j]);
    }
    chat_reply out;
    count = 0;
    scan_ns = 0;
    uint64_t start = tick();
    int rc = chat_turn(chat, q, &out, NULL);
    uint64_t elapsed = tick() - start;
    assert(!rc && out.stopped && !out.history_count && !out.abstained);
    assert(count == out.generated + 1 && out.passages == view.count);
    if (!arm) {
        assert(memory.db.node_count == 1 && !session_finish(&memory));
        chat->memory = NULL;
    }
    printf("{\"view\":%d,\"inspect\":%d,\"native_ns\":%" PRIu64
           ",\"scan_ns\":%" PRIu64 ",\"stop\":%d,\"passages\":",
           arm, inspect, elapsed, scan_ns, out.stopped);
    ids(out.passage_ids, out.passages);
    printf(",\"prompt\":");
    ids(chat->tokens, out.prompt_tokens);
    printf(",\"prompt_hex\":\"");
    for (int i = 0; i < out.prompt_tokens; ++i) piece(chat->vocab, chat->tokens[i]);
    printf("\",\"ids\":[");
    for (int i = 0; i < count; ++i) {
        assert(llama_vocab_is_eog(chat->vocab, steps[i].id) == (i == count-1));
        printf("%s%d", i ? "," : "", steps[i].id);
    }
    printf("],\"pieces\":[");
    for (int i = 0; i < out.generated; ++i) {
        printf("%s\"", i ? "," : "");
        piece(chat->vocab, steps[i].id);
        putchar('"');
    }
    printf("],\"draft_hex\":\"");
    for (const unsigned char *s = (const unsigned char *)out.text; *s; ++s) printf("%02x", *s);
    printf("\",\"probabilities\":[");
    for (int i = 0; inspect && i < count; ++i) printf("%s%.17g", i ? "," : "", steps[i].probability);
    puts("]}");
    assert(!fflush(stdout));
}

int main(int argc, char **argv) {
    if (argc != 6 || strlen(argv[5]) != 1 || !strchr("0123", argv[5][0])) {
        fprintf(stderr, "usage: cog-manifold MODEL INDEX QUESTION EMPTY_DIR ROTATION\n");
        return 2;
    }
    rag_config_t rag;
    assert(!rag_config_init(&rag) && !strcmp(rag.embedding_bin, "native") && !rag.evidence);
    assert(strlen(argv[2]) < sizeof(rag.index_dir));
    strcpy(rag.index_dir, argv[2]);
    rag.enabled = 1;
    rag_start(&rag);
    chat_t chat = {.model_path = argv[1], .rag = &rag};
    if (chat_init(&chat, 3072, 2, 0, 40, .9f)) return 1;
    capacity = chat.context;
    steps = calloc(capacity, sizeof(*steps));
    assert(steps && !rag_retrieve(&rag, argv[3], &retrieved, argv[1]));
    assert(retrieved.count == 2 && retrieved.total == 2);
    int rotation = argv[5][0] - '0';
    for (int k = 0; k < 4; ++k) {
        for (int rep = 0; rep < 2; ++rep) {
            inspect = rep ^ (rotation & 1);
            run(&chat, argv[3], argv[4], (rotation + k) % 4);
        }
    }
    free(steps);
    chat_close(&chat);
    return ferror(stdout) != 0;
}
