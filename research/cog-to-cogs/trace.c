/* Test-only instrumentation around the production chat pipeline. Each
 * process sees one real index and question, never the grading key. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include "../memory/group_count.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <sys/resource.h>
#include <time.h>

enum { TOP = 5, BUDGET = 96 };
typedef struct { llama_token id; float score; } choice;
typedef struct { llama_token selected; choice best[TOP]; } step;
static step samples[BUDGET];
static int count, observe, with_note;
static llama_token opening[32], replacement;
static int opening_len, intervene, changed_at;

/* A separate experiment, enabled only by the last command-line argument.
 * Check the exact token boundary before permitting the one substitution. */
static void verb_setup(const struct llama_vocab *v, const char *subject) {
    char text[96];
    llama_token alternative[32];
    int n = snprintf(text, sizeof(text), "The %s has", subject);
    assert(n > 0 && n < (int)sizeof(text));
    opening_len = llama_tokenize(v, text, n, opening, 32, false, false);
    assert(opening_len > 1 && opening_len <= 32);
    n = snprintf(text, sizeof(text), "The %s contains", subject);
    assert(n > 0 && n < (int)sizeof(text));
    int length = llama_tokenize(v, text, n, alternative, 32, false, false);
    assert(length == opening_len && !memcmp(opening, alternative, (length-1)*sizeof(*opening)));
    replacement = alternative[length-1];
    assert(replacement != opening[length-1]);
}

static uint64_t tick(void) {
    struct timespec ts;
    int rc = clock_gettime(CLOCK_MONOTONIC, &ts);
    assert(rc == 0);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static llama_token watch(struct llama_sampler *sampler, struct llama_context *ctx, int idx) {
    assert(count < BUDGET);
    step *s = &samples[count++];
    if (observe) {
        const float *scores = llama_get_logits_ith(ctx, idx);
        int n = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
        assert(scores && n >= TOP);
        for (int j = 0; j < TOP; j++) s->best[j] = (choice){-1, -INFINITY};
        /* Stable descending order, like greedy's first maximum. Never
         * reorder the original array or call the sampler twice. */
        for (int i = 0; i < n; i++) {
            float v = scores[i];
            assert(isfinite(v));
            if (v <= s->best[TOP-1].score) continue;
            int j = TOP-1;
            while (j && v > s->best[j-1].score) {
                s->best[j] = s->best[j-1];
                --j;
            }
            s->best[j] = (choice){i, v};
        }
    }
    s->selected = llama_sampler_sample(sampler, ctx, idx);
    assert(!observe || s->selected == s->best[0].id);
    if (intervene && count == opening_len) {
        for (int i = 0; i < count; ++i)
            if (samples[i].selected != opening[i]) return s->selected;
        /* The only sampler in this study is stateless greedy. */
        assert(llama_sampler_chain_n(sampler) == 1);
        changed_at = count-1;
        s->selected = replacement;
    }
    return s->selected;
}

static int note_policy(const char *input, const char *const *docs, int n, count_note *out) {
    return with_note && group_count(input, docs, n, out);
}

#define llama_sampler_sample watch
#define group_count note_policy
#include "../memory/chat.c"
#undef group_count
#undef llama_sampler_sample

static int progress(void *arg, const char *text, size_t length) {
    uint64_t *first = arg;
    if (!*first && length && utf8_length((const unsigned char *)text)) *first = tick();
    return 0;
}

/* Individual token pieces need not be valid UTF-8. */
static void piece(const struct llama_vocab *vocab, llama_token id) {
    char bytes[4096];
    int n = llama_token_to_piece(vocab, id, bytes, sizeof(bytes), 0, true);
    assert(n >= 0 && n <= (int)sizeof(bytes));
    for (int j = 0; j < n; ++j) printf("%02x", (unsigned char)bytes[j]);
}

static void ids(const int32_t *values, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", values[i]);
    putchar(']');
}

static session_t memory;

static int trial(chat_t *chat, const char *question, const char *dir, int order) {
    char path[PATH_MAX];
    int n = snprintf(path, sizeof(path), "%s/%d.v3", dir, order);
    if (n < 0 || n >= (int)sizeof(path)) return 1;
    session_init(&memory, path);
    if (session_load(&memory) != SESSION_MISSING) return 1;
    chat->memory = &memory;
    chat_reply answer;
    count = 0;
    changed_at = -1;
    uint64_t first = 0, begin = tick();
    int rc = chat_stream(chat, question, &answer, progress, &first);
    uint64_t complete = tick();
    if (rc || !first || answer.history_count || answer.abstained ||
        memory.db.node_count != 1 || count != answer.generated + answer.stopped) return 1;
    if (session_finish(&memory)) return 1;
    uint64_t saved = tick();
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage)) return 1;
    uint64_t peak = usage.ru_maxrss;
#ifndef __APPLE__
    peak *= 1024;
#endif
    printf("{\"order\":%d,\"note\":%d,\"observe\":%d,\"first_ns\":%" PRIu64
           ",\"complete_ns\":%" PRIu64 ",\"save_ns\":%" PRIu64 ",\"rss_bytes\":%" PRIu64,
           order, with_note, observe, first-begin, complete-begin, saved-complete, peak);
    if (opening_len)
        printf(",\"intervene\":%d,\"changed_at\":%d", intervene, changed_at);
    printf(",\"passages\":");
    ids(answer.passage_ids, answer.passages);
    printf(",\"prompt\":");
    ids(chat->tokens, answer.prompt_tokens);
    printf(",\"prompt_hex\":\"");
    for (int i = 0; i < answer.prompt_tokens; i++) piece(chat->vocab, chat->tokens[i]);
    printf("\",\"stop\":%d,\"ids\":[", answer.stopped);
    for (int i = 0; i < count; i++) {
        assert(llama_vocab_is_eog(chat->vocab, samples[i].selected) ==
               (answer.stopped && i == count-1));
        printf("%s%d", i ? "," : "", samples[i].selected);
    }
    printf("],\"top\":[");
    for (int i = 0; observe && i < count; i++) {
        printf("%s[", i ? "," : "");
        for (int j = 0; j < TOP; j++) {
            choice c = samples[i].best[j];
            printf("%s[%d,%.9g,\"", j ? "," : "", c.id, c.score);
            piece(chat->vocab, c.id);
            printf("\"]");
        }
        putchar(']');
    }
    puts("]}");
    return fflush(stdout) || ferror(stdout);
}

int main(int argc, char **argv) {
    if ((argc != 6 && argc != 7) || (strcmp(argv[5], "0") && strcmp(argv[5], "1"))) {
        fprintf(stderr, "usage: cog-trace MODEL INDEX QUESTION EMPTY_DIRECTORY REVERSE(0|1) [VERB_SUBJECT]\n");
        return 2;
    }
    rag_config_t rag;
    if (rag_config_init(&rag) || strlen(argv[2]) >= sizeof(rag.index_dir) ||
        strcmp(rag.embedding_bin, "native")) return 2;
    strcpy(rag.index_dir, argv[2]);
    rag.enabled = 1;
    rag_start(&rag);
    chat_t chat = {.model_path = argv[1], .rag = &rag, .predict = BUDGET};
    if (chat_init(&chat, 3072, 2, 0, 40, .9f)) return 1;
    chat_reply warm;
    if (argc == 7) verb_setup(chat.vocab, argv[6]);
    with_note = !opening_len;
    int rc = chat_turn(&chat, argv[3], &warm, NULL);
    int reverse = argv[5][0] - '0';
    for (int i = 0; !rc && i < 4; i++) {
        with_note = !opening_len && i < 2;
        intervene = opening_len && ((i >= 2) ^ reverse);
        observe = (i & 1) ^ reverse;
        rc = trial(&chat, argv[3], argv[4], i);
    }
    chat_close(&chat);
    return rc ? 1 : 0;
}
