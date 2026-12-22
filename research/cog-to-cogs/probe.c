/* Replay only. No chat state, sampler, correct label or emitted answer.
 * stdin: subject, four alternatives, [follow-up distractor], prompt size and IDs.
 * Numbers are tokenized for indexing the completed replay, never decoded. */
#include "llama.h"
#include "ggml-backend.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CAPACITY = 3072, OPTIONS = 4 };
typedef struct {
    int enabled, next, layers, width;
    float *values;
} capture;

static bool inspect(struct ggml_tensor *t, bool ask, void *user) {
    capture *c = user;
    if (!c->enabled) return !ask;
    const char *name = ggml_get_name(t);
    int index = -1, used = 0;
    if (!strcmp(name, "result_norm")) index = c->layers;
    else if (sscanf(name, "model.layers.{}.operator_norm-%d%n", &index, &used) != 1 ||
             !used || name[used]) return !ask;
    if (ask) return true;
    assert(index == c->next && index <= c->layers);
    assert(t->type == GGML_TYPE_F32 && t->ne[0] == c->width &&
           ggml_nelements(t) == c->width && ggml_is_contiguous(t));
    ggml_backend_tensor_get(t, c->values + (size_t)index * c->width, 0, ggml_nbytes(t));
    c->next++;
    return true;
}

static const float *replay(struct llama_context *ctx, llama_token *prompt, int n,
                           llama_token *prefix, int length, capture *c) {
    llama_memory_clear(llama_get_memory(ctx), true);
    int rc = llama_decode(ctx, llama_batch_get_one(prompt, n));
    assert(!rc);
    for (int i = 0; i < length; ++i) {
        if (c) c->enabled = i == length-1;
        rc = llama_decode(ctx, llama_batch_get_one(&prefix[i], 1));
        assert(!rc);
    }
    const float *values = llama_get_logits_ith(ctx, -1);
    assert(values);
    if (c) {
        assert(c->next == c->layers+1);
        c->enabled = c->next = 0;
    }
    return values;
}

static int tokens(const struct llama_vocab *v, const char *text, llama_token *out) {
    int n = llama_tokenize(v, text, (int)strlen(text), out, 128, false, false);
    assert(n > 0 && n <= 128);
    return n;
}

int main(int argc, char **argv) {
    if ((argc != 4 && argc != 5) ||
        (argc == 5 && strcmp(argv[4], "has") && strcmp(argv[4], "contains"))) {
        fprintf(stderr, "usage: cog-probe MODEL LOGITS.f32 ACTIVATIONS.f32 [has|contains] < prompts\n");
        return 2;
    }
    const char *verb = argc == 5 ? argv[4] : "has";
    int alternatives = OPTIONS + (argc == 5);
    FILE *logits = fopen(argv[2], "wbx");
    FILE *activations = fopen(argv[3], "wbx");
    if (!logits || !activations) return 1;
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int size = llama_vocab_n_tokens(vocab);
    capture c = {.width = llama_model_n_embd(model), .layers = llama_model_n_layer(model)};
    size_t elements = (size_t)c.width * (c.layers+1);
    c.values = calloc(elements, sizeof(float));
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CAPACITY;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.embeddings = false;
    struct llama_context *plain = llama_init_from_model(model, cp);
    cp.cb_eval = inspect;
    cp.cb_eval_user_data = &c;
    struct llama_context *instrumented = llama_init_from_model(model, cp);
    if (!plain || !instrumented || !c.values) return 1;
    char name[40], stem[80], joined[96];
    while (scanf("%39s", name) == 1) {
        llama_token prompt[CAPACITY], prefix[128], candidates[OPTIONS+1];
        int n;
        snprintf(stem, sizeof(stem), "The %s %s ", name, verb);
        int length = tokens(vocab, stem, prefix);
        for (int i = 0; i < alternatives; ++i) {
            int number;
            if (scanf("%d", &number) != 1 || number < 10 || number > 99) return 2;
            snprintf(joined, sizeof(joined), "%s%d", stem, number);
            llama_token full[128];
            /* Score a whole canonical number only if it really is one
             * token at this exact boundary on this checkpoint. */
            if (tokens(vocab, joined, full) != length+1 ||
                memcmp(prefix, full, length*sizeof(*full))) {
                fprintf(stderr, "Cannot score a single-token continuation: %s\n", joined);
                return 1;
            }
            candidates[i] = full[length];
        }
        if (scanf("%d", &n) != 1 || n < 1 || n > CAPACITY-length) return 2;
        for (int j = 0; j < n; ++j)
            if (scanf("%d", &prompt[j]) != 1 || prompt[j] < 0 || prompt[j] >= size) return 2;

        const float *a = replay(plain, prompt, n, prefix, length, NULL);
        const float *b = replay(instrumented, prompt, n, prefix, length, &c);
        if (memcmp(a, b, size*sizeof(*a))) {
            fprintf(stderr, "Observation changed replay logits\n");
            return 1;
        }
        if (fwrite(a, sizeof(*a), size, logits) != (size_t)size ||
            fwrite(c.values, sizeof(float), elements, activations) != elements) return 1;
        printf("{\"vocab\":%d,\"width\":%d,\"layers\":%d,\"prefix\":[", size, c.width, c.layers);
        for (int j = 0; j < length; ++j) printf("%s%d", j ? "," : "", prefix[j]);
        printf("],\"options\":[");
        for (int j = 0; j < alternatives; ++j) printf("%s%d", j ? "," : "", candidates[j]);
        puts("]}");
    }
    llama_free(instrumented);
    llama_free(plain);
    llama_model_free(model);
    llama_backend_free();
    free(c.values);
    return ferror(stdin) || fclose(activations) || fclose(logits) || fflush(stdout) || ferror(stdout);
}
