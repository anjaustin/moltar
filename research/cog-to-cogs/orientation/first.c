/* Capture the first choice after one intact prompt batch. No generation. */
#include "llama.h"
#include "ggml-backend.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

enum { WIDTH = 1024, VOCAB = 65536, PROMPT = 115, CTX = 3072 };

typedef struct {
    float final[WIDTH];
    int seen;
} sample;

static bool observe(struct ggml_tensor *t, bool ask, void *user) {
    sample *s = user;
    if (ask) return !strcmp(ggml_get_name(t), "result_norm");
    assert(!strcmp(ggml_get_name(t), "result_norm") && !s->seen);
    assert(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    assert(t->ne[0] == WIDTH && ggml_nelements(t) == WIDTH);
    ggml_backend_tensor_get(t, s->final, 0, sizeof(s->final));
    s->seen = 1;
    return true;
}

static const float *decode(struct llama_context *ctx, llama_token *ids) {
    llama_memory_clear(llama_get_memory(ctx), true);
    assert(!llama_decode(ctx, llama_batch_get_one(ids, PROMPT)));
    const float *scores = llama_get_logits_ith(ctx, -1);
    assert(scores);
    return scores;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    assert(model && llama_vocab_n_tokens(llama_model_get_vocab(model)) == VOCAB);
    assert(llama_model_n_embd(model) == WIDTH && llama_model_n_layer(model) == 16);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.embeddings = false;
    struct llama_context *plain = llama_init_from_model(model, cp);
    sample s = {0};
    cp.cb_eval_user_data = &s;
    cp.cb_eval = observe;
    struct llama_context *watched = llama_init_from_model(model, cp);
    assert(plain && watched);
    FILE *logits = fopen(argv[2], "wbx");
    FILE *states = fopen(argv[3], "wbx");
    assert(logits && states);
    int n, count = 0;
    while (scanf("%d", &n) == 1) {
        if (n != PROMPT) return 2;
        llama_token ids[PROMPT];
        for (int j = 0; j < PROMPT; ++j) {
            if (scanf("%d", &ids[j]) != 1 || ids[j] < 0 || ids[j] >= VOCAB) return 2;
        }
        s.seen = 0;
        const float *a = decode(plain, ids);
        const float *b = decode(watched, ids);
        assert(s.seen && !memcmp(a, b, VOCAB * sizeof(float)));
        if (fwrite(a, sizeof(float), VOCAB, logits) != VOCAB ||
            fwrite(s.final, sizeof(float), WIDTH, states) != WIDTH) return 1;
        ++count;
    }
    llama_free(watched);
    llama_free(plain);
    llama_model_free(model);
    llama_backend_free();
    printf("%d\n", count);
    return !feof(stdin) || ferror(stdin) || fclose(logits) || fclose(states) || fflush(stdout);
}
