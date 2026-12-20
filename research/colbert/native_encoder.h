#ifndef MOLTAR_NATIVE_ENCODER_H
#define MOLTAR_NATIVE_ENCODER_H

#include "llama.h"
#include "ggml-backend.h"

typedef struct {
    struct llama_model *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    llama_token mask[32], pad;
    uint64_t identity;
} encoder;

static void encoder_clean(const encoder *e) {
    if (e->ctx) llama_free(e->ctx);
    if (e->model) llama_model_free(e->model);
    llama_backend_free();
}

static void encoder_log(enum ggml_log_level level, const char *text, void *unused) {
    (void)unused;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

/* One model and context per operation, reused across all chunks of a file. */
static int encoder_init(encoder *e, const char *dir, const char *bin, const char *model, int docs) {
    (void)dir;
    if (strcmp(bin, "native")) return -1;
    e->identity = model_fingerprint(model);
    if (!e->identity) return -1;
    if (!getenv("MOLTAR_VERBOSE")) llama_log_set(encoder_log, NULL);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    const char *layers = getenv("LLAMA_ARG_N_GPU_LAYERS");
    if (layers && !strcmp(layers, "0")) mp.n_gpu_layers = 0;
    e->model = llama_model_load_from_file(model, mp);
    if (!e->model || llama_model_n_embd_out(e->model) != EMBED_DIM) return -1;
    e->vocab = llama_model_get_vocab(e->model);
    if (llama_tokenize(e->vocab, PAD_TOKEN, sizeof(PAD_TOKEN)-1, &e->pad, 1, false, true) != 1)
        return -1;
    if (docs) {
        int n = 0;
        for (char ch = 33; ch <= 126; ++ch) {
            if (isalnum((unsigned char)ch)) continue;
            if (llama_tokenize(e->vocab, &ch, 1, &e->mask[n++], 1, false, false) != 1) return -1;
        }
    }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = docs ? MAX_ROWS : COLBERT_MAX_QTOKENS;
    cp.embeddings = true;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    cp.n_threads = cp.n_threads_batch = 2;
    e->ctx = llama_init_from_model(e->model, cp);
    return e->ctx ? 0 : -1;
}

static int encode_input(encoder *e, const char *input, int query, int8_t *out) {
    llama_token ids[MAX_INPUT_BYTES+8];
    int count = llama_tokenize(e->vocab, input, (int)strlen(input), ids, MAX_INPUT_BYTES+8, true, true);
    if (count < 1) return -1;
    if (!query && count > MAX_ROWS) return ENCODE_TOO_LONG;
    if (query) {
        while (count < COLBERT_MAX_QTOKENS) ids[count++] = e->pad;
        count = COLBERT_MAX_QTOKENS;
    }
    llama_memory_clear(llama_get_memory(e->ctx), true);
    if (llama_decode(e->ctx, llama_batch_get_one(ids, count))) return -1;
    int kept = 0;
    for (int i = 0; i < count; ++i) {
        if (!query) {
            int skip = 0;
            for (int j = 0; j < 32; ++j) skip |= e->mask[j] == ids[i];
            if (skip) continue;
        }
        const float *row = llama_get_embeddings_ith(e->ctx, i);
        if (!row) return -1;
        for (int j = 0; j < EMBED_DIM; ++j) if (!isfinite(row[j])) return -1;
        colbert_quantize_f32_to_i8(row, out + kept * EMBED_DIM, EMBED_DIM);
        ++kept;
    }
    return kept;
}
#endif
