#ifndef MOLTAR_NATIVE_ENCODER_H
#define MOLTAR_NATIVE_ENCODER_H

#include "llama.h"
#include "ggml-backend.h"
#include "../evidence/moltar_evidence.h"

typedef struct {
    struct llama_model *model;
    struct llama_context *ctx;
    const struct llama_vocab *vocab;
    llama_token mask[32], pad;
    uint64_t identity;
    int query_start, query_end;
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

/* Pinned CPU LFM2: the logits and dense_2 projections are siblings. The
 * encoder reads only dense_2. GGML visits the graph before dispatching it
 * and skips nodes without COMPUTE. Restrict that optimization to the exact
 * unused output, never the shared embedding weights or hidden states.
 * libllama still copies the logits buffer, so initialize it after the batch
 * (when earlier scratch users are finished), then restore the graph flag. */
static bool embedding_only(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (!ask) {
        ggml_set_zero(t);
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;
        return true;
    }
    if (t->op != GGML_OP_MUL_MAT || t->type != GGML_TYPE_F32 ||
        !(t->flags & GGML_TENSOR_FLAG_OUTPUT) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        strcmp(t->name, "result_output") || t->ne[0] != 64402 || t->ne[1] < 1 ||
        t->ne[1] > MAX_ROWS || !ggml_is_matrix(t) || !ggml_is_contiguous(t) || t->view_src ||
        !t->src[0] || t->src[0]->type != GGML_TYPE_Q6_K || t->src[0]->ne[0] != 1024 ||
        t->src[0]->ne[1] != t->ne[0] || !ggml_is_matrix(t->src[0]) ||
        strcmp(t->src[0]->name, "token_embd.weight") || !t->src[1] ||
        t->src[1]->ne[0] != 1024 || t->src[1]->ne[1] != t->ne[1] ||
        t->src[1]->type != GGML_TYPE_F32 || !ggml_is_matrix(t->src[1]) ||
        strcmp(t->src[1]->name, "result_embd_pooled") ||
        !t->buffer || ggml_backend_buffer_get_type(t->buffer) != ggml_backend_cpu_buffer_type())
        return false;
    t->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
    return true;
}

/* One model and context per worker or input file. */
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
    if (e->identity == mev_encoder_id() && (mp.n_gpu_layers == 0 || !llama_supports_gpu_offload()))
        cp.cb_eval = embedding_only;
    e->ctx = llama_init_from_model(e->model, cp);
    return e->ctx ? 0 : -1;
}

static int encode_input(encoder *e, const char *input, int query, int8_t *out) {
    llama_token ids[MAX_INPUT_BYTES+8];
    int count = llama_tokenize(e->vocab, input, (int)strlen(input), ids, MAX_INPUT_BYTES+8, true, true);
    if (count < 1) return -1;
    if (!query && count > MAX_ROWS) return ENCODE_TOO_LONG;
    if (query) {
        e->query_end = count;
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

/* Only use the question, excluding the tag, padding and instructions after
 * '?'. Keep the original 32 rows intact for retrieval. A truncated question
 * or an ambiguous multi-question input is outside the experiment. */
static inline int question_rows(encoder *e, const char *text) {
    llama_token ids[MAX_INPUT_BYTES + 8];
    e->query_start = llama_tokenize(e->vocab, "[Q]", 3, ids, MAX_INPUT_BYTES+8, true, true);
    if (e->query_start < 1) return 0;
    const char *end = strchr(text, '?');
    int n = e->query_end;
    if (end) {
        if (strchr(end+1, '?') || end-text > MAX_INPUT_BYTES) return 0;
        char input[MAX_INPUT_BYTES+5] = "[Q] ";
        memcpy(input+4, text, end-text);
        n = llama_tokenize(e->vocab, input, (int)(end-text)+4, ids, MAX_INPUT_BYTES+8, true, true);
    }
    return n > e->query_start && n <= e->query_end && n <= COLBERT_MAX_QTOKENS ?
           n - e->query_start : 0;
}
#endif
