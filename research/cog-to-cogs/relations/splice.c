/* Study 21. Private CPU replay only. Keep the natural generation path intact
 * after exchanging positions at the input of the first attention block. */
#include "llama.h"
#include "ggml-backend.h"
#include <assert.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { WIDTH=1024, CTX=3072, VOCAB=65536, ROWS=5 };
typedef float vector[WIDTH];
typedef struct {
    vector state[2][CTX];
    int n, offset, side, mask, visited, additions, active;
} probe;
typedef struct {
    float scores[VOCAB];
    llama_token ids[CTX+1];
    int size;
} result;

static uint64_t now(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static bool hook(struct ggml_tensor *t, bool ask, void *data) {
    probe *p = data;
    if (ask) return p->active && !p->visited && t->op == GGML_OP_ADD;
    assert(p->active && !p->visited && t->op == GGML_OP_ADD);
    if (++p->additions < 4) return true;
    assert(t->src[1]->op == GGML_OP_MUL_MAT);
    assert(!strcmp(ggml_get_name(t->src[1]->src[0]), "blk.1.ffn_down.weight"));
    assert(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
    assert(t->ne[0] == WIDTH && ggml_nelements(t) == p->n * WIDTH);
    if (p->mask < 0) {
        ggml_backend_tensor_get(t, p->state[p->side], 0, ggml_nbytes(t));
    } else {
        vector patch[ROWS], old[ROWS];
        size_t start = (size_t)p->offset * sizeof(vector);
        ggml_backend_tensor_get(t, old, start, sizeof(old));
        assert(!memcmp(old, &p->state[p->side][p->offset], sizeof(old)));
        for (int i = 0; i < ROWS; i++)
            memcpy(patch[i], p->state[(p->mask >> i) & 1][p->offset+i], sizeof(vector));
        ggml_backend_tensor_set(t, patch, start, sizeof(patch));
        ggml_backend_tensor_get(t, old, start, sizeof(old));
        assert(!memcmp(patch, old, sizeof(old)));
    }
    p->visited = 1;
    return true;
}

static int best(const float *v) {
    int b = 0;
    for (int j = 0; j < VOCAB; ++j) {
        assert(isfinite(v[j]));
        if (v[j] > v[b]) b = j;
    }
    return b;
}

static void generate(struct llama_context *ctx, probe *p, int side, int mask,
                     llama_token *ids, result *out, const struct llama_vocab *vocab) {
    llama_memory_clear(llama_get_memory(ctx), true);
    p->side = side;
    p->mask = mask;
    p->additions = p->visited = 0;
    p->active = 1;
    assert(!llama_decode(ctx, llama_batch_get_one(ids, p->n)));
    const float *logits = llama_get_logits_ith(ctx, -1);
    assert(logits && p->visited && p->additions == 4);
    p->active = 0;
    memcpy(out->scores, logits, sizeof(out->scores));
    out->size = 0;
    for (;;) {
        llama_token id = best(logits);
        out->ids[out->size++] = id;
        if (llama_vocab_is_eog(vocab, id)) break;
        assert(out->size + p->n <= CTX);
        assert(!llama_decode(ctx, llama_batch_get_one(&id, 1)));
        logits = llama_get_logits_ith(ctx, -1);
        assert(logits);
    }
}

static void equal(const result *a, const result *b) {
    assert(!memcmp(a->scores, b->scores, sizeof(a->scores)));
    assert(a->size == b->size && !memcmp(a->ids, b->ids, a->size * sizeof(llama_token)));
}

static void emit(const result *r, const struct llama_vocab *v, int side, int mask, uint64_t elapsed) {
    printf("{\"side\":%d,\"mask\":%d,\"ns\":%" PRIu64 ",\"K\":%.17g,\"M\":%.17g,\"ids\":[",
           side, mask, elapsed, (double)r->scores[552], (double)r->scores[554]);
    for (int i = 0; i < r->size; i++) printf("%s%d", i ? "," : "", r->ids[i]);
    printf("],\"text\":\"");
    for (int i = 0; i+1 < r->size; i++) {
        char token[65536];
        int n = llama_token_to_piece(v, r->ids[i], token, sizeof(token), 0, true);
        assert(n >= 0 && n <= (int)sizeof(token));
        for (int j = 0; j < n; j++) printf("%02x", (unsigned char)token[j]);
    }
    puts("\"}");
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    assert(model && llama_model_n_layer(model) == 16 && llama_model_n_embd(model) == WIDTH);
    const struct llama_vocab *v = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(v) == VOCAB);
    probe *p = calloc(1, sizeof(*p));
    result *original = calloc(2, sizeof(*original)), *runs = calloc(33, sizeof(*runs));
    assert(p && original && runs);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.embeddings = false;
    struct llama_context *plain = llama_init_from_model(model, cp);
    cp.cb_eval = hook;
    cp.cb_eval_user_data = p;
    struct llama_context *watch = llama_init_from_model(model, cp);
    FILE *states = fopen(argv[2], "wbx");
    assert(plain && watch && states);
    llama_token ids[2][CTX];
    while (scanf("%d", &p->n) == 1) {
        if (p->n < 8 || p->n >= CTX || scanf("%d", &p->offset) != 1 ||
            p->offset < 0 || p->offset > p->n-8) return 2;
        for (int side = 0; side < 2; side++) {
            for (int j = 0; j < p->n; j++) {
                if (scanf("%d", &ids[side][j]) != 1 || ids[side][j] < 0 || ids[side][j] >= VOCAB) return 2;
                if (side) assert((ids[0][j] != ids[1][j]) == (j == p->offset));
            }
            llama_memory_clear(llama_get_memory(plain), true);
            assert(!llama_decode(plain, llama_batch_get_one(ids[side], p->n)));
            const float *a = llama_get_logits_ith(plain, -1);
            uint64_t start = now();
            generate(watch, p, side, -1, ids[side], &original[side], v);
            uint64_t elapsed = now() - start;
            assert(a && !memcmp(a, original[side].scores, sizeof(original[side].scores)));
            assert(fwrite(&p->state[side][p->offset], sizeof(vector), ROWS, states) == ROWS);
            emit(&original[side], v, side, -1, elapsed);
        }
        for (int j = 0; j < p->n; j++) {
            int diff = memcmp(p->state[0][j], p->state[1][j], sizeof(vector)) != 0;
            assert(diff == (j >= p->offset && j < p->offset + ROWS));
        }
        for (int side = 0; side < 2; side++) for (int m = 0; m < 32; m++) {
            if (side && m > 1 && m < 30) continue;
            result *out = &runs[side ? 32 : m];
            uint64_t start = now();
            generate(watch, p, side, m, ids[side], out, v);
            uint64_t elapsed = now() - start;
            if (side) equal(out, &runs[m]);
            if (m == 0 || m == 31) equal(out, &original[m == 31]);
            emit(out, v, side, m, elapsed);
        }
        assert(!fflush(stdout));
    }
    free(original);
    free(runs);
    free(p);
    llama_free(watch);
    llama_free(plain);
    llama_model_free(model);
    llama_backend_free();
    return !feof(stdin) || ferror(stdin) || fclose(states) || fflush(stdout);
}
