/* Standalone CPU diagnostic. Patch a single attention read, then let
 * the original decoder finish. Never edit the model or the library. */
#include "llama.h"
#include "ggml-backend.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CASES=64, CTX=3072, N=113, POS=120, H=16, D=64, B=6, VOCAB=65536 };
typedef float head[D];
typedef ggml_fp16_t row[H/2][D];
typedef struct {
    head q[H], out[H];
    row k[POS], v[POS];
} readout;
typedef struct {
    readout block[B];
    llama_token input[N], natural[10];
    int n, cut, low, high;
    float scores[VOCAB];
    uint8_t *state;
    size_t bytes;
} example;
static example cases[CASES], *base, *donor;
static struct llama_context *ctx;
static const struct llama_vocab *vocab;
static struct ggml_tensor *cache[2], *query;
static int active, layer, focus, which, seen;
static char mode;

static void get(struct ggml_tensor *t, void *data, size_t size) {
    assert(ggml_is_contiguous(t) && ggml_nbytes(t) >= size);
    ggml_backend_tensor_get(t, data, 0, size);
}

static void put(struct ggml_tensor *t, const void *data, size_t size) {
    ggml_backend_tensor_set(t, data, 0, size);
}

static void operand(struct ggml_tensor *t, int value, readout *a, readout *b) {
    size_t bytes = (size_t)base->n*sizeof(row);
    row *orig = value ? a->v : a->k, *other = value ? b->v : b->k;
    assert(t->type == GGML_TYPE_F16 && t->ne[0] == H/2*D);
    cache[value] = t;
    if (mode == 'n') {
        get(t, orig, bytes);
        return;
    }
    if (layer != focus || !strchr(value ? "avw" : "akclx", mode)) return;
    row copy[POS];
    get(t, copy, bytes);
    assert(!memcmp(copy, orig, bytes));
    int pos = base->cut == 5 ? 75 : 77;
    for (int j = 0; j < base->n; ++j) {
        int numeral = j == pos || j == pos+7;
        if ((mode == 'c' || mode == 'w') && !numeral) continue;
        if (mode == 'x' && numeral) continue;
        if (mode == 'l' && j != 71 && j != 79) continue;
        memcpy(copy[j][which/2], other[j][which/2], sizeof(copy[j][0]));
    }
    put(t, copy, bytes);
}

static bool observe(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && (t->op == GGML_OP_FLASH_ATTN_EXT || t->op == GGML_OP_SET_ROWS ||
                              (t->op == GGML_OP_ROPE && ggml_nelements(t) == H*D));
    assert(active && layer < B);
    readout *a = base->block+layer, *b = donor->block+layer;
    if (t->op == GGML_OP_ROPE) {
        assert(!seen && t->type == GGML_TYPE_F32);
        query = t;
        if (mode == 'n') get(t, a->q, sizeof(a->q));
        if (layer == focus && (mode == 'q' || mode == 'a')) {
            head copy[H];
            get(t, copy, sizeof(copy));
            assert(!memcmp(copy, a->q, sizeof(copy)));
            memcpy(copy[which], b->q[which], sizeof(head));
            put(t, copy, sizeof(copy));
        }
        ++seen;
    } else if (t->op == GGML_OP_SET_ROWS) {
        assert(seen == 1 || seen == 2);
        operand(t, seen-1, a, b);
        ++seen;
    } else {
        assert(seen == 3 && t->op == GGML_OP_FLASH_ATTN_EXT);
        assert(t->ne[0] == D && t->ne[1] == H && ggml_nbytes(t) == sizeof(a->out));
        assert(t->src[0]->data == query->data);
        for (int j = 0; j < 2; ++j) {
            assert(t->src[j+1]->data == cache[j]->data);
            assert(t->src[j+1]->nb[1] == sizeof(row) && t->src[j+1]->nb[2] == D*sizeof(ggml_fp16_t));
        }
        if (mode == 'n') get(t, a->out, sizeof(a->out));
        if (layer == focus) {
            head result[H];
            get(t, result, sizeof(result));
            if (mode == 'b') put(t, b->out, sizeof(result));
            else {
                if (mode == 'a') assert(!memcmp(result[which], b->out[which], sizeof(head)));
                if (mode == 'h') memcpy(result[which], b->out[which], sizeof(head));
                /* Each pair of query heads shares a KV head. Isolate just one. */
                for (int j = 0; j < H; j++) {
                    if (j == which) continue;
                    if (j/2 != which/2) assert(!memcmp(result[j], a->out[j], sizeof(head)));
                    memcpy(result[j], a->out[j], sizeof(head));
                }
                put(t, result, sizeof(result));
                put(cache[0], a->k, base->n*sizeof(row));
                put(cache[1], a->v, base->n*sizeof(row));
            }
        }
        ++layer;
        seen = 0;
    }
    return true;
}

static int winner(const float *v) {
    assert(v);
    int best = 0;
    for (int i = 0; i < VOCAB; ++i) {
        assert(isfinite(v[i]));
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static const float *decode(struct llama_context *c, llama_token *ids, int n) {
    assert(!llama_decode(c, llama_batch_get_one(ids, n)));
    return llama_get_logits_ith(c, -1);
}

static const float *prefix(struct llama_context *c, example *x) {
    llama_memory_clear(llama_get_memory(c), true);
    const float *v = decode(c, x->input, N);
    for (int j = 0; j < x->cut; ++j) {
        assert(winner(v) == x->natural[j]);
        if (j+1 < x->cut) v = decode(c, x->natural+j, 1);
    }
    return v;
}

static void run(int i, int j, int block, int h, char op) {
    static float swapped[VOCAB];
    static int last_i, last_j, last_h, last_b;
    assert(i >= 0 && i < CASES && j >= 0 && j < CASES);
    base = cases+i;
    donor = cases+j;
    assert(base->n == donor->n && block >= -1 && block < B && h >= 0 && h < H);
    focus = block;
    which = h;
    mode = op;
    if (op != 'n') {
        llama_memory_clear(llama_get_memory(ctx), true);
        assert(llama_state_seq_set_data(ctx, base->state, base->bytes, 0) == base->bytes);
    }
    layer = seen = 0;
    active = 1;
    const float *v = decode(ctx, base->natural+base->cut-1, 1);
    active = 0;
    assert(layer == B && !seen);
    if (op == 'n' || op == 'r') assert(!memcmp(base->scores, v, sizeof(base->scores)));
    if (op == 'h') {
        memcpy(swapped, v, sizeof(swapped));
        last_i = i; last_j = j; last_h = h; last_b = block;
    }
    if (op == 'a') {
        assert(i == last_i && j == last_j && h == last_h && block == last_b);
        assert(!memcmp(v, swapped, sizeof(swapped)));
    }
    printf("[%d,%d,%d,%d,\"%c\",%.17g,%.17g,[", i,j,block,h,op,v[base->low],v[base->high]);
    for (int k = base->cut; ; k++) {
        llama_token id = winner(v);
        if (op == 'n' || op == 'r') assert(k < 10 && id == base->natural[k]);
        printf("%s%d", k == base->cut ? "" : ",", id);
        if (llama_vocab_is_eog(vocab, id)) { assert(id == 7); break; }
        assert(k+N < CTX);
        v = decode(ctx, &id, 1);
    }
    puts("]]");
    assert(!fflush(stdout));
}

int main(int argc, char **argv) {
    assert(argc == 3);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    assert(model && llama_model_n_layer(model) == 16);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    struct llama_context *plain = llama_init_from_model(model, cp);
    cp.cb_eval = observe;
    ctx = llama_init_from_model(model, cp);
    assert(ctx && plain);
    int count;
    assert(scanf("%d", &count) == 1 && count > 0 && count <= CASES);
    for (int i = 0; i < count; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d", &x->cut, &x->low, &x->high) == 3);
        assert((x->cut == 5 || x->cut == 7) && (unsigned)x->low < VOCAB && (unsigned)x->high < VOCAB);
        x->n = N+x->cut;
        for (int j = 0; j < N; j++) assert(scanf("%d", x->input+j) == 1 && (unsigned)x->input[j] < VOCAB);
        for (int j = 0; j < 10; j++) assert(scanf("%d", x->natural+j) == 1 && (unsigned)x->natural[j] < VOCAB);
        prefix(plain, x);
        const float *v = decode(plain, x->natural+x->cut-1, 1);
        memcpy(x->scores, v, sizeof(x->scores));
        for (int k = x->cut; k < 10; ++k) {
            assert(winner(v) == x->natural[k]);
            if (k != 9) v = decode(plain, x->natural+k, 1);
        }
        prefix(ctx, x);
        x->bytes = llama_state_seq_get_size(ctx, 0);
        x->state = malloc(x->bytes);
        assert(x->state && llama_state_seq_get_data(ctx, x->state, x->bytes, 0) == x->bytes);
        run(i,i,-1,0,'n');
        run(i,i,-1,0,'r');
    }
    FILE *out = fopen(argv[2], "wbx");
    assert(out);
    int i,j,b,h;
    char op;
    while (scanf("%d%d%d%d %c", &i,&j,&b,&h,&op) == 5) {
        assert(i >= 0 && i < count && j >= 0 && j < count && b >= 0 && b < B && h >= 0 && h < H);
        if (op == 'd') {
            readout *a = cases[i].block+b;
            assert(fwrite(a->q[h], sizeof(head), 1, out) == 1);
            for (int k = 0; k < cases[i].n; ++k) {
                assert(fwrite(a->k[k][h/2], sizeof(ggml_fp16_t), D, out) == D);
                assert(fwrite(a->v[k][h/2], sizeof(ggml_fp16_t), D, out) == D);
            }
            assert(fwrite(a->out[h], sizeof(head), 1, out) == 1);
        } else {
            assert(strchr("bhakvqlcxw", op));
            run(i,j,b,h,op);
        }
    }
    assert(feof(stdin) && !ferror(stdin) && !fclose(out));
    for (int k = 0; k < count; k++) free(cases[k].state);
    llama_free(plain);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
