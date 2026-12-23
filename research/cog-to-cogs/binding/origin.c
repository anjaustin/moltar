#define main decision_probe_main
#include "read.c"
#undef main

typedef float vector[1024];
typedef ggml_fp16_t pair[2][D];
static vector span[CASES][2][5], original[N];
static pair keys;
static int index0, mask0, add, writes;

static bool observe_start(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && ((add < 4 && t->op == GGML_OP_ADD) || t->op == GGML_OP_SET_ROWS);
    if (t->op == GGML_OP_SET_ROWS) {
        assert(add == 4 && writes < 12);
        if (++writes == 11) {
            int hour = cases[index0].cut == 5, pos = hour ? 75 : 77, kv = hour ? 2 : 7;
            assert(t->type == GGML_TYPE_F16 && t->ne[0] == H/2*D && ggml_is_contiguous(t));
            for (int j = 0; j < 2; j++) {
                size_t offset = (pos+j*7)*sizeof(row)+kv*sizeof(keys[j]);
                ggml_backend_tensor_get(t,keys[j],offset,sizeof(keys[j]));
            }
        }
        return true;
    }
    assert(t->op == GGML_OP_ADD && !writes);
    if (++add < 4) return true;
    assert(t->type == GGML_TYPE_F32 && ggml_nbytes(t) == sizeof(original));
    assert(t->src[1]->op == GGML_OP_MUL_MAT);
    assert(!strcmp(ggml_get_name(t->src[1]->src[0]),"blk.1.ffn_down.weight"));
    vector rows[N];
    get(t,rows,sizeof(rows));
    if (mask0 < 0) {
        if (index0%2 == 0) memcpy(original,rows,sizeof(rows));
        else for (int k = 0; k < N; ++k) {
            int diff = (k >= 71 && k <= 75) || (k >= 79 && k <= 83);
            assert(!!memcmp(original[k],rows[k],sizeof(vector)) == diff);
        }
        for (int j = 0; j < 2; ++j) memcpy(span[index0][j],rows+71+8*j,sizeof(span[0][0]));
        return true;
    }
    for (int j = 0; j < 2; ++j) {
        assert(!memcmp(span[index0][j],rows+71+8*j,sizeof(span[0][0])));
        for (int k = 0; k < 5; ++k) {
            int side = mask0 >= 32 ? mask0-32 == j : (mask0>>k)&1;
            memcpy(rows[71+8*j+k],span[(index0&~1)+side][j][k],sizeof(vector));
        }
    }
    put(t,rows,sizeof(rows));
    return true;
}

static void test(int i, int m, FILE *file) {
    index0 = i;
    mask0 = m;
    add = writes = 0;
    llama_memory_clear(llama_get_memory(ctx),true);
    active = 1;
    const float *v = decode(ctx,cases[i].input,N);
    active = 0;
    assert(add == 4 && writes == 12);
    assert(fwrite(keys,sizeof(keys),1,file) == 1);
    printf("[%d,%d,[",i,m);
    int expected = m < 0 ? i : m == 0 || m == 31 ? (i&~1)+(m==31) : -1;
    for (int j = 0;; ++j) {
        llama_token id = winner(v);
        if (expected >= 0) assert(j < 10 && id == cases[expected].natural[j]);
        printf("%s%d",j ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id == 7); break; }
        assert(j+N < CTX);
        v = decode(ctx,&id,1);
    }
    puts("]]");
}

int main(int argc, char **argv) {
    assert(argc == 3);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model) == 16 && llama_model_n_embd(model) == 1024);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.cb_eval = observe_start;
    ctx = llama_init_from_model(model,cp);
    FILE *file = fopen(argv[2],"wbx");
    assert(ctx && file);
    int count;
    assert(scanf("%d",&count) == 1 && count > 0 && count <= CASES && !(count%2));
    for (int i = 0; i < count; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high) == 3 && (x->cut == 5 || x->cut == 7));
        for (int j = 0; j < N; ++j) assert(scanf("%d",x->input+j) == 1 && (unsigned)x->input[j] < VOCAB);
        for (int j = 0; j < 10; ++j) assert(scanf("%d",x->natural+j) == 1 && (unsigned)x->natural[j] < VOCAB);
        test(i,-1,file);
    }
    for (int i = 0; i < count; i += 2) {
        for (int m = 0; m < 34; ++m) test(i,m,file);
        for (int m = 0; m < 34; ++m)
            if (m < 2 || m >= 30) test(i+1,m,file);
        assert(!fflush(stdout) && !fflush(file));
    }
    assert(!fclose(file));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
