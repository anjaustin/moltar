/* Intervene during prefill. Share the exact types, decoder and winner
 * check from the first probe; make no edits to its frozen source. */
#define main decision_probe_main
#include "read.c"
#undef main

static int mask;
static unsigned changes[B][2];

static bool prefill(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && (t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_FLASH_ATTN_EXT);
    assert(active && layer < B);
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        assert(seen == 2 && t->ne[2] == N);
        assert(t->src[1]->data == cache[0]->data && t->src[2]->data == cache[1]->data);
        layer++;
        seen = 0;
        return true;
    }
    assert(seen < 2 && t->type == GGML_TYPE_F16 && t->ne[0] == D*H/2);
    int value = seen++;
    cache[value] = t;
    row *a = value ? base->block[layer].v : base->block[layer].k;
    row *b = value ? donor->block[layer].v : donor->block[layer].k;
    if (mode == 'n') {
        get(t,a,N*sizeof(row));
        return true;
    }
    row buf[N];
    get(t,buf,sizeof(buf));
    if (!mask) assert(!memcmp(a,buf,sizeof(buf)));
    int pos = base->cut == 5 ? 75 : 77;
    changes[layer][value] = 0;
    for (int k = 0; k < N; ++k) {
        int numeral = k == pos || k == pos+7;
        if (numeral && memcmp(a[k],b[k],sizeof(row))) changes[layer][value]++;
        if (!(mask & (1<<layer))) continue;
        int clock = (k >= 75 && k <= 77) || (k >= 82 && k <= 84);
        int patch = (mode == 'k' && !value && numeral) || (mode == 'v' && value && numeral) ||
            (mode == 'a' && numeral) || (mode == 'c' && clock) || (mode == 'p' && k >= 71) ||
            (mode == 'l' && !value && (k == 71 || k == 79)) || (mode == 'x' && !value && !numeral);
        if (patch) memcpy(buf[k],b[k],sizeof(row));
    }
    if (mask & (1<<layer)) put(t,buf,sizeof(buf));
    return true;
}

static void generate(int i, int j, int bits, char op) {
    base = &cases[i];
    donor = &cases[j];
    mode = op;
    mask = bits;
    llama_memory_clear(llama_get_memory(ctx),true);
    layer = seen = 0;
    active = 1;
    const float *v = decode(ctx,base->input,N);
    active = 0;
    assert(layer == B && !seen);
    printf("[%d,%d,%d,\"%c\",[",i,j,bits,op);
    for (int k = 0;;k++) {
        llama_token id = winner(v);
        if (!bits) assert(k < 10 && id == base->natural[k]);
        printf("%s%d",k ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id == 7); break; }
        assert(k+N < CTX);
        v = decode(ctx,&id,1);
    }
    printf("],[");
    if (!bits && op != 'n')
        for (int k = 0; k < B; ++k)
            printf("%s[%u,%u]",k ? "," : "",changes[k][0],changes[k][1]);
    puts("]]");
}

int main(int argc, char **argv) {
    assert(argc == 2);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model) == 16);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.cb_eval = prefill;
    ctx = llama_init_from_model(model,cp);
    assert(ctx);
    int count;
    assert(scanf("%d",&count) == 1 && count > 0 && count <= CASES && !(count%2));
    for (int i = 0; i < count; ++i) {
        example *x = &cases[i];
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high) == 3);
        assert(x->cut == 5 || x->cut == 7);
        for (int j = 0; j < N; ++j) assert(scanf("%d",x->input+j) == 1 && (unsigned)x->input[j] < VOCAB);
        for (int j = 0; j < 10; ++j) assert(scanf("%d",x->natural+j) == 1 && (unsigned)x->natural[j] < VOCAB);
        generate(i,i,0,'n');
    }
    for (int i = 0; i < count; ++i) {
        int j = i^1;
        for (int k = 0; k < N; ++k)
            assert((cases[i].input[k] != cases[j].input[k]) == (k == 71 || k == 79));
        for (int k = 0; k < 64; ++k) generate(i,j,k,'k');
        for (const char *s = "valxcp"; *s; ++s) generate(i,j,63,*s);
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
