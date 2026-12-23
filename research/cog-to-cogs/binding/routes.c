/* Hold fixed one record's cached keys and values while exchanging the
 * other. Reuse only the types and backend helpers of the decision probe. */
#define main decision_probe_main
#include "read.c"
#undef main

static int mask, second;

/* '0' is the base, '1' the donor. '-' leaves the newly computed row. */
static char origin(int k, int value) {
    int a = k < 66, b = !a && k < 86;
    int at = base->cut == 5 ? 75 : 77;
    switch (mode) {
    case '0': return a || b ? '0' : '-';
    case '1': return a ? '1' : b ? '0' : '-';
    case '2': return a ? '0' : b ? '1' : '-';
    case '3': return a || b ? '1' : '-';
    case 'a': return a ? '1' : '-';
    case 'b': return b ? '1' : '-';
    case 'k': return a && !value ? '1' : '-';
    case 'v': return a && value ? '1' : '-';
    case 'K': return b && !value ? '1' : '-';
    case 'V': return b && value ? '1' : '-';
    case 'l': return k == 53 || k == second ? '1' : '-';
    case 'x': return a && k != 53 && k != second ? '1' : '-';
    case 'd': case 'e': case 'f':
        if (k != at && k != at+7) return '-';
        return mode == 'd' || (mode == 'f') == value ? '1' : '-';
    default: abort();
    }
}

static bool capture(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && (t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_FLASH_ATTN_EXT);
    assert(active && layer < B);
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        assert(seen == 2 && t->ne[2] == N);
        for (int j = 0; j < 2; ++j) assert(t->src[j+1]->data == cache[j]->data);
        layer++;
        seen = 0;
        return true;
    }
    assert(seen < 2 && t->type == GGML_TYPE_F16 && t->ne[0] == D*H/2);
    int value = seen++;
    cache[value] = t;
    row *a = value ? base->block[layer].v : base->block[layer].k;
    row *b = value ? donor->block[layer].v : donor->block[layer].k;
    if (mode == 'n') get(t,a,N*sizeof(row));
    else if (mask & (1<<layer)) {
        row buf[N];
        get(t,buf,sizeof(buf));
        if (mode == '0') assert(!memcmp(a,buf,sizeof(buf)));
        for (int k = 0; k < N; ++k) {
            char source = origin(k,value);
            if (source != '-') memcpy(buf[k],source == '1' ? b[k] : a[k],sizeof(row));
        }
        put(t,buf,sizeof(buf));
    }
    return true;
}

static void answer(int i, char op, int m) {
    base = cases+i;
    donor = cases+(i^1);
    mode = op;
    mask = m;
    llama_memory_clear(llama_get_memory(ctx),true);
    layer = seen = 0;
    active = 1;
    const float *v = decode(ctx,base->input,N);
    active = 0;
    assert(layer == B && !seen);
    printf("[%d,\"%c\",%d,[",i,op,m);
    double lo = 0, hi = 0;
    int measured = 0;
    for (int k = 0;;k++) {
        llama_token id = winner(v);
        if (op == 'n' || op == '0') assert(k < 10 && id == base->natural[k]);
        if (k == base->cut) {
            lo = v[base->low];
            hi = v[base->high];
            measured = 1;
        }
        printf("%s%d",k ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id == 7); break; }
        assert(k+N < CTX);
        v = decode(ctx,&id,1);
    }
    if (measured) printf("],[%.17g,%.17g]]\n",lo,hi);
    else puts("],[]]");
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
    cp.cb_eval = capture;
    ctx = llama_init_from_model(model,cp);
    assert(ctx);
    int count;
    assert(scanf("%d",&count) == 1 && count > 0 && count <= CASES && !(count%2));
    for (int i = 0; i < count; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high) == 3 && (x->cut == 5 || x->cut == 7));
        for (int j = 0; j < N; ++j) assert(scanf("%d",x->input+j) == 1 && (unsigned)x->input[j] < VOCAB);
        for (int j = 0; j < 10; ++j) assert(scanf("%d",x->natural+j) == 1 && (unsigned)x->natural[j] < VOCAB);
        answer(i,'n',0);
    }
    for (int i = 0; i < count; ++i) {
        second = cases[i].input[60] == cases[i^1].input[60] ? 61 : 60;
        for (int k = 0; k < N; ++k)
            assert((cases[i].input[k] != cases[i^1].input[k]) == (k == 53 || k == second));
        for (const char *s = "0123abkvKVlxdef"; *s; ++s) answer(i,*s,63);
        for (int k = 0; k < B; ++k)
            for (const char *s = "ab"; *s; ++s) {
                answer(i,*s,1<<k);
                answer(i,*s,63-(1<<k));
            }
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
