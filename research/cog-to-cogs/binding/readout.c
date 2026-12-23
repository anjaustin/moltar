/* Reuse the native context, token and state helpers in Moltar's probe. */
#define main decision_probe_main
#include "read.c"
#undef main

static head reads[2][7][B][H];
static int current, index_in_reply, layers, selection;

static bool capture(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && t->op == GGML_OP_FLASH_ATTN_EXT;
    assert(active && layer < B && t->ne[0]==D && t->ne[1]==H);
    head buf[H];
    assert(t->type==GGML_TYPE_F32 && ggml_nbytes(t)==sizeof(buf));
    get(t,buf,sizeof(buf));
    if (layers < 0) memcpy(reads[current][index_in_reply][layer],buf,sizeof(buf));
    else if (layers & (1<<layer)) {
        int wanted = base->cut==5 ? 4 : 15;
        for (int h = 0; h < H; ++h)
            if (!selection || (selection==1)==(h==wanted))
                memcpy(buf[h],reads[1-current][index_in_reply][layer][h],sizeof(head));
        put(t,buf,sizeof(buf));
    }
    ++layer;
    return true;
}

static void save_start(example *x) {
    llama_memory_clear(llama_get_memory(ctx),true);
    const float *v = decode(ctx,x->input,N);
    assert(winner(v)==x->natural[0]);
    v = decode(ctx,x->natural,1);
    assert(winner(v)==x->natural[1] && x->natural[1]==x->input[95]);
    x->bytes = llama_state_seq_get_size(ctx,0);
    x->state = malloc(x->bytes);
    assert(x->state && llama_state_seq_get_data(ctx,x->state,x->bytes,0)==x->bytes);
}

/* 0: whole interval, 1: prior steps only, 2: decision only */
static void trial(int i, int f, int part, int mask, int heads) {
    current = f;
    layers = mask;
    selection = heads;
    base = cases+i;
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(llama_state_seq_set_data(ctx,base->state,base->bytes,0)==base->bytes);
    printf("[%d,%d,%d,%d,%d,[",i,f,part,mask,heads);
    int valid = 1, measured = 0;
    double a = 0,b = 0;
    llama_token input = cases[i^f].natural[1];
    for (int k = 2;; ++k) {
        index_in_reply = k-1;
        layer = 0;
        int decision = k==base->cut;
        active = valid && k<=base->cut && (!part || (part==2)==decision);
        const float *v = decode(ctx,&input,1);
        if (active) assert(layer==B);
        active = 0;
        if (decision && valid) {
            measured = 1;
            a = v[base->low];
            b = v[base->high];
        }
        input = winner(v);
        if (k<base->cut && input!=base->natural[k]) valid = 0;
        if (mask<0) assert(valid);
        printf("%s%d",k==2 ? "" : ",",input);
        if (llama_vocab_is_eog(vocab,input)) { assert(input==7); break; }
        assert(k+N<CTX);
    }
    if (measured) printf("],[%.17g,%.17g]]\n",a,b);
    else puts("],[]]");
}

int main(int argc, char **argv) {
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.cb_eval = capture;
    ctx = llama_init_from_model(model,cp);
    int n;
    assert(ctx && scanf("%d",&n)==1 && n>0 && n<=CASES && !(n%2));
    for (int i = 0; i < n; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high)==3 && (x->cut==5 || x->cut==7));
        for (int k = 0; k < N; ++k) assert(scanf("%d",x->input+k)==1 && (unsigned)x->input[k]<VOCAB);
        for (int k = 0; k < 10; ++k) assert(scanf("%d",x->natural+k)==1 && (unsigned)x->natural[k]<VOCAB);
    }
    for (int i = 0; i < n; ++i) {
        save_start(cases+i);
        for (int f = 0; f < 2; ++f) trial(i,f,0,-1,0);
        for (int f = 0; f < 2; ++f) {
            for (int part = 0; part < 3; ++part) {
                trial(i,f,part,63,0);
                trial(i,f,part,7,0);
                trial(i,f,part,56,0);
                for (int b = 0; b < B; ++b) {
                    trial(i,f,part,1<<b,0);
                    trial(i,f,part,63-(1<<b),0);
                }
            }
            for (int h = 1; h < 3; ++h) trial(i,f,2,32,h);
        }
        free(cases[i].state);
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
