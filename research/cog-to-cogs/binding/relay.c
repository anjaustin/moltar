#define main decision_probe_main
#include "read.c"
#undef main

/* At the selected block the two passes differ only in the letter supplied
 * to decode. Save all sixteen head outputs for each aligned input step. */
static head state[2][5][H];
static int feedback, time_index, steps, heads;

static bool relay(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && t->op==GGML_OP_FLASH_ATTN_EXT;
    assert(active && layer<B && t->ne[0]==D && t->ne[1]==H);
    if (layer++!=2) return true; /* attention blocks 2,5,8,10,12,14 */
    head buf[H];
    assert(t->type==GGML_TYPE_F32 && ggml_nbytes(t)==sizeof(buf));
    assert(time_index>=0 && time_index<5);
    if (steps<0) get(t,state[feedback][time_index],sizeof(buf));
    else if (steps & (1<<time_index)) {
        get(t,buf,sizeof(buf));
        for (int h=0; h<H; ++h)
            if (heads & (1<<h)) memcpy(buf[h],state[1-feedback][time_index][h],sizeof(head));
        put(t,buf,sizeof(buf));
    }
    return true;
}

static void test(int i, int f, int m, int h) {
    feedback = f;
    steps = m;
    heads = h;
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(llama_state_seq_set_data(ctx,base->state,base->bytes,0)==base->bytes);
    printf("[%d,%d,%d,%d,[",i,f,m,h);
    llama_token input = cases[i^f].natural[1];
    int valid = 1, measured = 0;
    double a = 0,b = 0;
    for (int k=2;;++k) {
        time_index = k-2;
        layer = 0;
        active = valid && k<base->cut;
        const float *v = decode(ctx,&input,1);
        if (active) assert(layer==B);
        active = 0;
        if (k==base->cut && valid) {
            measured = 1;
            a = v[base->low];
            b = v[base->high];
        }
        input = winner(v);
        if (k<base->cut && input!=base->natural[k]) valid = 0;
        if (m<0) assert(valid);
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
    cp.cb_eval = relay;
    ctx = llama_init_from_model(model,cp);
    int n;
    assert(ctx && scanf("%d",&n)==1 && n>0 && n<=CASES && !(n%2));
    for (int i=0; i<n; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high)==3 && (x->cut==5 || x->cut==7));
        for (int k=0; k<N; ++k) assert(scanf("%d",x->input+k)==1 && (unsigned)x->input[k]<VOCAB);
        for (int k=0; k<10; ++k) assert(scanf("%d",x->natural+k)==1 && (unsigned)x->natural[k]<VOCAB);
    }
    for (int i=0; i<n; ++i) {
        base = cases+i;
        llama_memory_clear(llama_get_memory(ctx),true);
        assert(winner(decode(ctx,base->input,N))==base->natural[0]);
        assert(winner(decode(ctx,base->natural,1))==base->natural[1]);
        base->bytes = llama_state_seq_get_size(ctx,0);
        base->state = malloc(base->bytes);
        assert(base->state && llama_state_seq_get_data(ctx,base->state,base->bytes,0)==base->bytes);
        for (int f=0; f<2; ++f) test(i,f,-1,0);
        int all = (1<<(base->cut-2))-1;
        for (int f=0; f<2; ++f) {
            test(i,f,all,65535);
            for (int t=0; t<base->cut-2; ++t) {
                test(i,f,1<<t,65535);
                test(i,f,all-(1<<t),65535);
            }
            for (int h=0; h<H; ++h) {
                test(i,f,all,1<<h);
                test(i,f,all,65535-(1<<h));
            }
        }
        free(base->state);
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
