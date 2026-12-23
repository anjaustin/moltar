/* Moltar diagnostic at the boundary between sampling and feedback. */
#define main decision_probe_main
#include "read.c"
#undef main

static int left, right, mask, position;
static row saved[CASES][B][2][19];
static int subject;

static bool capture(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && (t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_FLASH_ATTN_EXT);
    assert(layer < B);
    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        assert(seen == 2 && t->ne[2] == 1);
        for (int j = 0; j < 2; ++j) assert(t->src[j+1]->data == cache[j]->data);
        ++layer;
        seen = 0;
        return true;
    }
    assert(seen < 2 && t->type == GGML_TYPE_F16 && t->ne[0] == D*H/2 && ggml_is_contiguous(t));
    cache[seen] = t;
    row *past = saved[subject][layer][seen];
    row buf[19];
    ggml_backend_tensor_get(t,buf,95*sizeof(row),sizeof(buf));
    if (mask < 0) memcpy(past,buf,sizeof(buf));
    else {
        assert(!memcmp(past,buf,sizeof(buf)));
        if (mask & (1<<layer))
            ggml_backend_tensor_set(t,saved[subject^1][layer][seen]+left,
                                    (95+left)*sizeof(row),(right-left)*sizeof(row));
    }
    ++seen;
    return true;
}

static const float *step(llama_token id, int k) {
    layer = seen = 0;
    active = k == position;
    const float *v = decode(ctx,&id,1);
    if (active) assert(layer == B && !seen);
    active = 0;
    return v;
}

static void trial(int i, int q, int feedback, int m, int lo, int hi, int late) {
    subject = i^q;
    example *x = cases+subject;
    mask = m;
    left = lo;
    right = hi;
    position = late ? x->cut-1 : 1;
    llama_memory_clear(llama_get_memory(ctx),true);
    if (m < 0) {
        const float *v = decode(ctx,x->input,N);
        assert(winner(v) == x->natural[0]);
        v = decode(ctx,x->natural,1);
        assert(winner(v) == x->natural[1] && x->natural[1] == x->input[95]);
        x->bytes = llama_state_seq_get_size(ctx,0);
        x->state = malloc(x->bytes);
        assert(x->state && llama_state_seq_get_data(ctx,x->state,x->bytes,0) == x->bytes);
    } else assert(llama_state_seq_set_data(ctx,x->state,x->bytes,0) == x->bytes);
    int control = !m && q == feedback;
    llama_token input = cases[i^feedback].natural[1];
    printf("[%d,%d,%d,%d,%d,%d,%d,[",i,q,feedback,m,lo,hi,late);
    double a = 0,b = 0;
    int measured = 0;
    for (int k = 2;; ++k) {
        const float *v = step(input,k-1);
        if (k == x->cut) {
            if (m < 0) memcpy(x->scores,v,sizeof(x->scores));
            if (control) assert(!memcmp(x->scores,v,sizeof(x->scores)));
            measured = 1;
            a = v[x->low];
            b = v[x->high];
        }
        input = winner(v);
        if (m < 0 || control) assert(k < 10 && input == x->natural[k]);
        printf("%s%d",k == 2 ? "" : ",",input);
        if (llama_vocab_is_eog(vocab,input)) { assert(input == 7); break; }
        assert(k+N < CTX);
    }
    if (measured) printf("],[%.17g,%.17g]]\n",a,b);
    else puts("],[]]");
}

int main(int argc, char **argv) {
    assert(argc == 2);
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
        trial(i,0,0,-1,0,0,0);
    }
    for (int i = 0; i < n; ++i) {
        for (int q = 0; q < 2; ++q)
            for (int f = 0; f < 2; ++f) trial(i,q,f,0,0,0,0);
        trial(i,0,0,63,0,19,0);
        trial(i,0,0,63,0,19,1);
        trial(i,0,0,63,0,1,0);
        trial(i,0,0,63,1,5,0);
        trial(i,0,0,63,0,5,0);
        trial(i,0,0,63,5,19,0);
        for (int b = 0; b < B; ++b) {
            trial(i,0,0,1<<b,0,19,0);
            trial(i,0,0,63-(1<<b),0,19,0);
        }
        assert(!fflush(stdout));
    }
    for (int i = 0; i < n; ++i) free(cases[i].state);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
