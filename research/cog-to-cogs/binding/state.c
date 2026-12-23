/* Factor the memory read on the first common token after the bus letter. */
#define main decision_probe_main
#include "read.c"
#undef main

enum { CONV = 10, WIDTH = 1024, ALL = (1<<22)-1 };
static row kv[2][2][B];
static float lane[2][CONV][WIDTH][2];
static int conv, mask, side;

static void save_start(example *x) {
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(winner(decode(ctx,x->input,N))==x->natural[0]);
    assert(winner(decode(ctx,x->natural,1))==x->natural[1] && x->natural[1]==x->input[95]);
    x->bytes = llama_state_seq_get_size(ctx,0);
    x->state = malloc(x->bytes);
    assert(x->state && llama_state_seq_get_data(ctx,x->state,x->bytes,0)==x->bytes);
}

static bool history(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && (t->op==GGML_OP_CONCAT || t->op==GGML_OP_SET_ROWS ||
                               t->op==GGML_OP_FLASH_ATTN_EXT);
    assert(active && ggml_is_contiguous(t));
    if (t->op==GGML_OP_CONCAT) {
        float z[WIDTH][3];
        assert(t->ne[0]==3 && t->ne[1]==WIDTH && t->type==GGML_TYPE_F32 &&
               ggml_nbytes(t)==sizeof(z) && conv<CONV);
        get(t,z,sizeof(z));
        const int change = mask>=0 && (mask & (1<<(12+conv)));
        for (int k=0; k<WIDTH; ++k) {
            float *own = lane[side][conv][k];
            if (mask<0) memcpy(own,z[k],2*sizeof(float));
            else {
                assert(!memcmp(own,z[k],2*sizeof(float)));
                assert(!memcmp(own,lane[1-side][conv][k],sizeof(float)));
                if (change) z[k][1] = lane[1-side][conv][k][1];
            }
        }
        if (change) put(t,z,sizeof(z));
        ++conv;
    } else if (t->op==GGML_OP_SET_ROWS) {
        assert(t->type==GGML_TYPE_F16 && t->ne[0]==H/2*D && layer<B && seen<2);
        cache[seen] = t;
        size_t offset = (N+1)*sizeof(row);
        row z;
        ggml_backend_tensor_get(t,z,offset,sizeof(z));
        if (mask<0) memcpy(kv[side][seen][layer],z,sizeof(z));
        else {
            assert(!memcmp(kv[side][seen][layer],z,sizeof(z)));
            if (mask & (1<<(seen*B+layer)))
                ggml_backend_tensor_set(t,kv[1-side][seen][layer],offset,sizeof(z));
        }
        ++seen;
    } else {
        assert(t->op==GGML_OP_FLASH_ATTN_EXT && seen==2 && t->ne[2]==1);
        for (int j=0; j<2; ++j) assert(t->src[j+1]->data==cache[j]->data);
        seen = 0;
        ++layer;
    }
    return true;
}

/* Save only two control continuations at a time. Storage grows to EOG. */
typedef float distribution[VOCAB];
static distribution *scores[2];
static int count[2];

static void exchange(int i, int f, int bits) {
    side = f;
    mask = bits;
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(llama_state_seq_set_data(ctx,base->state,base->bytes,0)==base->bytes);
    llama_token input = cases[i^f].natural[1];
    printf("[%d,%d,%d,[",i,f,bits);
    int exact = 1, decision = -1, valid = 1;
    double a = 0, b = 0;
    int target = bits==0 ? f : 1-f;
    for (int k=2;; ++k) {
        seen = layer = conv = 0;
        active = k==3;
        const float *v = decode(ctx,&input,1);
        if (active) assert(!seen && layer==B && conv==CONV);
        active = 0;
        if (k>=3) {
            int j = k-3;
            if (bits<0) {
                assert(count[f]==j);
                scores[f] = realloc(scores[f],sizeof(distribution)*(j+1));
                assert(scores[f]);
                memcpy(scores[f][j],v,sizeof(distribution));
                ++count[f];
            } else {
                int equal = j<count[target] && !memcmp(scores[target][j],v,sizeof(distribution));
                exact &= equal;
                if (k==base->cut && valid) decision = equal;
            }
        }
        if (k==base->cut && valid) {
            a = v[base->low];
            b = v[base->high];
        }
        input = winner(v);
        if (k==2) assert(input==6977 && input==base->natural[k]);
        if (k<base->cut && input!=base->natural[k]) valid = 0;
        printf("%s%d",k==2 ? "" : ",",input);
        if (llama_vocab_is_eog(vocab,input)) {
            assert(input==7);
            if (bits>=0) exact &= count[target]==k-2;
            break;
        }
        assert(k+N<CTX);
    }
    if (!bits || bits==ALL) assert(exact && decision==1);
    printf("],[%.17g,%.17g],%d,%d]\n",a,b,decision,bits<0 ? -1 : exact);
}

int main(int argc, char **argv) {
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==WIDTH);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.cb_eval = history;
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
        save_start(base);
        for (int f=0; f<2; ++f) exchange(i,f,-1);
        for (int f=0; f<2; ++f) {
            for (int m=0; m<8; ++m)
                exchange(i,f,((m&1)?63:0) | ((m&2)?4032:0) | ((m&4)?ALL-4095:0));
            for (int j=0; j<16; ++j) {
                int bit = j<6 ? 65<<j : 1<<(j+6);
                exchange(i,f,bit);
                exchange(i,f,ALL-bit);
            }
            exchange(i,f,4);
            exchange(i,f,256);
        }
        for (int f=0; f<2; ++f) {
            free(scores[f]);
            scores[f] = NULL;
            count[f] = 0;
        }
        free(base->state);
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
