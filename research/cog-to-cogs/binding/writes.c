/* All cross-position writes of four rows, from the first attention on. */
#define main decision_probe_main
#include "read.c"
#undef main

enum { W=1024, C=8, ALL=(1<<20)-1 };
static const int src[4] = {71,72,79,80};
typedef float vector[W];
typedef ggml_fp16_t keypair[2][D];
typedef struct {
    row kv[2][B][4];
    vector bx[C][4];
    float logits[10][VOCAB];
} outgoing;
static outgoing endpoint[2];
static vector initial[2][4], hidden[N];
static float history[W][N+2];
static keypair numbers;
static int op, side, adds, conv;

static bool crossing(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && ((adds<4 && t->op==GGML_OP_ADD) ||
        t->op==GGML_OP_CONCAT || t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_FLASH_ATTN_EXT);
    assert(active && ggml_is_contiguous(t));
    if (t->op==GGML_OP_ADD) {
        if (++adds<4) return true;
        assert(!strcmp(ggml_get_name(t->src[1]->src[0]),"blk.1.ffn_down.weight"));
        assert(t->type==GGML_TYPE_F32 && ggml_nbytes(t)==sizeof(hidden));
        get(t,hidden,sizeof(hidden));
        for (int j=0; j<4; ++j) {
            float *orig = initial[side][j], *z = hidden[src[j]];
            if (op==-1) memcpy(orig,z,sizeof(vector));
            else assert(!memcmp(orig,z,sizeof(vector)));
            if (op==-2) memcpy(z,initial[1-side][j],sizeof(vector));
        }
        if (op==-2) put(t,hidden,sizeof(hidden));
        return true;
    }
    if (t->op==GGML_OP_CONCAT) {
        if (adds<4) return true;
        assert(conv<C && t->ne[0]==N+2 && t->ne[1]==W && t->type==GGML_TYPE_F32);
        assert(ggml_nbytes(t)==sizeof(history));
        get(t,history,sizeof(history));
        int use = op<0 ? op==-2 : (op>>(12+conv))&1;
        for (int j=0; j<4; ++j) {
            float *v = endpoint[use].bx[conv][j];
            for (int k=0; k<W; ++k) {
                float *a = &history[k][src[j]+2];
                if (op<0) v[k] = *a;
                else *a = v[k];
            }
        }
        if (op>=0) put(t,history,sizeof(history));
        ++conv;
        return true;
    }
    assert(layer<B && adds==4);
    if (t->op==GGML_OP_FLASH_ATTN_EXT) {
        assert(seen==2 && t->ne[2]==N);
        for (int v=0; v<2; ++v) assert(t->src[1+v]->data==cache[v]->data);
        seen = 0;
        ++layer;
        return true;
    }
    assert(t->op==GGML_OP_SET_ROWS && seen<2 && t->type==GGML_TYPE_F16 && t->ne[0]==H/2*D);
    int use = op<0 ? op==-2 : (op>>(layer+seen*B))&1;
    for (int j=0; j<4; ++j) {
        void *v = endpoint[use].kv[seen][layer][j];
        if (op<0) ggml_backend_tensor_get(t,v,src[j]*sizeof(row),sizeof(row));
        else ggml_backend_tensor_set(t,v,src[j]*sizeof(row),sizeof(row));
    }
    if (layer==5 && !seen) {
        int pos = 70+base->cut, kv = base->cut==5 ? 2 : 7;
        for (int j=0; j<2; ++j)
            ggml_backend_tensor_get(t,numbers[j],(pos+7*j)*sizeof(row)+kv*sizeof(numbers[j]),sizeof(numbers[j]));
    }
    cache[seen++] = t;
    return true;
}

static void run_case(int i, int bits, FILE *file) {
    side = i%2;
    op = bits;
    base = cases+i;
    llama_memory_clear(llama_get_memory(ctx),true);
    layer = seen = adds = conv = 0;
    active = 1;
    const float *v = decode(ctx,base->input,N);
    active = 0;
    assert(layer==B && !seen && adds==4 && conv==C);
    assert(fwrite(numbers,sizeof(numbers),1,file)==1);
    printf("[%d,%d,[",i,op);
    int exact = 3, valid = 1, measured = 0;
    double lo = 0, hi = 0;
    for (int k=0;; ++k) {
        llama_token id = winner(v);
        if (op<0) {
            int f = op==-2;
            assert(k<10 && id==cases[i^f].natural[k]);
            memcpy(endpoint[f].logits[k],v,sizeof(base->scores));
        } else {
            for (int f=0; f<2; ++f)
                if (k>=10 || memcmp(endpoint[f].logits[k],v,sizeof(base->scores))) exact &= ~(1<<f);
        }
        if (k==base->cut && valid) {
            measured = 1;
            lo = v[base->low];
            hi = v[base->high];
        }
        if (k<base->cut && id!=base->natural[k]) valid = 0;
        printf("%s%d",k ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        assert(k+N<CTX);
        v = decode(ctx,&id,1);
    }
    if (!op) assert(exact&1);
    if (op==ALL) assert(exact&2);
    printf("],[");
    if (measured) printf("%.17g,%.17g",lo,hi);
    printf("],%d]\n",op<0 ? -1 : exact);
}

int main(int argc,char **argv) {
    assert(argc==3);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==W);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.cb_eval = crossing;
    ctx = llama_init_from_model(model,cp);
    int n, count, masks[64];
    FILE *file = fopen(argv[2],"wbx");
    assert(ctx && file && scanf("%d%d",&n,&count)==2);
    assert(n>0 && n<=CASES && !(n%2) && count>0 && count<=64);
    for (int j=0; j<count; ++j) assert(scanf("%d",masks+j)==1 && (unsigned)masks[j]<=ALL);
    for (int i=0; i<n; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high)==3 && (x->cut==5 || x->cut==7));
        for (int j=0; j<N; ++j) assert(scanf("%d",x->input+j)==1 && (unsigned)x->input[j]<VOCAB);
        for (int j=0; j<10; ++j) assert(scanf("%d",x->natural+j)==1 && (unsigned)x->natural[j]<VOCAB);
    }
    for (int i=0; i<n; ++i) {
        for (int k=0; k<N; ++k)
            assert((cases[i].input[k]!=cases[i^1].input[k])==(k==71 || k==79));
        /* First load both sets of four source vectors. Save this
         * direction's own writes last, then those of its mixed endpoint. */
        run_case(i^1,-1,file);
        run_case(i,-1,file);
        run_case(i,-2,file);
        for (int k=0; k<count; ++k) run_case(i,masks[k],file);
        assert(!fflush(stdout) && !fflush(file));
    }
    assert(!fclose(file));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
