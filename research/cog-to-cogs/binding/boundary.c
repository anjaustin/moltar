/* Cut the prompt immediately after the routes. All positions in the
 * right half are recomputed from the original inputs. */
#define main decision_probe_main
#include "read.c"
#undef main

enum { END=66, WIDTH=H*D, CONVS=10, ALL=(1<<22)-1 };
typedef float distribution[VOCAB];
typedef struct {
    row kv[2][B][END];
    float bx[CONVS][WIDTH][2];
    head q[3][H];
    distribution *z;
    int count;
} crossing;
static crossing saved[2];
static int side, bits, conv, keys5, values5, n_query;
static FILE *operands;

static bool boundary(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (ask) return active && (t->op==GGML_OP_CONCAT || t->op==GGML_OP_SET_ROWS ||
        t->op==GGML_OP_FLASH_ATTN_EXT || (t->op==GGML_OP_ROPE && ggml_nelements(t)==WIDTH*N));
    assert(active && ggml_is_contiguous(t));
    if (t->op==GGML_OP_CONCAT) {
        static float buf[WIDTH][N+2];
        assert(conv<CONVS && t->type==GGML_TYPE_F32 && t->ne[0]==N+2 && t->ne[1]==WIDTH);
        assert(ggml_nbytes(t)==sizeof(buf));
        get(t,buf,sizeof(buf));
        int src = side ^ (bits>=0 && !!(bits & (1<<(12+conv))));
        for (int j=0; j<WIDTH; ++j) {
            /* Two history slots precede prompt position 0. */
            float *v = saved[src].bx[conv][j];
            if (bits==-1) memcpy(v,buf[j]+END,2*sizeof(float));
            else if (bits>=0) memcpy(buf[j]+END,v,2*sizeof(float));
        }
        if (bits>=0) put(t,buf,sizeof(buf));
        ++conv;
        return true;
    }
    assert(layer<B);
    if (t->op==GGML_OP_ROPE) {
        assert(t->type==GGML_TYPE_F32 && t->ne[0]==D && t->ne[1]==H && t->ne[2]==N);
        if (n_query++==1 && bits==-1) {
            int pos[] = {71,79,95};
            for (int j=0; j<3; ++j)
                ggml_backend_tensor_get(t,saved[side].q[j],pos[j]*sizeof(head)*H,sizeof(head)*H);
        }
        return true;
    }
    if (t->op==GGML_OP_FLASH_ATTN_EXT) {
        assert(seen==2 && t->ne[2]==N && n_query==layer+1);
        for (int j=0; j<2; ++j) assert(t->src[j+1]->data==cache[j]->data);
        ++layer;
        seen = 0;
        return true;
    }
    assert(t->op==GGML_OP_SET_ROWS && seen<2 && t->type==GGML_TYPE_F16 && t->ne[0]==H/2*D);
    row *own = saved[side].kv[seen][layer], *other = saved[1-side].kv[seen][layer];
    if (bits==-1) get(t,own,END*sizeof(row));
    else {
        int mask = bits==-2 || (bits&(1<<(layer+seen*B))) ? 255 : 0;
        if (layer==1 && keys5>=0) mask = seen ? values5 : keys5;
        row buf[END];
        for (int j=0; j<END; ++j)
            for (int h=0; h<H/2; ++h)
                memcpy(buf[j][h],(mask&(1<<h) ? other : own)[j][h],sizeof(buf[j][h]));
        put(t,buf,sizeof(buf));
    }
    cache[seen++] = t;
    return true;
}

static void test(int i,int arm,int mask,int k5,int v5) {
    side = i&1;
    base = cases+side;
    crossing *own = saved+side;
    bits = mask;
    keys5 = k5;
    values5 = v5;
    layer = conv = n_query = seen = 0;
    llama_memory_clear(llama_get_memory(ctx),true);
    active = 1;
    const float *v = decode(ctx,base->input,N);
    active = 0;
    assert(conv==CONVS && layer==B && n_query==B && !seen);
    int pos = base->input[75]==base->input[82] ? 77 : 75;
    if (mask==-1) {
        base->cut = pos-71+(winner(v)==22531);
        int second = base->input[60]==cases[1-side].input[60] ? 61 : 60;
        assert(fwrite(own->q,sizeof(own->q),1,operands)==1);
        assert(fwrite(own->kv[0][1]+53,sizeof(row),1,operands)==1);
        assert(fwrite(own->kv[0][1]+second,sizeof(row),1,operands)==1);
    }
    printf("[%d,%d,[",i,arm);
    int exact = 3, n = 0;
    double a = 0, b = 0;
    for (;;) {
        llama_token id = winner(v);
        if (mask==-1) {
            own->z = realloc(own->z,(n+1)*sizeof(distribution));
            assert(own->z);
            memcpy(own->z[n],v,sizeof(distribution));
        } else for (int j=0; j<2; ++j) {
            crossing *ref = saved+(side^j);
            if (n>=ref->count || memcmp(ref->z[n],v,sizeof(distribution))) exact &= ~(1<<j);
        }
        if (n==base->cut) {
            a = v[base->input[pos]];
            b = v[base->input[pos+7]];
        }
        printf("%s%d",n ? "," : "",id);
        ++n;
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        assert(n+N<=CTX);
        v = decode(ctx,&id,1);
    }
    if (mask==-1) own->count = n;
    else for (int j=0; j<2; ++j)
        if (n!=saved[side^j].count) exact &= ~(1<<j);
    if (mask==0 && k5<0) assert(exact&1);
    if (mask==ALL) assert(exact&2);
    printf("],[%.17g,%.17g],%d]\n",a,b,mask==-1 ? -1 : exact);
}

int main(int argc,char **argv) {
    assert(argc==3);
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
    cp.cb_eval = boundary;
    ctx = llama_init_from_model(model,cp);
    operands = fopen(argv[2],"wbx");
    int pairs,count,arms[64][3];
    assert(ctx && operands && scanf("%d%d",&pairs,&count)==2 && pairs>0 && count>0 && count<=64);
    for (int k=0; k<count; ++k) assert(scanf("%d%d%d",arms[k],arms[k]+1,arms[k]+2)==3);
    for (int j=0; j<pairs; ++j) {
        int i;
        assert(scanf("%d",&i)==1 && i>=0 && !(i%2));
        for (int f=0; f<2; ++f)
            for (int p=0; p<N; ++p)
                assert(scanf("%d",cases[f].input+p)==1 && (unsigned)cases[f].input[p]<VOCAB);
        int second = cases[0].input[60]==cases[1].input[60] ? 61 : 60;
        for (int p=0; p<N; ++p) assert((cases[0].input[p]!=cases[1].input[p])==(p==53 || p==second));
        for (int f=0; f<2; ++f) test(i+f,-1,-1,-1,-1);
        for (int f=0; f<2; ++f)
            for (int k=0; k<count; ++k) test(i+f,k,arms[k][0],arms[k][1],arms[k][2]);
        assert(!fflush(stdout) && !fflush(operands));
    }
    assert(!fclose(operands));
    for (int f=0; f<2; ++f) free(saved[f].z);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
