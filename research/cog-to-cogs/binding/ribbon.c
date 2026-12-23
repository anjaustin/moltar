/* Diagnose an observed cross-device difference on one complete turn.
 * Capture all prompt rows, then replay the other CPU's residuals. */
#define main decision_probe_main
#include "read.c"
#undef main

enum { PROMPT=112, STEPS=4, CUTS=34, W=1024, RECORD=-3, OWN=-2, OTHER=-1 };
typedef float scores[VOCAB];
typedef struct {
    float *data;
    int count;
} tensor;
typedef struct {
    tensor point[STEPS][CUTS];
    scores z[STEPS];
} trace;
static trace local, foreign;
static int mode_id, calls, added, visited, capturing, before[STEPS][CUTS];
static llama_token prompt_ids[PROMPT], plain[CTX], answer[CTX];
static scores plain_scores[STEPS];

static int32_t integer(FILE *f) {
    int32_t x;
    assert(fread(&x,sizeof(x),1,f)==1);
    return x;
}

static void store(int32_t x) {
    assert(fwrite(&x,sizeof(x),1,stdout)==1);
}

/* Extra first-block observations use negative codes; they never
 * participate in the intervention. End each step with code CUTS. */
static void load_trace(FILE *f) {
    for (int s=0;s<STEPS;++s) {
        int n = 0;
        for (;;) {
            int k = integer(f), count = integer(f);
            assert(count>0 && count<=3*W*PROMPT);
            if (k==CUTS) {
                assert(n==CUTS && count==VOCAB && fread(foreign.z[s],sizeof(scores),1,f)==1);
                break;
            }
            if (k<0) {
                assert(!fseek(f,count*(long)sizeof(float),SEEK_CUR));
                continue;
            }
            assert(k==n && k<CUTS);
            tensor *a = &foreign.point[s][n++];
            a->count = count;
            a->data = malloc(count*sizeof(float));
            assert(a->data && fread(a->data,sizeof(float),count,f)==(size_t)count);
        }
    }
    assert(getc(f)==EOF && !ferror(f) && !fclose(f));
}

static void capture(struct ggml_tensor *t,int k,tensor *a) {
    assert(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t));
    a->count = (int)ggml_nelements(t);
    size_t bytes = a->count*sizeof(float);
    assert(a->count>0 && a->count<=3*W*PROMPT && ggml_nbytes(t)==bytes);
    a->data = malloc(bytes);
    assert(a->data);
    get(t,a->data,bytes);
    store(k);
    store(a->count);
    assert(fwrite(a->data,bytes,1,stdout)==1);
}

static bool observe_ribbon(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (!capturing) return !ask;
    int embed = !strcmp(ggml_get_name(t),"model.embed_tokens");
    int norm = !strcmp(ggml_get_name(t),"result_norm");
    int op = t->op;
    int extra = mode_id==RECORD && !added && !embed && (op==GGML_OP_RMS_NORM ||
        op==GGML_OP_MUL || op==GGML_OP_MUL_MAT || op==GGML_OP_SSM_CONV || op==GGML_OP_CONCAT);
    if (ask) return embed || norm || op==GGML_OP_ADD || extra;
    if (extra) {
        tensor tmp;
        int code = op==GGML_OP_RMS_NORM ? -1 : op==GGML_OP_MUL ? -2 :
                   op==GGML_OP_MUL_MAT ? -3 : op==GGML_OP_SSM_CONV ? -4 : -5;
        capture(t,code,&tmp);
        free(tmp.data);
        return true;
    }
    int k = embed ? 0 : norm ? 33 : ++added;
    assert(k==visited++ && k<CUTS && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t));
    assert(t->ne[0]==W && ggml_nelements(t)==(calls==0 && k<31 ? PROMPT*W : W));
    if (mode_id==RECORD) capture(t,k,&local.point[calls][k]);
    else if (mode_id<0 || mode_id==k) {
        tensor *ref = &(mode_id==OWN ? &local : &foreign)->point[calls][k];
        static float current[PROMPT*W];
        assert(ref->count==ggml_nelements(t));
        get(t,current,ggml_nbytes(t));
        int differences = 0;
        for (int j=0;j<ref->count;++j)
            differences += !!memcmp(current+j,ref->data+j,sizeof(float));
        before[calls][k] = differences;
        if (mode_id==OWN) assert(!differences);
        put(t,ref->data,ggml_nbytes(t));
    }
    return true;
}

static int sample(int mode,int plain_run) {
    llama_memory_clear(llama_get_memory(ctx),true);
    mode_id = mode;
    memset(before,0,sizeof(before));
    int common = 1, exact = 3, n = 0;
    float a = 0, b = 0;
    for (;;) {
        calls = n;
        added = visited = 0;
        capturing = !plain_run && common && n<STEPS;
        const float *v = n ? decode(ctx,answer+n-1,1) : decode(ctx,prompt_ids,PROMPT);
        if (capturing) assert(visited==CUTS && added==32);
        capturing = 0;
        int id = winner(v);
        answer[n] = id;
        if (n<STEPS) {
            if (plain_run) memcpy(plain_scores[n],v,sizeof(scores));
            else if (mode==RECORD) {
                assert(!memcmp(plain_scores[n],v,sizeof(scores)));
                memcpy(local.z[n],v,sizeof(scores));
                store(CUTS);
                store(VOCAB);
                assert(fwrite(v,sizeof(scores),1,stdout)==1);
            } else {
                if (memcmp(local.z[n],v,sizeof(scores))) exact &= ~1;
                if (memcmp(foreign.z[n],v,sizeof(scores))) exact &= ~2;
            }
            if (n==STEPS-1) {
                a = v[856];
                b = v[7485];
            } else if (!plain_run && id!=plain[n]) common = 0;
        }
        ++n;
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        assert(n+PROMPT<=CTX);
    }
    if (plain_run) {
        memcpy(plain,answer,n*sizeof(*answer));
        return n;
    }
    if (mode==OWN) assert(exact&1);
    printf("[%d,[",mode);
    for (int k=0;k<n;++k) printf("%s%d",k ? "," : "",answer[k]);
    printf("],[%.17g,%.17g],%d,[",a,b,mode==RECORD ? 1 : exact);
    if (mode==OTHER) {
        for (int j=0;j<STEPS;++j) {
            printf("%s[",j ? "," : "");
            for (int k=0;k<CUTS;++k) printf("%s%d",k ? "," : "",before[j][k]);
            printf("]");
        }
    }
    puts("]]");
    assert(!fflush(stdout));
    return n;
}

int main(int argc,char **argv) {
    assert(argc==2 || argc==3);
    if (argc==3) {
        FILE *f = fopen(argv[2],"rb");
        assert(f);
        load_trace(f);
    }
    for (int i=0;i<PROMPT;++i) assert(scanf("%d",prompt_ids+i)==1 && (unsigned)prompt_ids[i]<VOCAB);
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
    ctx = llama_init_from_model(model,cp);
    assert(ctx);
    int count = sample(RECORD,1);
    assert(count>STEPS && plain[0]==1098 && plain[1]==3460 && plain[2]==51739);
    llama_free(ctx);
    cp.cb_eval = observe_ribbon;
    ctx = llama_init_from_model(model,cp);
    assert(ctx);
    int n = sample(RECORD,0);
    assert(n==count && !memcmp(answer,plain,n*sizeof(*plain)));
    if (argc==3) {
        for (int m=OWN;m<CUTS;++m) sample(m,0);
    }
    for (int j=0;j<STEPS;++j)
        for (int k=0;k<CUTS;++k) {
            free(local.point[j][k].data);
            free(foreign.point[j][k].data);
        }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
