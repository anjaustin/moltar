/* Reuse the sealed study 12 replay and verification code without editing it. */
#define main study12_main
#include "residual.c"
#undef main

typedef struct {
    vector operands[3], sums[3], norms[4];
} late_trace;

typedef struct {
    probe original;
    int mask, branches, adds, norms;
    late_trace row;
} experiment;

static bool later(struct ggml_tensor *t, bool ask, void *user) {
    experiment *e=user;
    probe *c=&e->original;
    int i=c->adds;
    if (!c->active || c->mode==BASE || i<29) return inspect(t,ask,c);
    int norm=t->op==GGML_OP_MUL && t->ne[0]==W && t->src[0]->op==GGML_OP_RMS_NORM;
    int branch=t->op==GGML_OP_MUL_MAT && t->ne[0]==W;
    if (ask) return norm || branch || t->op==GGML_OP_ADD;
    int j=i-29;
    assert(j>=0 && j<=3);
    if (norm) {
        assert(j==e->norms++);
        get(t,e->row.norms[j]);
    } else if (branch) {
        assert(j<3 && j==e->branches++ && e->norms==j+1);
        check_branch(t,i);
        if (!(e->mask & (1<<j))) {
            ggml_backend_tensor_set(t,c->row.operand[i],0,sizeof(vector));
        }
        get(t,e->row.operands[j]);
    } else {
        assert(j<3 && j==e->adds++ && e->branches==j+1);
        assert(inspect(t,false,c));
        get(t,e->row.sums[j]);
    }
    return true;
}

int main(int argc, char **argv) {
    if (argc!=6) {
        fprintf(stderr,"usage: late MODEL OLD_TRACE OLD_LOGITS NEW_TRACE NEW_LOGITS < positions.txt\n");
        return 2;
    }
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_embd(model)==W && llama_model_n_layer(model)==N/2);
    assert(llama_vocab_n_tokens(llama_model_get_vocab(model))==V);
    experiment *e=calloc(1,sizeof(*e));
    trace *old=malloc(sizeof(*old));
    float *reference=malloc(V*sizeof(float));
    assert(e && old && reference && sizeof(late_trace)==10*sizeof(vector));
    probe *c=&e->original;
    c->dir=gguf_init_from_file(argv[1],(struct gguf_init_params){.no_alloc=true});
    c->model=fopen(argv[1],"rb");
    assert(c->dir && c->model);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.embeddings=false;
    cp.cb_eval=later;
    cp.cb_eval_user_data=e;
    struct llama_context *watch=llama_init_from_model(model,cp);
    FILE *states=fopen(argv[2],"rb"), *scores=fopen(argv[3],"rb");
    FILE *trace_out=fopen(argv[4],"wbx"), *score_out=fopen(argv[5],"wbx");
    assert(watch && states && scores && trace_out && score_out);
    int n,k,a,b,count=0;
    llama_token seq[CTX];
    while (scanf("%d",&n)==1) {
        if (scanf("%d%d%d",&k,&a,&b)!=3 || n<1 || n>=CTX || k<1 || k>CTX-n ||
            a<0 || b<0 || a>=V || b>=V || a==b) return 2;
        for (int i=0;i<n+k;++i) if (scanf("%d",seq+i)!=1 || seq[i]<0 || seq[i]>=V) return 2;
        from_file(c,"token_embd.weight",a,c->row.a);
        from_file(c,"token_embd.weight",b,c->row.b);
        const float *v=replay(watch,c,seq,n,k,BASE);
        assert(fread(old,sizeof(*old),1,states)==1 && !memcmp(old,&c->row,sizeof(*old)));
        assert(fread(reference,sizeof(float),V,scores)==V && !memcmp(v,reference,V*sizeof(float)));
        assert(!fseek(scores,28*V*sizeof(float),SEEK_CUR));
        assert(fread(reference,sizeof(float),V,scores)==V);
        assert(!fseek(scores,3*V*sizeof(float),SEEK_CUR));
        for (int m=0;m<8;++m) {
            e->mask=m;
            e->branches=e->adds=e->norms=0;
            v=replay(watch,c,seq,n,k,28);
            assert(e->branches==3 && e->adds==3 && e->norms==4);
            if (m==7) assert(!memcmp(v,reference,V*sizeof(float)));
            assert(fwrite(&e->row,sizeof(e->row),1,trace_out)==1);
            assert(fwrite(v,sizeof(float),V,score_out)==V);
        }
        count++;
    }
    assert(feof(stdin) && !ferror(stdin));
    assert(fgetc(states)==EOF && feof(states) && fgetc(scores)==EOF && feof(scores));
    printf("%d\n",count);
    llama_free(watch);
    llama_model_free(model);
    llama_backend_free();
    gguf_free(c->dir);
    assert(!fclose(c->model));
    free(old);
    free(reference);
    free(e);
    return fclose(states) || fclose(scores) || fclose(trace_out) || fclose(score_out) || fflush(stdout);
}
