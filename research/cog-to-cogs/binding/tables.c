/* Use only the other platform's sin/cos table, keeping this run's inputs. */
#define _DARWIN_C_SOURCE
#define main decision_probe_main
#include "read.c"
#undef main

typedef struct { float theta,c,s; } phase;
typedef phase table[CTX][D/2];
static table here,other;
static float before[2][CTX*H*D],scratch[CTX*H*D];
static int foreign,first,width,loaded[2],visits[2],checked,miss,edits,rounds;

static void prepare(void) {
    assert(sizeof(phase)==3*sizeof(float));
    for (int p=0;p<CTX;p++) {
        float theta=(float)p;
        for (int d=0;d<D/2;d++) {
            phase *v=&here[p][d];
            v->theta=theta;
#ifdef __APPLE__
            __sincosf(theta,&v->s,&v->c);
#else
            v->c=cosf(theta);
            v->s=sinf(theta);
#endif
            theta*=powf(1000000.0f,-2.0f/D);
        }
    }
}

static float rotate(float a,float b,float c,float s) {
    return fmaf(a,c,b*s);
}

static bool inspect(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (ask) return t->op==GGML_OP_ROPE || (t->op==GGML_OP_MUL && t->ne[0]==D &&
        (t->ne[1]==H || t->ne[1]==H/2) && t->ne[2]==width);
    int heads=(int)t->ne[1],k=heads==H/2;
    size_t bytes=(size_t)width*heads*D*sizeof(float);
    assert(t->ne[0]==D && t->ne[2]==width && (heads==H || heads==H/2));
    assert(t->type==GGML_TYPE_F32 && ggml_nbytes(t)==bytes);
    if (t->op==GGML_OP_MUL) {
        assert(!loaded[k]);
        get(t,before[k],bytes);
        loaded[k]=1;
        return true;
    }
    assert(loaded[k] && visits[k]<B && t->op_params[1]==D &&
           t->op_params[2]==GGML_ROPE_TYPE_NEOX && !t->src[2]);
    loaded[k]=0;
    visits[k]++;
    float params[4];
    memcpy(params,t->op_params+5,sizeof(params));
    assert(params[0]==1000000 && params[1]==1 && params[2]==0 && params[3]==1);
    int positions[CTX];
    get(t->src[1],positions,width*sizeof(int));
    get(t,scratch,bytes);
    for (int j=0;j<width;j++) {
        assert(positions[j]==first+j && first+j<CTX);
        for (int h=0;h<heads;h++) for (int d=0;d<D/2;d++) {
            int ix=(j*heads+h)*D+d;
            float a=before[k][ix], b=before[k][ix+D/2];
            phase x=here[first+j][d],y=foreign ? other[first+j][d] : x;
            assert(x.theta==y.theta);
            float own[]={rotate(a,-b,x.c,x.s),rotate(a,b,x.s,x.c)};
            float alt[]={rotate(a,-b,y.c,y.s),rotate(a,b,y.s,y.c)};
            for (int m=0;m<2;m++) {
                float *v=scratch+ix+m*D/2;
                checked++;
                miss+=!!memcmp(v,&own[m],sizeof(float));
                if (foreign && memcmp(&own[m],&alt[m],sizeof(float))) {
                    edits++;
                    rounds+=ggml_fp32_to_fp16(own[m])!=ggml_fp32_to_fp16(alt[m]);
                    *v=alt[m];
                }
            }
        }
    }
    if (foreign) put(t,scratch,bytes);
    return true;
}

static void sample(int id,int n,int cut) {
    static llama_token input[CTX],ids[CTX];
    static float scores[VOCAB];
    assert(n>0 && n<CTX && cut>=0);
    for (int i=0;i<n;i++) assert(scanf("%d",input+i)==1 && (unsigned)input[i]<VOCAB);
    llama_memory_clear(llama_get_memory(ctx),true);
    checked=miss=edits=rounds=0;
    int step=0;
    memset(scores,0,sizeof(scores));
    for (;;) {
        first=step ? n+step-1 : 0;
        width=step ? 1 : n;
        assert(first+width<=CTX);
        visits[0]=visits[1]=0;
        const float *z=decode(ctx,step ? ids+step-1 : input,width);
        assert(!loaded[0] && !loaded[1] && visits[0]==B && visits[1]==B);
        if (step==cut) memcpy(scores,z,sizeof(scores));
        int tok=ids[step++]=winner(z);
        if (llama_vocab_is_eog(vocab,tok)) { assert(tok==7); break; }
    }
    assert(checked==(n+step-1)*B*(H+H/2)*D);
    int header[]={id,step,checked,miss,edits,rounds};
    assert(fwrite(header,sizeof(header),1,stdout)==1);
    assert(fwrite(ids,sizeof(*ids),step,stdout)==(size_t)step);
    assert(fwrite(scores,sizeof(scores),1,stdout)==1 && !fflush(stdout));
}

int main(int argc,char **argv) {
    assert(argc==2 || argc==3);
    prepare();
    foreign=argc==3;
    if (foreign) {
        FILE *f=fopen(argv[2],"rb");
        assert(f && fread(other,sizeof(other),1,f)==1 && getc(f)==EOF && !ferror(f) && !fclose(f));
    }
    assert(fwrite(here,sizeof(here),1,stdout)==1);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==H*D);
    vocab=llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.cb_eval=inspect;
    ctx=llama_init_from_model(model,cp);
    int count;
    assert(ctx && scanf("%d",&count)==1 && count>0);
    for (int i=0;i<count;i++) {
        int id,n,cut;
        assert(scanf("%d%d%d",&id,&n,&cut)==3);
        sample(id,n,cut);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return fflush(stdout);
}
