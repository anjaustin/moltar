/* Private, one-step causal diagnostic. Both prompts and the emitted prefix
   are from the earlier capture. Save the complete state before the common
   final input. Never use one run's current token, queries or logits in
   another run. Recompute that input from scratch for each intervention. */
#define main earlier_probe
#include "read.c"
#undef main

enum { WIDTH=1024, CONVS=10, PROMPT=1, GENERATED_K=2, GENERATED_V=4, SHORT=8, FULL=15 };
typedef struct {
    row *history[B][2];
    float recent[CONVS][WIDTH][2];
    float output[VOCAB];
    size_t length;
    uint8_t *saved;
} endpoint;
static endpoint endpoints[2];
static int side,swapmask,words,nin,conv;

static bool swap_memory(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if(ask) return active && (t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_FLASH_ATTN_EXT ||
                             t->op==GGML_OP_CONCAT);
    assert(active && ggml_is_contiguous(t));
    endpoint *own=endpoints+side, *other=endpoints+1-side;
    if(t->op==GGML_OP_CONCAT) {
        float lanes[WIDTH][3];
        assert(conv<CONVS && t->type==GGML_TYPE_F32 && t->ne[0]==3 && t->ne[1]==WIDTH);
        assert(ggml_nbytes(t)==sizeof(lanes));
        get(t,lanes,sizeof(lanes));
        for(int i=0;i<WIDTH;i++) {
            if(swapmask<0) memcpy(own->recent[conv][i],lanes[i],2*sizeof(float));
            else {
                assert(!memcmp(own->recent[conv][i],lanes[i],2*sizeof(float)));
                if(swapmask&SHORT)memcpy(lanes[i],other->recent[conv][i],2*sizeof(float));
            }
        }
        if(swapmask>=0 && (swapmask&SHORT))put(t,lanes,sizeof(lanes));
        conv++;
    } else if(t->op==GGML_OP_SET_ROWS) {
        assert(layer<B && seen<2 && t->type==GGML_TYPE_F16 && t->ne[0]==D*(H/2));
        int which=seen++;
        cache[which]=t;
        size_t count=words*sizeof(row);
        assert(count<ggml_nbytes(t));
        if(swapmask<0) {
            own->history[layer][which]=malloc(count);
            assert(own->history[layer][which]);
            get(t,own->history[layer][which],count);
        } else {
            static row before[CTX];
            get(t,before,count);
            assert(!memcmp(before,own->history[layer][which],count));
            row *src=other->history[layer][which];
            if(swapmask&PROMPT) put(t,src,nin*sizeof(row));
            if(swapmask&(which?GENERATED_V:GENERATED_K))
                ggml_backend_tensor_set(t,src+nin,nin*sizeof(row),(words-nin)*sizeof(row));
        }
    } else {
        assert(t->op==GGML_OP_FLASH_ATTN_EXT && layer<B && seen==2 && t->ne[2]==1);
        for(int j=0;j<2;j++) assert(cache[j]->data==t->src[j+1]->data);
        seen=0;
        layer++;
    }
    return true;
}

static void store(int f,llama_token *prompt,llama_token *prefix,int size) {
    endpoint *r=endpoints+f;
    llama_memory_clear(llama_get_memory(ctx),true);
    decode(ctx,prompt,nin);
    for(int j=0;j<size-1;j++)decode(ctx,prefix+j,1);
    r->length=llama_state_seq_get_size(ctx,0);
    r->saved=malloc(r->length);
    assert(r->saved && llama_state_seq_get_data(ctx,r->saved,r->length,0)==r->length);
}

static void take(int f,int mask,llama_token x,int a,int b) {
    endpoint *r=endpoints+f;
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(llama_state_seq_set_data(ctx,r->saved,r->length,0)==r->length);
    seen=layer=conv=0;
    side=f;
    swapmask=mask;
    active=1;
    const float *v=decode(ctx,&x,1);
    active=0;
    assert(layer==B && !seen && conv==CONVS);
    int w=winner(v);
    int identical=-1,transferred=-1;
    if(mask<0) memcpy(r->output,v,sizeof(r->output));
    else {
        identical=!memcmp(r->output,v,sizeof(r->output));
        transferred=!memcmp(endpoints[1-f].output,v,sizeof(r->output));
        if(!mask)assert(identical);
        if(mask==FULL)assert(transferred);
    }
    printf("[%d,%d,%d,\"%a\",\"%a\",\"%a\",%d,%d]\n",f,mask,w,v[a],v[b],v[w],identical,transferred);
}

int main(int argc,char **argv) {
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *m=llama_model_load_from_file(argv[1],mp);
    assert(m && llama_model_n_layer(m)==16 && llama_model_n_embd(m)==WIDTH);
    vocab=llama_model_get_vocab(m);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.cb_eval=swap_memory;
    ctx=llama_init_from_model(m,cp);
    assert(ctx);
    int n,a,b;
    llama_token ids[2][CTX],x[CTX];
    while(scanf("%d%d%d%d",&nin,&n,&a,&b)==4) {
        assert(nin>0 && n>1 && nin+n<=CTX && a!=b && (unsigned)a<VOCAB && (unsigned)b<VOCAB);
        words=nin+n-1;
        for(int f=0;f<2;f++)for(int j=0;j<nin;j++)
            assert(scanf("%d",&ids[f][j])==1 && (unsigned)ids[f][j]<VOCAB);
        int changed=0;
        for(int j=0;j<nin;j++)changed+=ids[0][j]!=ids[1][j];
        assert(changed==1);
        for(int j=0;j<n;j++)assert(scanf("%d",x+j)==1 && (unsigned)x[j]<VOCAB && !llama_vocab_is_eog(vocab,x[j]));
        for(int f=0;f<2;f++) {
            store(f,ids[f],x,n);
            take(f,-1,x[n-1],a,b);
        }
        for(int f=0;f<2;f++) for(int mask=0;mask<=FULL;mask++) take(f,mask,x[n-1],a,b);
        for(int f=0;f<2;f++) {
            free(endpoints[f].saved);
            for(int j=0;j<B;j++)for(int k=0;k<2;k++)free(endpoints[f].history[j][k]);
        }
        assert(!fflush(stdout));
    }
    assert(feof(stdin) && !ferror(stdin));
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
}
