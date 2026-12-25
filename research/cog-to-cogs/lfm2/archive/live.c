/* Device/host observation and execution only. The reader and switches are in live.cpp.
   No changes to the two models, sampler baseline, prompt or generation limit. */
#include "embedding.h"
#include "prompt_builder.h"
#include <assert.h>
#include <time.h>

enum { CTX=3072, VOCAB=65536 };
static encoder enc;
static struct llama_model *model;
static const struct llama_vocab *vocab;
static struct llama_context *ctx;
static llama_token tokens[CTX];
static int length;

void init_models(const char *col, const char *gen) {
    assert(!encoder_init(&enc,"","native",col,1));
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    model=llama_model_load_from_file(gen,mp);
    assert(model && llama_model_n_layer(model)==16);
    vocab=llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    ctx=llama_init_from_model(model,cp);
    assert(ctx);
}

void release_models(void) {
    llama_free(ctx);
    llama_model_free(model);
    encoder_clean(&enc);
}

static int rows(const char *s,int query,int8_t *dst) {
    int n=encode(&enc,s,strlen(s),query,dst);
    assert(n>0 && (!query || n==COLBERT_MAX_QTOKENS));
    return n;
}

void rank_inputs(const char *q,const char *a,const char *b,int *scores) {
    int8_t query[COLBERT_MAX_QTOKENS*EMBED_DIM], doc[MAX_ROWS*EMBED_DIM];
    int n=rows(q,1,query);
    for (int i=0;i<2;++i) {
        int m=rows(i ? b : a,0,doc);
        scores[i]=colbert_cosine_maxsim(query,doc,n,m);
    }
}

const int *make_prompt(const char *q,const char *a,const char *b,int *parts) {
    (void)exchange;
    token_buf t={vocab,tokens,0,CTX};
    assert(!append(&t,
             "<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
             "Answer based on the provided reference information when available. "
             "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n",1,1));
    assert(!append(&t,"<|im_start|>user\n",1,0));
    assert(!append(&t,"Context:\n",0,0));
    for(int i=0;i<2;++i) {
        parts[2*i]=t.length;
        assert(!append(&t,i?b:a,0,0));
        parts[2*i+1]=t.length;
        assert(!append(&t,"\n",0,0));
    }
    assert(!append(&t,"\nQuestion: ",0,0));
    assert(!append(&t,q,0,0));
    assert(!append(&t,"\nAnswer using only the context. Be concise.",0,0));
    assert(!append(&t,"<|im_end|>\n<|im_start|>assistant\n",1,0));
    parts[4]=length=t.length;
    return tokens;
}

int piece(int id,char *dst,int size) {
    int n=llama_token_to_piece(vocab,id,dst,size,0,true);
    assert(n>=0 && n<=size);
    return n;
}

int next_winner(int id) {
    if(id<0) llama_memory_clear(llama_get_memory(ctx),true);
    else assert(!llama_vocab_is_eog(vocab,id));
    assert(!llama_decode(ctx,llama_batch_get_one(id<0?tokens:&id,id<0?length:1)));
    const float *v=llama_get_logits_ith(ctx,-1);
    assert(v);
    int best=0;
    for(int i=0;i<VOCAB;++i) {
        assert(isfinite(v[i]));
        if(v[i]>v[best]) best=i;
    }
    assert(llama_vocab_is_eog(vocab,best)==(best==7));
    return best;
}
