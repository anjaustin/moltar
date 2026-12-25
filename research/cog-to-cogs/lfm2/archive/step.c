/* Frozen host. Only serve model argmax requests at the specified prefix.
   Batch the prompt, decode each subsequent token singly as in focus.c.
   Retain a context between requests only for an exact prefix extension. */
#define main decision_probe_main
#include "read.c"
#undef main

int main(int argc,char **argv) {
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16);
    vocab=llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    ctx=llama_init_from_model(model,cp);
    assert(ctx);
    llama_token ids[CTX],old[CTX];
    int n,m,lastn=0,last=0;
    const float *v=NULL;
    while (scanf("%d%d",&n,&m)==2) {
        assert(n>0 && n<CTX && m>=0 && m<=CTX-n);
        for(int j=0;j<n+m;++j) {
            assert(scanf("%d",ids+j)==1 && (unsigned)ids[j]<VOCAB);
            if(j>=n)assert(!llama_vocab_is_eog(vocab,ids[j]));
        }
        int extend=n==lastn && last<=n+m && !memcmp(ids,old,last*sizeof *ids);
        if(!extend) {
            llama_memory_clear(llama_get_memory(ctx),true);
            v=decode(ctx,ids,n);
            last=n;
        }
        for(int j=last;j<n+m;++j)v=decode(ctx,ids+j,1);
        int w=winner(v);
        printf("%d %d %d\n",w,llama_vocab_is_eog(vocab,w),extend);
        assert(!fflush(stdout));
        lastn=n;
        last=n+m;
        memcpy(old,ids,last*sizeof *old);
    }
    assert(feof(stdin) && !ferror(stdin));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
