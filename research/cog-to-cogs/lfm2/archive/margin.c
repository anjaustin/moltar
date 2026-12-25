/* CPU observation from frozen LFM2. Each input is a complete ordinary
   prompt. Record every greedy token and both specified logits. A second,
   separate observation evaluates a supplied prefix without scoring it as
   a generation. Never insert that prefix into an ordinary run. */
#define main earlier_probe
#include "read.c"
#undef main

int main(int argc, char **argv) {
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *m=llama_model_load_from_file(argv[1],mp);
    assert(m && llama_model_n_layer(m)==16);
    vocab=llama_model_get_vocab(m);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    ctx=llama_init_from_model(m,cp);
    assert(ctx);
    int n,a,b,cut;
    llama_token tokens[CTX];
    while(scanf("%d%d%d%d",&n,&a,&b,&cut)==4) {
        assert(n>0 && cut>=-1 && n+(cut<0?0:cut)<=CTX);
        assert((unsigned)a<VOCAB && (unsigned)b<VOCAB && a!=b);
        for(int j=0;j<n+(cut<0?0:cut);++j)
            assert(scanf("%d",&tokens[j])==1 && (unsigned)tokens[j]<VOCAB);
        llama_memory_clear(llama_get_memory(ctx),true);
        const float *v=decode(ctx,tokens,n);
        for(int j=0;j<cut;++j) v=decode(ctx,tokens+n+j,1);
        putchar('[');
        for(int j=0;;++j) {
            llama_token w=winner(v);
            if(j)putchar(',');
            printf("[%d,\"%a\",\"%a\",\"%a\"]",w,v[a],v[b],v[w]);
            if(cut>=0 || llama_vocab_is_eog(vocab,w))break;
            v=decode(ctx,&w,1);
        }
        puts("]");
    }
    assert(feof(stdin) && !ferror(stdin) && !fflush(stdout));
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
}
