/* Natural inference only. Check tokenization, complete output and reader
 * independently of the Python scorer. Use the same CPU helpers as read.c. */
#define main decision_probe_main
#include "read.c"
#undef main
#include "../../memory/facts.h"
#include "../../memory/prompt_builder.h"

static void line(char *s, int n) {
    assert(fgets(s,n,stdin));
    char *end = strchr(s,'\n');
    assert(end);
    *end = 0;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    ctx = llama_init_from_model(model,cp);
    assert(ctx);
    int n;
    assert(scanf("%d",&n)==1 && n>0 && n<=20 && getchar()=='\n');
    for (int i = 0; i < n; ++i) {
        char q[128],a[192],b[192];
        line(q,sizeof(q));
        line(a,sizeof(a));
        line(b,sizeof(b));
        fact_source docs[] = {{a,0},{b,0}};
        fact_result r;
        fact_check(q,docs,1+!!*b,1,&r);
        printf("[\"%s\",%u,\"%s\",[",fact_reason_name(r.reason),r.sources,r.text);
        /* Same tokenization boundaries as chat.c: each passage, newline,
         * question prefix and literal question is a separate append. */
        (void)exchange;
        llama_token tokens[CTX];
        token_buf buf = {vocab,tokens,0,CTX};
        assert(!append(&buf,
            "<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
            "Answer based on the provided reference information when available. "
            "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n",1,1));
        assert(!append(&buf,"<|im_start|>user\n",1,0));
        assert(!append(&buf,"Context:\n",0,0));
        for (int j = 0; j < 1+!!*b; ++j) {
            assert(!append(&buf,docs[j].text,0,0));
            assert(!append(&buf,"\n",0,0));
        }
        assert(!append(&buf,"\nQuestion: ",0,0));
        assert(!append(&buf,q,0,0));
        assert(!append(&buf,"\nAnswer using only the context. Be concise.",0,0));
        assert(!append(&buf,"<|im_end|>\n<|im_start|>assistant\n",1,0));
        int length = buf.length;
        assert(length>0 && length<CTX);
        for (int j = 0; j < length; ++j) printf("%s%d",j ? "," : "",tokens[j]);
        printf("],[");
        llama_memory_clear(llama_get_memory(ctx),true);
        const float *v = decode(ctx,tokens,length);
        unsigned char bytes[65536];
        size_t used = 0;
        for (int j = 0;; ++j) {
            llama_token id = winner(v);
            printf("%s%d",j ? "," : "",id);
            if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
            int z = llama_token_to_piece(vocab,id,(char *)bytes+used,(int)(sizeof(bytes)-used),0,true);
            assert(z>=0 && used+z<=sizeof(bytes) && length+j<CTX);
            used += z;
            v = decode(ctx,&id,1);
        }
        printf("],\"");
        for (size_t j = 0; j < used; ++j) printf("%02x",bytes[j]);
        puts("\"]");
    }
    assert(getchar()==EOF && !ferror(stdin));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return fflush(stdout);
}
