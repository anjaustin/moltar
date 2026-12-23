/* Host-only literal extraction. Read a sequence of independent requests
 * from stdin. No access to answer keys, labels or previous completions. */
#define main decision_probe_main
#include "../binding/read.c"
#undef main
#include "../../memory/prompt_builder.h"

static void read_string(char *s,int n) {
    int len;
    assert(scanf("%d",&len)==1 && len>=0 && len<n && getchar()=='\n');
    assert(fread(s,1,(size_t)len,stdin)==(size_t)len);
    s[len] = 0;
    assert(strlen(s)==(size_t)len);
}

int main(int argc,char **argv) {
    assert(argc==2);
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
    (void)exchange;
    while (1) {
        char q[8192],p[8192];
        read_string(q,sizeof(q));
        if (!*q) break;
        read_string(p,sizeof(p));
        llama_token tokens[CTX];
        token_buf buf = {vocab,tokens,0,CTX};
        assert(!append(&buf,
            "<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
            "Answer based on the provided reference information when available. "
            "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n",1,1));
        assert(!append(&buf,"<|im_start|>user\n",1,0));
        assert(!append(&buf,"Context:\n",0,0));
        assert(!append(&buf,p,0,0));
        assert(!append(&buf,"\n",0,0));
        assert(!append(&buf,"\nQuestion: ",0,0));
        assert(!append(&buf,q,0,0));
        assert(!append(&buf,"\nCopy the shortest complete answer exactly from the context. "
                       "If the answer is not in the context, write UNKNOWN. Give only the answer.",0,0));
        assert(!append(&buf,"<|im_end|>\n<|im_start|>assistant\n",1,0));
        assert(buf.length>0 && buf.length<CTX);
        printf("[[");
        for (int i=0; i<buf.length; ++i) printf("%s%d",i ? "," : "",tokens[i]);
        printf("],[");
        llama_memory_clear(llama_get_memory(ctx),true);
        const float *v = decode(ctx,tokens,buf.length);
        char piece[65536];
        unsigned char text[65536];
        size_t used = 0;
        for (int k=0;; ++k) {
            llama_token id = winner(v);
            printf("%s%d",k ? "," : "",id);
            if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
            int n = llama_token_to_piece(vocab,id,piece,sizeof(piece),0,true);
            assert(n>=0 && used+n<=sizeof(text) && buf.length+k<CTX);
            memcpy(text+used,piece,(size_t)n);
            used += n;
            v = decode(ctx,&id,1);
        }
        printf("],\"");
        for (size_t j=0; j<used; ++j) printf("%02x",text[j]);
        puts("\"]");
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
