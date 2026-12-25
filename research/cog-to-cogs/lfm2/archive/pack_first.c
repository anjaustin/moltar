/* The original single-passage template, with length-prefixed strings so
   that blank lines, trailing spaces and Unicode reach the model intact. */
#include "llama.h"
#include "ggml-backend.h"
#include "prompt_builder.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
static char *read_text(void) {
    uint32_t n;
    assert(fread(&n,sizeof(n),1,stdin)==1 && n<INT32_MAX);
    char *s=calloc(n+1,1);
    assert(s && fread(s,1,n,stdin)==n && strlen(s)==n);
    return s;
}
int main(int argc,char **argv) {
    (void)exchange;
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.vocab_only=true;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model);
    const struct llama_vocab *vocab=llama_model_get_vocab(model);
    uint32_t location;
    while(fread(&location,sizeof(location),1,stdin)==1) {
        char *story=read_text(), *question=read_text();
        llama_token tokens[3072];
        token_buf buf={vocab,tokens,0,3072};
        assert(!append(&buf,
            "<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
            "Answer based on the provided reference information when available. "
            "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n",1,1));
        assert(!append(&buf,"<|im_start|>user\n",1,0));
        assert(!append(&buf,"Context:\n",0,0));
        int begin=buf.length;
        assert(!append(&buf,story,0,0));
        int end=buf.length;
        assert(!append(&buf,"\n",0,0));
        assert(!append(&buf,"\nQuestion: ",0,0));
        assert(!append(&buf,question,0,0));
        assert(!append(&buf,"\nAnswer using only the context. Be concise.",0,0));
        assert(!append(&buf,"<|im_end|>\n<|im_start|>assistant\n",1,0));
        printf("[%u,%d,%d,[",location,begin,end);
        for(int j=0;j<buf.length;j++)printf("%s%d",j?",":"",tokens[j]);
        puts("]]");
        free(story);free(question);
    }
    assert(feof(stdin) && !ferror(stdin) && !fflush(stdout));
    llama_model_free(model);
    llama_backend_free();
}
