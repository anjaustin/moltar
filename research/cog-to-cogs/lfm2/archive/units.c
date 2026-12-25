/* Tokenize original observations without an implicit tag or BOS. */
#include "llama.h"
#include "ggml-backend.h"
#include "prompt_builder.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv) {
    (void)exchange;
    assert(argc==2);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    mp.vocab_only=true;
    struct llama_model *m=llama_model_load_from_file(argv[1],mp);
    assert(m);
    const struct llama_vocab *v=llama_model_get_vocab(m);
    assert(llama_vocab_n_tokens(v)==65536);
    uint32_t size;
    while(fread(&size,sizeof(size),1,stdin)==1) {
        assert(size<INT32_MAX);
        char *bytes=calloc(size+1,1);
        assert(bytes && fread(bytes,1,size,stdin)==size && strlen(bytes)==size);
        llama_token *ids=calloc(size+1,sizeof(llama_token));
        assert(ids);
        token_buf b={v,ids,0,(int)size+1};
        assert(!append(&b,bytes,0,0));
        putchar('[');
        for(int j=0;j<b.length;j++) {
            assert(!llama_vocab_is_eog(v,ids[j]));
            printf("%s%d",j?",":"",ids[j]);
        }
        puts("]");
        free(ids);free(bytes);
    }
    assert(feof(stdin) && !ferror(stdin) && !fflush(stdout));
    llama_model_free(m);
    llama_backend_free();
}
