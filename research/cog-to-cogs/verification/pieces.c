/* Decode recorded token IDs with the pinned vocabulary, without inference. */
#include "llama.h"
#include <assert.h>
#include <stdio.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    struct llama_model_params p = llama_model_default_params();
    p.vocab_only = true;
    p.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], p);
    assert(model);
    const struct llama_vocab *v = llama_model_get_vocab(model);
    int t;
    char buf[65536];
    while (scanf("%d", &t) == 1) {
        assert(t >= 0 && t < llama_vocab_n_tokens(v));
        int n = llama_token_to_piece(v, t, buf, sizeof(buf), 0, true);
        assert(n >= 0);
        printf("%d %d ", t, llama_vocab_is_eog(v, t));
        for (int i = 0; i < n; ++i) printf("%02x", (unsigned char)buf[i]);
        putchar('\n');
    }
    assert(feof(stdin));
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
