/* Reproduce the short-context decisions on a second context while the
 * first uses the model's own context capacity. Print the EOG from the
 * model, never a synthetic stop. An allocation/decode failure stays a
 * failure, with each earlier token retained in the output stream. */
#define main old_probe
#include "read.c"
#undef main

int main(int argc, char **argv) {
    assert(argc == 2);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    assert(model && llama_model_n_layer(model) == 16);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.n_ctx = CTX;
    struct llama_context *original = llama_init_from_model(model, cp);
    cp.n_ctx = 0;
    struct llama_context *full = llama_init_from_model(model, cp);
    assert(original && full && llama_n_ctx(original) == CTX);
    assert(llama_n_ctx(full) >= (uint32_t) llama_model_n_ctx_train(model));
    int n, id;
    llama_token prompt_ids[CTX];
    while (scanf("%d%d", &id, &n) == 2) {
        assert(n > 0 && n < CTX);
        for (int i = 0; i < n; ++i)
            assert(scanf("%d", prompt_ids+i) == 1 && (unsigned) prompt_ids[i] < VOCAB);
        llama_memory_clear(llama_get_memory(original), true);
        llama_memory_clear(llama_get_memory(full), true);
        const float *short_logits = decode(original, prompt_ids, n);
        const float *logits = decode(full, prompt_ids, n);
        for (int pos = n; ; ++pos) {
            llama_token token = winner(logits);
            int control = short_logits ? winner(short_logits) : -1;
            int end = llama_vocab_is_eog(vocab, token);
            printf("%d %d %d %d %d\n", id, pos, token, control, end);
            assert(!fflush(stdout));
            assert(!short_logits || control == token);
            if (end) break;
            short_logits = pos < CTX ? decode(original, &token, 1) : NULL;
            logits = decode(full, &token, 1);
        }
    }
    assert(feof(stdin) && !ferror(stdin));
    llama_free(original);
    llama_free(full);
    llama_model_free(model);
    llama_backend_free();
}
