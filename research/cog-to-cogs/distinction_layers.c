/* Use the unchanged study 1 callbacks on arbitrary recorded token prefixes.
 * Each record is two lengths followed by prompt IDs and then prefix IDs. */
#define main old_probe_main
#include "probe.c"
#undef main

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: cog-layers MODEL LOGITS.f32 LAYERS.f32 < ids.txt\n");
        return 2;
    }
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    /* Optional separate process *after* replay. No input prompt or decoding. */
    if (!strcmp(argv[2], "--tokenize")) {
        llama_token ids[128];
        int n = tokens(vocab, argv[3], ids);
        for (int i = 0; i < n; ++i) printf("%d\n", ids[i]);
        llama_model_free(model);
        llama_backend_free();
        return ferror(stdout);
    }
    FILE *logits = fopen(argv[2], "wbx"), *layers = fopen(argv[3], "wbx");
    if (!logits || !layers) return 1;
    int size = llama_vocab_n_tokens(vocab);
    capture c = {.width = llama_model_n_embd(model), .layers = llama_model_n_layer(model)};
    size_t elements = (size_t)c.width * (c.layers+1);
    c.values = calloc(elements, sizeof(float));
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CAPACITY;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.embeddings = false;
    struct llama_context *plain = llama_init_from_model(model, cp);
    cp.cb_eval = inspect;
    cp.cb_eval_user_data = &c;
    struct llama_context *watch = llama_init_from_model(model, cp);
    if (!plain || !watch || !c.values) return 1;
    int n, length, rows = 0;
    while (scanf("%d", &n) == 1) {
        llama_token ids[CAPACITY];
        if (n < 1 || n >= CAPACITY || scanf("%d", &length) != 1 ||
            length < 1 || length > CAPACITY-n) return 2;
        for (int j = 0; j < n+length; ++j) {
            if (scanf("%d", &ids[j]) != 1 || ids[j] < 0 || ids[j] >= size) return 2;
        }
        const float *a = replay(plain, ids, n, ids+n, length, NULL);
        const float *b = replay(watch, ids, n, ids+n, length, &c);
        assert(!memcmp(a, b, (size_t)size*sizeof(float)));
        if (fwrite(a, sizeof(float), size, logits) != (size_t)size ||
            fwrite(c.values, sizeof(float), elements, layers) != elements) return 1;
        rows++;
    }
    printf("{\"vocab\":%d,\"width\":%d,\"layers\":%d,\"rows\":%d}\n", size, c.width, c.layers, rows);
    llama_free(watch);
    llama_free(plain);
    llama_model_free(model);
    free(c.values);
    llama_backend_free();
    return !feof(stdin) || ferror(stdin) || fclose(layers) || fclose(logits) || fflush(stdout);
}
