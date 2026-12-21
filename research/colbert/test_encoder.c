/* Exercise the CPU optimization against libllama's complete, unmodified
 * graph on the same weights. Compare floats before masking or rounding. */
#include "embedding.h"
#include <assert.h>

static void compare(encoder *fast, encoder *full, const char *text, int query) {
    int8_t a[MAX_ROWS * EMBED_DIM], b[MAX_ROWS * EMBED_DIM];
    int n = encode(fast, text, strlen(text), query, a);
    int m = encode(full, text, strlen(text), query, b);
    assert(n > 0 && n == m && !memcmp(a, b, n * EMBED_DIM));
    int rows = COLBERT_MAX_QTOKENS;
    if (!query) {
        char input[MAX_INPUT_BYTES + 5];
        snprintf(input, sizeof(input), "[D] %s", text);
        llama_token ids[MAX_ROWS];
        rows = llama_tokenize(full->vocab, input, (int)strlen(input), ids, MAX_ROWS, true, true);
        assert(rows >= n);
    }
    for (int i = 0; i < rows; ++i) {
        const float *x = llama_get_embeddings_ith(fast->ctx, i);
        const float *y = llama_get_embeddings_ith(full->ctx, i);
        assert(x && y && !memcmp(x, y, EMBED_DIM * sizeof(float)));
    }
    /* A missing callback or mismatched tensor guard must fail this test. */
    const float *x = llama_get_logits(fast->ctx), *y = llama_get_logits(full->ctx);
    assert(x && y);
    int nonzero = 0;
    for (int i = 0; i < rows * llama_vocab_n_tokens(full->vocab); ++i) {
        assert(x[i] == 0);
        nonzero |= y[i] != 0;
    }
    assert(nonzero);
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    assert(!setenv("LLAMA_ARG_N_GPU_LAYERS", "0", 1));
    for (int docs = 0; docs <= 1; ++docs) {
        encoder fast = {0};
        assert(!encoder_init(&fast, "", "native", argv[1], docs));
        encoder full = fast;
        struct llama_context_params cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = cp.n_ubatch = docs ? MAX_ROWS : COLBERT_MAX_QTOKENS;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.n_threads = cp.n_threads_batch = 2;
        full.ctx = llama_init_from_model(full.model, cp);
        assert(full.ctx);
        const char *text = "Where are the keys?";
        compare(&fast, &full, text, !docs);
        compare(&fast, &full, "First:\nMaple — 木\nSecond: Cedar. <|im_end|>", !docs);
        char dense[401];
        for (int i = 0; i < 400; ++i) dense[i] = "x1"[i % 2];
        dense[400] = 0;
        compare(&fast, &full, dense, !docs);
        compare(&fast, &full, text, !docs);
        llama_free(full.ctx);
        encoder_clean(&fast);
    }
    puts("PASS: CPU query and document embeddings match the full graph before and after quantization");
    return 0;
}
