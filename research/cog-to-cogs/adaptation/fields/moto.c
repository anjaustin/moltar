/* Unedited LFM2-350M. One input line per independent greedy chat turn. */
#include "llama.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

enum { CTX=256, LIMIT=24 };

static long long now(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static void quiet(enum ggml_log_level level, const char *msg, void *data) {
    (void)data;
    if (level == GGML_LOG_LEVEL_ERROR) fputs(msg, stderr);
}

int main(void) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file("LFM2-350M-Q4_0.gguf", mp);
    assert(model && llama_model_n_layer(model) == 16);
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == 65536 && llama_vocab_eos(vocab) == 7);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    assert(ctx);
    char line[1024], text[1200];
    while (fgets(line, sizeof line, stdin)) {
        assert(strchr(line, '\n'));
        line[strcspn(line, "\n")] = 0;
        int size = snprintf(text, sizeof text, "<|startoftext|><|im_start|>user\n%s"
                            "<|im_end|>\n<|im_start|>assistant\n", line);
        assert(size > 0 && size < (int)sizeof text);
        llama_token prompt[CTX], out[LIMIT];
        int n = llama_tokenize(vocab, text, size, prompt, CTX, false, true);
        assert(n > 0 && n+LIMIT <= CTX && prompt[0] == llama_vocab_bos(vocab));
        llama_memory_clear(llama_get_memory(ctx), true);
        long long start = now(), first = 0;
        int k = 0;
        while (k < LIMIT) {
            assert(!llama_decode(ctx, llama_batch_get_one(k ? out+k-1 : prompt, k ? 1 : n)));
            const float *v = llama_get_logits_ith(ctx, -1);
            assert(v);
            int best = 0;
            for (int i=0; i<65536; ++i) {
                assert(isfinite(v[i]));
                if (v[i] > v[best]) best = i;
            }
            if (!k) first = now()-start;
            out[k++] = best;
            if (llama_vocab_is_eog(vocab, best)) break;
        }
        long long elapsed = now()-start;
        struct rusage usage;
        assert(!getrusage(RUSAGE_SELF, &usage));
        printf("{\"first\":%lld,\"elapsed\":%lld,\"rss_kib\":%ld,\"prompt\":[",
               first, elapsed, usage.ru_maxrss);
        for (int i=0; i<n; ++i) printf("%s%d", i ? "," : "", prompt[i]);
        printf("],\"tokens\":[");
        for (int i=0; i<k; ++i) {
            char buf[2048];
            int len = llama_token_to_piece(vocab, out[i], buf, sizeof buf, 0, true);
            assert(len >= 0 && len <= (int)sizeof buf);
            printf("%s[%d,\"", i ? "," : "", out[i]);
            for (int j=0; j<len; ++j) printf("%02x", (unsigned char)buf[j]);
            printf("\"]");
        }
        printf("],\"ended\":%s}\n", llama_vocab_is_eog(vocab, out[k-1]) ? "true" : "false");
        fflush(stdout);
    }
    assert(feof(stdin));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
