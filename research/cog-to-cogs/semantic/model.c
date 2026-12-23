/* Independent frozen-model comparison. One complete report and question,
 * no access to the semantic store, annotations or previous requests. */
#include "llama.h"
#include "ggml-backend.h"
#include "../../memory/prompt_builder.h"
#include "../../memory/api_json.h"
#include "semantic.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

#ifdef NDEBUG
#error "This measurement probe requires assertions"
#endif

enum { CTX = 3072 };

static long long now(void) {
    struct timespec t;
    assert(clock_gettime(CLOCK_MONOTONIC,&t) == 0);
    return 1000000000LL*t.tv_sec + t.tv_nsec;
}

static void run(const struct llama_vocab *vocab, struct llama_context *ctx, const char *line) {
    long long start = now(), writes = 0;
    char p[SOURCE_SIZE], q[SOURCE_SIZE];
    api_json_field fields[] = {
        {.name="passage",.text=p,.capacity=sizeof(p)}, {.name="question",.text=q,.capacity=sizeof(q)}
    };
    assert(!api_json_read(line,fields,2) && fields[0].present && fields[1].present);
    llama_token ids[CTX];
    token_buf b = {vocab,ids,0,CTX};
    (void)exchange;
    assert(!append(&b,"<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
                   "Answer based on the provided reference information when available. "
                   "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n",1,1));
    assert(!append(&b,"<|im_start|>user\n",1,0));
    assert(!append(&b,"Context:\n",0,0));
    assert(!append(&b,p,0,0));
    assert(!append(&b,"\n\nQuestion: ",0,0));
    assert(!append(&b,q,0,0));
    assert(!append(&b,"\nGive only the number of yards in digits, or UNKNOWN if the report does not say.",0,0));
    assert(!append(&b,"<|im_end|>\n<|im_start|>assistant\n",1,0));
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(!llama_decode(ctx,llama_batch_get_one(ids,b.length)));
    int used = b.length;
    for (;;) {
        const float *v = llama_get_logits_ith(ctx,-1);
        assert(v);
        llama_token best = 0;
        for (int j=0; j<llama_vocab_n_tokens(vocab); ++j) {
            assert(isfinite(v[j]));
            if (v[j] > v[best]) best = j;
        }
        if (llama_vocab_is_eog(vocab,best)) {
            long long elapsed = now()-start;
            struct rusage usage;
            assert(!getrusage(RUSAGE_SELF,&usage));
            long long peak = usage.ru_maxrss;
#ifndef __APPLE__
            peak *= 1024;
#endif
            printf("{\"eog\":%d,\"native_ns\":%lld,\"writes_ns\":%lld,\"peak_bytes\":%lld,\"prompt\":[",
                   best,elapsed,writes,peak);
            for (int j=0; j<b.length; ++j) printf("%s%d",j ? "," : "",ids[j]);
            puts("]}");
            assert(!fflush(stdout));
            return;
        }
        char piece[65536];
        int n = llama_token_to_piece(vocab,best,piece,sizeof(piece),0,true);
        assert(n >= 0);
        long long before = now();
        printf("[%d,\"",best);
        for (int j=0; j<n; ++j) printf("%02x",(unsigned char)piece[j]);
        puts("\"]");
        assert(!fflush(stdout));
        writes += now()-before;
        assert(used < CTX);
        ++used;
        assert(!llama_decode(ctx,llama_batch_get_one(&best,1)));
    }
}

int main(int argc, char **argv) {
    assert(argc == 2);
    ggml_backend_load_all();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model) == 16);
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab) == 65536);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    struct llama_context *ctx = llama_init_from_model(model,cp);
    assert(ctx);
    puts("{\"ready\":true}");
    assert(!fflush(stdout));
    char *line = NULL;
    size_t n = 0;
    while (getline(&line,&n,stdin) != -1) run(vocab,ctx,line);
    assert(feof(stdin));
    free(line);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
