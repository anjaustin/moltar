#define main decision_probe_main
#include "read.c"
#undef main
#include "../../memory/facts.h"

typedef float vector[1024];
static vector boundary[2][N];
static int side, mask, adds;

static bool intercept(struct ggml_tensor *t, bool ask, void *unused) {
    (void)unused;
    if (ask) return active && adds < 4 && t->op == GGML_OP_ADD;
    assert(t->op == GGML_OP_ADD && active);
    if (++adds != 4) return true;
    assert(t->type == GGML_TYPE_F32 && ggml_nbytes(t) == sizeof(boundary[side]));
    assert(t->src[1]->op == GGML_OP_MUL_MAT);
    assert(!strcmp(ggml_get_name(t->src[1]->src[0]),"blk.1.ffn_down.weight"));
    if (mask < 0) get(t,boundary[side],sizeof(boundary[side]));
    else {
        vector buf[N];
        get(t,buf,sizeof(buf));
        assert(!memcmp(buf,boundary[side],sizeof(buf)));
        for (int j = 0; j < N; ++j) {
            int bit = j >= 79 ? j-79 : j-71;
            int changed = bit >= 0 && bit < 5;
            assert(!!memcmp(buf[j],boundary[1-side][j],sizeof(vector)) == changed);
            if (changed && (mask & (1<<bit))) memcpy(buf[j],boundary[1-side][j],sizeof(vector));
        }
        put(t,buf,sizeof(buf));
    }
    return true;
}

static void test(llama_token *input, int i, int m) {
    side = i;
    mask = m;
    adds = 0;
    llama_memory_clear(llama_get_memory(ctx),true);
    active = 1;
    const float *v = decode(ctx,input,N);
    active = 0;
    assert(adds == 4);
    printf("[%d,%d,[",i,m);
    char piece[65536];
    unsigned char bytes[65536];
    size_t n = 0;
    for (int j = 0;; ++j) {
        llama_token id = winner(v);
        printf("%s%d",j ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id == 7); break; }
        int z = llama_token_to_piece(vocab,id,piece,sizeof(piece),0,true);
        assert(z >= 0 && n+z <= sizeof(bytes) && N+j < CTX);
        memcpy(bytes+n,piece,(size_t)z);
        n += z;
        v = decode(ctx,&id,1);
    }
    printf("],\"");
    for (size_t j = 0; j < n; ++j) printf("%02x",bytes[j]);
    puts("\"]");
}

static void line(char *s) {
    assert(fgets(s,256,stdin));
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
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==1024);
    vocab = llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = CTX;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.no_perf = true;
    cp.cb_eval = intercept;
    ctx = llama_init_from_model(model,cp);
    assert(ctx);
    for (int pair = 0; pair < 2; ++pair) {
        llama_token inputs[2][N];
        for (int i = 0; i < 2; ++i) {
            char q[256],route[256],schedule[256];
            line(q);
            line(route);
            line(schedule);
            fact_source sources[] = {{route,0},{schedule,0}};
            fact_result result;
            fact_check(q,sources,2,1,&result);
            printf("[\"reader\",\"%s\",%u,\"%s\",[",fact_reason_name(result.reason),result.sources,result.text);
            for (int j = 0; j < N; ++j) {
                int id;
                assert(scanf("%d",&id)==1 && (unsigned)id < VOCAB);
                inputs[i][j] = id;
                printf("%s%d",j ? "," : "",id);
                if (i) assert((inputs[0][j]!=id)==(j==71 || j==79));
            }
            assert(getchar()=='\n');
            puts("]]");
            test(inputs[i],i,-1);
        }
        int masks[] = {0,1,3,31};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 4; ++j) test(inputs[i],i,masks[j]);
    }
    assert(getchar()==EOF && !ferror(stdin));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return fflush(stdout);
}
