/* Recompute just one read with scores drawn from two native executions. */
#define main decision_probe_main
#include "read.c"
#undef main
#include "ggml-cpu.h"
#include <arm_neon.h>

enum { L = 2, HEAD = 12, ROWS = N+2 };
static example trace[2];
static float z[2][ROWS];
static int group[ROWS], side, select_mask;

static void measure(int f) {
    readout *a = trace[f].block+L;
    const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    ggml_fp16_t query16[D];
    ggml_fp32_to_fp16_row(a->q[HEAD],query16,D);
    for (int j=0; j<ROWS; ++j) {
        float dot;
        cpu->vec_dot(D,&dot,0,a->k[j][HEAD/2],0,query16,0,1);
        assert(isfinite(dot));
        z[f][j] = dot/8;
    }
}

static void combine(int f, int mask, head result) {
    float sum = 0, maximum = -INFINITY;
    float16x8_t acc[D/8] = {0};
    for (int j=0; j<ROWS; ++j) {
        int use = f ^ !!(mask & group[j]);
        float score = z[use][j], old = maximum;
        if (score>maximum) maximum = score;
        float scale = expf(old-maximum), weight = expf(score-maximum);
        sum = fmaf(sum,scale,weight);
        for (int k=0; k<D/8; ++k) {
            const ggml_fp16_t *val = trace[use].block[L].v[j][HEAD/2]+8*k;
            float16x8_t v = vreinterpretq_f16_u16(vld1q_u16(val));
            acc[k] = vfmaq_f16(vmulq_f16(acc[k],vdupq_n_f16(scale)),v,vdupq_n_f16(weight));
        }
    }
    for (int k=0; k<D; ++k) result[k] = (float)acc[k/8][k%8]*(1.0f/sum);
}

static bool intervene(struct ggml_tensor *t, bool ask, void *unused) {
    if (select_mask<0) return observe(t,ask,unused);
    if (ask) return active && t->op==GGML_OP_FLASH_ATTN_EXT;
    assert(active && layer<B && t->ne[0]==D && t->ne[1]==H);
    if (layer++!=L) return true;
    head all[H];
    get(t,all,sizeof(all));
    assert(!memcmp(all,trace[side].block[L].out,sizeof(all)));
    combine(side,select_mask,all[HEAD]);
    if (!select_mask || select_mask==15)
        assert(!memcmp(all[HEAD],trace[side^!!select_mask].block[L].out[HEAD],sizeof(head)));
    put(t,all,sizeof(all));
    return true;
}

static void run_one(int i,int f,int mask) {
    example *x = cases+i;
    llama_memory_clear(llama_get_memory(ctx),true);
    assert(llama_state_seq_set_data(ctx,x->state,x->bytes,0)==x->bytes);
    side = f;
    select_mask = mask;
    base = donor = trace+f;
    base->n = ROWS;
    mode = 'n';
    focus = -1;
    llama_token input = cases[i^f].natural[1];
    printf("[%d,%d,%d,[",i,f,mask);
    int valid = 1, measured = 0;
    double a = 0,b = 0;
    for (int k=2;; ++k) {
        layer = seen = 0;
        active = k==2;
        const float *v = decode(ctx,&input,1);
        if (active) assert(layer==B && !seen);
        active = 0;
        if (k==x->cut && valid) {
            measured = 1;
            a = v[x->low];
            b = v[x->high];
            if (mask<0) memcpy(base->scores,v,sizeof(base->scores));
            if (!mask) assert(!memcmp(base->scores,v,sizeof(base->scores)));
        }
        input = winner(v);
        if (k<x->cut && input!=x->natural[k]) valid = 0;
        if (mask<=0) assert(valid);
        printf("%s%d",k==2 ? "" : ",",input);
        if (llama_vocab_is_eog(vocab,input)) { assert(input==7); break; }
        assert(k+N<CTX);
    }
    if (measured) printf("],[%.17g,%.17g],[",a,b);
    else printf("],[],[");
    if (mask<0) {
        measure(f);
        for (int j=0; j<ROWS; ++j) printf("%s%.9g",j ? "," : "",z[f][j]);
    }
    puts("]]");
}

int main(int argc, char **argv) {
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
    cp.cb_eval = intervene;
    ctx = llama_init_from_model(model,cp);
    int n;
    assert(ctx && scanf("%d",&n)==1 && n>0 && n<=CASES && !(n%2));
    for (int i=0; i<n; ++i) {
        example *x = cases+i;
        assert(scanf("%d%d%d",&x->cut,&x->low,&x->high)==3 && (x->cut==5 || x->cut==7));
        for (int k=0; k<N; ++k) assert(scanf("%d",x->input+k)==1 && (unsigned)x->input[k]<VOCAB);
        for (int k=0; k<10; ++k) assert(scanf("%d",x->natural+k)==1 && (unsigned)x->natural[k]<VOCAB);
    }
    for (int i=0; i<n; ++i) {
        example *x = cases+i;
        llama_memory_clear(llama_get_memory(ctx),true);
        assert(winner(decode(ctx,x->input,N))==x->natural[0]);
        assert(winner(decode(ctx,x->natural,1))==x->natural[1] && x->natural[1]==x->input[95]);
        x->bytes = llama_state_seq_get_size(ctx,0);
        x->state = malloc(x->bytes);
        assert(x->state && llama_state_seq_get_data(ctx,x->state,x->bytes,0)==x->bytes);
        int second = x->input[60]==x->input[71] || x->input[60]==x->input[79] ? 60 : 61;
        assert(x->input[53]!=x->input[second] && (x->input[second]==x->input[71] || x->input[second]==x->input[79]));
        for (int j=0; j<ROWS; ++j)
            group[j] = j==53 || j==second ? 1 : j==71 || j==79 ? 2 : j==95 ? 4 : 8;
        for (int f=0; f<2; ++f) run_one(i,f,-1);
        assert(!memcmp(trace[0].block[L].k,trace[1].block[L].k,(ROWS-1)*sizeof(row)));
        assert(!memcmp(trace[0].block[L].v,trace[1].block[L].v,(ROWS-1)*sizeof(row)));
        for (int f=0; f<2; ++f)
            for (int m=0; m<16; ++m) run_one(i,f,m);
        free(x->state);
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
