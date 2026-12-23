/* Force a single attention output to the value at one prompt position.
 * The prompt and every decoder input remain the model's own. */
#define main decision_probe_main
#include "read.c"
#undef main
#include "ggml-cpu.h"

static float preference(const readout *a,int h,int pos) {
    const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    ggml_fp16_t q[D];
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    ggml_fp32_to_fp16_row(a->q[h],q,D);
    float z;
    cpu->vec_dot(D,&z,0,a->k[pos][h/2],0,q,0,1);
    assert(isfinite(z));
    return z/8;
}

static const float *record(llama_token token, int decision, int restore) {
    base = cases+(decision?2:0);
    donor = cases+1;
    layer = seen = 0;
    mode = restore ? 'h' : 'n';
    focus = restore ? 2 : -1;
    which = 12;
    active = 1;
    const float *v = decode(ctx,&token,1);
    active = 0;
    assert(layer==B && !seen);
    return v;
}

static void emit(llama_token id,char *text,size_t *used,size_t room) {
    int n = llama_token_to_piece(vocab,id,text+*used,(int)(room-*used),0,true);
    assert(n>=0 && *used+(size_t)n<=room);
    *used += n;
}

static void step(int i,int which_run,int pos,int start,int num) {
    example *x = cases;
    if (which_run>=0) {
        llama_memory_clear(llama_get_memory(ctx),true);
        assert(llama_state_seq_set_data(ctx,x->state,x->bytes,0)==x->bytes);
        float *result = cases[1].block[2].out[12];
        if (!which_run) memcpy(result,x->block[2].out[12],sizeof(head));
        else {
            assert(pos>=0 && pos<x->n);
            ggml_fp16_to_fp32_row(x->block[2].v[pos][6],result,D);
        }
    }
    printf("[%d,%d,%d,[",i,which_run,pos);
    char text[65536];
    size_t used = 0;
    for (int j=0; j<=start; ++j) {
        printf("%d,",x->natural[j]);
        emit(x->natural[j],text,&used,sizeof(text));
    }
    int valid = 1, measured = 0;
    float logit[2],attn[2];
    const float *v = record(x->natural[start],0,which_run>=0);
    if (which_run<0) memcpy(x->scores,v,sizeof(x->scores));
    if (!which_run) assert(!memcmp(x->scores,v,sizeof(x->scores)));
    for (int k=start+1;; ++k) {
        if (valid && k==x->cut) {
            int h = x->cut-start==4 ? 4 : 15;
            for (int j=0; j<2; ++j) {
                logit[j] = v[x->input[num+j*7]];
                attn[j] = preference(cases[2].block+5,h,num+j*7);
            }
            measured = 1;
        }
        llama_token id = winner(v);
        printf("%s%d",k==start+1 ? "" : ",",id);
        if (k<x->cut) {
            if (which_run<0) x->natural[k] = id;
            else if (id!=x->natural[k]) valid = 0;
        }
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        emit(id,text,&used,sizeof(text));
        assert(k+N<CTX);
        v = valid && k+1==x->cut ? record(id,1,0) : decode(ctx,&id,1);
    }
    printf("],[");
    if (measured) printf("%.17g,%.17g,%.9g,%.9g",logit[0],logit[1],attn[0],attn[1]);
    printf("],[");
    if (which_run<0) {
        assert(measured);
        for (int j=0; j<x->n; ++j)
            printf("%s%.9g",j ? "," : "",preference(x->block+2,12,j));
    }
    printf("],\"");
    for (size_t j=0; j<used; ++j) printf("%02x",(unsigned char)text[j]);
    puts("\"]");
}

int main(int argc,char **argv) {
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
    cp.cb_eval = observe;
    ctx = llama_init_from_model(model,cp);
    int n;
    assert(ctx && scanf("%d",&n)==1 && n>0);
    for (int i=0; i<n; ++i) {
        int len,t,r,u,q;
        example *x = cases;
        assert(scanf("%d%d%d%d%d",&len,&t,&r,&u,&q)==5);
        assert((len==98 || len==113) && (t==56 || t==71) && q==len-18);
        for (int j=0; j<len; ++j) assert(scanf("%d",x->input+j)==1 && (unsigned)x->input[j]<VOCAB);
        assert(x->input[t]!=x->input[t+8] && (x->input[t]==x->input[q] || x->input[t+8]==x->input[q]));
        llama_memory_clear(llama_get_memory(ctx),true);
        x->natural[0] = winner(decode(ctx,x->input,len));
        int start = x->natural[0]==22531;
        if (start) x->natural[1] = winner(decode(ctx,x->natural,1));
        int hour = x->input[t+4]!=x->input[t+11];
        int num = t+(hour?4:6);
        assert(x->input[num]!=x->input[num+7]);
        x->cut = start+(hour?4:6);
        x->n = len+start+1;
        cases[2].n = len+x->cut;
        x->bytes = llama_state_seq_get_size(ctx,0);
        x->state = malloc(x->bytes);
        assert(x->state && llama_state_seq_get_data(ctx,x->state,x->bytes,0)==x->bytes);
        step(i,-1,-1,start,num);
        int best = 0;
        for (int j=1; j<x->n; ++j)
            if (preference(x->block+2,12,j)>preference(x->block+2,12,best)) best = j;
        int right = preference(x->block+2,12,t+8)>preference(x->block+2,12,t);
        step(i,0,-1,start,num);
        step(i,1,t+right*8,start,num);
        step(i,2,t+(1-right)*8,start,num);
        step(i,3,q,start,num);
        step(i,4,best,start,num);
        if (len==113) {
            assert(r>=0 && r<u && u<q && x->input[r]!=x->input[u]);
            int first = x->input[r]==x->input[q];
            assert(first || x->input[u]==x->input[q]);
            step(i,5,first?r:u,start,num);
            step(i,6,first?u:r,start,num);
        }
        free(x->state);
        assert(!fflush(stdout));
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
