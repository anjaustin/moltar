/* One key from one occurrence. No new query, value or vocabulary scores
 * are supplied to the model. Keep later writes of the prefix intact. */
#define main decision_probe_main
#include "read.c"
#undef main
#include "ggml-cpu.h"

enum { END=66, KV=1 };
typedef float logits[VOCAB];
typedef struct {
    row kv[B][2][END];
    head prefill[N][H], q[3][2];
    logits *scores;
    int count;
} state;
static state saved[4];
static int side,source,position;

static bool change(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (ask) return active && (t->op==GGML_OP_FLASH_ATTN_EXT || t->op==GGML_OP_SET_ROWS ||
        (t->op==GGML_OP_ROPE && ggml_nelements(t)==N*H*D));
    assert(layer<B && ggml_is_contiguous(t));
    state *x=saved+side;
    if (t->op==GGML_OP_ROPE) {
        if (layer==1) {
            assert(t->ne[0]==D && t->ne[1]==H && t->type==GGML_TYPE_F32);
            int pos[]={71,79,95};
            for (int j=0;j<3;j++) {
                head v[2];
                ggml_backend_tensor_get(t,v,(pos[j]*H+2)*sizeof(head),sizeof(v));
                if (source<0) memcpy(x->q[j],v,sizeof(v));
                else assert(!memcmp(v,x->q[j],sizeof(v)));
            }
        }
    } else if (t->op==GGML_OP_SET_ROWS) {
        assert(seen<2 && t->ne[0]==H/2*D && t->type==GGML_TYPE_F16);
        int which=seen++;
        cache[which]=t;
        row *own=x->kv[layer][which];
        if (source<0) get(t,own,END*sizeof(row));
        else {
            row check[END];
            get(t,check,sizeof(check));
            assert(!memcmp(check,own,sizeof(check)));
            if (layer==1 && !which) {
                ggml_fp16_t *src=saved[source].kv[1][0][position][KV];
                size_t n=sizeof(check[0][KV]);
                assert((source==side)==!memcmp(src,own[position][KV],n));
                ggml_backend_tensor_set(t,src,position*sizeof(row)+KV*n,n);
            }
        }
    } else {
        assert(t->op==GGML_OP_FLASH_ATTN_EXT && seen==2 && t->ne[2]==N);
        for (int a=0;a<2;a++) assert(cache[a]->data==t->src[a+1]->data);
        if (layer==1) {
            static head out[N][H];
            assert(ggml_nbytes(t)==sizeof(out));
            if (source<0) get(t,x->prefill,sizeof(out));
            else {
                get(t,out,sizeof(out));
                for (int j=0;j<N;j++) for (int h=0;h<H;h++)
                    if (h/2!=KV || j<position || side==source)
                        assert(!memcmp(out[j][h],x->prefill[j][h],sizeof(head)));
                put(t,x->prefill,END*sizeof(out[0]));
                ggml_fp16_t v[D];
                ggml_backend_tensor_get(cache[0],v,position*sizeof(row)+KV*sizeof(v),sizeof(v));
                assert(!memcmp(v,saved[source].kv[1][0][position][KV],sizeof(v)));
            }
        }
        layer++;
        seen=0;
    }
    return true;
}

static void sample(int i,int a,int m) {
    side=a;
    source=m<0 ? -1 : a^m;
    state *x=saved+a;
    llama_token *input=cases[a].input;
    position=53;
    if (m>0) {
        int n=0;
        for (int j=0;j<N;j++) if (input[j]!=cases[source].input[j]) { position=j; n++; }
        assert(n==1 && (position==53 || position==61));
    }
    layer=seen=0;
    llama_memory_clear(llama_get_memory(ctx),true);
    active=1;
    const float *v=decode(ctx,input,N);
    active=0;
    assert(layer==B && !seen);
    int pos=input[75]==input[82] ? 77 : 75;
    if (m<0) cases[a].cut=pos-71+(winner(v)==22531);
    printf("[%d,%d,[",i+a,m);
    double z[2]={0};
    int exact=1,n=0;
    for (;;) {
        if (m<0) {
            x->scores=realloc(x->scores,(n+1)*sizeof(logits));
            assert(x->scores);
            memcpy(x->scores[n],v,sizeof(logits));
        } else if (n>=x->count || memcmp(x->scores[n],v,sizeof(logits))) exact=0;
        if (n==cases[a].cut) { z[0]=v[input[pos]]; z[1]=v[input[pos+7]]; }
        llama_token id=winner(v);
        printf("%s%d",n ? "," : "",id);
        ++n;
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        assert(n+N<=CTX);
        v=decode(ctx,&id,1);
    }
    if (m<0) x->count=n;
    if (n!=x->count) exact=0;
    assert(m || exact);
    printf("],[%.17g,%.17g],%d,%d]\n",z[0],z[1],m<0 ? -1 : exact,m>0 ? position : -1);
}

static void write_vectors(FILE *f) {
    const struct ggml_type_traits_cpu *cpu=ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    for (int a=0;a<4;a++) {
        state *x=saved+a;
        assert(fwrite(x->q,sizeof(x->q),1,f)==1);
        for (int b=0;b<2;b++)
            assert(fwrite(x->kv[1][0][53+8*b][KV],D*sizeof(ggml_fp16_t),1,f)==1);
        for (int j=0;j<3;j++) for (int h=0;h<2;h++) {
            ggml_fp16_t q16[D];
            ggml_fp32_to_fp16_row(x->q[j][h],q16,D);
            for (int k=0;k<4;k++) for (int b=0;b<2;b++) {
                float score;
                cpu->vec_dot(D,&score,0,saved[k].kv[1][0][53+8*b][KV],0,q16,0,1);
                score/=8;
                assert(isfinite(score) && fwrite(&score,sizeof(score),1,f)==1);
            }
        }
    }
}

int main(int argc,char **argv) {
    assert(argc==3);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==H*D);
    vocab=llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.cb_eval=change;
    ctx=llama_init_from_model(model,cp);
    FILE *f=fopen(argv[2],"wbx");
    int n;
    assert(f && ctx && scanf("%d",&n)==1 && n>0);
    for (int i=0;i<n;i++) {
        for (int a=0;a<4;a++) {
            for (int j=0;j<N;j++) assert(scanf("%d",cases[a].input+j)==1 && (unsigned)cases[a].input[j]<VOCAB);
            sample(4*i,a,-1);
        }
        write_vectors(f);
        for (int a=0;a<4;a++) for (int m=0;m<3;m++) sample(4*i,a,m);
        assert(!fflush(f) && !fflush(stdout));
    }
    for (int a=0;a<4;a++) free(saved[a].scores);
    assert(!fclose(f));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
