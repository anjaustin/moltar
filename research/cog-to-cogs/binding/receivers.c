#define main decision_probe_main
#include "read.c"
#undef main
#include "ggml-cpu.h"
#include <arm_neon.h>

enum { END=66, KV=1, L=1, FULL=255, LETTERS=256, REST=257 };
typedef float distribution[VOCAB];
typedef struct {
    row prefix[B][2][END];
    head prefill[N][H];
    distribution *z[2];
    int count[2];
} record;
static record logs[2];
static int side, arm, second, step, subject, checked;
static head q[H];
static row keys[CTX], values[CTX];

/* For a split decoder read, exactly one of the two heads may see the
 * original prefix. The entire suffix, including the current query and
 * all values, comes from this run. */
static void compute(int h,int original,head result) {
    const struct ggml_type_traits_cpu *cpu=ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    ggml_fp16_t query16[D];
    ggml_fp32_to_fp16_row(q[h],query16,D);
    float16x8_t acc[D/8]={0};
    float top=-INFINITY, sum=0;
    for (int j=0;j<N+step;j++) {
        const ggml_fp16_t *key=original && j<END ? logs[side].prefix[L][0][j][KV] : keys[j][KV];
        float dot;
        cpu->vec_dot(D,&dot,0,key,0,query16,0,1);
        float score=dot/8, old=top;
        if (score>top) top=score;
        float scale=expf(old-top), weight=expf(score-top);
        sum=fmaf(sum,scale,weight);
        for (int d=0;d<D/8;d++) {
            float16x8_t v=vreinterpretq_f16_u16(vld1q_u16(values[j][KV]+8*d));
            acc[d]=vfmaq_f16(vmulq_f16(acc[d],vdupq_n_f16(scale)),v,vdupq_n_f16(weight));
        }
    }
    for (int d=0;d<D;d++) result[d]=(float)acc[d/8][d%8]*(1.0f/sum);
}

static int group(int j,int h) {
    if (h==3) return 16;
    if (j<86) return j==71 || j==79 ? 1 : 2;
    return j==95 ? 4 : 8;
}

static void adjust(struct ggml_tensor *t) {
    record *x=logs+side;
    int mask=arm==-1 ? 0 : arm==-2 || arm>FULL ? FULL : arm;
    if (step) {
        assert(ggml_nbytes(t)==H*sizeof(head));
        if (mask==FULL || !mask) return;
        head out[H], check;
        get(t,out,sizeof(out));
        for (int h=2;h<4;h++) {
            compute(h,0,check);
            assert(!memcmp(check,out[h],sizeof(check)));
            checked++;
            int flag=h==3 ? 128 : step==subject ? 32 : 64;
            if (!(mask&flag)) compute(h,1,out[h]);
        }
        put(t,out,sizeof(out));
        return;
    }
    assert(ggml_nbytes(t)==sizeof(x->prefill));
    if (arm==-1) {
        get(t,x->prefill,sizeof(x->prefill));
        return;
    }
    static head buf[N][H];
    get(t,buf,sizeof(buf));
    for (int j=0;j<N;j++) for (int h=0;h<H;h++) {
        if (h/2!=KV) assert(!memcmp(buf[j][h],x->prefill[j][h],sizeof(head)));
        if (j<END || !(mask&group(j,h))) memcpy(buf[j][h],x->prefill[j][h],sizeof(head));
    }
    put(t,buf,sizeof(buf));
    if (!mask) put(cache[0],x->prefix[L][0],END*sizeof(row));
}

static bool receive(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (ask) return active && (t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_FLASH_ATTN_EXT ||
                              (step && t->op==GGML_OP_ROPE && ggml_nelements(t)==H*D));
    assert(layer<B && ggml_is_contiguous(t));
    if (t->op==GGML_OP_ROPE) {
        if (layer==L) get(t,q,sizeof(q));
    } else if (t->op==GGML_OP_FLASH_ATTN_EXT) {
        assert(seen==2 && t->ne[2]==(step ? 1 : N));
        for (int j=0;j<2;j++) assert(t->src[j+1]->data==cache[j]->data);
        if (layer==L) adjust(t);
        layer++;
        seen=0;
    } else {
        assert(t->op==GGML_OP_SET_ROWS && seen<2 && t->type==GGML_TYPE_F16 && t->ne[0]==D*H/2);
        int value=seen++;
        cache[value]=t;
        if (step) {
            if (layer==L) get(t,value ? values : keys,(N+step)*sizeof(row));
            return true;
        }
        row *own=logs[side].prefix[layer][value];
        if (arm==-1) get(t,own,END*sizeof(row));
        else {
            row buf[END];
            get(t,buf,sizeof(buf));
            assert(!memcmp(buf,own,sizeof(buf)));
            if (layer==L && !value) {
                for (int j=0;j<END;j++) {
                    int letter=j==53 || j==second;
                    if ((arm==LETTERS && !letter) || (arm==REST && letter)) continue;
                    memcpy(buf[j][KV],logs[1-side].prefix[L][0][j][KV],sizeof(buf[j][KV]));
                }
                put(t,buf,sizeof(buf));
            }
        }
    }
    return true;
}

static void sample(int i,int m) {
    side=i&1;
    arm=m;
    record *x=logs+side;
    base=cases+side;
    llama_memory_clear(llama_get_memory(ctx),true);
    int exact=3, slot=m==-1 ? 0 : 1;
    double a=0,b=0;
    int pos=base->input[75]==base->input[82] ? 77 : 75;
    printf("[%d,%d,[",i,m);
    llama_token id=0;
    checked=0;
    for (step=0;;step++) {
        seen=layer=0;
        active=1;
        const float *v=step ? decode(ctx,&id,1) : decode(ctx,base->input,N);
        active=0;
        assert(layer==B && !seen);
        id=winner(v);
        if (!step) {
            subject=1+(id==22531);
            if (m==-1) base->cut=pos-71+(id==22531);
        }
        if (step==base->cut) {
            a=v[base->input[pos]];
            b=v[base->input[pos+7]];
        }
        if (m<0) {
            x->z[slot]=realloc(x->z[slot],(step+1)*sizeof(distribution));
            assert(x->z[slot]);
            memcpy(x->z[slot][step],v,sizeof(distribution));
        } else for (int j=0;j<2;j++)
            if (step>=x->count[j] || memcmp(x->z[j][step],v,sizeof(distribution))) exact &= ~(1<<j);
        printf("%s%d",step ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        assert(step+N+1<=CTX);
    }
    if (m<0) x->count[slot]=step+1;
    else for (int j=0;j<2;j++) if (step+1!=x->count[j]) exact &= ~(1<<j);
    if (!m || m==FULL) assert(exact&(m ? 2 : 1));
    printf("],[%.17g,%.17g],%d,%d]\n",a,b,m<0 ? -1 : exact,checked);
}

int main(int argc,char **argv) {
    assert(argc==2);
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
    cp.cb_eval=receive;
    ctx=llama_init_from_model(model,cp);
    int pairs,count,masks[64];
    assert(ctx && scanf("%d%d",&pairs,&count)==2 && pairs>0 && count>0 && count<=64);
    for (int i=0;i<count;i++) assert(scanf("%d",masks+i)==1 && (unsigned)masks[i]<=REST);
    for (int j=0;j<pairs;j++) {
        int i;
        assert(scanf("%d",&i)==1 && !(i&1) && i>=0);
        for (int f=0;f<2;f++) for (int k=0;k<N;k++)
            assert(scanf("%d",cases[f].input+k)==1 && (unsigned)cases[f].input[k]<VOCAB);
        second=cases[0].input[60]==cases[1].input[60] ? 61 : 60;
        for (int k=0;k<N;k++) assert((cases[0].input[k]!=cases[1].input[k])==(k==53 || k==second));
        for (int f=0;f<2;f++) sample(i+f,-1);
        for (int f=0;f<2;f++) {
            sample(i+f,-2);
            for (int k=0;k<count;k++) sample(i+f,masks[k]);
        }
        assert(!fflush(stdout));
    }
    for (int f=0;f<2;f++) for (int j=0;j<2;j++) free(logs[f].z[j]);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
