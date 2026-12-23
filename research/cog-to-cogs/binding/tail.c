/* Standalone full-reply observer, sharing the two frozen prompt calculations. */
#include "rotations.h"
#include "ggml-cpu.h"
#include <arm_neon.h>

extern double ggml_vec_soft_max_f32(int,float *,const float *,float);
typedef struct { float x,y; uint32_t count; } item;
static item *data;
static uint32_t *slots,capacity,size;
static int cross,absent,changed,changed16,used,order_errors;
static int alive=511,ambiguous,modified,padded,split,heads;
static head qq[CTX][H],out[CTX][H];
static row kk[CTX],vv[CTX];
static ggml_vec_dot_t product;

static uint32_t find(float x) {
    uint32_t bits;
    memcpy(&bits,&x,sizeof(bits));
    uint32_t k=(bits*2654435761u)>>(32-__builtin_ctz(capacity));
    while (slots[k] && memcmp(&x,&data[slots[k]-1].x,4)) k=(k+1)&(capacity-1);
    return k;
}

static void enlarge(void) {
    capacity=capacity ? capacity*2 : 4096;
    free(slots);
    slots=calloc(capacity,sizeof(*slots));
    data=realloc(data,(capacity/2)*sizeof(*data));
    assert(slots && data);
    for (uint32_t j=0;j<size;j++) slots[find(data[j].x)]=j+1;
}

static float factor(float x,int record) {
    assert(x<=0);
    float y=expf(x);
    if (!record) return y;
    used++;
    uint32_t k=find(x);
    if (!slots[k]) {
        if (cross) { absent++; return y; }
        if (size==capacity/2) { enlarge(); k=find(x); }
        data[size]=(item){x,y,0};
        slots[k]=++size;
    }
    item *value=data+slots[k]-1;
    if (cross) {
        static uint32_t next;
        if (!value->count) order_errors+=next++!=slots[k]-1;
        changed+=y!=value->y;
        changed16+=ggml_fp32_to_fp16(y)!=ggml_fp32_to_fp16(value->y);
    } else assert(value->y==y);
    value->count++;
    return value->y;
}

#include "tiles.h"

/* Keep the denominator and the unnormalized sum of values until both
 * threads' contributions are known. */
typedef struct { float peak,sum; head v; } part;
typedef struct { part a,b; float left,right; } sections;
static void chunk(int h,int start,int stop,int collect,part *p) {
    ggml_fp16_t q[D];
    ggml_fp32_to_fp16_row(qq[0][h],q,D);
    float16x8_t acc[D/8]={0};
    p->peak=-INFINITY;
    p->sum=0;
    for (int j=start;j<stop;j++) {
        float z=weight(q,h,j),s=1,v=1;
        if (z>p->peak) {
            s=factor(p->peak-z,collect);
            p->peak=z;
        } else v=factor(z-p->peak,collect);
        p->sum=fmaf(p->sum,s,v);
        for (int d=0;d<D/8;d++) {
            float16x8_t y=vreinterpretq_f16_u16(vld1q_u16(vv[j][h/2]+8*d));
            acc[d]=vfmaq_f16(vmulq_f16(acc[d],vdupq_n_f16(s)),y,vdupq_n_f16(v));
        }
    }
    for (int d=0;d<D;d++) p->v[d]=(float)acc[d/8][d%8];
}

static void portions(int h,int collect,sections *s) {
    int middle=(padded+1)/2;
    assert(middle<first+1);
    chunk(h,0,middle,collect,&s->a);
    chunk(h,middle,first+1,collect,&s->b);
    assert(factor(-INFINITY,collect)==0 && factor(0,collect)==1);
    float top=fmaxf(s->a.peak,s->b.peak);
    s->left=factor(s->a.peak-top,collect);
    s->right=factor(s->b.peak-top,collect);
}

static float add(float a,float u,float b,float v,int mode) {
    if (mode==0) return fmaf(a,u,b*v);
    if (mode==1) return fmaf(b,v,a*u);
    return a*u+b*v;
}

static void join(const sections *s,int variant,head output) {
    float inv=1.0f/add(s->a.sum,s->left,s->b.sum,s->right,variant/3);
    for (int d=0;d<D;d++)
        output[d]=add(s->a.v[d],s->left,s->b.v[d],s->right,variant%3)*inv;
}

static void observe_head(int j,int h) {
    head native,other;
    float *actual=out[j][h];
    heads++;
    if (width==1 && padded>=512) {
        sections base,mix;
        portions(h,0,&base);
        portions(h,1,&mix);
        split++;
        int found=0;
        for (int a=0;a<9;a++) if (alive&(1<<a)) {
            join(&base,a,native);
            if (memcmp(native,actual,sizeof(head))) alive^=1<<a;
            else {
                head candidate;
                join(&mix,a,candidate);
                if (!found) memcpy(other,candidate,sizeof(other));
                else ambiguous+=!!memcmp(candidate,other,sizeof(other));
                found++;
            }
        }
        assert(found);
    } else {
        rebuild(j,h,0,native);
        assert(!memcmp(native,actual,sizeof(head)));
        rebuild(j,h,1,other);
    }
    for (int d=0;d<D;d++) modified+=!!memcmp(actual+d,other+d,4);
    if (cross) memcpy(actual,other,sizeof(head));
}

static bool callback(struct ggml_tensor *t,bool ask,void *unused) {
    if (ask) return inspect(t,true,unused) || t->op==GGML_OP_FLASH_ATTN_EXT || t->op==GGML_OP_SET_ROWS;
    if (t->op==GGML_OP_SET_ROWS) {
        assert(seen<2 && t->ne[0]==D*H/2 && t->type==GGML_TYPE_F16);
        get(t,seen ? vv : kk,(first+width)*sizeof(row));
        cache[seen++]=t;
    } else if (t->op==GGML_OP_FLASH_ATTN_EXT) {
        assert(seen==2 && ggml_nbytes(t)==width*sizeof(out[0]));
        for (int k=0;k<2;k++) assert(t->src[1+k]->data==cache[k]->data);
        padded=(int)t->src[1]->ne[1];
        assert(padded>=first+width);
        get(t,out,ggml_nbytes(t));
        for (int j=0;j<width;j++) for (int h=0;h<H;h++) observe_head(j,h);
        if (cross) put(t,out,ggml_nbytes(t));
        seen=0;
    } else {
        inspect(t,false,unused);
        if (t->op==GGML_OP_ROPE && t->ne[1]==H) get(t,qq,width*sizeof(qq[0]));
    }
    return true;
}

int main(int argc,char **argv) {
    prepare();
    assert(sizeof(item)==12);
    enlarge();
#ifdef __ANDROID__
    assert(argc==2 || argc==3);
    cross=argc==3;
#else
    assert(argc==3 || argc==4);
    foreign=1;
    cross=argc==4;
    FILE *rot=fopen(argv[2],"rb");
    assert(rot && fread(other,sizeof(other),1,rot)==1 && getc(rot)==EOF && !ferror(rot) && !fclose(rot));
#endif
    if (cross) {
        FILE *f=fopen(argv[argc-1],"rb");
        item x;
        assert(f);
        while (fread(&x,sizeof(x),1,f)==1) {
            if (size==capacity/2) enlarge();
            uint32_t k=find(x.x);
            assert(!slots[k] && x.x<=0 && x.y>=0 && x.y<=1 && !x.count);
            data[size]=x;
            slots[k]=++size;
        }
        assert(size && !ferror(f) && (size_t)ftell(f)==size*sizeof(x) && !fclose(f));
    }
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==H*D);
    vocab=llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    const struct ggml_type_traits_cpu *cpu=ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    product=cpu->vec_dot;
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.cb_eval=callback;
    ctx=llama_init_from_model(model,cp);
    int count,id,n,cut;
    assert(ctx && scanf("%d%d%d%d",&count,&id,&n,&cut)==4 && count==1 && id==0 && n==81 && cut==415);
    llama_token input[CTX],ids[CTX];
    for (int j=0;j<n;j++) assert(scanf("%d",input+j)==1 && (unsigned)input[j]<VOCAB);
    llama_memory_clear(llama_get_memory(ctx),true);
    int step=0;
    static float scores[3][VOCAB];
    for (;;) {
        first=step ? n+step-1 : 0;
        width=step ? 1 : n;
        assert(first+width<=CTX);
        visits[0]=visits[1]=0;
        const float *z=decode(ctx,step ? ids+step-1 : input,width);
        assert(!seen && !loaded[0] && !loaded[1] && visits[0]==B && visits[1]==B);
        if (step==54 || step==129 || step==cut) memcpy(scores[step==54 ? 0 : step==129 ? 1 : 2],z,VOCAB*sizeof(float));
        int tok=ids[step++]=winner(z);
        if (llama_vocab_is_eog(vocab,tok)) { assert(tok==7); break; }
    }
    int report[]={step,checked,miss,heads,split,alive,ambiguous,modified,used,(int)size,absent,changed,changed16,order_errors};
    assert(fwrite(report,sizeof(report),1,stdout)==1);
    assert(fwrite(ids,sizeof(*ids),step,stdout)==(size_t)step);
    assert(fwrite(scores,sizeof(scores),1,stdout)==1);
    assert(fwrite(data,sizeof(*data),size,stdout)==size && !fflush(stdout));
    free(slots);
    free(data);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
