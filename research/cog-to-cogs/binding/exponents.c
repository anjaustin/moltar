/* The private build includes the unchanged observer prefix of tables.c.
 * Keep the phone rotations in both arms. Change only scalar expf results
 * measured at the very same binary32 arguments on the other platform. */
#include "rotations.h"
#include "ggml-cpu.h"
#include <arm_neon.h>

extern double ggml_vec_soft_max_f32(int,float *,const float *,float);
typedef struct { float input,output; } event;
static event *dictionary,*record;
static size_t entries,used,capacity;
static int crossing,unknown,changed,changed16,examined,unequal,altered;
static int trace,scanned;
static head qq[CTX][H],out[CTX][H];
static row kk[CTX],vv[CTX];
static ggml_vec_dot_t product;

static int compare(const void *a,const void *b) {
    return memcmp(a,b,sizeof(float));
}

static float factor(float x,int use) {
    assert(x<=0);
    float native=expf(x),value=native;
    if (use && crossing) {
        const event *found=bsearch(&x,dictionary,entries,sizeof(event),compare);
        if (!found) unknown++;
        else value=found->output;
        changed+=native!=value;
        changed16+=ggml_fp32_to_fp16(native)!=ggml_fp32_to_fp16(value);
    }
    if (use) {
        if (used==capacity) {
            capacity=capacity ? 2*capacity : 4096;
            record=realloc(record,capacity*sizeof(event));
            assert(record);
        }
        record[used++]=(event){x,value};
    }
    return value;
}

static float weight(ggml_fp16_t *q,int h,int pos) {
    float z;
    product(D,&z,0,kk[pos][h/2],0,q,0,1);
    return z/8;
}

static void rebuild(int pos,int h,int use,head result) {
    ggml_fp16_t q[D];
    ggml_fp32_to_fp16_row(qq[pos][h],q,D);
    float peak=-INFINITY,sum=0;
    if (width==1) {
        float16x8_t acc[D/8]={0};
        for (int j=0;j<=first;j++) {
            float z=weight(q,h,j),scale=1,p=1;
            if (z>peak) {
                scale=factor(peak-z,use);
                peak=z;
            } else p=factor(z-peak,use);
            sum=fmaf(sum,scale,p);
            for (int d=0;d<D/8;d++) {
                float16x8_t v=vreinterpretq_f16_u16(vld1q_u16(vv[j][h/2]+8*d));
                acc[d]=vfmaq_f16(vmulq_f16(acc[d],vdupq_n_f16(scale)),v,vdupq_n_f16(p));
            }
        }
        for (int d=0;d<D;d++) result[d]=(float)acc[d/8][d%8]*(1.0f/sum);
    } else {
        float acc[D]={0};
        for (int j=0;j<=pos;j+=16) {
            float old=peak,scores[16],p[16];
            for (int k=0;k<16;k++) {
                scores[k]=j+k>pos ? -INFINITY : weight(q,h,j+k);
                peak=fmaxf(peak,scores[k]);
            }
            if (old<peak) {
                float scale=factor(old-peak,use);
                sum*=scale;
                for (int d=0;d<D;d++) acc[d]*=scale;
            }
            sum=(float)((double)sum+ggml_vec_soft_max_f32(16,p,scores,peak));
            for (int k=0;k<16 && j+k<=pos;k++) {
                head v;
                ggml_fp16_to_fp32_row(vv[j+k][h/2],v,D);
                for (int d=0;d<D;d++) acc[d]=fmaf(p[k],v[d],acc[d]);
            }
        }
        for (int d=0;d<D;d++) result[d]=acc[d]*(1.0f/sum);
    }
}

static bool attention(struct ggml_tensor *t,bool ask,void *unused) {
    if (ask) return inspect(t,true,unused) || (trace &&
                  (t->op==GGML_OP_FLASH_ATTN_EXT || t->op==GGML_OP_SET_ROWS));
    if (t->op==GGML_OP_MUL || t->op==GGML_OP_ROPE) {
        inspect(t,false,unused);
        if (trace && t->op==GGML_OP_ROPE && t->ne[1]==H) get(t,qq,width*sizeof(qq[0]));
    } else if (t->op==GGML_OP_SET_ROWS) {
        assert(trace && seen<2 && t->ne[0]==D*H/2 && t->type==GGML_TYPE_F16);
        get(t,seen ? vv : kk,(first+width)*sizeof(row));
        cache[seen++]=t;
    } else {
        assert(t->op==GGML_OP_FLASH_ATTN_EXT && trace && seen==2);
        assert(ggml_nbytes(t)==width*sizeof(out[0]) && t->src[1]->ne[1]<512);
        for (int j=0;j<2;j++) assert(t->src[j+1]->data==cache[j]->data);
        get(t,out,ggml_nbytes(t));
        for (int j=0;j<width;j++) for (int h=0;h<H;h++) {
            head native,mixed;
            rebuild(j,h,0,native);
            rebuild(j,h,1,mixed);
            for (int d=0;d<D;d++) {
                examined++;
                if (memcmp(native+d,out[j][h]+d,4)) unequal++;
                if (memcmp(native+d,mixed+d,4)) {
                    altered++;
                    out[j][h][d]=mixed[d];
                }
            }
        }
        if (crossing) put(t,out,ggml_nbytes(t));
        seen=0;
        scanned++;
    }
    return true;
}

static void run_case(int i,int n,int cut) {
    static llama_token input[CTX],ids[CTX];
    static float scores[VOCAB];
    assert(n>0 && n+cut<256);
    for (int j=0;j<n;j++) assert(scanf("%d",input+j)==1 && (unsigned)input[j]<VOCAB);
    llama_memory_clear(llama_get_memory(ctx),true);
    checked=miss=edits=rounds=seen=scanned=0;
    used=unknown=changed=changed16=examined=unequal=altered=0;
    int step=0;
    memset(scores,0,sizeof(scores));
    for (;;) {
        first=step ? n+step-1 : 0;
        width=step ? 1 : n;
        assert(first+width<=CTX);
        trace=step<=cut;
        visits[0]=visits[1]=0;
        const float *z=decode(ctx,step ? ids+step-1 : input,width);
        assert(!loaded[0] && !loaded[1] && visits[0]==B && visits[1]==B);
        if (step==cut) memcpy(scores,z,sizeof(scores));
        int tok=ids[step++]=winner(z);
        if (llama_vocab_is_eog(vocab,tok)) { assert(tok==7); break; }
    }
    assert(checked==(n+step-1)*B*(H+H/2)*D && used<INT32_MAX);
    int header[]={i,step,checked,miss,scanned,examined,unequal,altered,(int)used,unknown,changed,changed16};
    assert(fwrite(header,sizeof(header),1,stdout)==1);
    assert(fwrite(ids,sizeof(*ids),step,stdout)==(size_t)step);
    assert(fwrite(scores,sizeof(scores),1,stdout)==1);
    assert(fwrite(record,sizeof(event),used,stdout)==used && !fflush(stdout));
}

int main(int argc,char **argv) {
    prepare();
    FILE *f;
#ifdef __ANDROID__
    assert(argc==2 || argc==3);
    foreign=0;
    crossing=argc==3;
#else
    assert(argc==3 || argc==4);
    foreign=1;
    f=fopen(argv[2],"rb");
    assert(f && fread(other,sizeof(other),1,f)==1 && getc(f)==EOF && !ferror(f) && !fclose(f));
    crossing=argc==4;
#endif
    if (crossing) {
        f=fopen(argv[argc-1],"rb");
        assert(f && !fseek(f,0,SEEK_END));
        long end=ftell(f);
        assert(end>0 && !(end%sizeof(event)) && !fseek(f,0,SEEK_SET));
        entries=(size_t)end/sizeof(event);
        dictionary=malloc(entries*sizeof(event));
        assert(dictionary && fread(dictionary,sizeof(event),entries,f)==entries && !fclose(f));
        for (size_t j=1;j<entries;j++) assert(compare(dictionary+j-1,dictionary+j)<0);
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
    cp.cb_eval=attention;
    ctx=llama_init_from_model(model,cp);
    int count;
    assert(ctx && scanf("%d",&count)==1 && count>0);
    for (int i=0;i<count;i++) {
        int id,n,cut;
        assert(scanf("%d%d%d",&id,&n,&cut)==3);
        run_case(id,n,cut);
    }
    free(dictionary);
    free(record);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return fflush(stdout);
}
