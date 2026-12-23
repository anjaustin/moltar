/* Cross-device arithmetic probe. The only edits are in the second
 * attention block during the prompt. No forced generation. */
#define main decision_probe_main
#include "read.c"
#undef main
#include "ggml-cpu.h"

extern double ggml_vec_soft_max_f32(int, float *, const float *, float);
enum { P=112, R=71, W=H*D, T=16, NT=R/T+1, NV=4, PACK=34, NG=W/32 };
typedef float vector[W];
typedef float distribution[VOCAB];
typedef struct {
    float z[NT*T], weights[NT*T], scale[NT], sums[NT], result[D];
} tiles;
typedef struct {
    vector q0[P], q[P];
    float k0[P][W/2], k[P][W/2];
    row k16[P], v16[P];
    vector out[P];
    unsigned char blocks[P][NG][PACK];
    tiles detail[H];
} read_block;
typedef struct {
    float phase[P][D/2][3];
    read_block attn[2];
    distribution z[NV];
} recording;
static recording here, there;
static int edit, nq, nk;
static llama_token input[P], ids[CTX];

static int differs(float a,float b) {
    return memcmp(&a,&b,sizeof(float))!=0;
}

static void angles(struct ggml_tensor *t) {
    assert(t->op_params[1]==D && t->op_params[2]==GGML_ROPE_TYPE_NEOX && !t->src[2]);
    float params[4];
    memcpy(params,t->op_params+5,sizeof(params));
    assert(params[0]==1000000 && params[1]==1 && params[2]==0 && params[3]==1);
    int pos[P];
    get(t->src[1],pos,sizeof(pos));
    for (int j=0;j<P;j++) {
        assert(pos[j]==j);
        float theta = pos[j];
        for (int k=0;k<D/2;k++) {
            float *v = here.phase[j][k];
            v[0] = theta;
            v[1] = cosf(theta);
            v[2] = sinf(theta);
            theta *= powf(params[0],-2.0f/D);
        }
    }
}

/* This is an independent calculation on recorded prompt inputs. */
static void rebuild(const read_block *x, int h, tiles *u, const tiles *other, int flags) {
    const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(GGML_TYPE_F16);
    assert(cpu && cpu->vec_dot_type==GGML_TYPE_F16);
    ggml_fp16_t query16[D];
    ggml_fp32_to_fp16_row(x->q[R]+h*D,query16,D);
    float top = -INFINITY, sum = 0, acc[D] = {0};
    for (int j=0;j<NT;j++) {
        float old = top, *z = u->z+j*T, *a = u->weights+j*T;
        for (int k=0;k<T;k++) {
            int ix = j*T+k;
            cpu->vec_dot(D,z+k,0,x->k16[ix][h/2],0,query16,0,1);
            z[k] = ix>R ? -INFINITY : z[k]/8;
            top = fmaxf(top,z[k]);
        }
        float scale = flags&1 ? other->scale[j] : expf(old-top);
        u->scale[j] = scale;
        sum *= scale;
        for (int d=0;d<D;d++) acc[d] *= scale;
        double increment = ggml_vec_soft_max_f32(T,a,z,top);
        if (flags&2) {
            memcpy(a,other->weights+j*T,T*sizeof(float));
            increment = 0;
            for (int k=0;k<T;k+=4)
                increment += (a[k]+a[k+1])+(a[k+2]+a[k+3]);
        }
        u->sums[j] = sum = (float)((double)sum+increment);
        for (int k=0;k<T;k++) {
            float v[D];
            ggml_fp16_to_fp32_row(x->v16[j*T+k][h/2],v,D);
            for (int d=0;d<D;d++) acc[d] = fmaf(a[k],v[d],acc[d]);
        }
    }
    for (int d=0;d<D;d++) u->result[d] = acc[d]*(1.0f/sum);
}

static void rotated(struct ggml_tensor *t, read_block *x, const read_block *y) {
    int q = t->ne[1]==H;
    size_t n = q ? sizeof(x->q) : sizeof(x->k);
    assert(t->ne[0]==D && t->ne[2]==P && t->type==GGML_TYPE_F32 && ggml_nbytes(t)==n);
    if (q) nq++; else nk++;
    if (edit<0) {
        angles(t);
        get(t->src[0],q ? (void *)x->q0 : (void *)x->k0,n);
        get(t,q ? (void *)x->q : (void *)x->k,n);
    } else if (layer==1) {
        if (edit==(q ? 1 : 2) || edit==3)
            put(t,q ? (const void *)y->q : (const void *)y->k,n);
        if (q && edit==22) {
            vector mix;
            for (int j=0;j<W;j++) {
                float a=x->q[R][j], b=y->q[R][j];
                mix[j] = ggml_fp32_to_fp16(a)==ggml_fp32_to_fp16(b) ? a : b;
            }
            ggml_backend_tensor_set(t,mix,R*sizeof(vector),sizeof(vector));
        }
    }
}

static bool inspect(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (ask) return active && layer<2 && (t->op==GGML_OP_ROPE || t->op==GGML_OP_SET_ROWS ||
                                          t->op==GGML_OP_FLASH_ATTN_EXT);
    assert(active && layer<2 && ggml_is_contiguous(t));
    read_block *x = &here.attn[layer], *y = &there.attn[layer];
    if (t->op==GGML_OP_ROPE) {
        rotated(t,x,y);
        return true;
    }
    if (t->op==GGML_OP_SET_ROWS) {
        assert(seen<2 && t->type==GGML_TYPE_F16 && t->ne[0]==W/2);
        if (edit<0) get(t,seen ? x->v16 : x->k16,sizeof(x->k16));
        if (edit==23 && layer==1 && !seen) put(t,y->k16,sizeof(y->k16));
        cache[seen++] = t;
        return true;
    }
    assert(t->op==GGML_OP_FLASH_ATTN_EXT && seen==2 && nq==layer+1 && nk==nq);
    for (int j=0;j<2;j++) assert(cache[j]->data==t->src[1+j]->data);
    assert(t->ne[0]==D && t->ne[1]==H && t->ne[2]==P && ggml_nbytes(t)==sizeof(x->out));
    if (edit<0) {
        get(t,x->out,sizeof(x->out));
        const struct ggml_type_traits_cpu *cpu = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        assert(cpu && cpu->from_float && ggml_type_size(GGML_TYPE_Q8_0)==PACK);
        for (int j=0;j<P;j++) cpu->from_float(x->out[j],x->blocks[j],W);
        for (int h=0;h<H;h++) rebuild(x,h,x->detail+h,NULL,0);
    } else if (layer==1 && (edit==0 || (edit>=4 && edit!=22 && edit!=23))) {
        static vector buf[P];
        get(t,buf,sizeof(buf));
        assert(!memcmp(buf,x->out,sizeof(buf)));
        if (edit>=4 && edit<20) {
            int j = (edit-4)*D;
            memcpy(buf[R]+j,y->out[R]+j,D*sizeof(float));
        } else if (edit==20) memcpy(buf[R],y->out[R],sizeof(vector));
        else if (edit==21) {
            memcpy(buf,y->out,sizeof(buf));
            memcpy(buf[R],x->out[R],sizeof(vector));
        } else if (edit>=24 && edit<28) {
            for (int h=0;h<H;h++) {
                tiles u;
                rebuild(x,h,&u,y->detail+h,edit-24);
                memcpy(buf[R]+D*h,u.result,sizeof(head));
            }
        } else if (edit>=1000) {
            int j=edit-1000;
            assert(j<W);
            buf[R][j]=y->out[R][j];
        } else if (edit>=100) {
            int j=32*(edit-100);
            assert(j<W);
            memcpy(buf[R]+j,y->out[R]+j,32*sizeof(float));
        } else assert(!edit);
        put(t,buf,sizeof(buf));
    }
    seen=0;
    ++layer;
    return true;
}

static void sample_phase(int arm) {
    edit=arm;
    layer=seen=nq=nk=0;
    llama_memory_clear(llama_get_memory(ctx),true);
    active=1;
    const float *v=decode(ctx,input,P);
    active=0;
    assert(layer==2 && !seen);
    int n=0, exact=3;
    double a=0,b=0;
    for (;;) {
        ids[n]=winner(v);
        if (n<NV) {
            if (arm<0) memcpy(here.z[n],v,sizeof(distribution));
            if (memcmp(v,here.z[n],sizeof(distribution))) exact &= ~1;
            if (memcmp(v,there.z[n],sizeof(distribution))) exact &= ~2;
            if (n==3) { a=v[856]; b=v[7485]; }
        }
        ++n;
        if (llama_vocab_is_eog(vocab,ids[n-1])) { assert(ids[n-1]==7); break; }
        assert(P+n<=CTX);
        v=decode(ctx,ids+n-1,1);
    }
    if (arm<0) assert(fwrite(&here,sizeof(here),1,stdout)==1);
    printf("[%d,%d,[%.17g,%.17g],[",arm,exact,a,b);
    for (int i=0;i<n;i++) printf("%s%d",i ? "," : "",ids[i]);
    puts("]]");
    assert(!fflush(stdout));
}

int main(int argc,char **argv) {
    assert(argc==2 || argc==3);
    if (argc==3) {
        FILE *f=fopen(argv[2],"rb");
        assert(f && fread(&there,sizeof(there),1,f)==1 && getc(f)==EOF && !ferror(f) && !fclose(f));
    }
    for (int j=0;j<P;j++) assert(scanf("%d",input+j)==1 && (unsigned)input[j]<VOCAB);
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==16 && llama_model_n_embd(model)==W);
    vocab=llama_model_get_vocab(model);
    assert(llama_vocab_n_tokens(vocab)==VOCAB);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.cb_eval=inspect;
    ctx=llama_init_from_model(model,cp);
    assert(ctx);
    sample_phase(-1);
    if (argc==3) {
        for (int a=0;a<28;a++) sample_phase(a);
        read_block *x=here.attn+1, *y=there.attn+1;
        for (int g=0;g<NG;g++) if (memcmp(x->blocks[R][g],y->blocks[R][g],PACK)) {
            sample_phase(100+g);
            for (int j=32*g;j<32*g+32;j++)
                if (differs(x->out[R][j],y->out[R][j])) sample_phase(1000+j);
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
