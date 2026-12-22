/* Moltar study 12. Private prompt replay only. No changes to llama/ggml. */
#include "llama.h"
#include "ggml-backend.h"
#include "gguf.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W=1024, N=32, V=65536, CTX=3072, BASE=-2, IDENTICAL=-1 };
typedef float vector[W];
typedef struct {
    vector start, operand[N], sum[N], scale[N+1], norm[N+1], a, b;
} trace;
typedef struct {
    int active, mode, adds, norms, embeds, branch, attention, writes, token;
    struct gguf_context *dir;
    FILE *model;
    trace row;
} probe;

static int attention(int il) {
    return il==2 || il==5 || il==8 || il==10 || il==12 || il==14;
}

static void get(const struct ggml_tensor *t, vector dest) {
    assert(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           ggml_nelements(t)==W && t->ne[0]==W);
    ggml_backend_tensor_get(t,dest,0,sizeof(vector));
}

static void from_file(probe *c, const char *name, int token, vector dest) {
    int64_t idx=gguf_find_tensor(c->dir,name);
    assert(idx>=0);
    enum ggml_type type=gguf_get_tensor_type(c->dir,idx);
    size_t offset=gguf_get_data_offset(c->dir)+gguf_get_tensor_offset(c->dir,idx);
    if (token<0) {
        assert(type==GGML_TYPE_F32 && gguf_get_tensor_size(c->dir,idx)==sizeof(vector));
        assert(!fseek(c->model,(long)offset,SEEK_SET) && fread(dest,sizeof(vector),1,c->model)==1);
    } else {
        assert(type==GGML_TYPE_Q6_K && token<V);
        unsigned char packed[4*210];
        assert(gguf_get_tensor_size(c->dir,idx)==V*sizeof(packed));
        assert(!fseek(c->model,(long)(offset+token*sizeof(packed)),SEEK_SET));
        assert(fread(packed,sizeof(packed),1,c->model)==1);
        ggml_get_type_traits(type)->to_float(packed,dest,W);
    }
}

static void check_branch(struct ggml_tensor *t, int i) {
    while (t->op==GGML_OP_RESHAPE || t->op==GGML_OP_GET_ROWS) t=t->src[0];
    assert(t->op==GGML_OP_MUL_MAT && t->src[0]);
    char name[96];
    const char *which=i%2 ? "ffn_down" : attention(i/2) ? "attn_output" : "shortconv.out_proj";
    snprintf(name,sizeof(name),"blk.%d.%s.weight",i/2,which);
    assert(!strcmp(ggml_get_name(t->src[0]),name));
}

static bool inspect(struct ggml_tensor *t, bool ask, void *userdata) {
    probe *c=userdata;
    if (!c->active) return !ask;
    int embed=!strcmp(ggml_get_name(t),"model.embed_tokens");
    int norm=t->op==GGML_OP_MUL && t->src[0]->op==GGML_OP_RMS_NORM && t->ne[0]==W;
    int branch=t->op==GGML_OP_MUL_MAT && t->ne[0]==W && t->src[0] &&
               (strstr(t->src[0]->name,"ffn_down.weight") ||
                strstr(t->src[0]->name,"attn_output.weight") ||
                strstr(t->src[0]->name,"shortconv.out_proj.weight"));
    if (ask) {
        if (t->op==GGML_OP_FLASH_ATTN_EXT) {
            assert(c->adds<N && !(c->adds%2) && attention(c->adds/2));
            c->attention |= 1<< (c->adds/2);
        }
        return t->op==GGML_OP_ADD || (c->mode==BASE && (embed || norm || branch));
    }
    trace *r=&c->row;
    int i=c->adds;
    vector tmp;
    if (embed) {
        assert(t->op==GGML_OP_GET_ROWS && !c->embeds && !i);
        get(t,r->start);
        from_file(c,"token_embd.weight",c->token,tmp);
        assert(!memcmp(tmp,r->start,sizeof(tmp)));
        c->embeds++;
    } else if (norm) {
        assert(i==c->norms && i<=N);
        char name[96];
        if (i==N) strcpy(name,"token_embd_norm.weight");
        else snprintf(name,sizeof(name),"blk.%d.%s_norm.weight",i/2,i%2?"ffn":"attn");
        assert(!strcmp(name,t->src[1]->name));
        from_file(c,name,-1,r->scale[i]);
        get(t->src[1],tmp);
        assert(!memcmp(tmp,r->scale[i],sizeof(tmp)));
        get(t,r->norm[i]);
        c->norms++;
    } else if (branch) {
        assert(i<N && i==c->branch && i+1==c->norms);
        check_branch(t,i);
        get(t,r->operand[i]);
        c->branch++;
    } else {
        assert(t->op==GGML_OP_ADD && i<N);
        check_branch(t->src[1],i);
        get(t,tmp);
        const float *before=i ? r->sum[i-1] : r->start;
        if (c->mode==BASE) {
            assert(c->branch==i+1);
            memcpy(r->sum[i],tmp,sizeof(tmp));
            for (int j=0;j<W;++j) {
                float check=before[j]+r->operand[i][j];
                assert(!memcmp(&check,tmp+j,sizeof(check)));
            }
        } else if (c->mode==IDENTICAL || i<=c->mode) {
            assert(!memcmp(tmp,r->sum[i],sizeof(tmp)));
            if (c->mode==IDENTICAL || i==c->mode) {
                ggml_backend_tensor_set(t,c->mode==IDENTICAL ? tmp : before,0,sizeof(tmp));
                c->writes++;
            }
        }
        c->adds++;
    }
    return true;
}

static const float *replay(struct llama_context *ctx, probe *c, llama_token *seq,
                           int n, int k, int mode) {
    llama_memory_clear(llama_get_memory(ctx),true);
    if (c) {
        c->mode=mode;
        c->active=c->adds=c->norms=c->branch=c->embeds=c->attention=c->writes=0;
        c->token=seq[n+k-1];
    }
    assert(!llama_decode(ctx,llama_batch_get_one(seq,n)));
    for (int i=0;i<k;++i) {
        if (c) c->active=i==k-1;
        assert(!llama_decode(ctx,llama_batch_get_one(seq+n+i,1)));
    }
    const float *out=llama_get_logits_ith(ctx,-1);
    assert(out);
    if (c) {
        c->active=0;
        int expected=0;
        for (int il=0;il<N/2;++il) if (attention(il)) expected|=1<<il;
        assert(c->attention==expected && c->adds==N);
        if (mode==BASE) assert(c->embeds==1 && c->norms==N+1 && c->branch==N);
        assert(c->writes==(mode==IDENTICAL ? N : mode==BASE ? 0 : 1));
    }
    return out;
}

int main(int argc, char **argv) {
    if (argc!=4) {
        fprintf(stderr,"usage: residual MODEL TRACE.f32 LOGITS.f32 < positions.txt\n");
        return 2;
    }
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_embd(model)==W && llama_model_n_layer(model)==N/2);
    assert(llama_vocab_n_tokens(llama_model_get_vocab(model))==V);
    probe *c=calloc(1,sizeof(*c));
    assert(c && sizeof(trace)==133*sizeof(vector));
    c->dir=gguf_init_from_file(argv[1],(struct gguf_init_params){.no_alloc=true});
    c->model=fopen(argv[1],"rb");
    assert(c->dir && c->model);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.embeddings=false;
    struct llama_context *plain=llama_init_from_model(model,cp);
    cp.cb_eval=inspect;
    cp.cb_eval_user_data=c;
    struct llama_context *watch=llama_init_from_model(model,cp);
    FILE *states=fopen(argv[2],"wbx"), *scores=fopen(argv[3],"wbx");
    assert(plain && watch && states && scores);
    int n,k,a,b,count=0;
    llama_token seq[CTX];
    while (scanf("%d",&n)==1) {
        if (scanf("%d%d%d",&k,&a,&b)!=3 || n<1 || n>=CTX || k<1 || k>CTX-n ||
            a<0 || b<0 || a>=V || b>=V || a==b) return 2;
        for (int i=0;i<n+k;++i) if (scanf("%d",seq+i)!=1 || seq[i]<0 || seq[i]>=V) return 2;
        from_file(c,"token_embd.weight",a,c->row.a);
        from_file(c,"token_embd.weight",b,c->row.b);
        const float *original=replay(plain,NULL,seq,n,k,BASE);
        for (int mode=BASE;mode<N;++mode) {
            const float *logits=replay(watch,c,seq,n,k,mode);
            if (mode<0) assert(!memcmp(logits,original,V*sizeof(float)));
            if (mode==BASE) assert(fwrite(&c->row,sizeof(trace),1,states)==1);
            if (mode!=IDENTICAL) assert(fwrite(logits,sizeof(float),V,scores)==V);
        }
        count++;
    }
    assert(feof(stdin) && !ferror(stdin));
    printf("%d\n",count);
    llama_free(watch);
    llama_free(plain);
    llama_model_free(model);
    llama_backend_free();
    gguf_free(c->dir);
    assert(!fclose(c->model));
    free(c);
    return fclose(states) || fclose(scores) || fflush(stdout);
}
