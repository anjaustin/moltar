/* Diagnostic replay on one fixed prefix, using only public llama/ggml APIs.
 * Save the two unmodified histories first. Replace ONLY earlier projected keys
 * and values, in private replays, at all six attention layers. See PROTOCOL.md. */
#include "llama.h"
#include "ggml-backend.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { CTX=3072, W=1024, KV=512, DEPTH=16, ATTN=6, V=65536 };
static const int layer[ATTN]={2,5,8,10,12,14};
static const int reach[ATTN]={16,12,8,6,4,2};

typedef struct {
    float *inputs[DEPTH];
    float *keys[ATTN], *values[ATTN];
    float final[W], scores[V];
} record;

typedef struct {
    record src[2];
    int n, start, count, side, mask;
    unsigned visited;
    float final[W];
} experiment;

static bool inspect(struct ggml_tensor *t, bool ask, void *user) {
    experiment *e=user;
    const char *name=ggml_get_name(t);
    int il=-1, k=-1, type=-1, pos=0;
    if (!strcmp(name,"result_norm") && e->start+e->count==e->n) {
        type=3;
    } else if (sscanf(name,"model.layers.{}.self_attn.k_proj-%d%n",&il,&pos)==1 && pos && !name[pos]) {
        type=0;
    } else if (sscanf(name,"model.layers.{}.self_attn.v_proj-%d%n",&il,&pos)==1 && pos && !name[pos]) {
        type=1;
    } else if (e->mask<0 && sscanf(name,"model.layers.{}.operator_norm-%d%n",&il,&pos)==1 && pos && !name[pos]) {
        type=2;
    }
    if (ask) return type>=0;
    assert(type>=0 && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t));
    if (type==3) {
        assert(ggml_nelements(t)==W);
        ggml_backend_tensor_get(t,e->final,0,sizeof(e->final));
        e->visited |= 1u<<28;
        return true;
    }
    assert(il>=0 && il<DEPTH);
    int width=type==2 ? W : KV;
    assert(t->ne[0]==width && ggml_nelements(t)==width*e->count);
    if (type==2) {
        assert(!(e->visited & (1u<<(12+il))));
        e->visited |= 1u<<(12+il);
        ggml_backend_tensor_get(t,e->src[e->side].inputs[il]+W*e->start,0,ggml_nbytes(t));
        return true;
    }
    for (int i=0;i<ATTN;++i) if (layer[i]==il) k=i;
    assert(k>=0 && !(e->visited & (1u<<(2*k+type))));
    e->visited |= 1u<<(2*k+type);
    record *s=&e->src[e->mask<0 ? e->side : (e->mask>>k)&1];
    float *base=(type==0 ? s->keys[k] : s->values[k])+KV*e->start;
    if (e->mask<0) {
        ggml_backend_tensor_get(t,base,0,ggml_nbytes(t));
    } else {
        int len=e->n-1-reach[k]-e->start;
        if (len>e->count) len=e->count;
        if (len>0) ggml_backend_tensor_set(t,base,0,(size_t)len*KV*sizeof(float));
    }
    return true;
}

static const float *forward(struct llama_context *ctx, experiment *e,
                            llama_token *ids, int prompt, int length, int side, int mask) {
    llama_memory_clear(llama_get_memory(ctx),true);
    for (int i=0; i<=length; ++i) {
        int start = i==0 ? 0 : prompt+i-1;
        int count = i==0 ? prompt : 1;
        if (e) {
            e->side=side;
            e->mask=mask;
            e->start=start;
            e->count=count;
            e->visited=0;
        }
        assert(!llama_decode(ctx,llama_batch_get_one(ids+start,count)));
        if (e) {
            unsigned wanted=mask<0 ? (1u<<28)-1 : (1u<<12)-1;
            if (i==length) wanted|=1u<<28;
            if (e->visited!=wanted) fprintf(stderr,"capture mask %08x expected %08x\n",e->visited,wanted);
            assert(e->visited==wanted);
        }
    }
    const float *result=llama_get_logits_ith(ctx,-1);
    assert(result);
    return result;
}

static float *allocate(int rows, int width) {
    float *a=calloc((size_t)rows*width,sizeof(float));
    assert(a);
    return a;
}

static void changed(const float *a, const float *b, int n, int width) {
    int first=1;
    putchar('[');
    for (int i=0;i<n;++i) {
        if (memcmp(a+i*width,b+i*width,width*sizeof(float))) {
            printf("%s%d",first?"":",",i);
            first=0;
        }
    }
    putchar(']');
}

static void compare(struct llama_context *plain, struct llama_context *watch, experiment *e,
                    llama_token ids[2][CTX], int prompt, int length, FILE *scores, FILE *states, int modes) {
    e->n=prompt+length;
    assert(e->n>21 && !memcmp(ids[0]+e->n-21,ids[1]+e->n-21,21*sizeof(llama_token)));
    for (int i=0;i<2;++i) {
        record *r=&e->src[i];
        for (int j=0;j<DEPTH;++j) r->inputs[j]=allocate(e->n,W);
        for (int j=0;j<ATTN;++j) {
            r->keys[j]=allocate(e->n,KV);
            r->values[j]=allocate(e->n,KV);
        }
        const float *a=forward(plain,NULL,ids[i],prompt,length,i,-1);
        const float *b=forward(watch,e,ids[i],prompt,length,i,-1);
        assert(!memcmp(a,b,sizeof(r->scores)));
        memcpy(r->scores,a,sizeof(r->scores));
        memcpy(r->final,e->final,sizeof(e->final));
    }
    record *l=&e->src[0], *r=&e->src[1];
    printf("{\"n\":%d,\"changed_inputs\":[",e->n);
    for (int i=0;i<DEPTH;++i) {
        if (i) putchar(',');
        changed(l->inputs[i],r->inputs[i],e->n,W);
    }
    printf("],\"boundary\":[");
    for (int j=0;j<ATTN;++j) {
        int n=e->n-1-reach[j];
        printf("%s{\"layer\":%d,\"limit\":%d,\"keys\":",j?",":"",layer[j],n);
        changed(l->keys[j],r->keys[j],n,KV);
        printf(",\"values\":");
        changed(l->values[j],r->values[j],n,KV);
        putchar('}');
    }
    printf("],\"masks\":%d}\n",modes);
    assert(!fflush(stdout));
    float *first=allocate(1,V);
    float hidden[W];
    for (int j=0;j<modes;++j) {
        int m=modes==2 ? 63*j : j;
        const float *a=forward(watch,e,ids[0],prompt,length,0,m);
        memcpy(first,a,V*sizeof(float));
        memcpy(hidden,e->final,sizeof(hidden));
        const float *b=forward(watch,e,ids[1],prompt,length,1,m);
        assert(!memcmp(first,b,V*sizeof(float)) && !memcmp(hidden,e->final,sizeof(hidden)));
        if (m==0 || m==63) {
            record *end=&e->src[m==63];
            assert(!memcmp(first,end->scores,sizeof(end->scores)) && !memcmp(hidden,end->final,sizeof(hidden)));
        }
        assert(fwrite(first,sizeof(float),V,scores)==V && fwrite(hidden,sizeof(float),W,states)==W);
    }
    free(first);
    for (int i=0;i<2;++i) {
        record *item=&e->src[i];
        for (int j=0;j<DEPTH;++j) free(item->inputs[j]);
        for (int j=0;j<ATTN;++j) { free(item->keys[j]); free(item->values[j]); }
    }
}

int main(int argc, char **argv) {
    if (argc!=5 || (strcmp(argv[4],"2") && strcmp(argv[4],"64"))) {
        fprintf(stderr,"usage: routes MODEL LOGITS.f32 FINAL.f32 2|64 < pairs.txt\n");
        return 2;
    }
    ggml_backend_load_all();
    struct llama_model_params mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    struct llama_model *model=llama_model_load_from_file(argv[1],mp);
    assert(model && llama_model_n_layer(model)==DEPTH && llama_model_n_embd(model)==W);
    assert(llama_vocab_n_tokens(llama_model_get_vocab(model))==V);
    struct llama_context_params cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=CTX;
    cp.n_threads=cp.n_threads_batch=2;
    cp.no_perf=true;
    cp.embeddings=false;
    struct llama_context *plain=llama_init_from_model(model,cp);
    experiment *e=calloc(1,sizeof(*e));
    assert(plain && e);
    cp.cb_eval=inspect;
    cp.cb_eval_user_data=e;
    struct llama_context *watch=llama_init_from_model(model,cp);
    assert(watch);
    FILE *scores=fopen(argv[2],"wbx"), *states=fopen(argv[3],"wbx");
    assert(scores && states);
    int prompt,length;
    while (scanf("%d",&prompt)==1) {
        if (prompt<1 || prompt>=CTX || scanf("%d",&length)!=1 || length<1 || length>CTX-prompt) return 2;
        llama_token ids[2][CTX];
        for (int i=0;i<2;++i) for (int j=0;j<prompt+length;++j)
            if (scanf("%d",&ids[i][j])!=1 || ids[i][j]<0 || ids[i][j]>=V) return 2;
        compare(plain,watch,e,ids,prompt,length,scores,states,atoi(argv[4]));
    }
    llama_free(watch);
    llama_free(plain);
    llama_model_free(model);
    llama_backend_free();
    free(e);
    return !feof(stdin) || ferror(stdin) || fclose(states) || fclose(scores) || fflush(stdout);
}
