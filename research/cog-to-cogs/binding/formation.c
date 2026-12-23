/* Follow the minute positions from the first attention to the final read. */
#define main decision_probe_main
#include "read.c"
#undef main

enum { W=H*D };
typedef float vector[W];
typedef float logits[VOCAB];
typedef struct {
    vector early[2],query[2],attn[N],gate[8][6];
    row kv[B][2][N];
    logits *z;
    int count;
} endpoint;
static endpoint actual[2];
static int side,arm,conv,adds,queries;
static const int nums[]={77,84,75,82,76,83};
static vector output[2];
static ggml_fp16_t late[2][D];
static FILE *file;

static int window(int j) {
    return j>=71 && j<=75 ? j-71 : j>=79 && j<=83 ? j-79 : -1;
}

static void at_minutes(struct ggml_tensor *t,vector *v) {
    assert(t->type==GGML_TYPE_F32 && ggml_nbytes(t)==N*sizeof(vector));
    for (int k=0;k<2;k++) ggml_backend_tensor_get(t,v[k],nums[k]*sizeof(vector),sizeof(vector));
}

static int selected(int j,int value) {
    int offset=window(j);
    if (offset<0) return 0;
    if (arm<8) return !!(arm&(1<<(offset<2 ? offset : 2)));
    if (arm<10) return arm==8+value;
    return arm==10+(j>77);
}

static bool observe_minute(struct ggml_tensor *t,bool ask,void *unused) {
    (void)unused;
    if (ask) return active && ((adds<4 && t->op==GGML_OP_ADD) || t->op==GGML_OP_CONCAT ||
        t->op==GGML_OP_SET_ROWS || t->op==GGML_OP_FLASH_ATTN_EXT ||
        (t->op==GGML_OP_ROPE && ggml_nelements(t)==W*N));
    assert(ggml_is_contiguous(t));
    endpoint *a=actual+side,*b=actual+1-side;
    int writes=arm>=12,mask=writes ? (arm-12)%8 : 0,span=arm<20 ? 2 : 6;
    if (t->op==GGML_OP_ADD) {
        if (++adds==4) {
            assert(!strcmp(ggml_get_name(t->src[1]->src[0]),"blk.1.ffn_down.weight"));
            vector probe[2];
            at_minutes(t,probe);
            if (arm<0) memcpy(a->early,probe,sizeof(probe));
            else assert(!memcmp(a->early,probe,sizeof(probe)));
        }
    } else if (t->op==GGML_OP_CONCAT) {
        if (adds<4) return true;
        static float buf[W][N+2];
        assert(conv<8 && t->ne[0]==N+2 && t->ne[1]==W && ggml_nbytes(t)==sizeof(buf));
        if (arm<0 || writes) {
            get(t,buf,sizeof(buf));
            for (int k=0;k<(arm<0 ? 6 : span);k++) for (int d=0;d<W;d++) {
                float *v=buf[d]+nums[k]+2;
                if (arm<0) a->gate[conv][k][d]=*v;
                else *v=(mask&4 ? b : a)->gate[conv][k][d];
            }
            if (writes) put(t,buf,sizeof(buf));
        }
        conv++;
    } else if (t->op==GGML_OP_ROPE) {
        if (!queries++) {
            vector probe[2];
            at_minutes(t,probe);
            if (arm<0) memcpy(a->query,probe,sizeof(probe));
            else assert(!memcmp(a->query,probe,sizeof(probe)));
        }
    } else if (t->op==GGML_OP_SET_ROWS) {
        assert(layer<B && seen<2 && t->type==GGML_TYPE_F16 && t->ne[0]==H/2*D);
        row *own=a->kv[layer][seen],*other=b->kv[layer][seen];
        if (arm<0) get(t,own,N*sizeof(row));
        else if (writes) {
            row *from=mask&(1<<seen) ? other : own;
            for (int k=0;k<span;k++)
                ggml_backend_tensor_set(t,from[nums[k]],nums[k]*sizeof(row),sizeof(row));
        } else if (!layer) {
            row mixed[N];
            get(t,mixed,sizeof(mixed));
            assert(!memcmp(mixed,own,sizeof(mixed)));
            for (int j=0;j<N;j++) if (selected(j,seen)) memcpy(mixed[j],other[j],sizeof(row));
            put(t,mixed,sizeof(mixed));
        }
        if (layer==5 && !seen) for (int k=0;k<2;k++)
            ggml_backend_tensor_get(t,late[k],nums[k]*sizeof(row)+7*sizeof(late[k]),sizeof(late[k]));
        cache[seen++]=t;
    } else {
        assert(t->op==GGML_OP_FLASH_ATTN_EXT && layer<B && seen==2 && queries==layer+1);
        for (int k=0;k<2;k++) assert(t->src[k+1]->data==cache[k]->data);
        if (!layer) {
            at_minutes(t,output);
            if (arm<0) get(t,a->attn,sizeof(a->attn));
            else if (!writes) {
                if (arm==7 || arm==10) assert(!memcmp(output[0],b->attn[77],sizeof(vector)));
                if (arm==7) assert(!memcmp(output[1],b->attn[84],sizeof(vector)));
                if (arm==11) assert(!memcmp(output[0],a->attn[77],sizeof(vector)));
                for (int k=0;k<2;k++) put(cache[k],a->kv[0][k],N*sizeof(row));
                put(t,a->attn,sizeof(a->attn));
                for (int k=0;k<2;k++) ggml_backend_tensor_set(t,output[k],nums[k]*sizeof(vector),sizeof(vector));
            }
        }
        layer++;
        seen=0;
    }
    return true;
}

static void generate(int i,int m) {
    arm=m;
    side=i%2;
    endpoint *a=actual+side;
    llama_token *p=cases[side].input;
    llama_memory_clear(llama_get_memory(ctx),true);
    layer=seen=adds=conv=queries=0;
    active=1;
    const float *v=decode(ctx,p,N);
    active=0;
    assert(layer==B && queries==B && adds==4 && conv==8 && !seen);
    assert(fwrite(output,sizeof(output),1,file)==1 && fwrite(late,sizeof(late),1,file)==1);
    int n=0,exact=3;
    double one=0,two=0;
    int firstpos=m<0 ? 6+(winner(v)==22531) : cases[side].cut;
    printf("[%d,%d,[",i,m);
    for (;;) {
        if (m<0) {
            a->z=realloc(a->z,(n+1)*sizeof(logits));
            assert(a->z);
            memcpy(a->z[n],v,sizeof(logits));
        } else for (int k=0;k<2;k++) {
            endpoint *ref=actual+(side^k);
            if (n>=ref->count || memcmp(ref->z[n],v,sizeof(logits))) exact&=~(1<<k);
        }
        if (n==firstpos) { one=v[p[77]]; two=v[p[84]]; }
        int id=winner(v);
        printf("%s%d",n++ ? "," : "",id);
        if (llama_vocab_is_eog(vocab,id)) { assert(id==7); break; }
        assert(n+N<=CTX);
        v=decode(ctx,&id,1);
    }
    if (m<0) {
        a->count=n;
        cases[side].cut=firstpos;
    } else {
        for (int k=0;k<2;k++) if (n!=actual[side^k].count) exact&=~(1<<k);
        if (m==0 || m==12 || m==20) assert(exact&1);
    }
    printf("],[%.17g,%.17g],%d]\n",one,two,m<0 ? -1 : exact);
}

int main(int argc,char **argv) {
    assert(argc==3);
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
    cp.cb_eval=observe_minute;
    ctx=llama_init_from_model(model,cp);
    file=fopen(argv[2],"wbx");
    int count;
    assert(ctx && file && scanf("%d",&count)==1 && count>0);
    while (count--) {
        int start;
        assert(scanf("%d",&start)==1 && !(start%2));
        for (int a=0;a<2;a++) {
            for (int j=0;j<N;j++) assert(scanf("%d",cases[a].input+j)==1 && (unsigned)cases[a].input[j]<VOCAB);
            generate(start+a,-1);
        }
        assert(!memcmp(actual->early,actual[1].early,sizeof(actual->early)));
        assert(!memcmp(actual->query,actual[1].query,sizeof(actual->query)));
        for (int a=0;a<2;a++) {
            assert(fwrite(actual[a].early,sizeof(actual[a].early),1,file)==1);
            assert(fwrite(actual[a].query,sizeof(actual[a].query),1,file)==1);
            assert(fwrite(actual[a].kv[0],sizeof(actual[a].kv[0]),1,file)==1);
        }
        for (int k=0;k<2;k++) for (int j=0;j<N;j++) if (window(j)<0)
            assert(!memcmp(actual->kv[0][k][j],actual[1].kv[0][k][j],sizeof(row)));
        for (int a=0;a<2;a++) for (int m=0;m<28;m++) generate(start+a,m);
        assert(!fflush(file) && !fflush(stdout));
    }
    free(actual[0].z);
    free(actual[1].z);
    assert(!fclose(file));
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
