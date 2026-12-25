/* Expose document rows as well as the native MaxSim winners. All encodings
   are produced by the regular CPU encoder, including its punctuation mask. */
#include "embedding.h"
#include <assert.h>

static int dump(encoder *e, const char *s, int query, int8_t *v) {
    int n=encode(e,s,strlen(s),query,v);
    assert(n>0 && (!query || n==COLBERT_MAX_QTOKENS));
    char input[MAX_INPUT_BYTES+5];
    snprintf(input,sizeof input,"%s%s",query?"[Q] ":"[D] ",s);
    llama_token ids[MAX_INPUT_BYTES+8];
    int count=llama_tokenize(e->vocab,input,(int)strlen(input),ids,MAX_INPUT_BYTES+8,true,true);
    assert(count>0 && (!query || count<=COLBERT_MAX_QTOKENS));
    if(query) while(count<COLBERT_MAX_QTOKENS) ids[count++]=e->pad;
    int k=0;
    printf("[");
    for(int j=0;j<count;++j) {
        int skip=0;
        if(!query) for(int r=0;r<32;++r) skip|=ids[j]==e->mask[r];
        if(skip) continue;
        char bytes[1024];
        int b=llama_token_to_piece(e->vocab,ids[j],bytes,sizeof bytes,0,true);
        assert(b>0 && b<=(int)sizeof bytes && k<n);
        printf("%s[%d,%d,\"",k?",":"",j,ids[j]);
        for(int r=0;r<b;++r) printf("%02x",(unsigned char)bytes[r]);
        printf("\",\"");
        for(int r=0;r<EMBED_DIM;++r) printf("%02x",(unsigned char)v[k*EMBED_DIM+r]);
        printf("\"]");
        ++k;
    }
    assert(k==n);
    printf("]");
    return n;
}

int main(int argc,char **argv) {
    assert(argc==2);
    encoder e={0};
    assert(!encoder_init(&e,"","native",argv[1],1));
    char buf[MAX_INPUT_BYTES*2+3];
    int8_t q[COLBERT_MAX_QTOKENS*EMBED_DIM], d[MAX_ROWS*EMBED_DIM];
    while(fgets(buf,sizeof buf,stdin)) {
        char *text=strchr(buf,'\t'),*end=strchr(buf,'\n');
        assert(text && end && text<end);
        *end=0;
        *text++=0;
        printf("[");
        int n=dump(&e,buf,1,q);
        printf(",");
        int m=dump(&e,text,0,d);
        colbert_match a[COLBERT_MAX_QTOKENS];
        int score=colbert_align(q,d,n,m,a);
        printf(",%d,[",score);
        for(int j=0;j<n;++j) printf("%s[%d,\"%a\"]",j?",":"",a[j].row,a[j].cosine);
        printf("]]\n");
    }
    encoder_clean(&e);
    assert(!ferror(stdin) && !fflush(stdout));
}
