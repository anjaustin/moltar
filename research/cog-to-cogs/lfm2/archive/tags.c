/* Read-only inspection of the exact token boundaries used by question_rows. */
#include "embedding.h"
#include <assert.h>

int main(int argc, char **argv) {
    assert(argc==2);
    encoder e={0};
    assert(!encoder_init(&e, "", "native", argv[1], 0));
    char line[MAX_INPUT_BYTES+5]="[Q] ";
    while (fgets(line+4,MAX_INPUT_BYTES,stdin)) {
        char *end=strchr(line,'\n');
        assert(end);
        *end=0;
        llama_token ids[COLBERT_MAX_QTOKENS];
        int n=llama_tokenize(e.vocab,line,(int)strlen(line),ids,COLBERT_MAX_QTOKENS,true,true);
        assert(n>0);
        e.query_end=n;
        int count=question_rows(&e,line+4);
        printf("%d %d %d",e.query_start,count,n);
        for(int i=0;i<n;i++) {
            char bytes[256];
            int k=llama_token_to_piece(e.vocab,ids[i],bytes,sizeof bytes,0,true);
            assert(k>=0);
            printf(" %d:",ids[i]);
            for(int j=0;j<k;j++)printf("%02x",(unsigned char)bytes[j]);
        }
        putchar('\n');
    }
    encoder_clean(&e);
    assert(!ferror(stdin) && !fflush(stdout));
}
