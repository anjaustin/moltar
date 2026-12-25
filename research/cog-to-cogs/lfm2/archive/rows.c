/* Record the native row scores before the quantity-only evidence layer.
   No changes to either encoder, the retrieval score, or its precision. */
#include "embedding.h"
#include "evidence.h"
#include <assert.h>

int main(int argc, char **argv) {
    assert(argc == 2);
    encoder e = {0};
    assert(!encoder_init(&e, "", "native", argv[1], 1));
    int8_t q[COLBERT_MAX_QTOKENS * EMBED_DIM], d[MAX_ROWS * EMBED_DIM];
    char s[2*MAX_INPUT_BYTES + 3], old[MAX_INPUT_BYTES + 1] = "";
    int n = 0;
    while (fgets(s, sizeof s, stdin)) {
        char *doc = strchr(s, '\t'), *end = strchr(s, '\n');
        assert(doc && end && end > doc+1 && doc > s && doc-s <= MAX_INPUT_BYTES);
        *doc++ = *end = '\0';
        if (strcmp(old,s)) {
            assert(encode(&e, s, strlen(s), 1, q) == COLBERT_MAX_QTOKENS);
            n = question_rows(&e, s);
            assert(n > 0);
            strcpy(old,s);
        }
        int m = encode(&e, doc, strlen(doc), 0, d);
        assert(m > 0);
        colbert_match a[COLBERT_MAX_QTOKENS];
        int whole = colbert_align(q, d, COLBERT_MAX_QTOKENS, m, a);
        int inner = colbert_cosine_maxsim(q + e.query_start * EMBED_DIM, d, n, m);
        colbert_evidence source = {e.identity, a+e.query_start, n};
        double x[MEV_ALIGNED_DIM];
        int status = colbert_provider(s, doc, &source, x);
        printf("%d %d %d %d %d",whole,inner,e.query_start,n,status);
        for (int i=0; i<COLBERT_MAX_QTOKENS; i++) printf(" %a",a[i].cosine);
        putchar('\n');
    }
    encoder_clean(&e);
    assert(!ferror(stdin) && !fflush(stdout));
}
