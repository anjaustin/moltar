/* Offline training input: TSV question, passage. No labels enter the encoder.
 * Share one loaded model across rows; encode() clears state between sequences. */
#include "embedding.h"
#include "evidence.h"
#include <inttypes.h>

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: evidence_pairs COLBERT.gguf < pairs.tsv\n");
        return 1;
    }
    encoder e = {0};
    int status = 1, line = 0;
    if (encoder_init(&e, "", "native", argv[1], 1)) goto done;
    printf("%016" PRIx64 "\n", e.identity);
    char input[2*MAX_INPUT_BYTES+3], previous[MAX_INPUT_BYTES+1] = {0};
    int8_t query[COLBERT_MAX_QTOKENS * EMBED_DIM], doc[MAX_ROWS * EMBED_DIM];
    int rows = 0;
    while (fgets(input, sizeof(input), stdin)) {
        ++line;
        char *text = strchr(input, '\t'), *end = strchr(input, '\n');
        if (!text || !end || text == input || text-input > MAX_INPUT_BYTES ||
            strchr(text+1, '\t')) goto done;
        *text++ = *end = '\0';
        if (strcmp(input, previous)) {
            if (encode(&e, input, strlen(input), 1, query) != COLBERT_MAX_QTOKENS) goto done;
            rows = question_rows(&e, input);
            if (!rows) goto done;
            strcpy(previous, input);
        }
        int n = encode(&e, text, strlen(text), 0, doc);
        if (n < 1) goto done;
        colbert_match trace[COLBERT_MAX_QTOKENS];
        int score = colbert_align(query, doc, COLBERT_MAX_QTOKENS, n, trace);
        double x[MEV_ALIGNED_DIM];
        colbert_evidence source = {e.identity, trace + e.query_start, rows};
        if (colbert_provider(input, text, &source, x) != MEV_ALIGNED_DIM) goto done;
        printf("%d", score);
        for (int i = 0; i < MEV_ALIGNED_DIM; ++i) printf("\t%.17g", x[i]);
        putchar('\n');
    }
    status = !line || ferror(stdin) || fflush(stdout) || ferror(stdout);
done:
    if (status) fprintf(stderr, "Evidence extraction failed at line %d\n", line);
    encoder_clean(&e);
    return status;
}
