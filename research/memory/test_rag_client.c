/* The chat-side snapshot reader must work without a model or a live index. */
#include "rag_client.h"
#include <assert.h>

static rag_config_t cfg = {.top_k = 5, .n_chunks = 1};
static rag_hits_t hits;

static int parse(char *data, size_t size) {
    FILE *input = fmemopen(data, size, "r");
    assert(input);
    int result = rag_read_hits(input, &cfg, &hits);
    assert(!fclose(input));
    return result;
}

int main(void) {
    /* The parent last saw one chunk. Trust the searched count, including
     * for a tied score and a multiline passage resembling a record. */
    char pair[] = "MOLTAR1|2\n1|42|0|9\n木\n2|1|0\n2|42|1|4\nlast\n";
    assert(!parse(pair, sizeof(pair)-1));
    assert(hits.count == 2 && hits.total == 2 && hits.ids[0] == 0 && hits.ids[1] == 1);
    assert(!strcmp(hits.text[0], "木\n2|1|0") && !strcmp(hits.text[1], "last"));
    for (size_t i = 1; i < sizeof(pair)-1; ++i) assert(parse(pair, i));
    assert(parse(pair, sizeof(pair)));  /* even a trailing NUL is excess */

    char bad[][80] = {
        "MOLTAR1|0\n",
        "MOLTAR1|4097\n1|2|0|1\nx\n",
        "MOLTAR1|1\n1|2|0|0\n\n",
        "MOLTAR1|1\n1|2|0|5\n\u00a0\u3000\n",
        "MOLTAR1|1\n1|4294967297|0|1\nx\n",
        "MOLTAR1|1\n1|2|1|1\nx\n",
        "MOLTAR1|2\n1|2|0|1\nx\n2|1|0|1\ny\n", /* repeated ID */
        "MOLTAR1|2\n1|2|0|1\nx\n2|3|1|1\ny\n", /* increasing score */
        "MOLTAR1|2\n1|2|1|1\nx\n2|2|0|1\ny\n", /* wrong tie order */
    };
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); ++i)
        assert(parse(bad[i], strlen(bad[i])));

    cfg.evidence = EVIDENCE_GUARDED;
    char mixed[] = "MOLTAR1|2\n1|2|0|3000|1\nx\n2|1|1|-2147483648|1\ny\n";
    assert(parse(mixed, sizeof(mixed)-1));  /* cannot partially bypass scoring */
    char record[RAG_MAX_CHUNK_BYTES + 80];
    cfg.top_k = 1;
    int prefix = snprintf(record, sizeof(record), "MOLTAR1|4096\n1|-1|4095|-2147483648|%d\n",
                          RAG_MAX_CHUNK_BYTES);
    assert(prefix > 0 && prefix < 80);
    memset(record + prefix, 'x', RAG_MAX_CHUNK_BYTES);
    size_t end = prefix + RAG_MAX_CHUNK_BYTES;
    record[end] = '\n';
    assert(!parse(record, end+1));
    assert(hits.total == 4096 && hits.count == 1 && hits.margins[0] == INT_MIN);
    assert(strlen(hits.text[0]) == RAG_MAX_CHUNK_BYTES);
    record[end-1] = '\xc2';
    assert(parse(record, end+1));  /* truncated UTF-8 */
    record[end-1] = '\0';
    assert(parse(record, end+1));
    memset(record + prefix, '\t', RAG_MAX_CHUNK_BYTES);
    assert(parse(record, end+1));

    prefix = snprintf(record, sizeof(record), "MOLTAR1|1\n1|2|0|0|%d\n", RAG_MAX_CHUNK_BYTES + 1);
    assert(prefix > 0 && prefix < 80);
    memset(record + prefix, 'a', RAG_MAX_CHUNK_BYTES + 1);
    end = prefix + RAG_MAX_CHUNK_BYTES + 1;
    record[end] = '\n';
    assert(parse(record, end+1));
    puts("PASS: snapshot count, multiline, truncation at every byte, maximum length and UTF-8");
}
