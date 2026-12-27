/* The chat-side snapshot reader must work without a model or a live index. */
#include "rag_client.h"
#include <assert.h>
#include <signal.h>

static rag_config_t cfg = {.top_k = 5, .n_chunks = 1};
static rag_hits_t hits;

static int parse(char *data, size_t size) {
    FILE *input = fmemopen(data, size, "r");
    assert(input);
    int result = rag_read_hits(input, &cfg, &hits);
    assert(!fclose(input));
    return result;
}

/* A child with no model: exercise the production spawn, framing, parser,
 * error paths and lifetime, including the CLI's default SIGPIPE handling. */
static int worker(const char *model) {
    assert(!getenv("MOLTAR_TOKEN"));
    for (uint32_t seq = 1; ; ++seq) {
        rag_frame frame;
        if (fread(&frame, sizeof(frame), 1, stdin) != 1) return !feof(stdin);
        assert(frame.seq == seq && frame.bytes && frame.bytes <= 4095);
        char text[4096];
        assert(fread(text, 1, frame.bytes, stdin) == frame.bytes);
        text[frame.bytes] = 0;
        if (!strcmp(text, "second")) assert(seq == 2);
        if (!strcmp(text, "first")) assert(seq == 1);
        if (!strcmp(text, "replace")) assert(!rag_write_text(model, "changed in flight"));
        if (!strcmp(text, "crash")) return 1;
        if (!strcmp(text, "stall")) raise(SIGSTOP);
        char data[4352];
        int len = snprintf(data, sizeof(data), "MOLTAR1|1\n1|1|0|%u\n%s\n", frame.bytes, text);
        assert(len > 0 && len < (int)sizeof(data));
        frame.bytes = (uint32_t)len;
        if (!strcmp(text, "wrong")) ++frame.seq;
        if (!strcmp(text, "huge")) frame.bytes = UINT32_MAX;
        if (!strcmp(text, "empty")) frame.bytes = 0;
        if (!strcmp(text, "garbage")) data[0] = '!';
        if (!strcmp(text, "short header")) return fwrite(&frame, 1, 3, stdout) != 3;
        if (!strcmp(text, "short body")) --len;
        assert(fwrite(&frame, sizeof(frame), 1, stdout) == 1);
        assert(fwrite(data, 1, len, stdout) == (size_t)len && !fflush(stdout));
        if (!strcmp(text, "duplicate")) {
            assert(fwrite(&frame, sizeof(frame), 1, stdout) == 1);
            return 0;
        }
        if (!strcmp(text, "short body") || !strcmp(text, "exit")) return 0;
    }
}

static void lifecycle(const char *self) {
    char dir[PATH_MAX];
    assert(!rag_temp_directory(dir));
    rag_config_t c = {.top_k = RAG_TOP_K, .enabled = 1};
    assert(strlen(self) < sizeof(c.search_bin));
    strcpy(c.search_bin, self);
    strcpy(c.embedding_bin, "native");
    strcpy(c.index_dir, dir);
    assert(snprintf(c.colbert_model, PATH_MAX, "%s/model", dir) < PATH_MAX);
    assert(!rag_write_text(c.colbert_model, "test"));
    assert(!setenv("MOLTAR_TOKEN", "must-not-reach-the-ranker", 1));
    const char *bad[] = {"crash", "wrong", "huge", "empty", "short header", "short body", "garbage"};
    for (size_t i = 0; i < sizeof(bad)/sizeof(*bad); ++i) {
        assert(!rag_worker_query(&c, "hello\n木", &hits));
        assert(hits.count == 1 && !strcmp(hits.text[0], "hello\n木"));
        /* The child insists on consecutive request IDs. */
        assert(!rag_worker_query(&c, "second", &hits) && !strcmp(hits.text[0], "second"));
        assert(rag_worker_query(&c, bad[i], &hits) && !c.worker && !hits.count && !hits.total);
        assert(waitpid(-1, NULL, WNOHANG) == -1 && errno == ECHILD);
    }
    assert(!rag_worker_query(&c, "exit", &hits));
    /* Observe termination without reaping. A new request may safely start
     * a fresh child if the previous one died while idle. */
    siginfo_t info;
    assert(!waitid(P_ALL, 0, &info, WEXITED | WNOWAIT));
    assert(!rag_worker_query(&c, "first", &hits) && !strcmp(hits.text[0], "first"));
    assert(!rag_worker_query(&c, "duplicate", &hits));
    assert(!waitid(P_ALL, 0, &info, WEXITED | WNOWAIT));
    assert(rag_worker_query(&c, "stale", &hits) && !c.worker && !hits.count);
    assert(!rag_worker_query(&c, "restored", &hits));
    assert(!unlink(c.colbert_model));
    assert(rag_worker_query(&c, "missing", &hits) && !c.worker);
    assert(!rag_write_text(c.colbert_model, "again"));
    assert(!rag_worker_query(&c, "ok", &hits));
    char next[PATH_MAX];
    assert(snprintf(next, sizeof(next), "%s/next", dir) < PATH_MAX);
    assert(!rag_write_text(next, "other") && !rename(next, c.colbert_model));
    assert(!rag_worker_query(&c, "first", &hits));  /* new inode, identical size */
    assert(rag_worker_query(&c, "replace", &hits) && !c.worker);
    assert(!rag_worker_query(&c, "first", &hits));
    /* No second wait on a concurrent writer after the exchange times out. */
    assert(snprintf(next, sizeof(next), "%s/.ingest.lock", dir) < PATH_MAX);
    int lock = open(next, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    assert(lock >= 0 && !flock(lock, LOCK_EX));
    assert(rag_count_locked(dir, LOCK_NB) == RAG_INDEX_BUSY);
    assert(rag_retrieve(&c, "stall", &hits, self) && !c.worker && c.failed && !hits.count);
    assert(c.n_chunks == RAG_INDEX_BUSY);
    assert(!close(lock) && !unlink(next));
    assert(rag_count_locked(dir, LOCK_NB) == 0);
    int saved[3];
    for (int i = 0; i < 3; ++i) {
        saved[i] = fcntl(i, F_DUPFD_CLOEXEC, 3);
        if (saved[i] >= 0) assert(!close(i));
    }
    int rc = rag_worker_query(&c, "first", &hits);
    for (int i = 0; i < 3; ++i)
        if (saved[i] >= 0) assert(dup2(saved[i], i) == i && !close(saved[i]));
    assert(!rc && !strcmp(hits.text[0], "first"));
    rag_stop(&c);
    rag_stop(&c);
    assert(waitpid(-1, NULL, WNOHANG) == -1 && errno == ECHILD);
    assert(!unlink(c.colbert_model) && !rmdir(dir));
    puts("PASS: isolated worker, broken streams, stale sequence, restart, missing model and cleanup");
}

int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1], "worker")) return worker(argv[4]);
    lifecycle(argv[0]);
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

    /* Extra inspection records must be as complete and well-formed as the
     * five returned to the caller. A larger frame is opt-in only. */
    char extended[512];
    int len = snprintf(extended, sizeof(extended), "MOLTAR1|%d\n", RAG_VERIFY_K+1);
    for (int i = 0; i < RAG_VERIFY_K; ++i)
        len += snprintf(extended+len, sizeof(extended)-len, "%d|9|%d|1\nx\n", i+1, i);
    assert(parse(extended, len));
    cfg.inspect = 1;
    assert(!parse(extended, len));
    assert(hits.inspected == RAG_VERIFY_K && hits.count == 5 && hits.total == RAG_VERIFY_K+1);
    for (int i = 1; i < len; ++i) assert(parse(extended, i));
    char *sixth = strstr(extended, "6|9|5|1");
    assert(sixth);
    sixth[4] = '0';
    assert(parse(extended, len));  /* duplicate between prompt and inspection records */
    sixth[4] = '5';
    sixth[2] = '8';
    assert(parse(extended, len));  /* seventh score now exceeds sixth */
    cfg.inspect = 0;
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
