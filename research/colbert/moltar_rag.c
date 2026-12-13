/* On-device index for ColBERT late-interaction retrieval. */
#include "rag_index.h"
#include "../memory/subproc.h"

#include <ctype.h>
#include <math.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>

#define MAX_LINE_LEN 8192
#define MAX_CHUNK_BYTES 1600
#define MIN_PARAGRAPH_CHUNK 80

/* Load raw float rows from llama-embedding. Search can read a bounded prefix
 * of a legacy file; new document embeddings have to fit in full. */
static int load_embeddings(const char *path, int8_t *out, int limit, int allow_prefix) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[MAX_LINE_LEN];
    int count = 0;
    while (fgets(line, sizeof(line), f)) {
        const char *p = line + strspn(line, " \t\r\n");
        if (!*p) continue;
        if (!strchr(line, '\n') && !feof(f)) { count = -1; break; }
        if (count == limit) {
            if (allow_prefix) fprintf(stderr, "moltar_rag: using the first %d tokens from %s\n", limit, path);
            else count = -1;
            break;
        }
        float embedding[COLBERT_EMB_DIM];
        int dim = 0;
        for (; dim < COLBERT_EMB_DIM; dim++) {
            char *end;
            embedding[dim] = strtof(p, &end);
            if (end == p || !isfinite(embedding[dim])) break;
            p = end;
            if (*p && !isspace((unsigned char)*p)) break;
        }
        if (dim != COLBERT_EMB_DIM || p[strspn(p, " \t\r\n")]) {
            count = -1;
            break;
        }
        if (out) colbert_quantize_f32_to_i8(embedding, out + count * COLBERT_EMB_DIM, COLBERT_EMB_DIM);
        count++;
    }
    if (ferror(f)) count = -1;
    fclose(f);
    return count;
}

static void chunk_path(char path[PATH_MAX], const char *dir, int id, const char *extension) {
    snprintf(path, PATH_MAX, "%s/chunk_%d.%s", dir, id, extension);
}

typedef struct {
    int id, tokens;
    int64_t score;
} scored_chunk;

static int compare_scores(const void *first, const void *second) {
    const scored_chunk *a = first, *b = second;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->id - b->id;
}

static int cmd_search(const char *query_path, const char *index, int n_chunks, int top_k) {
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    int8_t query[COLBERT_MAX_QTOKENS * COLBERT_EMB_DIM];
    int n_query = load_embeddings(query_path, query, COLBERT_MAX_QTOKENS, 1);
    if (n_query <= 0) {
        fprintf(stderr, "moltar_rag: invalid or empty query embeddings: %s\n", query_path);
        return 1;
    }

    /* Retain token scores, not every document's embeddings. */
    int32_t (*per_token)[COLBERT_MAX_QTOKENS] = malloc((size_t)n_chunks * sizeof(*per_token));
    scored_chunk *chunks = malloc((size_t)n_chunks * sizeof(*chunks));
    if (!per_token || !chunks) {
        free(per_token);
        free(chunks);
        fprintf(stderr, "moltar_rag: cannot allocate search workspace\n");
        return 1;
    }
    int8_t tokens[COLBERT_MAX_DTOKENS * COLBERT_EMB_DIM];
    int loaded = 0;
    for (int id = 0; id < n_chunks; id++) {
        char path[PATH_MAX];
        chunk_path(path, index, id, "emb");
        int count = load_embeddings(path, tokens, COLBERT_MAX_DTOKENS, 1);
        if (count <= 0) continue;
        chunks[loaded] = (scored_chunk){.id = id, .tokens = count};
        for (int q = 0; q < n_query; q++) {
            int32_t best = INT32_MIN;
            for (int d = 0; d < count; d++) {
                int32_t score = colbert_dot_i8(query + q * COLBERT_EMB_DIM,
                                               tokens + d * COLBERT_EMB_DIM);
                if (score > best) best = score;
            }
            per_token[loaded][q] = best;
        }
        loaded++;
    }
    if (loaded != n_chunks) {
        fprintf(stderr, "moltar_rag: skipped %d missing or invalid chunks in %s\n",
                n_chunks - loaded, index);
    }
    if (loaded == 0) {
        free(per_token);
        free(chunks);
        return 1;
    }

    /* Mean-center each query token's scores and emphasize tokens with high variance. */
    float mean[COLBERT_MAX_QTOKENS], stddev[COLBERT_MAX_QTOKENS];
    float max_stddev = 0.0f;
    for (int q = 0; q < n_query; q++) {
        double sum = 0.0;
        for (int c = 0; c < loaded; c++) sum += per_token[c][q];
        mean[q] = (float)(sum / loaded);
        double variance = 0.0;
        for (int c = 0; c < loaded; c++) {
            double diff = (double)per_token[c][q] - mean[q];
            variance += diff * diff;
        }
        stddev[q] = (float)sqrt(variance / loaded);
        if (stddev[q] > max_stddev) max_stddev = stddev[q];
    }
    for (int c = 0; c < loaded; c++) {
        float score = 0.0f;
        for (int q = 0; q < n_query; q++) {
            float weight = max_stddev > 0.0f ? stddev[q] / max_stddev : 1.0f;
            score += (weight * weight) * ((float)per_token[c][q] - mean[q]);
        }
        chunks[c].score = (int64_t)(1000.0f * (score / sqrtf((float)chunks[c].tokens)));
    }
    free(per_token);
    qsort(chunks, (size_t)loaded, sizeof(*chunks), compare_scores);

    for (int rank = 0; rank < top_k && rank < loaded; rank++) {
        int64_t score = chunks[rank].score;
        if (score > INT32_MAX) score = INT32_MAX;
        if (score < INT32_MIN) score = INT32_MIN;
        printf("%d|%d|%d\n", rank + 1, (int32_t)score, chunks[rank].id);
    }
    free(chunks);
    clock_gettime(CLOCK_MONOTONIC, &end);
    int64_t ns = (end.tv_sec - start.tv_sec) * INT64_C(1000000000) + end.tv_nsec - start.tv_nsec;
    fprintf(stderr, "moltar_rag: searched %d chunks in %lld us (%d query tokens, variance-weighted)\n",
            loaded, (long long)(ns / 1000), n_query);
    return 0;
}

typedef struct {
    const char *text;
    size_t len;
    int tokens;
} text_chunk;

static int split_chunks(char *text, size_t length, text_chunk *chunks, int capacity) {
    const char *finish = text + length;
    int count = 0;
    for (const char *p = text; p < finish; ) {
        while (p < finish && isspace((unsigned char)*p)) p++;
        if (p == finish) break;
        if (count == capacity) return -1;

        size_t remaining = (size_t)(finish - p);
        const char *end = p + (remaining > MAX_CHUNK_BYTES ? MAX_CHUNK_BYTES : remaining);
        const char *paragraph = p + (remaining < MIN_PARAGRAPH_CHUNK ? remaining : MIN_PARAGRAPH_CHUNK);
        while (end - paragraph > 1 && !(paragraph[0] == '\n' && paragraph[1] == '\n'))
            paragraph++;
        if (paragraph < end && end - paragraph > 1) {
            end = paragraph;
        } else if (end != finish) {
            const char *word = end;
            while (word - p > MIN_PARAGRAPH_CHUNK && !isspace((unsigned char)word[-1]))
                word--;
            if (word - p > MIN_PARAGRAPH_CHUNK) end = word;
            else {
                /* Avoid bisecting a UTF-8 character when a word exceeds the limit. */
                const char *boundary = end;
                for (int i = 0; i < 3 && ((unsigned char)*boundary & 0xc0) == 0x80; i++)
                    boundary--;
                end = boundary;
            }
        }
        chunks[count++] = (text_chunk){.text = p, .len = (size_t)(end - p)};
        p = end;
    }
    return count;
}

static int write_file(const char *path, const char *bytes, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f) {
        close(fd);
        return -1;
    }
    int ok = fwrite(bytes, 1, len, f) == len && fflush(f) == 0 && fsync(fd) == 0;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static int stage_chunk(const char *dir, int id, text_chunk *chunk,
                       const char *embedding_bin, const char *model) {
    char text_path[PATH_MAX], embed_path[PATH_MAX];
    chunk_path(text_path, dir, id, "txt");
    chunk_path(embed_path, dir, id, "emb");
    if (write_file(text_path, chunk->text, chunk->len) != 0) return -1;
    char *argv[] = {
        MOLTAR_RAG_AFFINITY (char *)embedding_bin, "-m", (char *)model,
        "-c", "1024", "-f", text_path, "--pooling", "none", "--embd-normalize", "-1",
        "--embd-output-format", "raw", "-t", "2", "--no-warmup", NULL
    };
    if (moltar_spawn(argv, embed_path, 1) != 0) return -1;
    chunk->tokens = load_embeddings(embed_path, NULL, COLBERT_MAX_DTOKENS, 0);
    if (chunk->tokens <= 0) return -1;
    int fd = open(embed_path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return -1;
    int result = fsync(fd);
    if (close(fd) != 0) result = -1;
    return result;
}

static int publish_chunks(const char *stage, const char *index, int first, int count) {
    char manifest[PATH_MAX], staged_manifest[PATH_MAX], content[32];
    snprintf(manifest, sizeof(manifest), "%s/manifest.txt", index);
    snprintf(staged_manifest, sizeof(staged_manifest), "%s/manifest.txt", stage);
    int len = snprintf(content, sizeof(content), "%d\n", first + count);
    if (write_file(staged_manifest, content, (size_t)len) != 0) return -1;

    int moved = 0;
    for (int id = first; id < first + count; id++) {
        char from[PATH_MAX], to[PATH_MAX];
        chunk_path(from, stage, id, "txt");
        chunk_path(to, index, id, "txt");
        if (rename(from, to) != 0) break;
        moved++;
        chunk_path(from, stage, id, "emb");
        chunk_path(to, index, id, "emb");
        if (rename(from, to) != 0) goto rollback;
    }
    if (moved == count && rename(staged_manifest, manifest) == 0) return 0;

rollback:
    for (int id = first; id < first + moved; id++) {
        char path[PATH_MAX];
        chunk_path(path, index, id, "txt");
        unlink(path);
        chunk_path(path, index, id, "emb");
        unlink(path);
    }
    return -1;
}

static int ingest_locked(const char *index, char *text, size_t len,
                         const char *embedding_bin, const char *model) {
    int first = rag_manifest_count(index);
    if (first < 0) {
        fprintf(stderr, "moltar_rag: invalid manifest in %s\n", index);
        return 1;
    }
    int capacity = COLBERT_MAX_DOCS - first;
    text_chunk *chunks = malloc((size_t)(capacity + 1) * sizeof(*chunks));
    if (!chunks) return 1;
    int count = split_chunks(text, len, chunks, capacity);
    if (count <= 0) {
        fprintf(stderr, "moltar_rag: %s\n", count == 0 ? "no text to index" : "index capacity exceeded");
        free(chunks);
        return 1;
    }

    char stage[PATH_MAX];
    snprintf(stage, sizeof(stage), "%s/.ingest-XXXXXX", index);
    if (!mkdtemp(stage)) {
        perror("moltar_rag: create ingest workspace");
        free(chunks);
        return 1;
    }
    int result = 1;
    int prepared = 0;
    for (; prepared < count; prepared++) {
        if (stage_chunk(stage, first + prepared, &chunks[prepared], embedding_bin, model) != 0) {
            fprintf(stderr, "moltar_rag: chunk %d embedding failed or exceeded %d tokens\n",
                    first + prepared, COLBERT_MAX_DTOKENS);
            break;
        }
    }
    if (prepared == count) {
        if (publish_chunks(stage, index, first, count) == 0) {
            for (int i = 0; i < count; i++)
                printf("%d|%d|%zu\n", first + i, chunks[i].tokens, chunks[i].len);
            fprintf(stderr, "moltar_rag: ingested %d chunks (%d total)\n", count, first + count);
            result = 0;
        } else {
            fprintf(stderr, "moltar_rag: cannot publish index update in %s\n", index);
        }
    }
    char path[PATH_MAX + 16];
    snprintf(path, sizeof(path), "%s/manifest.txt", stage);
    unlink(path);
    for (int i = 0; i < count && i <= prepared; i++) {
        chunk_path(path, stage, first + i, "txt");
        unlink(path);
        chunk_path(path, stage, first + i, "emb");
        unlink(path);
    }
    rmdir(stage);
    free(chunks);
    return result;
}

static int cmd_ingest(const char *file, const char *index,
                      const char *embedding_bin, const char *model) {
    int input = open(file, O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (input < 0) { perror("moltar_rag: open input"); return 1; }
    struct stat st;
    if (fstat(input, &st) != 0 || !S_ISREG(st.st_mode)) {
        fprintf(stderr, "moltar_rag: expected a regular input file\n");
        close(input);
        return 1;
    }
    FILE *f = fdopen(input, "rb");
    if (!f) { close(input); return 1; }
    char *text = malloc(RAG_MAX_FILE + 1);
    if (!text) { fclose(f); return 1; }
    size_t len = fread(text, 1, RAG_MAX_FILE + 1, f);
    int ok = !ferror(f) && len > 0 && len <= RAG_MAX_FILE && !memchr(text, '\0', len);
    fclose(f);
    if (!ok) {
        fprintf(stderr, "moltar_rag: expected nonempty text up to 256 KiB\n");
        free(text);
        return 1;
    }
    if (mkdir(index, 0700) != 0 && errno != EEXIST) {
        perror("moltar_rag: create index directory");
        free(text);
        return 1;
    }
    char path[PATH_MAX];
    snprintf(path, sizeof(path), "%s/.ingest.lock", index);
    int lock = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    int status = 1;
    if (lock >= 0 && flock(lock, LOCK_EX) == 0)
        status = ingest_locked(index, text, len, embedding_bin, model);
    else
        perror("moltar_rag: lock index");
    if (lock >= 0) close(lock);
    free(text);
    return status;
}

int main(int argc, char **argv) {
    if (argc != 6 || !*argv[3] || strlen(argv[3]) >= PATH_MAX - 64) {
        fprintf(stderr,
            "Usage:\n"
            "  moltar_rag search <query.emb> <index_dir> <n_chunks> <top_k>\n"
            "  moltar_rag ingest <text_file> <index_dir> <embedding_bin> <colbert_model>\n");
        return 1;
    }
    if (strcmp(argv[1], "ingest") == 0)
        return cmd_ingest(argv[2], argv[3], argv[4], argv[5]);
    if (strcmp(argv[1], "search") == 0) {
        int n_chunks = rag_parse_count(argv[4], COLBERT_MAX_DOCS);
        int top_k = rag_parse_count(argv[5], COLBERT_MAX_DOCS);
        if (n_chunks > 0 && top_k > 0)
            return cmd_search(argv[2], argv[3], n_chunks, top_k);
        fprintf(stderr, "moltar_rag: n_chunks and top_k must be between 1 and %d\n", COLBERT_MAX_DOCS);
        return 1;
    }
    fprintf(stderr, "moltar_rag: unknown command '%s'\n", argv[1]);
    return 1;
}
