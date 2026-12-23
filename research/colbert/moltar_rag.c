/* On-device index for ColBERT late-interaction retrieval. */
#if defined(__ANDROID__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "embedding.h"
#ifdef MOLTAR_LINK_LLAMA
#include "evidence.h"
#endif

#include <ctype.h>
#include <math.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>

#define MIN_PARAGRAPH_CHUNK 80

static void chunk_path(char path[PATH_MAX], const char *dir, int id, const char *extension) {
    snprintf(path, PATH_MAX, "%s/chunk_%d.%s", dir, id, extension);
}

static int read_doc(const char *index, int id, int8_t *out, uint64_t model,
                    char *verified_text, uint64_t *content) {
    char path[PATH_MAX];
    chunk_path(path, index, id, "emb");
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    embedding_header header;
    int valid = fread(&header, sizeof(header), 1, f) == 1 && header.magic == EMBED_MAGIC;
    if (!valid && !model && !verified_text && !content) {
        /* Explicit low-level search can still read legacy float indices. */
        if (ferror(f) || fseek(f, 0, SEEK_SET)) { fclose(f); return -1; }
        int n = read_rows(f, out, MAX_ROWS, NULL, NULL);
        fclose(f);
        return n;
    }
    valid = valid && (!model || header.model == model) && header.rows && header.rows <= MAX_ROWS &&
        fread(out, EMBED_DIM, header.rows, f) == header.rows && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!valid) return -1;
    chunk_path(path, index, id, "txt");
    f = fopen(path, "rb");
    if (!f) return -1;
    char text[RAG_MAX_CHUNK_BYTES + 1];
    size_t n = fread(text, 1, sizeof(text), f);
    valid = n && n <= RAG_MAX_CHUNK_BYTES && !ferror(f);
    fclose(f);
    uint64_t hash = fingerprint(HASH_SEED, text, n);
    if (!valid || !rag_content_length(text, n) ||
        fingerprint(hash, out, header.rows * EMBED_DIM) != header.content) return -1;
    text[n] = '\0';
    if (memchr(text, 0, n) || !utf8_valid(text)) return -1;
    if (verified_text) memcpy(verified_text, text, n + 1);
    if (content) *content = header.content;
    return (int)header.rows;
}

typedef struct {
    int id;
    int32_t score;
    uint64_t content;
} scored_chunk;

typedef struct {
    const char *text;
    int start, count;
    uint64_t encoder;
} evidence_query;

#ifdef MOLTAR_LINK_LLAMA
/* Run only on the already-ranked candidates. Never change the retrieval
 * scores or candidate set. INT_MIN marks an out-of-scope question. */
static int candidate_margin(const char *doc, const int8_t *query,
                            const evidence_query *q, const int8_t *tokens, int n, int *margin) {
    *margin = INT_MIN;
    if (!q->count) return 0;
    colbert_match matches[COLBERT_MAX_QTOKENS];
    colbert_align(query + q->start * EMBED_DIM, tokens, q->count, n, matches);
    colbert_evidence source = {q->encoder, matches, q->count};
    int status = mev_evaluate(MEV_ALIGNED_V1, colbert_provider, &source, q->text, doc, margin);
    return status == MEV_ERROR ? -1 : 0;
}
#endif

static int compare_scores(const void *first, const void *second) {
    const scored_chunk *a = first, *b = second;
    if (a->score != b->score) return a->score > b->score ? -1 : 1;
    return a->id - b->id;
}

static int search(const int8_t *query, int n_query, const char *index, int n_chunks,
                  int top_k, uint64_t model, const evidence_query *evidence, int snapshot, FILE *out) {
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    if (n_query <= 0 || n_chunks <= 0 || top_k <= 0) return 1;
    scored_chunk *chunks = malloc((size_t)n_chunks * sizeof(*chunks));
    if (!chunks) return 1;
    int8_t tokens[COLBERT_MAX_DTOKENS * COLBERT_EMB_DIM];
    for (int id = 0; id < n_chunks; id++) {
        int count = read_doc(index, id, tokens, model, NULL,
                             snapshot || evidence ? &chunks[id].content : NULL);
        if (count <= 0) {
            fprintf(stderr, "moltar_rag: corrupt or incompatible chunk %d; rebuild into a new index\n", id);
            free(chunks);
            return 1;
        }
        chunks[id].id = id;
        chunks[id].score = colbert_cosine_maxsim(query, tokens, n_query, count);
    }
    qsort(chunks, (size_t)n_chunks, sizeof(*chunks), compare_scores);
    if (snapshot) fprintf(out, RAG_SNAPSHOT "%d\n", n_chunks);
    for (int rank = 0; rank < top_k && rank < n_chunks; rank++) {
        const scored_chunk *hit = &chunks[rank];
        char doc[RAG_MAX_CHUNK_BYTES + 1];
        if (snapshot || evidence) {
            /* Published pairs are immutable. Bind the text and any margin
             * to the same verified bytes used for ranking. */
            uint64_t content;
            int n = read_doc(index, hit->id, tokens, model, doc, &content);
            if (n <= 0 || content != hit->content) { free(chunks); return 1; }
            fprintf(out, "%d|%d|%d", rank+1, hit->score, hit->id);
#ifdef MOLTAR_LINK_LLAMA
            if (evidence) {
                int margin;
                if (candidate_margin(doc, query, evidence, tokens, n, &margin)) {
                    free(chunks);
                    return 1;
                }
                fprintf(out, "|%d", margin);
            }
#endif
            if (snapshot) fprintf(out, "|%zu\n%s", strlen(doc), doc);
            fputc('\n', out);
        } else {
            fprintf(out, "%d|%d|%d\n", rank+1, hit->score, hit->id);
        }
    }
    free(chunks);
    clock_gettime(CLOCK_MONOTONIC, &end);
    int64_t ns = (end.tv_sec - start.tv_sec) * INT64_C(1000000000) + end.tv_nsec - start.tv_nsec;
    fprintf(stderr, "moltar_rag: searched %d chunks in %lld us (%d query tokens, cosine MaxSim)\n",
            n_chunks, (long long)(ns / 1000), n_query);
    return fflush(out) != 0 || ferror(out);
}

static int rank_text(encoder *e, const char *text, size_t n, const char *index,
                     int k, int score_evidence, int snapshot, FILE *out) {
    int8_t query[COLBERT_MAX_QTOKENS * EMBED_DIM];
    int rows = encode(e, text, n, 1, query);
    if (rows < 1) { fprintf(stderr, "moltar_rag: query embedding failed\n"); return 1; }
    evidence_query q = {.text = text};
#ifdef MOLTAR_LINK_LLAMA
    if (score_evidence) {
        if (e->identity != mev_encoder_id()) {
            fprintf(stderr, "moltar_rag: evidence scoring requires the pinned ColBERT model\n");
            return 1;
        }
        q.count = question_rows(e, text);
        q.start = e->query_start;
        q.encoder = e->identity;
    }
#endif
    /* Pin a fresh directory for each search, even when the caller changes a
     * symlink. Later appends cannot change the committed prefix we ranked. */
    int cwd = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (cwd < 0) return 1;
    int result = 1;
    if (!chdir(index)) {
        result = search(query, rows, ".", rag_manifest_count("."), k,
                        e->identity, score_evidence ? &q : NULL, snapshot, out);
        if (fchdir(cwd)) result = 1;
    }
    close(cwd);
    return result;
}

#ifdef MOLTAR_LINK_LLAMA
/* Private chat worker. A failure closes the stream without publishing a
 * partial frame. Never retain an index, ranking or evidence decision. */
static int cmd_worker(const char *mode, const char *index, const char *model, int k) {
    int evidence = !strcmp(mode, "evidence");
    if ((!evidence && strcmp(mode, "query")) || k < 1 || k > (evidence ? RAG_TOP_K : RAG_VERIFY_K)) return 1;
    encoder e = {0};
    int result = 1;
    if (encoder_init(&e, "", "native", model, 0)) goto done;
    for (uint32_t seq = 1; ; ++seq) {
        rag_frame frame;
        size_t len = fread(&frame, 1, sizeof(frame), stdin);
        if (!len && feof(stdin) && !ferror(stdin)) { result = 0; break; }
        if (len != sizeof(frame) || frame.seq != seq ||
            !frame.bytes || frame.bytes > MAX_INPUT_BYTES) break;
        char text[MAX_INPUT_BYTES + 1];
        if (fread(text, 1, frame.bytes, stdin) != frame.bytes || memchr(text, 0, frame.bytes)) break;
        text[frame.bytes] = 0;
        char data[RAG_SNAPSHOT_MAX + 1];
        FILE *out = fmemopen(data, sizeof(data), "w");
        if (!out) break;
        int rc = rank_text(&e, text, frame.bytes, index, k, evidence, 1, out);
        long size = ftell(out);
        if (fclose(out) || rc || size <= 0 || size > RAG_SNAPSHOT_MAX) break;
        frame.bytes = (uint32_t)size;
        if (fwrite(&frame, sizeof(frame), 1, stdout) != 1 ||
            fwrite(data, 1, frame.bytes, stdout) != frame.bytes || fflush(stdout)) break;
    }
done:
    encoder_clean(&e);
    return result;
}
#endif

static int cmd_query(const char *path, const char *index, const char *bin, const char *model,
                     int k, int score_evidence, int snapshot) {
    if (k <= 0) return 1;
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    char text[MAX_INPUT_BYTES+1];
    size_t n = fread(text, 1, sizeof(text), f);
    int ok = n && n < sizeof(text) && !memchr(text, 0, n) && !ferror(f);
    fclose(f);
    if (!ok) return 1;
    /* encode() takes a length; question_rows() and the evidence providers
     * consume a C string, including when there is no question mark. */
    text[n] = '\0';
    char temp[PATH_MAX] = {0};
#ifndef MOLTAR_LINK_LLAMA
    if (snprintf(temp, sizeof(temp), "%s/moltar-query.XXXXXX", rag_tmp_root()) >= PATH_MAX ||
        !mkdtemp(temp)) return 1;
#endif
    encoder e = {0};
    int result = encoder_init(&e, temp, bin, model, 0) ? 1 :
                 rank_text(&e, text, n, index, k, score_evidence, snapshot, stdout);
    encoder_clean(&e);
    if (*temp) rmdir(temp);
    return result;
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
        size_t remaining = (size_t)(finish - p);
        const char *end = p + (remaining > RAG_MAX_CHUNK_BYTES ? RAG_MAX_CHUNK_BYTES : remaining);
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
        if (rag_content_length(p, (size_t)(end - p))) {
            if (count == capacity) return -1;
            chunks[count++] = (text_chunk){.text = p, .len = (size_t)(end - p)};
        }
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

static int stage_chunk(const char *dir, int id, text_chunk *chunk, encoder *e) {
    char text_path[PATH_MAX], embed_path[PATH_MAX];
    chunk_path(text_path, dir, id, "txt");
    chunk_path(embed_path, dir, id, "emb");
    struct { embedding_header header; int8_t rows[MAX_ROWS * EMBED_DIM]; } doc;
    chunk->tokens = encode(e, chunk->text, chunk->len, 0, doc.rows);
    if (chunk->tokens == ENCODE_TOO_LONG) return ENCODE_TOO_LONG;
    if (chunk->tokens <= 0 || write_file(text_path, chunk->text, chunk->len) != 0) return -1;
    size_t len = chunk->tokens * EMBED_DIM;
    uint64_t hash = fingerprint(HASH_SEED, chunk->text, chunk->len);
    doc.header = (embedding_header){EMBED_MAGIC, chunk->tokens, e->identity,
                                    fingerprint(hash, doc.rows, len)};
    return write_file(embed_path, (const char *)&doc, sizeof(doc.header) + len);
}

static int publish_file(const char *src, const char *dst) {
#ifdef __ANDROID__
    /* Android's shell domain cannot create hard links under /data/local/tmp. */
    return renameat2(AT_FDCWD, src, AT_FDCWD, dst, RENAME_NOREPLACE);
#else
    return link(src, dst);
#endif
}

static int publish_chunks(const char *stage, const char *index, int first, int count) {
    char manifest[PATH_MAX], staged_manifest[PATH_MAX], content[32];
    snprintf(manifest, sizeof(manifest), "%s/manifest.txt", index);
    snprintf(staged_manifest, sizeof(staged_manifest), "%s/manifest.txt", stage);
    int len = snprintf(content, sizeof(content), "%d\n", first + count);
    if (write_file(staged_manifest, content, (size_t)len) != 0) return -1;

    int linked = 0;
    /* Only remove files this writer successfully published. */
    while (linked < 2 * count) {
        char from[PATH_MAX], to[PATH_MAX];
        const char *ext = linked % 2 ? "emb" : "txt";
        chunk_path(from, stage, first + linked/2, ext);
        chunk_path(to, index, first + linked/2, ext);
        if (publish_file(from, to)) break;
        linked++;
    }
    if (linked == 2 * count && rename(staged_manifest, manifest) == 0) return 0;
    while (linked > 0) {
        --linked;
        char path[PATH_MAX];
        chunk_path(path, index, first + linked/2, linked % 2 ? "emb" : "txt");
        unlink(path);
    }
    return -1;
}

static int ingest_locked(const char *index, char *text, size_t len,
                         const char *embedding_bin, const char *model) {
    int first = rag_check_index(index);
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

    /* main reserves 64 bytes below PATH_MAX for the staging directory
     * and its longest child name. Keep that bound visible to the compiler. */
    char stage[PATH_MAX - 32];
    snprintf(stage, sizeof(stage), "%s/.ingest-XXXXXX", index);
    if (!mkdtemp(stage)) {
        perror("moltar_rag: create ingest workspace");
        free(chunks);
        return 1;
    }
    int result = 1;
    int prepared = 0;
    encoder e = {0};
    if (encoder_init(&e, stage, embedding_bin, model, 1)) {
        fprintf(stderr, "moltar_rag: cannot initialize encoder; check model and embedding backend\n");
        goto cleanup;
    }
    for (int id = 0; id < first; ++id) {
        int8_t tokens[MAX_ROWS * EMBED_DIM];
        if (read_doc(index, id, tokens, e.identity, NULL, NULL) <= 0) {
            fprintf(stderr, "moltar_rag: corrupt or incompatible index; rebuild into a new directory\n");
            goto cleanup;
        }
    }
    while (prepared < count) {
        text_chunk *cur = chunks + prepared;
        int rc = stage_chunk(stage, first + prepared, cur, &e);
        if (rc == ENCODE_TOO_LONG) {
            /* Retry without trailing padding before allocating a second
             * slot. Leave the bytes of already fitting passages intact. */
            size_t content = rag_content_length(cur->text, cur->len);
            if (content < cur->len) {
                cur->len = content;
                continue;
            }
            /* Byte limits alone cannot bound token count. Bisect a dense
             * chunk at a word or UTF-8 boundary and retry without dropping text. */
            size_t mid = cur->len / 2, cut = mid;
            while (cut > mid / 2 && !isspace((unsigned char)cur->text[cut-1])) --cut;
            if (cut == mid / 2) cut = mid;
            while (cut && ((unsigned char)cur->text[cut] & 0xc0) == 0x80) --cut;
            if (!cut) break;
            /* The right half ends in content. The left can be all padding. */
            if (!rag_content_length(cur->text, cut)) {
                cur->text += cut;
                cur->len -= cut;
                continue;
            }
            if (count == capacity) {
                fprintf(stderr, "moltar_rag: index capacity exceeded\n");
                break;
            }
            memmove(cur + 2, cur + 1, (count - prepared - 1) * sizeof(*cur));
            cur[1] = (text_chunk){.text = cur->text + cut, .len = cur->len - cut};
            cur->len = cut;
            ++count;
            continue;
        }
        if (rc) {
            fprintf(stderr, "moltar_rag: chunk %d embedding failed or exceeded %d tokens\n",
                    first + prepared, COLBERT_MAX_DTOKENS);
            break;
        }
        ++prepared;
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
cleanup:
    encoder_clean(&e);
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
    int evidence = 0;
#ifdef MOLTAR_LINK_LLAMA
    if (argc == 6 && !strcmp(argv[1], "worker") && *argv[3] && strlen(argv[3]) < PATH_MAX - 64)
        return cmd_worker(argv[2], argv[3], argv[4], rag_parse_count(argv[5], RAG_VERIFY_K));
    evidence = argc > 1 && !strcmp(argv[1], "evidence");
#endif
    int snapshot = argc == 8 && !strcmp(argv[7], "--snapshot");
    if ((argc != 6 && !((argc == 7 || snapshot) && (evidence || !strcmp(argv[1], "query")))) ||
        !*argv[3] || strlen(argv[3]) >= PATH_MAX - 64) {
        fprintf(stderr,
            "Usage:\n"
            "  moltar_rag search <query.emb> <index_dir> <n_chunks> <top_k>\n"
            "  moltar_rag query <query.txt> <index_dir> <embedding_bin> <colbert_model> [top_k]\n"
#ifdef MOLTAR_LINK_LLAMA
            "  moltar_rag_native evidence <query.txt> <index_dir> native <colbert_model> [top_k]\n"
#endif
            "  moltar_rag ingest <text_file> <index_dir> <embedding_bin> <colbert_model>\n");
        return 1;
    }
    if (strcmp(argv[1], "ingest") == 0)
        return cmd_ingest(argv[2], argv[3], argv[4], argv[5]);
    if (evidence || strcmp(argv[1], "query") == 0)
        return cmd_query(argv[2], argv[3], argv[4], argv[5],
                         argc >= 7 ? rag_parse_count(argv[6], COLBERT_MAX_DOCS) : 5, evidence, snapshot);
    if (strcmp(argv[1], "search") == 0) {
        int n_chunks = rag_parse_count(argv[4], COLBERT_MAX_DOCS);
        int top_k = rag_parse_count(argv[5], COLBERT_MAX_DOCS);
        if (n_chunks > 0 && top_k > 0) {
            int8_t q[1024 * EMBED_DIM];
            FILE *f = fopen(argv[2], "rb");
            if (!f) return 1;
            int n = read_rows(f, q, 1024, NULL, NULL);
            fclose(f);
            if (n > COLBERT_MAX_QTOKENS) n = COLBERT_MAX_QTOKENS;
            return search(q, n, argv[3], n_chunks, top_k, 0, NULL, 0, stdout);
        }
        fprintf(stderr, "moltar_rag: n_chunks and top_k must be between 1 and %d\n", COLBERT_MAX_DOCS);
        return 1;
    }
    fprintf(stderr, "moltar_rag: unknown command '%s'\n", argv[1]);
    return 1;
}
