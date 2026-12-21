#ifndef MOLTAR_RAG_CLIENT_H
#define MOLTAR_RAG_CLIENT_H

#include <ctype.h>
#include <limits.h>
#include <unistd.h>

#include "subproc.h"
#include "utf8.h"
#include "../colbert/rag_index.h"

#define RAG_TOP_K     5

typedef enum { EVIDENCE_OFF, EVIDENCE_SHADOW, EVIDENCE_FILTER, EVIDENCE_GUARDED } evidence_mode;

static inline int parse_evidence(const char *arg, evidence_mode *mode) {
    if (!strcmp(arg, "shadow")) *mode = EVIDENCE_SHADOW;
    else if (!strcmp(arg, "filter")) *mode = EVIDENCE_FILTER;
    else if (!strcmp(arg, "guarded")) *mode = EVIDENCE_GUARDED;
    else return -1;
    return 0;
}

typedef struct {
    int  enabled, failed;
    evidence_mode evidence;
    char colbert_model[PATH_MAX];
    char embedding_bin[PATH_MAX];
    char search_bin[PATH_MAX];
    char index_dir[PATH_MAX];
    int  top_k;
    int  n_chunks;
} rag_config_t;

typedef struct {
    int count;
    int ids[RAG_TOP_K];
    int margins[RAG_TOP_K];
    char text[RAG_TOP_K][1601];
} rag_hits_t;

static inline int rag_config_init(rag_config_t *cfg) {
    const char *base = rag_base();
    if (strlen(base) + 64 >= PATH_MAX) return -1;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled = -1; /* Decide after parsing --rag-index and explicit overrides. */
    cfg->top_k = RAG_TOP_K;
    snprintf(cfg->colbert_model, PATH_MAX, "%s/LFM2-ColBERT-350M-Q4_0.gguf", base);
    snprintf(cfg->embedding_bin, PATH_MAX, "%s/llama-embedding", base);
    snprintf(cfg->search_bin, PATH_MAX, "%s/moltar_rag", base);
    snprintf(cfg->index_dir, PATH_MAX, "%s/rag_index", base);
#ifndef __ANDROID__
    const char *override = getenv("MOLTAR_RAG_BASE");
    if ((!override || !*override) && !strcmp(base, "/data/local/tmp")) {
        strcpy(cfg->colbert_model, "data/LFM2-ColBERT-350M-Q4_0.gguf");
        strcpy(cfg->embedding_bin, "research/llama.cpp/build/bin/llama-embedding");
        strcpy(cfg->search_bin, "research/colbert/moltar_rag");
        strcpy(cfg->index_dir, "data/rag_index");
    }
#endif
    char linked[PATH_MAX];
    if (snprintf(linked, sizeof(linked), "%s_native", cfg->search_bin) < (int)sizeof(linked) &&
        !access(linked, X_OK)) {
        strcpy(cfg->search_bin, linked);
        strcpy(cfg->embedding_bin, "native");
    }
    return 0;
}

static inline int rag_load_manifest(const rag_config_t *cfg) {
    int n = rag_manifest_count(cfg->index_dir);
    if (n < 0) {
        fprintf(stderr, "[rag] invalid manifest in %s\n", cfg->index_dir);
    }
    return n;
}

static inline void rag_start(rag_config_t *cfg) {
    if (!cfg->enabled) return;
    cfg->n_chunks = rag_load_manifest(cfg);
    /* A damaged index must surface a retrieval error, never a silent fallback. */
    if (cfg->enabled < 0) cfg->enabled = cfg->n_chunks != 0;
}

/* Ask the kernel to warm the start of the model mapping after embedding.
 * Keep the hint bounded: reading the whole model competes with inference. */
static inline void rag_prefetch_model(const char *path) {
#if defined(__linux__)
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        (void)posix_fadvise(fd, 0, 16 * 1024 * 1024, POSIX_FADV_WILLNEED);
        close(fd);
    }
#else
    (void)path;
#endif
}

/* A unique 0700 directory keeps request contents and subprocess output private. */
static inline int rag_temp_directory(char dir[PATH_MAX]) {
    const char *base = rag_tmp_root();
    int len = snprintf(dir, PATH_MAX, "%s/moltar-rag-XXXXXX", base);
    return len > 0 && len < PATH_MAX && mkdtemp(dir) != NULL ? 0 : -1;
}

static inline int rag_ingest(const rag_config_t *cfg, const char *path) {
    char *argv[] = {
        MOLTAR_RAG_AFFINITY (char *)cfg->search_bin, "ingest", (char *)path,
        (char *)cfg->index_dir, (char *)cfg->embedding_bin, (char *)cfg->colbert_model, NULL
    };
    return moltar_spawn(argv, NULL, 0);
}

static inline int rag_write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    int ok = fputs(text, f) != EOF;
    return fclose(f) == 0 && ok ? 0 : -1;
}

/* Parse one signed decimal field. Reject partial lines and values that
 * cannot be represented in the ranker's output type. */
static inline int rag_number(const char **at, char separator, int *value) {
    const char *p = *at;
    const char *digits = *p == '-' ? p + 1 : p;
    if (!isdigit((unsigned char)*digits)) return -1;
    char *end;
    errno = 0;
    long number = strtol(p, &end, 10);
    if (errno || number < INT_MIN || number > INT_MAX || *end != separator) return -1;
    *at = end+1;
    *value = (int)number;
    return 0;
}

/* Embed the query and retrieve matching chunks using request-local files. */
static inline int rag_retrieve(rag_config_t *cfg, const char *query,
                               rag_hits_t *out, const char *model_path) {
    out->count = 0;
    if (!cfg->enabled) return 0;
    cfg->n_chunks = rag_load_manifest(cfg);
    cfg->failed = cfg->n_chunks != 0;
    if (cfg->n_chunks <= 0) return -1;

    char dir[PATH_MAX];
    if (rag_temp_directory(dir) != 0) {
        fprintf(stderr, "[rag] cannot create temporary directory\n");
        return -1;
    }
    char query_path[PATH_MAX + 16], hits_path[PATH_MAX + 16];
    snprintf(query_path, sizeof(query_path), "%s/query.txt", dir);
    snprintf(hits_path, sizeof(hits_path), "%s/hits.txt", dir);

    int result = -1;
    char top_k[16];
    snprintf(top_k, sizeof(top_k), "%d", cfg->top_k);
    char *search_argv[] = {
        MOLTAR_RAG_AFFINITY cfg->search_bin, cfg->evidence ? "evidence" : "query", query_path,
        cfg->index_dir, cfg->embedding_bin, cfg->colbert_model, top_k, NULL
    };
    if (rag_write_text(query_path, query) || moltar_spawn(search_argv, hits_path, 0)) {
        fprintf(stderr, "[rag] search failed\n");
        goto cleanup;
    }
    rag_prefetch_model(model_path);

    FILE *hits = fopen(hits_path, "r");
    if (!hits) goto cleanup;
    char line[256];
    int expected = cfg->n_chunks < cfg->top_k ? cfg->n_chunks : cfg->top_k;
    int last_score = INT_MAX;
    while (out->count < expected && fgets(line, sizeof(line), hits)) {
        int rank, score, id, margin = INT_MIN;
        const char *p = line;
        if (rag_number(&p, '|', &rank) || rag_number(&p, '|', &score) ||
            rag_number(&p, cfg->evidence ? '|' : '\n', &id) ||
            (cfg->evidence && rag_number(&p, '\n', &margin)) ||
            *p || rank != out->count + 1 ||
            id < 0 || id >= cfg->n_chunks || score > last_score ||
            (score == last_score && out->count && id < out->ids[out->count-1])) break;
        if (margin != INT_MIN && (margin < -1000000000 || margin > 1000000000)) break;
        if (out->count && (margin == INT_MIN) != (out->margins[0] == INT_MIN)) break;
        int duplicate = 0;
        for (int i = 0; i < out->count; ++i) duplicate |= out->ids[i] == id;
        if (duplicate) break;
        out->ids[out->count] = id;
        out->margins[out->count] = margin;
        last_score = score;

        char path[PATH_MAX + 32], *text = out->text[out->count];
        snprintf(path, sizeof(path), "%s/chunk_%d.txt", cfg->index_dir, id);
        FILE *chunk = fopen(path, "r");
        if (!chunk) break;
        size_t len = fread(text, 1, sizeof(out->text[0]), chunk);
        int ok = !ferror(chunk) && len < sizeof(out->text[0]);
        fclose(chunk);
        if (!ok || !len || memchr(text, 0, len)) break;
        while (len && (text[len - 1] == '\n' || text[len - 1] == ' ')) len--;
        text[len] = '\0';
        if (!len || !utf8_valid(text)) break;
        out->count++;
    }
    if (out->count == expected && fgetc(hits) == EOF && !ferror(hits)) result = 0;
    fclose(hits);

cleanup:
    unlink(query_path);
    unlink(hits_path);
    rmdir(dir);
    cfg->failed = result != 0;
    return result;
}

#endif
