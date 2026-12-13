#ifndef MOLTAR_RAG_CLIENT_H
#define MOLTAR_RAG_CLIENT_H

#include <limits.h>
#include <unistd.h>

#include "subproc.h"

#define RAG_BASE      MOLTAR_RAG_BASE
#define RAG_COLBERT   RAG_BASE "/LFM2-ColBERT-350M-Q4_0.gguf"
#define RAG_EMBEDDING RAG_BASE "/llama-embedding"
#define RAG_SEARCH    RAG_BASE "/moltar_rag"
#define RAG_INDEX     RAG_BASE "/rag_index"
#define RAG_TOP_K     5
#define RAG_MAX_FILE  (256 * 1024)

typedef struct {
    int  enabled;
    char colbert_model[256];
    char embedding_bin[256];
    char search_bin[256];
    char index_dir[256];
    int  top_k;
    int  n_chunks;
} rag_config_t;

static int rag_load_manifest(const rag_config_t *cfg) {
    char path[512];
    snprintf(path, sizeof(path), "%s/manifest.txt", cfg->index_dir);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int n = 0;
    if (fscanf(f, "%d", &n) != 1 || n < 0) n = 0;
    fclose(f);
    return n;
}

/* Ask the kernel to warm the start of the model mapping after embedding.
 * Keep the hint bounded: reading the whole model competes with inference. */
static void rag_prefetch_model(const char *path) {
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
static int rag_temp_directory(char dir[PATH_MAX]) {
    const char *base = getenv("TMPDIR");
    if (!base || !*base) base = RAG_BASE;
    int len = snprintf(dir, PATH_MAX, "%s/moltar-rag-XXXXXX", base);
    return len > 0 && len < PATH_MAX && mkdtemp(dir) != NULL ? 0 : -1;
}

static int rag_ingest(const rag_config_t *cfg, const char *path) {
    char *argv[] = {
        MOLTAR_RAG_AFFINITY (char *)cfg->search_bin, "ingest", (char *)path,
        (char *)cfg->index_dir, (char *)cfg->embedding_bin, (char *)cfg->colbert_model, NULL
    };
    return moltar_spawn(argv, NULL, 0);
}

static int rag_write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    if (!f) return -1;
    int ok = fputs(text, f) != EOF;
    return fclose(f) == 0 && ok ? 0 : -1;
}

/* Embed the query and retrieve matching chunks using request-local files. */
static int rag_retrieve(const rag_config_t *cfg, const char *query,
                        char *out, int capacity, const char *model_path) {
    if (!cfg->enabled || cfg->n_chunks <= 0) return 0;

    char dir[PATH_MAX];
    if (rag_temp_directory(dir) != 0) {
        fprintf(stderr, "[rag] cannot create temporary directory\n");
        return 0;
    }
    char query_path[PATH_MAX + 16], emb_path[PATH_MAX + 16], hits_path[PATH_MAX + 16];
    snprintf(query_path, sizeof(query_path), "%s/query.txt", dir);
    snprintf(emb_path, sizeof(emb_path), "%s/query.emb", dir);
    snprintf(hits_path, sizeof(hits_path), "%s/hits.txt", dir);

    int pos = 0, found = 0;
    char *embed_argv[] = {
        MOLTAR_RAG_AFFINITY (char *)cfg->embedding_bin, "-m", (char *)cfg->colbert_model,
        "-c", "1024", "-f", query_path, "--pooling", "none", "--embd-normalize", "-1",
        "--embd-output-format", "raw", "-t", "2", "--no-warmup", NULL
    };
    if (rag_write_text(query_path, query) != 0 || moltar_spawn(embed_argv, emb_path, 1) != 0) {
        fprintf(stderr, "[rag] query embedding failed\n");
        goto cleanup;
    }
    rag_prefetch_model(model_path);

    char chunks[16], top_k[16];
    snprintf(chunks, sizeof(chunks), "%d", cfg->n_chunks);
    snprintf(top_k, sizeof(top_k), "%d", cfg->top_k);
    char *search_argv[] = {
        MOLTAR_RAG_AFFINITY (char *)cfg->search_bin, "search", emb_path,
        (char *)cfg->index_dir, chunks, top_k, NULL
    };
    if (moltar_spawn(search_argv, hits_path, 1) != 0) {
        fprintf(stderr, "[rag] search failed\n");
        goto cleanup;
    }

    FILE *hits = fopen(hits_path, "r");
    if (!hits) goto cleanup;
    char line[256];
    while (found < cfg->top_k && fgets(line, sizeof(line), hits)) {
        int rank, score, id;
        if (sscanf(line, "%d|%d|%d", &rank, &score, &id) != 3 ||
            id < 0 || id >= cfg->n_chunks) continue;

        char path[512], text[2048];
        snprintf(path, sizeof(path), "%s/chunk_%d.txt", cfg->index_dir, id);
        FILE *chunk = fopen(path, "r");
        if (!chunk) continue;
        size_t len = fread(text, 1, sizeof(text) - 1, chunk);
        fclose(chunk);
        while (len && (text[len - 1] == '\n' || text[len - 1] == ' ')) len--;
        text[len] = '\0';
        if (len + 4 <= (size_t)(capacity - pos)) {
            pos += snprintf(out + pos, capacity - pos, "- %s\n", text);
            found++;
        }
    }
    fclose(hits);

cleanup:
    unlink(query_path);
    unlink(emb_path);
    unlink(hits_path);
    rmdir(dir);
    return pos;
}

#endif
