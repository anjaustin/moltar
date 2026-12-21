#ifndef MOLTAR_EMBEDDING_H
#define MOLTAR_EMBEDDING_H

/* LFM2-ColBERT-350M: binary record and encoder interfaces. */
#include "rag_index.h"
#include "../memory/subproc.h"
#include "../memory/utf8.h"
#include <ctype.h>
#include <math.h>

#define EMBED_DIM COLBERT_EMB_DIM
#define MAX_ROWS COLBERT_MAX_DTOKENS
#define EMBED_MAGIC UINT32_C(0x3142434d) /* MCB1: [D], mask, int8, cosine MaxSim */
#define PAD_TOKEN "<|im_end|>"
#define ENCODE_TOO_LONG (-2)
#define MAX_INPUT_BYTES RAG_MAX_QUERY_BYTES

typedef struct {
    uint32_t magic, rows;
    uint64_t model, content;
} embedding_header;

_Static_assert(sizeof(embedding_header) == 24, "binary embedding header");

/* Accidental change detection for model compatibility and text/vector pairs. */
static uint64_t fingerprint(uint64_t hash, const void *bytes, size_t count) {
    const unsigned char *p = bytes;
    while (count--) hash = (hash ^ *p++) * UINT64_C(1099511628211);
    return hash;
}

#define HASH_SEED UINT64_C(14695981039346656037)

static uint64_t model_fingerprint(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint64_t buf[4096];
    size_t n;
    uint64_t hash = HASH_SEED;
    /* Read every byte, mixing one little-endian word at a time. */
    while ((n = fread(buf, 1, sizeof(buf), f)) != 0) {
        for (size_t i = 0; i < n / 8; ++i) hash = (hash ^ buf[i]) * UINT64_C(1099511628211);
        hash = fingerprint(hash, buf + n / 8, n % 8);
        if (n < sizeof(buf)) break;  /* EOF or error; never resume a partial read. */
    }
    if (ferror(f) || hash == HASH_SEED) hash = 0;
    fclose(f);
    return hash;
}

static inline int read_rows(FILE *f, int8_t *out, int limit, const int *ids, const int *mask) {
    char line[8192];
    int rows = 0, kept = 0;
    while (fgets(line, sizeof(line), f)) {
        if (!strchr(line, '\n') && !feof(f)) return -1;
        const char *p = line + strspn(line, " \t\r\n");
        if (!*p) continue;
        if (rows == limit) return -1;
        float v[EMBED_DIM];
        for (int j = 0; j < EMBED_DIM; j++) {
            char *end;
            v[j] = strtof(p, &end);
            if (end == p || !isfinite(v[j]) || (*end && !isspace((unsigned char)*end))) return -1;
            p = end;
        }
        if (p[strspn(p, " \t\r\n")]) return -1;
        int skip = 0;
        if (mask)
            for (int j = 0; j < 32; ++j) skip |= ids[rows] == mask[j];
        /* The command-line backend may emit a full long query. Preserve
         * only the first 32 rows but validate the entire output. */
        if (!skip && (!ids || mask || kept < COLBERT_MAX_QTOKENS)) {
            colbert_quantize_f32_to_i8(v, out + kept * EMBED_DIM, EMBED_DIM);
            ++kept;
        }
        ++rows;
    }
    return ferror(f) || (ids && rows != limit) ? -1 : kept;
}

#ifdef MOLTAR_LINK_LLAMA
#include "native_encoder.h"
#else
/* Standalone build for systems with the upstream executables only. */
typedef struct {
    const char *bin, *model;
    char tokenizer[PATH_MAX], prompt[PATH_MAX], output[PATH_MAX];
    int mask[32];
    uint64_t identity;
} encoder;

static int encode_ids(encoder *e, const char *text, int *ids, int max, int no_bos) {
    FILE *f = fopen(e->prompt, "wb");
    if (!f) return -1;
    int ok = fputs(text, f) >= 0;
    if (fclose(f) || !ok) return -1;
    char *argv[] = { MOLTAR_RAG_AFFINITY e->tokenizer, "-m", (char *)e->model,
        "--ids", "--log-disable", "--no-escape", "-f", e->prompt,
        no_bos ? "--no-bos" : NULL, NULL };
    if (moltar_spawn(argv, e->output, 1)) return -1;
    f = fopen(e->output, "rb");
    if (!f) return -1;
    int count = 0, c = fgetc(f);
    if (c == '[') {
        do {
            long id;
            if (count >= max || fscanf(f, "%ld", &id) != 1 || id < 0 || id > INT_MAX) break;
            ids[count++] = (int)id;
            c = fgetc(f);
        } while (c == ',');
    }
    fclose(f);
    return c == ']' ? count : -1;
}

static void encoder_clean(const encoder *e) {
    unlink(e->prompt);
    unlink(e->output);
}

static int encoder_init(encoder *e, const char *dir, const char *bin, const char *model, int docs) {
    e->bin = bin;
    e->model = model;
    const char *slash = strrchr(bin, '/');
    int prefix = slash ? (int)(slash - bin + 1) : 0;
    if (snprintf(e->tokenizer, PATH_MAX, "%.*sllama-tokenize", prefix, bin) >= PATH_MAX ||
        snprintf(e->prompt, PATH_MAX, "%s/input", dir) >= PATH_MAX ||
        snprintf(e->output, PATH_MAX, "%s/output", dir) >= PATH_MAX) return -1;
    e->identity = model_fingerprint(model);
    if (!e->identity) return -1;
    if (!docs) return 0;

    /* Tokenize all ASCII punctuation in one call. Separate symbols with a
     * special token to prevent merges and verify the expected vocabulary. */
    char symbols[512] = PAD_TOKEN;
    for (int ch = 33; ch <= 126; ++ch) {
        if (isalnum(ch)) continue;
        size_t len = strlen(symbols);
        symbols[len] = (char)ch;
        memcpy(symbols + len + 1, PAD_TOKEN, sizeof(PAD_TOKEN));
    }
    int ids[65];
    if (encode_ids(e, symbols, ids, 65, 1) != 65) return -1;
    for (int i = 0; i < 32; ++i) {
        if (ids[2*i+2] != ids[0]) return -1;
        e->mask[i] = ids[2*i+1];
    }
    return 0;
}

static int encode_input(encoder *e, const char *input, int query, int8_t *out) {
    int ids[MAX_INPUT_BYTES+8];
    int count = encode_ids(e, input, ids, MAX_INPUT_BYTES+8, 0);
    if (count <= 0) return -1;
    if (!query && count > MAX_ROWS) return ENCODE_TOO_LONG;
    if (query && count < COLBERT_MAX_QTOKENS) {
        FILE *f = fopen(e->prompt, "ab");
        if (!f) return -1;
        for (; count < COLBERT_MAX_QTOKENS; ++count)
            if (fputs(PAD_TOKEN, f) < 0) break;
        if (fclose(f) || count != COLBERT_MAX_QTOKENS) return -1;
    }
    char sep[48];
    for (int i = 0; ; ++i) {
        snprintf(sep, sizeof(sep), "<moltar-sequence-%d>", i);
        if (!strstr(input, sep)) break;
    }
    char context[16];
    snprintf(context, sizeof(context), "%d", count < 1024 ? 1024 : count);
    char *argv[] = { MOLTAR_RAG_AFFINITY (char *)e->bin, "-m", (char *)e->model,
        "-c", context, "-f", e->prompt, "--no-escape", "--embd-separator", sep,
        "--pooling", "none", "--embd-normalize", "-1", "--embd-output-format", "raw",
        "-t", "2", "--no-warmup", NULL };
    if (moltar_spawn(argv, e->output, 1)) return -1;
    FILE *f = fopen(e->output, "rb");
    if (!f) return -1;
    int rows = read_rows(f, out, count, ids, query ? NULL : e->mask);
    fclose(f);
    return rows;
}

#endif /* MOLTAR_LINK_LLAMA */

static int encode(encoder *e, const char *text, size_t n, int query, int8_t *out) {
    while (n && (text[n-1] == '\n' || text[n-1] == '\r')) --n;
    if (!n || n > MAX_INPUT_BYTES) return -1;
    char input[MAX_INPUT_BYTES+5];
    memcpy(input, query ? "[Q] " : "[D] ", 4);
    memcpy(input+4, text, n);
    input[n+4] = 0;
    if (!utf8_valid(input)) return -1;
    return encode_input(e, input, query, out);
}
#endif
