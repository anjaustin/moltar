#ifndef MOLTAR_RAG_INDEX_H
#define MOLTAR_RAG_INDEX_H

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "colbert.h"

#define RAG_MAX_FILE (256 * 1024)

static inline int rag_parse_count(const char *text, int limit) {
    char *end;
    errno = 0;
    long n = strtol(text, &end, 10);
    if (errno || end == text || n < 0 || n > limit || end[strspn(end, " \t\r\n")])
        return -1;
    return (int)n;
}

/* Missing manifests represent empty indices; corrupt ones must not be
 * treated as empty by writers. */
static inline int rag_manifest_count(const char *directory) {
    char path[PATH_MAX];
    int len = snprintf(path, sizeof(path), "%s/manifest.txt", directory);
    if (len < 0 || (size_t)len >= sizeof(path)) return -1;
    FILE *f = fopen(path, "r");
    if (!f) return errno == ENOENT ? 0 : -1;
    char line[64];
    int count = -1;
    size_t size = fread(line, 1, sizeof(line), f);
    if (size < sizeof(line) && !ferror(f) && !memchr(line, '\0', size)) {
        line[size] = '\0';
        count = rag_parse_count(line, COLBERT_MAX_DOCS);
    }
    fclose(f);
    return count;
}

#endif
