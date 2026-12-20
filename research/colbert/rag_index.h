#ifndef MOLTAR_RAG_INDEX_H
#define MOLTAR_RAG_INDEX_H

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <unistd.h>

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

static inline int rag_read_count(const char *directory) {
    char path[PATH_MAX];
    int len = snprintf(path, sizeof(path), "%s/manifest.txt", directory);
    if (len < 0 || (size_t)len >= sizeof(path)) return -1;
    int fd = open(path, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return errno == ENOENT ? 0 : -1;
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode)) { close(fd); return -1; }
    FILE *f = fdopen(fd, "r");
    if (!f) { close(fd); return -1; }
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

/* A count is valid only if every advertised pair exists, and there are no
 * orphaned files. A lost manifest must never make occupied IDs reusable. */
static inline int rag_check_index(const char *directory) {
    int count = rag_read_count(directory);
    if (count < 0) return -1;
    DIR *dir = opendir(directory);
    if (!dir) return errno == ENOENT && !count ? 0 : -1;
    int files = 0, result = -1;
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(dir);
        if (!e) {
            if (!errno && files == count * 2) result = count;
            break;
        }
        if (strncmp(e->d_name, "chunk_", 6)) continue;
        const char *name = e->d_name + 6;
        char *suffix;
        long id = strtol(name, &suffix, 10);
        if (*name < '0' || *name > '9' || (*name == '0' && suffix > name+1) ||
            id < 0 || id >= count || (strcmp(suffix, ".txt") && strcmp(suffix, ".emb"))) break;
        struct stat st;
        if (fstatat(dirfd(dir), e->d_name, &st, AT_SYMLINK_NOFOLLOW) ||
            !S_ISREG(st.st_mode) || !st.st_size) break;
        files++;
    }
    closedir(dir);
    return result;
}

static inline int rag_manifest_count(const char *directory) {
    char path[PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/.ingest.lock", directory) >= (int)sizeof(path)) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return errno == ENOENT ? rag_check_index(directory) : -1;
    int count = flock(fd, LOCK_SH) == 0 ? rag_check_index(directory) : -1;
    close(fd);
    return count;
}

#endif
