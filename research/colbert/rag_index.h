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
#define RAG_MAX_CHUNK_BYTES 1600
#define RAG_MAX_QUERY_BYTES 4096
/* Private chat protocol: header + total, followed by ranked records with
 * a decimal byte length and that many bytes of verified, multiline text. */
#define RAG_SNAPSHOT "MOLTAR1|"

/* Private, local native-worker protocol. One request in flight. Each frame
 * contains a sequence number, a byte count, then the query or snapshot. */
#define RAG_TOP_K 5
/* Verification can inspect additional records from the very same ranking.
 * They never enter the model prompt or supply facts for the answer. */
#define RAG_VERIFY_K 16
#define RAG_SNAPSHOT_MAX (256 + RAG_VERIFY_K * (256 + RAG_MAX_CHUNK_BYTES + 1))
typedef struct {
    uint32_t seq, bytes;
} rag_frame;

/* Length up to the last nonblank byte. Use the same definition in the
 * index and the frontend, independent of locale. In addition to ASCII
 * controls and space, recognize the UTF-8 forms of Unicode White_Space.
 * The input can be a bounded slice without a terminating NUL. */
static inline size_t rag_content_length(const char *text, size_t n) {
    const unsigned char *s = (const unsigned char *)text;
    while (n) {
        if (s[n-1] <= ' ') { --n; continue; }
        if (s[n-1] < 128) break;
        if (n >= 2 && s[n-2] == 0xc2 && (s[n-1] == 0x85 || s[n-1] == 0xa0)) {
            n -= 2;
            continue;
        }
        if (n < 3) break;
        if (!memcmp(s+n-3, "\u1680", 3) || !memcmp(s+n-3, "\u205f", 3) ||
            !memcmp(s+n-3, "\u3000", 3) ||
            (s[n-3] == 0xe2 && s[n-2] == 0x80 &&
             ((s[n-1] >= 0x80 && s[n-1] <= 0x8a) ||
              s[n-1] == 0xa8 || s[n-1] == 0xa9 || s[n-1] == 0xaf))) {
            n -= 3;
            continue;
        }
        break;
    }
    return n;
}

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

/* A writer is transiently busy; this says nothing about index integrity. */
enum { RAG_INDEX_BUSY = -2 };

static inline int rag_count_locked(const char *directory, int flags) {
    char path[PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/.ingest.lock", directory) >= (int)sizeof(path)) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return errno == ENOENT ? rag_check_index(directory) : -1;
    int count = -1;
    if (!flock(fd, LOCK_SH | flags)) count = rag_check_index(directory);
    else if ((flags & LOCK_NB) && errno == EWOULDBLOCK) count = RAG_INDEX_BUSY;
    close(fd);
    return count;
}

static inline int rag_manifest_count(const char *directory) {
    return rag_count_locked(directory, 0);
}

#endif
