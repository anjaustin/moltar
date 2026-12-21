#include "session.h"
#include "recall.h"
#include "utf8.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <string.h>
#include <unistd.h>

#define SESSION_MAGIC UINT32_C(0x4D4F4C54)
#define SESSION_VERSION 3

/* V3 retains V2 graph fields, followed by length-delimited pairs of UTF-8
 * strings. Supported host and Android targets are little-endian. */
typedef struct {
    uint32_t magic, version, n_turns, node_count, max_nodes, prng_state;
    uint16_t entry_point;
    uint8_t max_level, M;
    uint32_t reserved;
} session_header;

typedef struct {
    uint32_t node_count;
    uint16_t entry_point;
    uint8_t max_level, M;
    unsigned char unused_addresses[16];
    uint32_t max_nodes, prng_state;
} session_v1_graph;

typedef struct { uint32_t user, answer, valid; } record_lengths;
typedef struct { char text[2048]; int32_t valid; } legacy_turn;

_Static_assert(sizeof(session_header) == 32, "fixed session header");
_Static_assert(sizeof(session_v1_graph) == 32, "legacy 64-bit graph header");
_Static_assert(sizeof(legacy_turn) == 2052, "legacy turn");
_Static_assert(sizeof(record_lengths) == 12, "v3 record header");

void session_init(session_t *s, const char *path) {
    memset(s, 0, sizeof(*s));
    s->path = path;
    s->snapshot = -1;
    lcvdb_init(&s->db, s->topo, s->vecs, MAX_TURNS);
}

void session_destroy(session_t *s) {
    free(s->terms);
    for (int i = 0; i < MAX_TURNS; ++i) {
        free(s->turns[i].user);
        free(s->turns[i].answer);
    }
    if (s->snapshot >= 0) close(s->snapshot);
}

static int write_snapshot(FILE *file, const session_t *s) {
    const lcvdb_t *db = &s->db;
    size_t count = db->node_count;
    if (count > MAX_TURNS) return -1;
    session_header hdr = {
        .magic = SESSION_MAGIC, .version = SESSION_VERSION, .n_turns = (uint32_t)count,
        .node_count = db->node_count, .max_nodes = db->max_nodes, .prng_state = db->prng_state,
        .entry_point = db->entry_point, .max_level = db->max_level, .M = db->M
    };
    if (fwrite(&hdr, sizeof(hdr), 1, file) != 1 ||
        fwrite(s->topo, sizeof(*s->topo), count, file) != count ||
        fwrite(s->vecs, sizeof(*s->vecs), count, file) != count) return -1;
    for (size_t i = 0; i < count; ++i) {
        const turn_t *t = &s->turns[i];
        record_lengths lens = {strlen(t->user), strlen(t->answer), t->valid};
        if (fwrite(&lens, sizeof(lens), 1, file) != 1 ||
            fwrite(t->user, 1, lens.user, file) != lens.user ||
            fwrite(t->answer, 1, lens.answer, file) != lens.answer) return -1;
    }
    return fflush(file) == 0 && fsync(fileno(file)) == 0 ? 0 : -1;
}

/* Pin the loaded inode until the next successful load/save. Every Moltar
 * writer publishes via rename; pinning prevents inode reuse, even for two
 * writers with identical turn counts. The lock must survive that rename. */
static int current(const session_t *s) {
    struct stat st;
    if (lstat(s->path, &st)) return errno == ENOENT && s->snapshot < 0;
    if (s->snapshot < 0) return 0;
    const struct stat *was = &s->version;
#ifdef __APPLE__
    #define MTIME st_mtimespec
#else
    #define MTIME st_mtim
#endif
    return st.st_dev == was->st_dev && st.st_ino == was->st_ino &&
           st.st_size == was->st_size && st.MTIME.tv_sec == was->MTIME.tv_sec &&
           st.MTIME.tv_nsec == was->MTIME.tv_nsec;
    #undef MTIME
}

static int write_temp(const session_t *s, char *name) {
    int fd = mkstemp(name);
    if (fd < 0) return -1;
    FILE *file = fdopen(fd, "wb");
    int copy = -1;
    if (file) {
        if (write_snapshot(file, s) == 0)
            copy = fcntl(fd, F_DUPFD_CLOEXEC, 0);
        if (fclose(file) && copy >= 0) { close(copy); copy = -1; }
    } else close(fd);
    if (copy < 0) unlink(name);
    return copy;
}

int session_save(session_t *s) {
    char name[PATH_MAX];
    if (!s->path || strlen(s->path) + sizeof(".conflict.XXXXXX") > sizeof(name))
        return SESSION_INVALID;
    snprintf(name, sizeof(name), "%s.lock", s->path);
    int lock = open(name, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (lock < 0) return SESSION_INVALID;
    int status = SESSION_INVALID;
    if (flock(lock, LOCK_EX)) goto done;
    if (!current(s)) { status = SESSION_CONFLICT; goto done; }
    if (!s->dirty && s->snapshot >= 0) { status = 0; goto done; }
    snprintf(name, sizeof(name), "%s.tmp.XXXXXX", s->path);
    int fd = write_temp(s, name);
    if (fd < 0) goto done;
    struct stat st;
    if (fstat(fd, &st) || rename(name, s->path)) {
        close(fd);
        unlink(name);
        goto done;
    }
    if (s->snapshot >= 0) close(s->snapshot);
    s->snapshot = fd;
    s->version = st;
    s->dirty = 0;
    status = 0;
done:
    close(lock);
    return status;
}

int session_finish(session_t *s) {
    int status = 0;
    if (s->path && s->dirty && (status = session_save(s)) != 0) {
        fprintf(stderr, "Cannot save session %s%s\n", s->path,
                status == SESSION_CONFLICT ? ": snapshot changed" : "");
        char backup[PATH_MAX];
        int n = snprintf(backup, sizeof(backup), "%s.conflict.XXXXXX", s->path);
        int fd = n > 0 && (size_t)n < sizeof(backup) ? write_temp(s, backup) : -1;
        if (fd >= 0) {
            close(fd);
            fprintf(stderr, "Preserved local session in %s\n", backup);
        } else fprintf(stderr, "Could not persist local changes\n");
    }
    session_destroy(s);
    return status;
}

static int session_read_header(FILE *file, session_header *hdr, size_t *header_bytes) {
    uint32_t prefix[3];
    if (fread(prefix, sizeof(prefix), 1, file) != 1 || prefix[0] != SESSION_MAGIC) return -1;
    if (prefix[1] == SESSION_VERSION || prefix[1] == 2) {
        memcpy(hdr, prefix, sizeof(prefix));
        size_t remaining = sizeof(*hdr) - sizeof(prefix);
        if (fread((unsigned char *)hdr + sizeof(prefix), 1, remaining, file) != remaining)
            return -1;
        *header_bytes = sizeof(*hdr);
        return 0;
    }
    if (prefix[1] != 1) return -1;

    /* Old writers copied the process's graph pointers to disk. Only the
     * integer fields are interpreted here; the two addresses are discarded. */
    session_v1_graph legacy;
    if (fread(&legacy, sizeof(legacy), 1, file) != 1) return -1;
    *hdr = (session_header){
        .magic = prefix[0], .version = prefix[1], .n_turns = prefix[2],
        .node_count = legacy.node_count, .max_nodes = legacy.max_nodes,
        .prng_state = legacy.prng_state, .entry_point = legacy.entry_point,
        .max_level = legacy.max_level, .M = legacy.M
    };
    /* An old CLI with memory disabled could save an all-zero graph. */
    if (hdr->n_turns == 0 && hdr->node_count == 0 && hdr->max_nodes == 0 && hdr->M == 0) {
        hdr->max_nodes = MAX_TURNS;
        hdr->entry_point = LCVDB_INVALID_ID;
        hdr->prng_state = UINT32_C(0x12345678);
        hdr->M = LCVDB_M;
    }
    *header_bytes = sizeof(prefix) + sizeof(legacy);
    return 0;
}

static int session_valid_header(const session_header *hdr, uint32_t capacity) {
    if (hdr->node_count != hdr->n_turns ||
        hdr->max_nodes == 0 || hdr->max_nodes > MAX_TURNS ||
        hdr->node_count > hdr->max_nodes || hdr->node_count > capacity ||
        hdr->max_level >= LCVDB_ENTRY_RANKS || hdr->M != LCVDB_M ||
        hdr->prng_state == 0 || hdr->reserved != 0) return 0;
    if (hdr->node_count == 0)
        return hdr->entry_point == LCVDB_INVALID_ID && hdr->max_level == 0;
    return hdr->entry_point < hdr->node_count;
}

static int session_valid_records(const session_header *hdr, session_t *records) {
    for (uint32_t i = 0; i < hdr->node_count; i++) {
        lcvdb_topo_t *topo = &records->topo[i];
        if (topo->neighbor_count > LCVDB_M || topo->max_layer > hdr->max_level ||
            (topo->flags & ~LCVDB_FLAG_DELETED) != 0 || topo->payload_id != i)
            return 0;
        for (unsigned int j = 0; j < topo->neighbor_count; j++) {
            uint16_t id = topo->neighbors[j];
            if (id >= hdr->node_count || id == i) return 0;
            for (unsigned int k = 0; k < j; k++)
                if (id == topo->neighbors[k]) return 0;
        }
        memset(topo->_reserved, 0, sizeof(topo->_reserved));
        memset(records->vecs[i]._padding, 0, sizeof(records->vecs[i]._padding));
    }
    return 1;
}

static int read_string(FILE *file, char **out, size_t len) {
    char *str = *out = malloc(len + 1);
    if (!str || fread(str, 1, len, file) != len || memchr(str, 0, len)) return -1;
    str[len] = 0;
    return utf8_valid(str) ? 0 : -1;
}

static int read_turn(FILE *file, int version, turn_t *t) {
    if (version < 3) {
        legacy_turn old;
        if (fread(&old, sizeof(old), 1, file) != 1 ||
            !memchr(old.text, 0, sizeof(old.text)) || !utf8_valid(old.text) ||
            (old.valid != 0 && old.valid != 1)) return -1;
        char *user = old.text;
        if (!strncmp(user, "User: ", 6)) user += 6;
        char *sep = strstr(user, "\nAssistant: ");
        if (sep) *sep = 0;
        t->user = strdup(user);
        t->answer = strdup(sep ? sep + sizeof("\nAssistant: ")-1 : "");
        t->valid = old.valid;
        return t->user && t->answer ? 0 : -1;
    }
    record_lengths lens;
    if (fread(&lens, sizeof(lens), 1, file) != 1 || lens.user > MAX_USER_BYTES ||
        lens.answer > MAX_ANSWER_BYTES || lens.valid > 1) return -1;
    t->valid = lens.valid;
    return read_string(file, &t->user, lens.user) || read_string(file, &t->answer, lens.answer) ? -1 : 0;
}

/* Validate into an independent owner. Failed reloads leave the prior
 * snapshot, including any unsaved messages, untouched. */
int session_load(session_t *s) {
    if (!s->path) return SESSION_INVALID;
    int fd = open(s->path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
    if (fd < 0) return errno == ENOENT ? SESSION_MISSING : SESSION_INVALID;

    FILE *file = fdopen(fd, "rb");
    if (!file) {
        close(fd);
        return SESSION_INVALID;
    }
    session_t *records = NULL;
    session_header hdr;
    size_t header_bytes;
    int result = SESSION_INVALID;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        session_read_header(file, &hdr, &header_bytes) != 0 ||
        !session_valid_header(&hdr, MAX_TURNS)) goto done;

    size_t count = hdr.n_turns;
    size_t minimum = header_bytes + count * (sizeof(lcvdb_topo_t) + sizeof(lcvdb_vec_t) +
                            (hdr.version < 3 ? sizeof(legacy_turn) : sizeof(record_lengths)));
    if (st.st_size < (off_t)minimum ||
        posix_memalign((void **)&records, _Alignof(session_t), sizeof(*records)) != 0)
        goto done;
    session_init(records, s->path);
    if (fread(records->topo, sizeof(*records->topo), count, file) != count ||
        fread(records->vecs, sizeof(*records->vecs), count, file) != count ||
        !session_valid_records(&hdr, records)) goto done;
    for (size_t i = 0; i < count; ++i)
        if (read_turn(file, hdr.version, records->turns + i)) goto done;
    if (fgetc(file) != EOF || ferror(file)) goto done;
    records->snapshot = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (records->snapshot < 0) goto done;
    records->version = st;
    records->db.node_count = hdr.node_count;
    records->db.entry_point = hdr.entry_point;
    records->db.max_level = hdr.max_level;
    records->db.prng_state = hdr.prng_state;
    if (hdr.version < 3) {
        /* Legacy vectors describe model output. Recover user vectors and
         * topology in memory; only a subsequent edit migrates the file. */
        for (size_t i = 0; i < count; ++i)
            if (records->topo[i].flags & LCVDB_FLAG_DELETED) records->turns[i].valid = 0;
        lcvdb_init(&records->db, records->topo, records->vecs, MAX_TURNS);
        for (size_t i = 0; i < count; ++i) {
            int8_t vec[LCVDB_VEC_DIM];
            recall_vector(records->turns[i].user, vec);
            if (lcvdb_insert(&records->db, vec, i) != i) goto done;
        }
    }
    for (size_t i = 0; i < count; ++i) {
        if (recall_reserve(records, records->turns[i].user)) goto done;
        recall_index(records, (unsigned)i);
    }
    session_destroy(s);
    *s = *records;
    s->db.topo_array = s->topo;
    s->db.vec_array = s->vecs;
    result = 0;

done:
    if (records && result != 0) session_destroy(records);
    free(records);
    fclose(file);
    return result;
}

int session_add_turn(session_t *s, const char *input, const char *response) {
    uint32_t id = s->db.node_count;
    if (id >= MAX_TURNS || strlen(input) > MAX_USER_BYTES || strlen(response) > MAX_ANSWER_BYTES ||
        !utf8_valid(input) || !utf8_valid(response)) return -1;
    turn_t turn = {.user = strdup(input), .answer = strdup(response), .valid = 1};
    int8_t vec[LCVDB_VEC_DIM];
    recall_vector(input, vec);
    if (!turn.user || !turn.answer || recall_reserve(s, input) ||
        lcvdb_insert(&s->db, vec, id) == LCVDB_INVALID_ID) {
        free(turn.user);
        free(turn.answer);
        return -1;
    }
    s->turns[id] = turn;
    recall_index(s, id);
    s->dirty = 1;
    return 0;
}
