#ifndef MOLTAR_SESSION_H
#define MOLTAR_SESSION_H

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include "chat_prompt.h"

#define SESSION_MAGIC UINT32_C(0x4D4F4C54)
#define SESSION_VERSION 2

enum { SESSION_INVALID = -1, SESSION_MISSING = 1 };

/* V2 stores only fixed-width graph fields. Both versions use little-endian
 * records on the supported 64-bit targets. */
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

typedef struct {
    lcvdb_topo_t topo[MAX_TURNS];
    lcvdb_vec_t vecs[MAX_TURNS];
    turn_t turns[MAX_TURNS];
} session_records;

_Static_assert(sizeof(session_header) == 32, "fixed session header");
_Static_assert(sizeof(session_v1_graph) == 32, "legacy 64-bit graph header");
_Static_assert(sizeof(turn_t) == MAX_TURN_TEXT + 4, "fixed session turn record");

static int session_save(const char *path, const lcvdb_t *db,
                        const turn_t *turns, int n_turns) {
    if (n_turns < 0 || n_turns > MAX_TURNS || db->node_count != (uint32_t)n_turns ||
        db->node_count > db->max_nodes || !db->topo_array || !db->vec_array)
        return SESSION_INVALID;

    char temp[PATH_MAX];
    int len = snprintf(temp, sizeof(temp), "%s.tmp.XXXXXX", path);
    if (len < 0 || (size_t)len >= sizeof(temp)) return SESSION_INVALID;
    int fd = mkstemp(temp);
    if (fd < 0) return SESSION_INVALID;
    FILE *file = fdopen(fd, "wb");
    if (!file) {
        close(fd);
        unlink(temp);
        return SESSION_INVALID;
    }

    size_t count = (size_t)n_turns;
    session_header hdr = {
        .magic = SESSION_MAGIC, .version = SESSION_VERSION, .n_turns = (uint32_t)count,
        .node_count = db->node_count, .max_nodes = db->max_nodes, .prng_state = db->prng_state,
        .entry_point = db->entry_point, .max_level = db->max_level, .M = db->M
    };
    int ok = fwrite(&hdr, sizeof(hdr), 1, file) == 1 &&
             fwrite(db->topo_array, sizeof(*db->topo_array), count, file) == count &&
             fwrite(db->vec_array, sizeof(*db->vec_array), count, file) == count &&
             fwrite(turns, sizeof(*turns), count, file) == count &&
             fflush(file) == 0 && fsync(fd) == 0;
    if (fclose(file) != 0) ok = 0;
    if (ok && rename(temp, path) == 0) return 0;
    unlink(temp);
    return SESSION_INVALID;
}

static int session_read_header(FILE *file, session_header *hdr, size_t *header_bytes) {
    uint32_t prefix[3];
    if (fread(prefix, sizeof(prefix), 1, file) != 1 || prefix[0] != SESSION_MAGIC) return -1;
    if (prefix[1] == SESSION_VERSION) {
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

static int session_valid_records(const session_header *hdr, session_records *records) {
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
        turn_t *turn = &records->turns[i];
        char *end = memchr(turn->text, '\0', sizeof(turn->text));
        if (!end || (turn->valid != 0 && turn->valid != 1)) return 0;
        memset(end, 0, sizeof(turn->text) - (size_t)(end - turn->text));
        memset(topo->_reserved, 0, sizeof(topo->_reserved));
        memset(records->vecs[i]._padding, 0, sizeof(records->vecs[i]._padding));
    }
    return 1;
}

/* On any read or validation failure the caller's working memory is intact. */
static int session_load(const char *path, lcvdb_t *db, turn_t *turns, int *n_turns) {
    if (!db->topo_array || !db->vec_array) return SESSION_INVALID;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) return errno == ENOENT ? SESSION_MISSING : SESSION_INVALID;

    FILE *file = fdopen(fd, "rb");
    if (!file) {
        close(fd);
        return SESSION_INVALID;
    }
    session_records *records = NULL;
    session_header hdr;
    size_t header_bytes;
    int result = SESSION_INVALID;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        session_read_header(file, &hdr, &header_bytes) != 0 ||
        !session_valid_header(&hdr, db->max_nodes)) goto done;

    size_t count = hdr.n_turns;
    size_t expected = header_bytes + count * (sizeof(lcvdb_topo_t) + sizeof(lcvdb_vec_t) + sizeof(turn_t));
    if (st.st_size != (off_t)expected ||
        posix_memalign((void **)&records, _Alignof(session_records), sizeof(*records)) != 0)
        goto done;
    if (fread(records->topo, sizeof(*records->topo), count, file) != count ||
        fread(records->vecs, sizeof(*records->vecs), count, file) != count ||
        fread(records->turns, sizeof(*records->turns), count, file) != count ||
        fgetc(file) != EOF || ferror(file) || !session_valid_records(&hdr, records))
        goto done;

    memcpy(db->topo_array, records->topo, count * sizeof(*records->topo));
    memcpy(db->vec_array, records->vecs, count * sizeof(*records->vecs));
    memcpy(turns, records->turns, count * sizeof(*turns));
    memset(turns + count, 0, (MAX_TURNS - count) * sizeof(*turns));
    db->node_count = hdr.node_count;
    db->entry_point = hdr.entry_point;
    db->max_level = hdr.max_level;
    db->prng_state = hdr.prng_state;
    *n_turns = (int)count;
    result = 0;

done:
    free(records);
    fclose(file);
    return result;
}

static int session_add_turn(lcvdb_t *db, turn_t *turns, int *n_turns,
                            const int8_t *vec, const char *input, const char *response) {
    if (lcvdb_insert(db, vec, (uint32_t)*n_turns) == LCVDB_INVALID_ID) return -1;

    /* Keep the exchange separator even if the user input exceeds the record. */
    const int text_bytes = MAX_TURN_TEXT - sizeof("User: \nAssistant: ");
    int response_bytes = (int)strnlen(response, (size_t)text_bytes / 2);
    turn_t *turn = &turns[*n_turns];
    snprintf(turn->text, sizeof(turn->text), "User: %.*s\nAssistant: %s",
             text_bytes - response_bytes, input, response);
    turn->valid = 1;
    (*n_turns)++;
    return 0;
}

#endif
