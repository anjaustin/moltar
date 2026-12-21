#ifndef MOLTAR_SESSION_H
#define MOLTAR_SESSION_H

#include <stddef.h>
#include <sys/stat.h>
#include "../lcvdb/lcvdb.h"

#define MAX_TURNS 256
#define MAX_USER_BYTES 4095
#define MAX_ANSWER_BYTES 65535

typedef struct {
    char *user, *answer;
    int valid;
    /* Derived once by recall_index. Never serialized. */
    enum { STATEMENT, QUESTION, REVISION, DIRECT_CORRECTION } kind;
} turn_t;

/* Owns all strings and the pinned snapshot descriptor. Do not shallow copy. */
typedef struct {
    lcvdb_t db;
    lcvdb_topo_t topo[MAX_TURNS];
    lcvdb_vec_t vecs[MAX_TURNS];
    turn_t turns[MAX_TURNS];
    /* Rebuilt from user text on load. Never persist host pointers. */
    struct recall_term *terms;
    size_t capacity, used;
    const char *path;
    struct stat version;
    int snapshot, dirty;
} session_t;

enum { SESSION_CONFLICT = -2, SESSION_INVALID = -1, SESSION_MISSING = 1 };

void session_init(session_t *s, const char *path);
int session_load(session_t *s);
int session_save(session_t *s);
int session_add_turn(session_t *s, const char *input, const char *response);
void session_destroy(session_t *s);
int session_finish(session_t *s);

#endif
