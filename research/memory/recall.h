#ifndef MOLTAR_RECALL_H
#define MOLTAR_RECALL_H

#include "session.h"

#define MAX_HISTORY 4

/* Reserve before changing the graph so allocation failure is transactional. */
int recall_reserve(session_t *s, const char *text);
void recall_index(session_t *s, unsigned id);
size_t recall_bytes(const session_t *s);

/* Use the same user-only representation for the query and stored turns. */
void recall_vector(const char *text, int8_t out[LCVDB_VEC_DIM]);
/* For a literal name question with a recorded update, return the relevant
 * statement ID and an optional reminder. -1 leaves ordinary ranking in charge. */
int recall_name(const session_t *s, const char *input, char *note, size_t capacity);
int recall_rank(const session_t *s, const char *input, int ids[MAX_HISTORY], int *matched);
static inline int recall_turns(const session_t *s, const char *input, int ids[MAX_HISTORY]) {
    int matched;
    return recall_rank(s, input, ids, &matched);
}

#endif
