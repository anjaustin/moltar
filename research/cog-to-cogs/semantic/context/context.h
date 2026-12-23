#ifndef MOLTAR_CONTEXT_H
#define MOLTAR_CONTEXT_H

#include "../semantic.h"
#include <string.h>

enum format { REPORT=1, SINGLE, CLAIM };
enum kind {
    OPAQUE, BAD_GAME, HALF, PARTIAL, CLOSED, IMPORTED,
    BAD_BRIDGE, PASSED, FAILED, QUAKE, PAINT,
    HIT, MISS, REPEAT, COUNTS, VOIDED, PENDING, EMPTY_LOG
};
enum { AT_LEAST=PROPOSAL+1, INSPECTION, CLEARANCE, MAX_PENDING=8 };

/* For a header, at and n locate the scope. For a kick they locate the
 * distance. Each repeat and ruling links to its original row. */
typedef struct {
    uint32_t kind, begin, end, at, n, ref, value;
} row;

/* Immutable indices into an append-only file. Bits refer to primary
 * rows within the cited entry. The whole section is the evidence set. */
typedef struct {
    uint32_t source, head, op, limit, value, lo, hi, through;
} proof;

typedef struct {
    char id[ID_SIZE];
    uint32_t format, revision, size, count;
    char *text;
    union { row rows[MAX_FACTS]; proof saved; };
} entry;

typedef struct {
    entry items[MAX_REVISIONS];
    unsigned count;
} journal;

typedef struct {
    unsigned op, limit;
    char scope[ID_SIZE];
} question;

typedef struct {
    proof p;
    const char *reason; /* NULL only for a supported conclusion */
} decision;

static inline int game_header(unsigned k) { return k>=BAD_GAME && k<=IMPORTED; }
static inline int header(unsigned k) { return k<=PAINT; }
static inline int bridge(question q) { return q.op==INSPECTION || q.op==CLEARANCE; }
static inline uint64_t bits(proof p) { return ((uint64_t)p.hi<<32) | p.lo; }
static inline uint64_t bit(unsigned i) { return UINT64_C(1)<<i; }
static inline unsigned boundary(const entry *e, unsigned i) {
    while (++i<e->count && !header(e->rows[i].kind)) {}
    return i;
}

long long now(void);
int find_entry(const journal *, const char *id);
int load_file(journal *, const char *path);
int save_file(journal *, const char *path);
int identifier(const char *);
void read_evidence(entry *);
int valid_rows(const entry *);
void scope_name(const entry *, unsigned, char *);
question parse(const char *);
decision decide(const journal *, const char *, question);
int verify(const journal *, const char *, question, proof);
int relevant(const journal *, unsigned claim_index, question);

#endif
