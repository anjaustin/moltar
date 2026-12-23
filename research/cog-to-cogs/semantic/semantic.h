#ifndef MOLTAR_SEMANTIC_H
#define MOLTAR_SEMANTIC_H

#include <stddef.h>
#include <stdint.h>

enum { ID_SIZE = 48, SOURCE_SIZE = 16384, MAX_FACTS = 64, MAX_REVISIONS = 512 };
enum relation { GAME = 1, FEES };
enum status { MADE, MISSED, CURRENT, EXPIRED, UNAPPROVED };
enum operation { UNSUPPORTED, MINIMUM, MAXIMUM, FIRST, LAST, COUNT, SUM, RANGE,
                 NOW, OLD, PROPOSAL };

/* Half-open byte ranges in the immutable UTF-8 source. For a game the
 * subject is the report ID. For a fee it is text[name:name+length]. */
typedef struct {
    uint32_t state, value, begin, end, number, name, length;
} fact;

typedef struct {
    char id[ID_SIZE];
    uint32_t relation, revision, size, count, incomplete;
    fact facts[MAX_FACTS];
    char *text;
} document;

typedef struct {
    document docs[MAX_REVISIONS];
    unsigned count;
} store;

typedef struct {
    enum operation op;
    char subject[ID_SIZE];
} query;

void extract(document *d);
query interpret(const char *question);
int calculate(enum operation op, const fact *facts, unsigned n);
int latest(const store *s, const char *id);
int valid_id(const char *id);
int restore(store *s, const char *path);
int publish(store *s, const char *path);
void release(store *s);

#endif
