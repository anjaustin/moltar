/* One fresh loopback server, with the same two fixed texts as a study 19 turn.
 * Never built into either normal frontend. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../../memory/chat.h"

static int fixed_hits(rag_config_t *cfg, const char *q, rag_hits_t *hits, const char *model) {
    (void)model;
    if (!cfg->enabled || cfg->evidence || !getenv("REL_QUESTION") ||
        strcmp(q, getenv("REL_QUESTION"))) return -1;
    *hits = (rag_hits_t){.count=2, .total=2, .ids={1, 0}};
    for (int i = 0; i < 2; ++i) {
        const char *doc = getenv(i ? "REL_SECOND" : "REL_FIRST");
        if (!doc || !*doc || strlen(doc) > RAG_MAX_CHUNK_BYTES) return -1;
        strcpy(hits->text[i], doc);
    }
    return 0;
}

static int fixed_count(const rag_config_t *cfg) {
    return cfg->enabled ? 2 : 0;
}

#define rag_retrieve fixed_hits
#define rag_load_manifest fixed_count
#include "../natural.c"
