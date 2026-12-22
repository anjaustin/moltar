/* Test only: retrieve once for the original joint question. Retain the two
 * actual passages in rank order for three other wordings. Reuse the P0
 * sampler, progress callback and V3 writer without editing that observer. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "../memory/chat.h"
#include <assert.h>

static rag_hits_t ranked;

static int fixed_hits(rag_config_t *cfg, const char *query, rag_hits_t *out, const char *model) {
    (void)cfg;
    (void)query;
    (void)model;
    *out = ranked;
    return 0;
}

#define rag_retrieve fixed_hits
#define main original_trace_main
#include "trace.c"
#undef main
#undef rag_retrieve

int main(int argc, char **argv) {
    if (argc != 9 || strlen(argv[4]) != 1 || !strchr("0123", argv[4][0])) {
        fprintf(stderr, "usage: cog-cross MODEL INDEX EMPTY_DIR ROTATION JOINT REVERSED TOTAL GROUP\n");
        return 2;
    }
    rag_config_t rag;
    if (rag_config_init(&rag) || strlen(argv[2]) >= sizeof(rag.index_dir) ||
        strcmp(rag.embedding_bin, "native")) return 2;
    strcpy(rag.index_dir, argv[2]);
    rag.enabled = 1;
    rag_start(&rag);
    chat_t chat = {.model_path = argv[1], .rag = &rag, .predict = BUDGET};
    if (chat_init(&chat, 3072, 2, 0, 40, .9f)) return 1;
    int rc = rag_retrieve(&rag, argv[5], &ranked, argv[1]);
    if (ranked.count != 2 || ranked.total != 2) rc = 1;
    chat_reply warm;
    if (!rc) rc = chat_turn(&chat, argv[5], &warm, NULL);
    int rotation = argv[4][0]-'0';
    for (int k = 0; k < 4 && !rc; k++) {
        int q = (rotation+k)%4;
        /* The prompt capacity remains identical, with ample room for both
         * passages. Only the limit of the generation loop differs. */
        chat.predict = q < 2 ? BUDGET : BUDGET/2;
        for (int rep = 0; rep < 2 && !rc; rep++) {
            observe = (rep+k)%2;
            rc = trial(&chat, argv[5+q], argv[3], 2*k+rep);
        }
    }
    chat_close(&chat);
    return rc ? 1 : 0;
}
