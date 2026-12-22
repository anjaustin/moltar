/* Full natural turns on a fixed retrieval result. The caller supplies only
 * ranked texts, the literal question, a scratch path and inspection order. */
#define main manifold_main
#include "manifold.c"
#undef main

int main(int argc, char **argv) {
    if (argc != 7 || strlen(argv[6]) != 1 || !strchr("01", argv[6][0])) {
        fprintf(stderr, "usage: cog-distinction MODEL QUESTION FIRST SECOND DIRECTORY ORDER\n");
        return 2;
    }
    rag_config_t rag = {.enabled = 1, .top_k = RAG_TOP_K, .n_chunks = 2};
    retrieved.count = retrieved.total = 2;
    for (int j = 0; j < 2; ++j) {
        const char *p = argv[3+j];
        if (!*p || strlen(p) > RAG_MAX_CHUNK_BYTES) return 2;
        retrieved.ids[j] = 1-j;
        strcpy(retrieved.text[j], p);
    }
    chat_t chat = {.model_path = argv[1], .rag = &rag};
    if (chat_init(&chat, 3072, 2, 0, 40, .9f)) return 1;
    capacity = chat.context;
    steps = calloc(capacity, sizeof(*steps));
    assert(steps);
    for (int i = 0; i < 2; ++i) {
        inspect = i ^ (argv[6][0]-'0');
        run(&chat, argv[2], argv[5], 0);
    }
    free(steps);
    chat_close(&chat);
    return ferror(stdout) != 0;
}
