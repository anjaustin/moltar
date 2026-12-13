#ifndef MOLTAR_CHAT_PROMPT_H
#define MOLTAR_CHAT_PROMPT_H

#include <string.h>

#include "llama.h"
#include "prompt_builder.h"
#include "../lcvdb/lcvdb.h"

#define MAX_TURNS       256
#define MAX_TURN_TEXT   2048
#define MAX_CONTEXT     3
#define MAX_PROMPT_BUF  16384
#define MAX_PROMPT_TOKENS 2048

typedef struct {
    char text[MAX_TURN_TEXT];
    int valid;
} turn_t;

enum { PROMPT_ERROR = -1, PROMPT_TOO_LONG = -2 };

static void append_turn(prompt_builder_t *pb, const turn_t *turn) {
    if (!turn->valid) return;
    const char *user = turn->text;
    if (strncmp(user, "User: ", 6) == 0) user += 6;
    static const char separator[] = "\nAssistant: ";
    const char *answer = strstr(user, separator);
    if (!answer) return;
    pb_appendf(pb, "<|im_start|>user\n%.*s<|im_end|>\n"
                   "<|im_start|>assistant\n%s<|im_end|>\n",
               (int)(answer - user), user, answer + sizeof(separator) - 1);
}

static int build_prompt(char *buf, int size, const char *input, const char *knowledge,
                        const lcvdb_t *db, const turn_t *turns, int n_turns, int no_think) {
    prompt_builder_t pb;
    pb_init(&pb, buf, size);
    pb_appendf(&pb, "<|im_start|>system\n"
        "You are Moltar, a concise and accurate AI assistant. "
        "Answer based on the provided reference information when available. "
        "If the reference does not answer the question, say so. "
        "Do not make up facts.");
    if (knowledge && *knowledge)
        pb_appendf(&pb, "\n\n## Reference\n%s", knowledge);
    pb_appendf(&pb, "<|im_end|>\n");

    if (db && n_turns > 0) {
        uint16_t last_id = (uint16_t)(n_turns - 1);
        uint16_t ids[MAX_CONTEXT + 1];
        int32_t scores[MAX_CONTEXT + 1];
        int found = lcvdb_search(db, db->vec_array[last_id].vector,
                                 MAX_CONTEXT + 1, ids, scores);
        for (int i = 0, included = 0; i < found && included < MAX_CONTEXT; i++) {
            uint16_t id = ids[i];
            if (id == last_id || id >= n_turns || !turns[id].valid) continue;
            append_turn(&pb, &turns[id]);
            included++;
        }
        append_turn(&pb, &turns[last_id]);
    }
    pb_appendf(&pb, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", input);
    if (no_think) pb_appendf(&pb, "<think>\n</think>\n");
    return pb.overflow ? PROMPT_TOO_LONG : pb.pos;
}

static int tokenize_prompt(const struct llama_context *ctx, const struct llama_vocab *vocab,
                           const char *prompt, int len, llama_token tokens[MAX_PROMPT_TOKENS],
                           int *n_predict) {
    if (len < 0) return len;
    uint32_t ctx_size = llama_n_ctx(ctx);
    uint32_t batch_size = llama_n_batch(ctx);
    if (ctx_size == 0 || batch_size == 0) return PROMPT_ERROR;
    uint32_t limit = ctx_size - (*n_predict > 0);
    if (limit > batch_size) limit = batch_size;
    if (limit > MAX_PROMPT_TOKENS) limit = MAX_PROMPT_TOKENS;

    /* The zero-capacity call reports the required size as a negative value.
     * Check the signed bound before negation, including INT32_MIN. */
    int32_t required = llama_tokenize(vocab, prompt, len, NULL, 0, true, true);
    if (required < -(int32_t)limit) return PROMPT_TOO_LONG;
    if (required >= 0) return PROMPT_ERROR;
    required = -required;
    int n = llama_tokenize(vocab, prompt, len, tokens, required, true, true);
    if (n != required) return PROMPT_ERROR;

    uint32_t available = ctx_size - (uint32_t)n;
    if ((uint32_t)*n_predict > available) *n_predict = (int)available;
    return n;
}

#endif
