#ifndef MOLTAR_PROMPT_BUILDER_H
#define MOLTAR_PROMPT_BUILDER_H

/* Include after llama.h or the test tokenizer. Tokenize delimiters separately:
 * special-token spellings in saved text and reference material stay literal. */
#include <stdint.h>
#include <string.h>

typedef struct {
    const struct llama_vocab *vocab;
    llama_token *data;
    int length, capacity;
} token_buf;

static int append(token_buf *b, const char *text, int special, int bos) {
    if (!*text) return 0;
    if (b->length >= b->capacity) return 413;
    int room = b->capacity - b->length;
    int n = llama_tokenize(b->vocab, text, (int)strlen(text), b->data + b->length,
                           room, bos, special);
    if (n == INT32_MIN || !n || n > room) return 500;
    if (n < 0) return 413;
    b->length += n;
    return 0;
}

static int exchange(token_buf *b, const char *user, const char *answer) {
    int start = b->length;
    int rc = append(b, "<|im_start|>user\n", 1, 0);
    if (!rc) rc = append(b, user, 0, 0);
    if (!rc) rc = append(b, "<|im_end|>\n<|im_start|>assistant\n", 1, 0);
    if (!rc && answer) rc = append(b, answer, 0, 0);
    if (!rc && answer) rc = append(b, "<|im_end|>\n", 1, 0);
    if (rc) b->length = start;
    return rc;
}

#endif
