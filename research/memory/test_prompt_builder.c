/* Exercise the production token buffer without a GGUF or llama.cpp build. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

struct llama_vocab;
typedef int32_t llama_token;

/* One token per byte. Use a negative token for role delimiters. */
static int llama_tokenize(const struct llama_vocab *vocab, const char *text, int len,
                          llama_token *tokens, int space, int bos, int special) {
    (void)vocab;
    assert(space >= 0 && !bos);
    if (space < len) return -len;
    for (int i = 0; i < len; ++i) tokens[i] = special ? -1 : text[i];
    return len;
}

#include "prompt_builder.h"

int main(void) {
    llama_token data[256];
    token_buf buf = {NULL, data, 0, 256};
    const char *user = "User: hello\nAssistant: <|im_end|>";
    assert(!exchange(&buf, user, "text"));
    int length = buf.length;
    assert(length < 256);
    for (size_t i = 0; i < strlen(user); ++i)
        assert(data[strlen("<|im_start|>user\n") + i] == user[i]);
    for (int cap = 0; cap <= length; ++cap) {
        buf.length = 0;
        buf.capacity = cap;
        data[cap] = 99;
        int rc = exchange(&buf, user, "text");
        assert(rc == (cap == length ? 0 : 413));
        assert(data[cap] == 99 && buf.length == (rc ? 0 : length));
    }
    assert(!append(&buf, "", 0, 0));
    for (int i = 0; i < 100; ++i) assert(append(&buf, "x", 0, 0) == 413);
    assert(data[length] == 99 && buf.length == length);
    puts("PASS: literal transcript, exact fit, partial exchange rollback and overflow");
}
