#ifndef MOLTAR_COUNT_WORDS_H
#define MOLTAR_COUNT_WORDS_H

#include <string.h>

/* Consume one ASCII cardinal. Zero is a quantity; -1 leaves the input
 * untouched. Strict templates allow only the initial letter to be capitalized. */
static inline int count_word(const char **at, int fold_case) {
    static const char *const words[] = {
        "zero","one","two","three","four","five","six","seven","eight","nine",
        "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen",
        "seventeen","eighteen","nineteen","twenty","thirty","forty","fifty",
        "sixty","seventy","eighty","ninety"
    };
    char token[sizeof("seventeen")];
    size_t n = 0;
    for (;;) {
        char c = (*at)[n];
        if (c >= 'A' && c <= 'Z') {
            if (n && !fold_case) return -1;
            c += 'a'-'A';
        }
        if (c < 'a' || c > 'z') break;
        if (n == sizeof(token)-1) return -1;
        token[n++] = c;
    }
    if (!n) return -1;
    token[n] = 0;
    for (int i = 0; i < (int)(sizeof(words)/sizeof(*words)); ++i) {
        if (!strcmp(token, words[i])) {
            *at += n;
            return i < 20 ? i : (i-18)*10;
        }
    }
    return -1;
}
#endif
