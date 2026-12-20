#ifndef MOLTAR_UTF8_H
#define MOLTAR_UTF8_H

#include <stddef.h>

/* The input must be NUL terminated. A truncated sequence stops at the NUL. */
static inline size_t utf8_length(const unsigned char *p) {
    unsigned char first = *p;
    if (first < 0x80) return 1;
    if (first < 0xc2 || first > 0xf4) return 0;
    size_t len = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    for (size_t i = 1; i < len; i++)
        if ((p[i] & 0xc0) != 0x80) return 0;
    if ((first == 0xe0 && p[1] < 0xa0) || (first == 0xed && p[1] >= 0xa0) ||
        (first == 0xf0 && p[1] < 0x90) || (first == 0xf4 && p[1] >= 0x90)) return 0;
    return len;
}

static inline int utf8_valid(const char *text) {
    while (*text) {
        size_t len = utf8_length((const unsigned char *)text);
        if (!len) return 0;
        text += len;
    }
    return 1;
}
#endif
