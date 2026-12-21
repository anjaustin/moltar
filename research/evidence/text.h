#ifndef MOLTAR_EVIDENCE_TEXT_H
#define MOLTAR_EVIDENCE_TEXT_H

/* Validate NUL-terminated text before dispatch, including candidates that
 * would otherwise be skipped by an early question bypass. */
static inline int mev_valid_text(const char *s) {
    if (!s) return 0;
    const unsigned char *p = (const unsigned char *)s;
    int content = 0;
    while (*p) {
        unsigned char first = *p++;
        if (first <= ' ') continue;
        content = 1;
        if (first < 0x80) continue;
        if (first < 0xc2 || first > 0xf4 ||
            (first == 0xe0 && *p < 0xa0) || (first == 0xed && *p >= 0xa0) ||
            (first == 0xf0 && *p < 0x90) || (first == 0xf4 && *p >= 0x90)) return 0;
        int following = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        while (following--) if ((*p++ & 0xc0) != 0x80) return 0;
    }
    return content;
}
#endif
