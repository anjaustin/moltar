#ifndef MOLTAR_GROUP_COUNT_H
#define MOLTAR_GROUP_COUNT_H

#include <stdio.h>
#include <string.h>
#include <strings.h>

/* A small, literal grammar for a common retrieval error: the generator
 * copies the larger group's size when asked for the size of the whole.
 * Never add unrelated numbers, separate passages or inferred units. */
static inline int group_size(const char **at) {
    static const char *const words[] = {
        "one ", "two ", "three ", "four ", "five ", "six ",
        "seven ", "eight ", "nine ", "ten ", "eleven ", "twelve "
    };
    const char *p = *at;
    for (size_t i = 0; i < sizeof(words)/sizeof(*words); ++i) {
        size_t n = strlen(words[i]);
        if (!strncasecmp(p, words[i], n)) {
            *at = p + n;
            return i + 1;
        }
    }
    size_t n = strspn(p, "0123456789");
    if (!n || n > 6 || *p == '0') return 0;
    int size = 0;
    for (size_t i = 0; i < n; ++i) size = size * 10 + p[i] - '0';
    p += n;
    if (*p == 'x') ++p;
    if (*p != ' ') return 0;
    *at = p + 1;
    return size;
}

/* Skip an optional rating such as "at 1.4GHz". Never count its digits. */
static inline const char *group_rating(const char *p) {
    if (strncmp(p, " at ", 4)) return p;
    p += 4;
    size_t n = strspn(p, "0123456789");
    if (!n) return NULL;
    p += n;
    if (*p == '.') {
        n = strspn(++p, "0123456789");
        if (!n) return NULL;
        p += n;
    }
    n = strspn(p, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ");
    return n ? p + n : NULL;
}

/* One or two descriptive words followed by the requested noun. */
static inline int read_group(const char **at, const char *noun, char label[32]) {
    const char *p = *at;
    int size = group_size(&p);
    if (!size) return 0;
    size_t len = strlen(noun) - (size == 1);
    const char *letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    for (int i = 0; i < 2; ++i) {
        if (!*p || !strchr(letters, *p) || !strncasecmp(p, "of ", 3) ||
            !strncasecmp(p, "or ", 3) || !strncasecmp(p, "and ", 4)) return 0;
        size_t word = strspn(p, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-");
        if (word >= 32) return 0;
        if (!i) {
            memcpy(label, p, word);
            label[word] = 0;
        }
        p += word;
        if (*p++ != ' ') return 0;
        if (strncasecmp(p, noun, len)) continue;
        *at = group_rating(p + len);
        return *at ? size : 0;
    }
    return 0;
}

/* For a component described inside a larger product, require a separate
 * description of that component with matching multiplicities and labels.
 * Neither a shared noun nor an association by rank is sufficient. */
static inline int corroborated(const char *const *docs, int count, int source,
                               const char *name, size_t length, const char *noun,
                               int a, const char *first, int b, const char *second) {
    char left[64], right[64];
    snprintf(left, sizeof(left), "It combines %dx %s", a, first);
    snprintf(right, sizeof(right), " with %dx %s", b, second);
    int found = 0;
    for (int i = 0; i < count; ++i) {
        if (i == source) continue;
        const char *doc = docs[i];
        if (!strncasecmp(doc, "the ", 4)) doc += 4;
        if (strncasecmp(doc, name, length) || strncmp(doc+length, " is ", 4)) continue;
        const char *p = strstr(doc+length, ". ");
        if (!p || strncmp(p+2, left, strlen(left))) return 0;
        p = group_rating(p+2+strlen(left));
        if (!p || strncmp(p, right, strlen(right))) return 0;
        p = group_rating(p + strlen(right));
        if (!p || strstr(p, noun) || strstr(p, " combines ")) return 0;
        /* Allow a trailing description of the arrangement. Another
         * quantity, alternative or list item invalidates the match. */
        if (!strncmp(p, " in ", 4)) {
            while (*p && !(*p == '.' && (!p[1] || p[1] == ' '))) {
                if (!strchr("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ .-", *p) ||
                    !strncmp(p, " and ", 5) || !strncmp(p, " or ", 4) || !strncmp(p, " with ", 6))
                    return 0;
                ++p;
            }
        }
        if (*p && (*p != '.' || (p[1] && p[1] != ' '))) return 0;
        ++found;
    }
    return found == 1;
}

/* Only unqualified plural counts. "How many blue pins ...?" must never
 * receive a total for all pins. Don't combine competing descriptions. */
static inline int group_count(const char *question, const char *const *docs, int count,
                              char note[64]) {
    if (strncasecmp(question, "how many ", 9)) return 0;
    char noun[32], subject[96];
    char mark, extra;
    if (sscanf(question+9, "%31[a-z] does %95[A-Za-z0-9 -]%c%c",
               noun, subject, &mark, &extra) != 3 || mark != '?') return 0;
    size_t len = strlen(noun), n = strlen(subject);
    if (len < 3 || noun[len-1] != 's') return 0;
    if (n > 9 && !strcmp(subject+n-9, " in total")) n -= 9;
    if (n <= 5 || strncmp(subject+n-5, " have", 5)) return 0;
    subject[n-5] = 0;
    const char *name = !strncmp(subject, "the ", 4) ? subject+4 : subject;
    if (!*name || *name == ' ') return 0;
    size_t length = strlen(name);
    int total = 0;
    for (int i = 0; i < count; ++i) {
        const char *doc = docs[i];
        for (const char *s = doc; *s; ++s) {
            if ((s != doc && s[-1] != ' ') || strncasecmp(s, name, length)) continue;
            const char *p = s + length;
            const char *prefix = s;
            int direct = !strncmp(p, " combines ", 10);
            if (direct) {
                if (s != doc+(name-subject) || strncasecmp(doc, subject, strlen(subject))) return 0;
                for (int j = 0; j < count; ++j)
                    if (j != i && strstr(docs[j], name)) return 0;
                p += 10;
            } else {
                if (!strncasecmp(p, " has ", 5)) return 0;
                /* A named component of a larger product: "... has a
                 * <name> <type> with ...". Require the enclosing claim. */
                if (*p != ' ' || !strncmp(p, " is ", 4)) continue;
                const char *type = p+1;
                p = type + strspn(type, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ");
                if (p == type || strncmp(p, " with ", 6)) return 0;
                const char *start = s;
                while (start > doc && !strchr(".!?\n", start[-1])) --start;
                const char *has = strstr(start, " has a ");
                if (!has || has+7 > s || strstr(doc, " not ")) return 0;
                /* At most one additional word (e.g. the manufacturer). */
                prefix = has + 7;
                if (prefix != s && prefix + strcspn(prefix, " ") != s-1) return 0;
                p += 6;
            }
            char first[32], second[32];
            int a = read_group(&p, noun, first);
            if (!a || total) return 0;
            const char *join = direct ? " with " : " and ";
            if (strncmp(p, join, strlen(join))) return 0;
            p += strlen(join);
            int b = read_group(&p, noun, second);
            if (!b || !strcasecmp(first, second)) return 0;
            if (*p && (*p != '.' || (p[1] && !strchr(" \t\r\n", p[1])))) return 0;
            if (direct) {
                if (*p && p[1]) return 0;
            } else if (strstr(p, noun) ||
                       !corroborated(docs, count, i, prefix, s-prefix+length, noun, a, first, b, second))
                return 0;
            total = a + b;
        }
    }
    if (!total) return 0;
    snprintf(note, 64, "Total: %d %s.\n", total, noun);
    return 1;
}
#endif
