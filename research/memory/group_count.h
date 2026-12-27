#ifndef MOLTAR_GROUP_COUNT_H
#define MOLTAR_GROUP_COUNT_H

#include <stdio.h>
#include <string.h>
#include <strings.h>
#include "count_words.h"

static inline const char *count_find(const char *text, const char *term) {
    size_t n = strlen(term);
    for (; *text; ++text)
        if (!strncasecmp(text, term, n)) return text;
    return NULL;
}

/* A small, literal grammar for a common retrieval error: the generator
 * copies the larger group's size when asked for the size of the whole.
 * Never add unrelated numbers, separate passages or inferred units. */
static inline int group_size(const char **at) {
    const char *p = *at;
    size_t n = strspn(p, "0123456789");
    int size = 0;
    if (n) {
        if (n > 6 || (n > 1 && *p == '0')) return -1;
        for (size_t i = 0; i < n; ++i) size = size * 10 + p[i] - '0';
        p += n;
        if (*p == 'x') ++p;
    } else {
        size = count_word(&p, 1);
        if (size < 0) return -1;
    }
    if (*p != ' ') return -1;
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

typedef struct {
    int size;
    char label[32];
    const char *rating;
    size_t rating_len;
} count_group;

/* These words can be part of a larger or imprecise amount. They can
 * disqualify a calculation, never serve as a group label or operand. */
static inline int count_term(const char *text) {
    const char *end = text;
    if (count_word(&end, 1) >= 0) return 1;
    static const char *const words[] = {
        "no", "some", "several", "many", "more", "few", "dozen", "hundred", "thousand", "million"
    };
    size_t n = strcspn(text, " \t\r\n-");
    for (size_t i = 0; i < sizeof(words)/sizeof(*words); ++i)
        if (strlen(words[i]) == n && !strncasecmp(text, words[i], n)) return 1;
    return 0;
}

/* These modifiers do not establish two disjoint, present groups. */
static inline int count_modifier(const char *text, size_t len) {
    static const char *const excluded[] = {
        "of", "or", "and", "not", "missing", "optional", "possible",
        "proposed", "planned", "shared", "overlapping", "same", "duplicate",
        "including", "excluding"
    };
    if (count_term(text)) return 0;
    for (size_t i = 0; i < sizeof(excluded)/sizeof(*excluded); ++i)
        if (strlen(excluded[i]) == len && !strncasecmp(text, excluded[i], len)) return 0;
    return 1;
}

/* One or two descriptive words followed by the requested noun. */
static inline int read_group(const char **at, const char *noun, count_group *group) {
    const char *p = *at;
    group->size = group_size(&p);
    if (group->size <= 0) return 0;
    size_t len = strlen(noun) - (group->size == 1);
    const char *letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    for (int i = 0; i < 2; ++i) {
        if (!*p || !strchr(letters, *p)) return 0;
        size_t word = strspn(p, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-");
        if (word >= sizeof(group->label) || !count_modifier(p, word)) return 0;
        if (!i) {
            memcpy(group->label, p, word);
            group->label[word] = 0;
        }
        p += word;
        if (*p++ != ' ') return 0;
        if (strncasecmp(p, noun, len)) continue;
        group->rating = p + len;
        *at = group_rating(group->rating);
        if (!*at) return 0;
        group->rating_len = (size_t)(*at - group->rating);
        return 1;
    }
    return 0;
}

/* Ratings can be omitted, but two explicit ratings must agree. */
static inline const char *match_group(const char *p, const count_group *group) {
    char text[48];
    int n = snprintf(text, sizeof(text), "%dx %s", group->size, group->label);
    if (n < 0 || n >= (int)sizeof(text) || strncmp(p, text, (size_t)n)) return NULL;
    p += n;
    const char *end = group_rating(p);
    if (end && end != p && group->rating_len &&
        ((size_t)(end-p) != group->rating_len || strncmp(p, group->rating, group->rating_len)))
        return NULL;
    return end;
}

/* For a veto, recognize either inflection even if the number is malformed
 * or disagrees with the noun. Operands still require agreement. */
static inline size_t count_noun(const char *s, const char *noun, size_t n) {
    if (strncasecmp(s, noun, n-1)) return 0;
    size_t len = n-1 + (s[n-1] == 's' || s[n-1] == 'S');
    return !s[len] || strchr(" \t\r\n,.;:!?)]}\"'=", s[len]) ? len : 0;
}

/* Other text may mention the component in passing. An explicit competing
 * count or another list of multiplicities makes the total ambiguous. */
static inline int other_count(const char *text, const char *noun,
                              const count_group *first, const count_group *second) {
    size_t n = strlen(noun);
    for (const char *p = text; *p; ++p) {
        if (p != text && !strchr(" \t\r\n:([{\"'=", p[-1])) continue;
        size_t noun_len = count_noun(p, noun, n);
        if (noun_len) {
            const char *after = p + noun_len;
            if (!strncasecmp(after, " count", 6)) after += 6;
            after += strspn(after, " \t");
            if (*after == ':' || *after == '=') return 1;
        }
        const char *end = p;
        int size = group_size(&end);
        if (size < 0) {
            /* Unbounded or malformed amounts can veto a calculation but
             * never supply an operand or confirm a known subgroup. */
            if (*end == '-' || *end == '+') ++end;
            size_t digits = strspn(end, "0123456789");
            if (!digits && !count_term(end)) continue;
            if (digits && end[digits] == '-' && count_noun(end+digits+1, noun, n)) return 1;
            end += strcspn(end, " \t\r\n");
            if (!*end) continue;
            ++end;
        }
        if (*p >= '0' && *p <= '9' && end[-2] == 'x') return 1;
        end += strspn(end, " \t\r\n");
        const char *label = end;
        for (int i = 0; i <= 2; ++i) {
            if (count_noun(end, noun, n)) {
                /* A third passage can refer to a known subgroup, e.g.
                 * "the two fast cores". Never add that count again. */
                if (!i || !first) return 1;
                size_t word = strcspn(label, " \t\r\n");
                if ((first->size != size || strlen(first->label) != word ||
                     strncasecmp(first->label, label, word)) &&
                    (second->size != size || strlen(second->label) != word ||
                     strncasecmp(second->label, label, word))) return 1;
                break;
            }
            end += strcspn(end, " \t\r\n.,;:!?");
            if (!*end || !strchr(" \t\r\n", *end)) break;
            end += strspn(end, " \t\r\n");
        }
    }
    return 0;
}

/* For a component described inside a larger product, require a separate
 * description of that component with matching multiplicities and labels.
 * Neither a shared noun nor an association by rank is sufficient. */
static inline int corroborated(const char *const *docs, int count, int source,
                               const char *name, size_t length, const char *noun,
                               const char *type, const count_group *first, const count_group *second) {
    size_t type_len = strcspn(type, " ");
    int found = 0;
    for (int i = 0; i < count; ++i) {
        if (i == source) continue;
        const char *doc = docs[i];
        if (!strncasecmp(doc, "the ", 4)) doc += 4;
        if (strncasecmp(doc, name, length) || strncmp(doc+length, " is ", 4)) {
            if (other_count(doc, noun, first, second)) return 0;
            continue;
        }
        const char *desc = doc + length + 4;
        if (strncmp(desc, "a ", 2) && strncmp(desc, "an ", 3)) return 0;
        const char *p = strstr(desc, ". ");
        if (!p || strncmp(p, ". It combines ", 14) || count_find(desc, " not ")) return 0;
        const char *word = desc;
        while (word < p) {
            size_t len = strcspn(word, " .");
            if (len == type_len && !strncasecmp(word, type, len)) break;
            word += len + 1;
        }
        if (word >= p) return 0;
        p = match_group(p+14, first);
        if (!p || strncmp(p, " with ", 6)) return 0;
        p = match_group(p+6, second);
        if (!p || count_find(p, noun) || count_find(p, " combines ") ||
            count_find(p, "total:") || other_count(p, noun, NULL, NULL)) return 0;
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

typedef struct {
    char total[64];
    char equation[64];  /* Optional longer rendering of the same total. */
} count_note;

/* Only unqualified plural counts. "How many blue pins ...?" must never
 * receive a total for all pins. Don't combine competing descriptions. */
static inline int group_count(const char *question, const char *const *docs, int count,
                              count_note *note) {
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
    int total = 0, left = 0;
    for (int i = 0; i < count; ++i) {
        const char *doc = docs[i];
        /* A separate passage can dispute the partition without giving a
         * number. Apply this veto to direct and corroborated claims alike. */
        if (count_find(doc, "overlap") || count_find(doc, "both groups") ||
            count_find(doc, "not disjoint") || count_find(doc, "in common") ||
            count_find(doc, "are shared") || count_find(doc, "double-count") ||
            count_find(doc, "incomplete") || count_find(doc, "not exhaustive") ||
            count_find(doc, "not complete") || count_find(doc, "were omitted")) return 0;
        for (const char *s = doc; *s; ++s) {
            if ((s != doc && s[-1] != ' ') || strncasecmp(s, name, length)) continue;
            const char *p = s + length;
            const char *prefix = s;
            int direct = !strncmp(p, " combines ", 10);
            const char *type = NULL;
            if (direct) {
                if (s != doc+(name-subject) || strncasecmp(doc, subject, strlen(subject))) return 0;
                for (int j = 0; j < count; ++j)
                    if (j != i && (count_find(docs[j], name) ||
                                   other_count(docs[j], noun, NULL, NULL))) return 0;
                p += 10;
            } else {
                if (*p == ':' || !strncasecmp(p, " has ", 5)) return 0;
                /* A named component of a larger product: "... has a
                 * <name> <type> with ...". Require the enclosing claim. */
                if (*p != ' ' || !strncmp(p, " is ", 4)) continue;
                type = p+1;
                p = type + strspn(type, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ");
                if (p == type || strncmp(p, " with ", 6)) return 0;
                const char *start = s;
                while (start > doc && !strchr(".!?\n", start[-1])) --start;
                const char *has = strstr(start, " has a ");
                if (!has || has+7 > s || count_find(doc, " not ")) return 0;
                /* Require a simple affirmative subject or a relative clause.
                 * Do not mine a reported, negated or hypothetical sentence. */
                start += strspn(start, " \t\r\n");
                if (has <= start || (strncasecmp(start, "the ", 4) &&
                    (has-start < 7 || strncmp(has-7, ", which", 7)))) return 0;
                if (count_find(doc, " that ") || count_find(doc, " if ")) return 0;
                /* At most one additional word (e.g. the manufacturer). */
                prefix = has + 7;
                if (prefix != s && prefix + strcspn(prefix, " ") != s-1) return 0;
                p += 6;
            }
            count_group first, second;
            if (total || !read_group(&p, noun, &first)) return 0;
            const char *join = direct ? " with " : " and ";
            if (strncmp(p, join, strlen(join))) return 0;
            p += strlen(join);
            if (!read_group(&p, noun, &second) || !strcasecmp(first.label, second.label)) return 0;
            if (*p && (*p != '.' || (p[1] && !strchr(" \t\r\n", p[1])))) return 0;
            if (direct) {
                if (*p && p[1]) return 0;
            } else if (count_find(p, noun) || other_count(p, noun, NULL, NULL) ||
                       !corroborated(docs, count, i, prefix, s-prefix+length, noun, type, &first, &second))
                return 0;
            total = first.size + second.size;
            /* When the whole claim is in one of several passages, show
             * which two operands belong to it. Other numbers may be nearby. */
            if (direct && count > 1) left = first.size;
        }
    }
    if (!total) return 0;
    snprintf(note->total, sizeof(note->total), "Total: %d %s.\n", total, noun);
    note->equation[0] = 0;
    if (left) {
        int used = snprintf(note->equation, sizeof(note->equation),
                            "Total: %d + %d = %d %s.\n", left, total-left, total, noun);
        if (used < 0 || (size_t)used >= sizeof(note->equation)) note->equation[0] = 0;
    }
    return 1;
}
#endif
