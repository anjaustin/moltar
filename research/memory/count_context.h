#ifndef MOLTAR_COUNT_CONTEXT_H
#define MOLTAR_COUNT_CONTEXT_H

#include "group_count.h"
#include <stdarg.h>
#include <stdlib.h>

/* A qualification is never a short total. If the complete text won't
 * fit, the original passages are more useful than a truncated hint. */
static inline int count_context_text(char *dst, size_t cap, const char *format, ...) {
    va_list args;
    va_start(args, format);
    int n = vsnprintf(dst, cap, format, args);
    va_end(args);
    return n > 0 && (size_t)n < cap;
}

static inline int count_take(const char **p, const char *s) {
    size_t n = strlen(s);
    if (strncasecmp(*p, s, n)) return 0;
    *p += n;
    return 1;
}

static inline int count_field(const char **p, char word[32]) {
    size_t n = strspn(*p, "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ");
    if (!n || n >= 32) return 0;
    memcpy(word, *p, n);
    word[n] = 0;
    *p += n;
    return 1;
}

/* One complete list with two simple groups. Keep the counted nouns
 * separate, including when the requested unit occurs second. */
typedef struct {
    count_group group;
    char unit[32];
    int alternative;
    enum { PRESENT, OPTIONAL, MISSING, UNCERTAIN } status;
} listed_part;

static inline int listed_group(const char **at, const char *noun, listed_part *part) {
    const char *p = *at;
    part->group.size = group_size(&p);
    if (part->group.size <= 0) return 0;
    if (count_take(&p, "or ")) {
        part->alternative = group_size(&p);
        if (part->alternative < 2 || part->alternative == part->group.size) return 0;
    }
    if (count_take(&p, "optional ")) part->status = OPTIONAL;
    else if (count_take(&p, "missing ")) part->status = MISSING;
    else if (count_take(&p, "shared ") || count_take(&p, "overlapping ") ||
             count_take(&p, "not ")) part->status = UNCERTAIN;
    if (!part->status || !count_noun(p, noun, strlen(noun))) {
        const char *start = p;
        if (!count_field(&p, part->group.label) || !count_modifier(start, (size_t)(p-start)) ||
            !count_take(&p, " ")) return 0;
    }
    if (!count_field(&p, part->unit)) return 0;
    size_t n = strlen(part->unit);
    if (n < 3 || part->unit[n-1] != 's' || part->group.size == 1) return 0;
    *at = p;
    return 1;
}

static inline int qualified_list(const char *doc, const char *subject, const char *noun,
                                 char *dst, size_t cap) {
    if (!count_take(&doc, subject)) return 0;
    if (!count_take(&doc, " combines ")) {
        char edition[32];
        if (!count_take(&doc, " ") || !count_field(&doc, edition) ||
            !count_take(&doc, " combines ")) return 0;
        if (strcasecmp(edition, "plus") && strcasecmp(edition, "pro") &&
            strcasecmp(edition, "max") && strcasecmp(edition, "mini") &&
            strcasecmp(edition, "lite") && strcasecmp(edition, "ultra")) return 0;
        count_group a, b;
        if (!read_group(&doc, noun, &a) || !count_take(&doc, " with ") ||
            !read_group(&doc, noun, &b) || strcmp(doc, ".")) return 0;
        return count_context_text(dst, cap, "Unknown total: different product edition.");
    }
    listed_part a = {0}, b = {0};
    if (!listed_group(&doc, noun, &a)) return 0;
    int choice = count_take(&doc, " or ");
    if ((!choice && !count_take(&doc, " with ")) || !listed_group(&doc, noun, &b) ||
        strcmp(doc, ".")) return 0;
    if (strcasecmp(a.unit, noun)) {
        listed_part swap = a;
        a = b;
        b = swap;
    }
    if (strcasecmp(a.unit, noun)) return 0;
    int other = strcasecmp(b.unit, noun);
    if (choice) {
        if (other || a.status || b.status || a.alternative || b.alternative) return 0;
        return count_context_text(dst, cap, "Unknown total: the listed counts are alternatives.");
    }
    if (a.status || b.alternative) {
        if (other) return 0;
        listed_part swap = a;
        a = b;
        b = swap;
    }
    int x = a.group.size, y = b.group.size;
    if (a.alternative) {
        if (other || a.status || b.status || b.alternative ||
            !variants(&a.group, &b.group, 1)) return 0;
        return count_context_text(dst, cap, "The possible totals are %d or %d %s.",
                                  x+y, a.alternative+y, noun);
    }
    if (b.alternative) return 0;
    if (other) {
        if (a.status || b.status || !variants(&a.group, &b.group, 1)) return 0;
        return count_context_text(dst, cap, "Only %d %s are listed.", x, noun);
    }
    if (a.status && a.status != UNCERTAIN && b.status != UNCERTAIN) return 0;
    if (a.status == UNCERTAIN || b.status == UNCERTAIN ||
        !strcasecmp(a.group.label, b.group.label))
        return count_context_text(dst, cap, "The total is unknown because the groups may overlap.");
    if (a.status || !b.status) return 0;
    if (!variants(&a.group, &b.group, 1) &&
        (strcasecmp(a.group.label, "fitted") || *b.group.label)) return 0;
    if (b.status == MISSING)
        return count_context_text(dst, cap, "Only %d %s are installed.", x, noun);
    return count_context_text(dst, cap, "%d %s are fitted, up to %d with options.", x, noun, x+y);
}

/* A competing total must use the requested unit and finish the sentence.
 * A pronoun or an attached "Total:" is scoped to just one product. */
static inline int reported_total(const char *text, const char *name, const char *noun,
                                 const char **end, int attached) {
    const char *p = text;
    int by_name = !attached && count_take(&p, name) && count_take(&p, ": ");
    if (!by_name) p = text;
    int pronoun = !attached && !by_name && count_take(&p, "It has ");
    if (attached && !count_take(&p, "Total: ")) return 0;
    const char *number = p;
    int n = group_size(&p);
    if (n < 2 || (*number >= '0' && *number <= '9' && p[-2] == 'x') || !count_take(&p, noun)) return 0;
    if (by_name) {
        if (!count_take(&p, " overall")) count_take(&p, " total");
    } else if (pronoun) {
        if (!count_take(&p, " in total")) return 0;
    } else if (!attached && (!count_take(&p, " are used by each ") || !count_take(&p, name))) {
        return 0;
    }
    if (!count_take(&p, ".")) return 0;
    *end = p;
    return n;
}

static inline int compare_totals(const char *noun, int a, int b, char *dst, size_t cap) {
    if (!a || !b) return 0;
    if (a == b) return count_context_text(dst, cap, "Both totals agree: %d %s.", a, noun);
    return count_context_text(dst, cap, "Conflicting totals: %d and %d %s.",
                              a < b ? a : b, a < b ? b : a, noun);
}

/* When comparing an explicit total to a component list, the two remaining
 * passages must end at the list. A later qualification can change its meaning. */
static inline int ends_with_list(const char *doc) {
    const char *end = strchr(doc, '.');
    while (end && end[1]) {
        if (end[1] >= '0' && end[1] <= '9' && end > doc && end[-1] >= '0' && end[-1] <= '9') {
            end = strchr(end+1, '.');
        } else {
            if (strncmp(end, ". It combines ", 14)) return 0;
            end = strchr(end+14, '.');
        }
    }
    return end != NULL;
}

/* Reuse the ordinary list checks, including corroboration. Isolate only
 * the complete conflicting sentence; never remove a correction or ignore
 * another source. No passage bytes are changed in the model prompt. */
static inline int competing_totals(const char *const *docs, int count, const char *subject,
                                  const char *name, const char *noun, char *dst, size_t cap) {
    if (count == 2) {
        int a = list_total(noun, subject, docs, 1, NULL);
        int b = list_total(noun, subject, docs+1, 1, NULL);
        if (a && b) return compare_totals(noun, a, b, dst, cap);
    }
    for (int i = 0; i < count; ++i) {
        const char *rest = NULL, *replacement = NULL;
        char shortened[512];
        int n = reported_total(docs[i], name, noun, &rest, 0);
        if (n) {
            if (*rest) {
                if (count != 2 || *rest != ' ' || strncasecmp(docs[i], name, strlen(name))) continue;
                replacement = rest+1;
            }
        } else {
            const char *suffix = count_find(docs[i], ". Total: ");
            if (!suffix || count != 2 || strncasecmp(docs[i], name, strlen(name))) continue;
            n = reported_total(suffix+2, name, noun, &rest, 1);
            size_t len = (size_t)(suffix-docs[i])+1;
            if (!n || *rest || len >= sizeof(shortened)) continue;
            memcpy(shortened, docs[i], len);
            shortened[len] = 0;
            replacement = shortened;
        }
        const char *other[3];
        int used = 0;
        for (int j = 0; j < count; ++j) {
            if (i != j) other[used++] = docs[j];
            else if (replacement) other[used++] = replacement;
        }
        if (used == 2 && (!ends_with_list(other[0]) || !ends_with_list(other[1]) ||
                          list_total(noun, subject, other, 1, NULL) ||
                          list_total(noun, subject, other+1, 1, NULL))) continue;
        int sum = list_total(noun, subject, other, used, NULL);
        if (sum) return compare_totals(noun, sum, n, dst, cap);
    }
    return 0;
}

/* A component specification repeats multiplicities and labels, but
 * usually leaves the unit to its enclosing product description. */
static inline int spec_part(const char **at, count_group *g) {
    const char *p = *at;
    if (*p < '0' || *p > '9') return 0;
    g->size = group_size(&p);
    if (g->size <= 0 || p[-2] != 'x' || !count_field(&p, g->label)) return 0;
    g->rating = p;
    *at = group_rating(p);
    if (!*at) return 0;
    g->rating_len = (size_t)(*at - p);
    return 1;
}

static inline int component_context(const char *product, const char *spec, const char *name,
                                    const char *noun, char *dst, size_t cap) {
    char host[32], type[32], kind[32];
    int unconfirmed = count_take(&product, "It is false that ") || count_take(&product, "Suppose ") ||
                      count_take(&product, "A rumor says ");
    if (!count_take(&product, "the ") || !count_field(&product, host) ||
        (!count_take(&product, " has a ") && !count_take(&product, " has an ")) ||
        !count_take(&product, name) || !count_take(&product, " ") || !count_field(&product, type) ||
        !count_take(&product, " with ")) return 0;
    count_group list[2] = {0}, parts[2] = {0};
    if (!read_group(&product, noun, list) || !count_take(&product, " and ") ||
        !read_group(&product, noun, list+1) || strcmp(product, ".") ||
        !variants(list, list+1, 0)) return 0;
    count_take(&spec, "the ");
    if (!count_take(&spec, name) || !count_take(&spec, " is ")) return 0;
    int denied = count_take(&spec, "not ");
    if ((!count_take(&spec, "a ") && !count_take(&spec, "an ")) || !count_field(&spec, kind)) return 0;
    if (count_take(&spec, " ") && !count_field(&spec, kind)) return 0;
    if (!count_take(&spec, ". It combines ") || !spec_part(&spec, parts) ||
        !count_take(&spec, " with ") || !spec_part(&spec, parts+1) || strcmp(spec, ".")) return 0;
    if (unconfirmed)
        return count_context_text(dst, cap, "Unknown total: unconfirmed product description.");
    if (denied && strcasecmp(type, kind)) return 0;
    if (denied || strcasecmp(type, kind))
        return count_context_text(dst, cap, "Unknown total: conflicting component types.");
    int reversed = !strcasecmp(list[0].label, parts[1].label);
    for (int i = 0; i < 2; ++i) {
        const count_group *a = list+i, *b = parts+(i^reversed);
        if (strcasecmp(a->label, b->label) || a->size != b->size)
            return count_context_text(dst, cap, "Unknown total: conflicting component lists.");
        if (!a->rating_len || !b->rating_len) continue;
        char *u, *v;
        double x = strtod(a->rating+4, &u), y = strtod(b->rating+4, &v);
        const char *end_a = a->rating+a->rating_len, *end_b = b->rating+b->rating_len;
        if (u >= end_a || v >= end_b || end_a-u != end_b-v || strncmp(u, v, (size_t)(end_a-u))) continue;
        if (x != y)
            return count_context_text(dst, cap, "The %s ratings conflict: %.*s versus %.*s. "
                                      "The total is uncertain.", a->label,
                                      (int)a->rating_len-4, a->rating+4, (int)b->rating_len-4, b->rating+4);
    }
    return 0;
}

static inline int count_context(const char *question, const char *const *docs, int count,
                                char *dst, size_t cap) {
    char noun[32], subject[96];
    if (count < 1 || count > 3 || !count_question(question, noun, subject)) return 0;
    const char *name = !strncasecmp(subject, "the ", 4) ? subject+4 : subject;
    if (!*name || *name == ' ') return 0;
    if (count == 1) return qualified_list(docs[0], subject, noun, dst, cap);
    if (competing_totals(docs, count, subject, name, noun, dst, cap)) return 1;
    return count == 2 && (component_context(docs[0], docs[1], name, noun, dst, cap) ||
                          component_context(docs[1], docs[0], name, noun, dst, cap));
}

#endif
