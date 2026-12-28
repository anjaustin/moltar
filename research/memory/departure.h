#ifndef MOLTAR_DEPARTURE_H
#define MOLTAR_DEPARTURE_H

#include <stdio.h>
#include <string.h>

/* Roles come from the frozen bank and synthetic probes. The returned
 * clock always comes from the requested bus in the current evidence. */
typedef struct {
    const char *pattern;
    unsigned slot, votes, groups;
    const char *exclude[6];
} departure_form;

#include "departure_forms.h"

typedef struct {
    char bus[5], time[6];
    int short_only, inline_notice, anchored, sentences, bytes, reports, conflict;
    const char *basis, *failure;
} departure_request;

static int dep_digit(char c) { return c >= '0' && c <= '9'; }

/* Collapse ASCII whitespace and fold case. Never drop punctuation or qualifiers. */
static int dep_clean(const char *src, char *dst, size_t size) {
    size_t n = 0;
    int space = 0;
    for (; *src; ++src) {
        unsigned char c = (unsigned char)*src;
        if (c == ' ' || (c >= '\t' && c <= '\r')) {
            space = n > 0;
            continue;
        }
        if (n + space + 1 >= size) {
            dst[n] = 0;
            return 0;
        }
        if (space) dst[n++] = ' ';
        space = 0;
        dst[n++] = c >= 'A' && c <= 'Z' ? c + ('a'-'A') : c;
    }
    dst[n] = 0;
    return n != 0;
}

static const char *dep_id(const char *s, char bus[5]) {
    size_t n = strspn(s, "0123456789");
    if ((n != 3 && n != 4) || s[n] != ' ') return NULL;
    memcpy(bus, s, n);
    bus[n] = 0;
    return s+n+1;
}

/* Six unanimous lessons from other clock pairs suffice. Otherwise count
 * only probes sharing neither the route nor the unordered clock pair. */
static const char *dep_basis(const departure_form *form, const char *bus, char clocks[2][6]) {
    if (!form->votes) return "withdrawal";
    int first = strcmp(clocks[0], clocks[1]) > 0;
    char pair[11];
    memcpy(pair, clocks[first], 5);
    memcpy(pair+5, clocks[1-first], 6);
    unsigned groups = form->groups;
    if (groups == 6) {
        for (int i = 0; i < 6; ++i)
            if (!strcmp(pair, form->exclude[i])) --groups;
    }
    if (groups >= 6) return "verified";
    int count = 0;
    for (size_t i = 0; i < sizeof(departure_probes)/sizeof(*departure_probes); ++i) {
        if ((form->votes & (1u << i)) && strcmp(bus, departure_probes[i].bus) &&
            strcmp(pair, departure_probes[i].pair)) ++count;
    }
    return count >= 6 ? "consensus" : NULL;
}

/* Consume an entire sentence. Each time must occupy a whole word. */
static int dep_sentence(departure_request *q, const char *s) {
    char bus[5], pattern[96], clocks[2][6];
    if (strncmp(s, "bus ", 4) || !(s = dep_id(s+4, bus))) return 0;
    size_t n = 0;
    int count = 0;
    while (*s) {
        if (n+1 >= sizeof(pattern)) return 0;
        if (dep_digit(*s)) {
            if (count == 2 || !n || pattern[n-1] != ' ' ||
                !dep_digit(s[1]) || s[2] != ':' || !dep_digit(s[3]) || !dep_digit(s[4]) ||
                (s[5] && s[5] != ' ') || *s > '2' || (*s == '2' && s[1] > '3') || s[3] > '5')
                return 0;
            memcpy(clocks[count], s, 5);
            clocks[count++][5] = 0;
            pattern[n++] = '#';
            s += 5;
        } else {
            if (*s != ' ' && (*s < 'a' || *s > 'z')) return 0;
            pattern[n++] = *s++;
        }
    }
    pattern[n] = 0;
    const departure_form *form = NULL;
    if (count == 2 && strcmp(clocks[0], clocks[1])) {
        for (size_t i = 0; i < sizeof(departure_forms)/sizeof(*departure_forms); ++i)
            if (!strcmp(pattern, departure_forms[i].pattern)) form = &departure_forms[i];
        if (!form) return 0;
    } else if (count != 1 || strcmp(pattern, "leaves at #")) return 0;
    if (strcmp(q->bus, bus)) return 1;
    if (q->reports && (form || strcmp(q->basis, "literal"))) {
        q->failure = "ambiguous";
        return 1;
    }
    q->basis = form ? dep_basis(form, bus, clocks) : "literal";
    if (!q->basis) {
        q->failure = "insufficient";
        return 1;
    }
    const char *current = clocks[form ? form->slot : 0];
    if (q->reports && strcmp(q->time, current)) q->conflict = 1;
    strcpy(q->time, current);
    ++q->reports;
    return 1;
}

static void departure_source(departure_request *q, const char *text) {
    char buf[1025];
    int fits = dep_clean(text, buf, sizeof(buf));
    if (!strncmp(buf, "bus ", 4) && dep_digit(buf[4])) q->anchored = 1;
    if (!fits) {
        q->failure = "unsupported";
        return;
    }
    q->bytes += (int)strlen(buf) + (q->bytes != 0);
    char *s = buf;
    while (*s) {
        char *end = strchr(s, '.');
        if (q->bytes > 1024 || ++q->sentences > 5 || !end || (end[1] && end[1] != ' ')) {
            q->failure = "unsupported";
            return;
        }
        *end = 0;
        if (!dep_sentence(q, s)) {
            q->failure = "unsupported";
            return;
        }
        s = end+1;
        if (*s == ' ') ++s;
    }
}

/* Split a normalized message at an exact single question. A prior
 * question can be ignored, but any preceding notice remains evidence. */
static int dep_question(char *buf, char bus[5], int *short_only) {
    char *mark = strchr(buf, '?');
    if (!mark) return 0;
    if (mark[1]) {
        if (strcmp(mark+1, " answer only hh:mm.")) return 0;
        *short_only = 1;
        mark[1] = 0;
    }
    char *end = strrchr(buf, '.');
    const char *s = buf;
    if (end) {
        if (end[1] != ' ' || strncmp(buf, "bus ", 4) || !dep_digit(buf[4])) return 0;
        s = end+2;
    }
    if (!strncmp(s, "when does bus ", 14)) s += 14;
    else if (!strncmp(s, "what time does bus ", 19)) s += 19;
    else return 0;
    s = dep_id(s, bus);
    if (!s || (strcmp(s, "leave?") && strcmp(s, "leave now?") &&
               strcmp(s, "depart?") && strcmp(s, "depart now?"))) return 0;
    if (end) end[1] = 0;
    else buf[0] = 0;
    return 1;
}

static int departure_begin(departure_request *q, const char *input) {
    char buf[1153];
    if (!strchr(input, '?') || !dep_clean(input, buf, sizeof(buf))) return 0;
    *q = (departure_request){0};
    if (!dep_question(buf, q->bus, &q->short_only)) return 0;
    if (*buf) {
        q->inline_notice = q->anchored = 1;
        departure_source(q, buf);
    }
    return 1;
}

/* NULL leaves unrelated chat entirely alone. A recognized but unsafe
 * notice gets a qualification rather than an unchecked model guess. */
static const char *departure_finish(const departure_request *q, int complete, char *out, size_t cap) {
    if (!q->anchored && complete) return NULL;
    const char *basis, *short_text, *format;
    if (!complete || q->failure) {
        basis = complete ? q->failure : "incomplete";
        short_text = "ABSTAIN";
        format = "I can't determine the current departure for bus %s from the available information.";
    } else if (q->conflict) {
        basis = "conflict";
        short_text = "CONFLICT";
        format = "The departure times reported for bus %s conflict.";
    } else if (!q->reports) {
        basis = "unknown";
        short_text = "UNKNOWN";
        format = "No departure for bus %s is listed in these notices.";
    } else {
        basis = q->basis;
        short_text = q->time;
        format = "Bus %s leaves at %s.";
    }
    int n = q->short_only ? snprintf(out, cap, "%s", short_text) :
                            snprintf(out, cap, format, q->bus, q->time);
    return n > 0 && (size_t)n < cap ? basis : NULL;
}

#endif
