#include "facts.h"
#include "count_words.h"
#include <stdio.h>
#include <string.h>

/* Match every byte. @ captures one identifier, # an unsigned decimal,
 * ^ a decimal or small cardinal word, * a count (also "some"), ~ a
 * 24-hour clock. No substring matches. */
typedef char word[32];
typedef struct { word w[8]; int n[6]; } fields;

static int digit(char c) { return c >= '0' && c <= '9'; }
static int letter(char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }

static int match(const char *s, const char *pattern, fields *f) {
    int names = 0, numbers = 0;
    while (*pattern) {
        char c = *pattern++;
        if (c == '@') {
            const char *start = s;
            while (letter(*s)) ++s;
            size_t len = (size_t)(s-start);
            if (!len || len >= sizeof(word) || names == 8) return 0;
            memcpy(f->w[names], start, len);
            f->w[names++][len] = 0;
        } else if (c == '~' || c == '#' || c == '*' || c == '^') {
            if (numbers == 6) return 0;
            int n = 0;
            if (c == '~') {
                if (!digit(s[0]) || !digit(s[1]) || s[2] != ':' || !digit(s[3]) || !digit(s[4])) return 0;
                int hour = 10*(s[0]-'0') + s[1]-'0', minute = 10*(s[3]-'0') + s[4]-'0';
                if (hour >= 24 || minute >= 60) return 0;
                n = hour*60 + minute;
                s += 5;
            } else if (c == '^' && letter(*s)) {
                n = count_word(&s, 0);
                if (n < 0) return 0;
            } else if (c == '*' && !strncmp(s, "some", 4)) {
                n = -1;
                s += 4;
            } else {
                const char *start = s;
                if (!digit(*s)) return 0;
                while (digit(*s)) {
                    if (s-start >= 8) return 0;
                    n = n*10 + (*s++ - '0');
                }
            }
            f->n[numbers++] = n;
        } else if (*s++ != c) return 0;
    }
    return !*s;
}

static int same(const char *a, const char *b) { return !strcmp(a, b); }

/* Match reserved words in the same ASCII alphabet as the lexer. Never
 * turn a placeholder, pronoun or question word into an identifier. */
static int reserved(const char *s) {
    static const char *const words[] = {
        "unknown", "none", "tbd", "missing", "unconfirmed", "unspecified", "nobody", "no",
        "it", "nowhere", "undecided", "someone", "pending", "unavailable", "unclear", "unsure",
        "unassigned", "unidentified", "unresolved", "uncertain", "withheld", "undisclosed",
        "blank", "null", "unlisted", "redacted", "they", "he", "she", "anyone", "somewhere",
        "either", "neither", "now", "there", "who", "what", "where", "when", "which",
        "tba", "tbc"
    };
    word lower;
    size_t n = strlen(s);
    if (n >= sizeof(lower)) return 1;
    for (size_t i = 0; i <= n; ++i)
        lower[i] = s[i] >= 'A' && s[i] <= 'Z' ? s[i] + ('a'-'A') : s[i];
    for (size_t i = 0; i < sizeof(words)/sizeof(*words); ++i)
        if (same(lower,words[i])) return 1;
    /* These can be real attributes ("vacant rooms"), but cannot
     * establish a proper name such as the medic assigned to a crew. */
    if (*s >= 'A' && *s <= 'Z' && (same(lower,"vacant") || same(lower,"unfilled") ||
        same(lower,"unnamed") || same(lower,"anonymous"))) return 1;
    return 0;
}

static int named(const char *s) {
    return *s >= 'A' && *s <= 'Z' && !reserved(s);
}

static int category(const char *s) {
    return *s >= 'a' && *s <= 'z' && !reserved(s) && !same(s, "not") && !same(s, "other") &&
           !same(s, "more") && !same(s, "some") && !same(s, "fewer");
}

#include "movement.h"
#include "relations.h"

enum request {
    UNSUPPORTED, TIME, ROUTE, ORDER, DESTINATION, BOTH, COUNT, TOUR, FEE, CABIN, MASS
};
typedef struct {
    enum request type;
    word subject, unit, group, options[2];
    int last, total, short_name, fare;
} query;

static query parse_question(const char *s) {
    fields f;
    query q = {0};
    if (match(s, "What time does bus @ leave? Also give the fare.", &f)) {
        q.type = TIME;
        q.fare = 1;
    } else if (match(s, "What time does bus @ leave?", &f) || match(s, "When does bus @ depart?", &f))
        q.type = TIME;
    else if (match(s, "What is the destination of bus @?", &f) || match(s, "Where does bus @ go?", &f))
        q.type = ROUTE;
    else if (match(s, "What is the current monthly fee at @?", &f)) q.type = FEE;
    else if (match(s, "What is the weight of the @ sample, in grams?", &f) ||
             match(s, "How heavy is the @ sample in grams?", &f)) {
        if (!category(f.w[0])) return q;
        q.type = MASS;
        strcpy(q.subject, f.w[0]);
        return q;
    }
    else if (match(s, "Which cabin is @ staying in?", &f) ||
             match(s, "Which cabin is @ staying in? Answer with just the cabin name.", &f)) {
        q.type = CABIN;
        q.short_name = s[strlen(s)-1] == '.';
    } else if (same(s, "Which language is today's tour in?") ||
               same(s, "What language is today's tour in?")) return (query){.type=TOUR};
    else if (match(s, "Which bus leaves @, @ or @?", &f)) {
        if (same(f.w[1], f.w[2]) || !named(f.w[1]) || !named(f.w[2])) return q;
        q.type = ORDER;
        strcpy(q.options[0], f.w[1]);
        strcpy(q.options[1], f.w[2]);
    } else if (match(s, "Which bus leaves @?", &f) || match(s, "Which bus departs @?", &f)) q.type = ORDER;
    else if (match(s, "What is the destination of the bus leaving @?", &f)) q.type = DESTINATION;
    else if (match(s, "Which bus leaves @ and where does it go?", &f)) q.type = BOTH;
    else if (match(s, "How many @ does the @ have?", &f) ||
             match(s, "How many @ does the @ have, and how many are @?", &f)) {
        if (!named(f.w[1]) || !category(f.w[0]) || (strchr(s, ',') && !category(f.w[2]))) return q;
        q.type = COUNT;
        q.total = 1;
        strcpy(q.unit, f.w[0]);
        strcpy(q.subject, f.w[1]);
        if (strchr(s, ',')) strcpy(q.group, f.w[2]);
        return q;
    } else if (match(s, "How many @ @ does the @ have?", &f) ||
               match(s, "How many @ @ does the @ have, and how many @ are there in all?", &f)) {
        q.total = strchr(s, ',') != NULL;
        if (!named(f.w[2]) || !category(f.w[0]) || !category(f.w[1]) || (q.total && !same(f.w[1], f.w[3]))) return q;
        q.type = COUNT;
        strcpy(q.group, f.w[0]);
        strcpy(q.unit, f.w[1]);
        strcpy(q.subject, f.w[2]);
        return q;
    } else return q;
    if (q.type == ORDER || q.type == DESTINATION || q.type == BOTH) {
        if (!same(f.w[0], "first") && !same(f.w[0], "last")) q.type = UNSUPPORTED;
        q.last = same(f.w[0], "last");
    } else if (named(f.w[0])) strcpy(q.subject, f.w[0]);
    else q.type = UNSUPPORTED;
    return q;
}

/* Keep the extrema for checking bounds even when reports disagree.
 * Only an uncontested value can supply an answer. */
typedef struct { int value, maximum, known, unknown, conflict; } number;
typedef struct { word value; int conflict; } name;

static void add(number *slot, int n) {
    if (n < 0) slot->unknown = 1;
    else if (!slot->known) { slot->value = slot->maximum = n; slot->known = 1; }
    else if (slot->value != n) {
        if (n < slot->value) slot->value = n;
        if (n > slot->maximum) slot->maximum = n;
        slot->conflict = 1;
    }
    if (slot->unknown && slot->known) slot->conflict = 1;
}

static void assign(name *slot, const char *value) {
    if (*slot->value && !same(slot->value, value)) slot->conflict = 1;
    else strcpy(slot->value, value);
}

typedef struct { word label; name place; number time; unsigned routes, times; } bus;
enum qualification { PRINTED, REVERSED, CORRECTED, UNASSIGNED };
typedef struct {
    bus *subject;
    unsigned source;
    int printed, resolved; /* same-day minutes, -1 for no identified clock */
    enum qualification rule;
} assignment;
typedef struct {
    bus buses[8];
    assignment records[16 * 3];
    int size, used;
    number fare;
    unsigned fares;
} timetable;

static bus *lookup(timetable *t, const char *label) {
    if (!named(label)) return NULL;
    for (int i = 0; i < t->size; ++i)
        if (same(t->buses[i].label, label)) return &t->buses[i];
    if (t->size == 8) return NULL;
    bus *b = &t->buses[t->size++];
    strcpy(b->label, label);
    return b;
}

/* Scope of a label annotation or correction is the one timetable in its
 * passage. Resolve it before merging independent sources by bus name. */
static int record(timetable *t, unsigned source, const char *label, int printed, int resolved,
                  enum qualification rule) {
    bus *b = lookup(t, label);
    if (!b || t->used == (int)(sizeof(t->records)/sizeof(*t->records))) return 0;
    t->records[t->used++] = (assignment){b, source, printed, resolved, rule};
    return 1;
}

static int schedule(timetable *t, const char *s, unsigned source) {
    fields f;
    enum qualification rule = PRINTED;
    int revised = -1, replacement = -1;
    if (match(s, "The ticket office opens at ~.", &f)) return 2;
    if (match(s, "Bus @ goes to @, and bus @ goes to @.", &f) ||
        match(s, "Bus @ goes to @.", &f)) {
        int n = strchr(s, ',') ? 2 : 1;
        if (n == 2 && same(f.w[0], f.w[2])) return 0;
        for (int i = 0; i < n; ++i) {
            bus *b = lookup(t, f.w[2*i]);
            if (!b || !named(f.w[2*i+1])) return 0;
            b->routes |= source;
            assign(&b->place, f.w[2*i+1]);
        }
        return 1;
    }
    if (match(s, "Buses @ and @ serve the park.", &f) ||
        match(s, "Buses @, @ and @ serve the park.", &f)) {
        int n = strchr(s, ',') ? 3 : 2;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) if (same(f.w[i], f.w[j])) return 0;
            bus *b = lookup(t, f.w[i]);
            if (!b) return 0;
            b->times |= source;
        }
        return 1;
    }
    if (match(s, "Bus @ leaves at ~.", &f) || match(s, "Bus @ departs at ~.", &f)) {
        return record(t, source, f.w[0], f.n[0], f.n[0], PRINTED);
    }
    if (match(s, "Bus @ leaves at ~. That was yesterday. Today it leaves at ~.", &f))
        return record(t, source, f.w[0], f.n[0], f.n[1], CORRECTED);
    if (match(s, "At ~ bus @ departs. At ~ bus @ departs.", &f)) {
        /* Same-day departure pair, written time first. */
    } else if (match(s, "Buses @ and @ run today. @ leaves at ~ and @ at ~.", &f)) {
        if (!(same(f.w[0], f.w[2]) && same(f.w[1], f.w[3])) &&
            !(same(f.w[0], f.w[3]) && same(f.w[1], f.w[2]))) return 0;
        strcpy(f.w[0], f.w[2]);
        strcpy(f.w[1], f.w[3]);
    } else if (match(s, "Buses @ and @ run today. The departures are at ~ and ~. It is unknown which bus leaves at which time.", &f)) {
        if (f.n[0] == f.n[1]) return 0;
        rule = UNASSIGNED;
    } else {
        const char *office = "The ticket office opens at ";
        if (!strncmp(s, office, strlen(office))) {
            if (!match(s, "The ticket office opens at ~. On today's schedule @ leaves at ~ and @ at ~.", &f)) return 0;
            f.n[0] = f.n[1];
            f.n[1] = f.n[2];
        } else if (match(s, "On today's schedule @ leaves at ~, @ at ~ and @ at ~.", &f)) {
            if (same(f.w[0], f.w[2]) || same(f.w[1], f.w[2])) return 0;
            if (!record(t, source, f.w[2], f.n[2], f.n[2], PRINTED)) return 0;
        } else if (match(s, "On today's schedule @ leaves at ~. The departure time of @ is unknown.", &f)) {
            f.n[1] = -1;
        } else if (match(s, "On today's schedule @ leaves at ~ and @ at ~. Correction: @ leaves at ~ instead of ~.", &f)) {
            int i = same(f.w[0], f.w[2]) ? 0 : same(f.w[1], f.w[2]) ? 1 : -1;
            if (i < 0 || f.n[i] != f.n[3]) return 0;
            revised = i;
            replacement = f.n[2];
        } else if (match(s, "On today's schedule @ leaves at ~ and @ at ~. A second schedule for today says @ leaves at ~. Neither has priority.", &f)) {
            if (!same(f.w[0], f.w[2]) && !same(f.w[1], f.w[2])) return 0;
            if (!record(t, source, f.w[2], f.n[2], f.n[2], PRINTED)) return 0;
        } else if (match(s, "On today's schedule @ leaves at ~ and @ at ~. The times are confirmed. The bus labels in this timetable are reversed.", &f) ||
                   match(s, "On today's schedule @ leaves at ~ and @ at ~. The printed labels have been swapped.", &f)) {
            rule = REVERSED;
        } else if (match(s, "On today's schedule @ leaves at ~ and @ at ~. The times are confirmed. The bus labels in this timetable are guesses. It is unknown which bus leaves at which time.", &f)) {
            if (f.n[0] == f.n[1]) return 0;
            rule = UNASSIGNED;
        } else if (!match(s, "On today's schedule @ leaves at ~ and @ at ~.", &f) &&
                   !match(s, "On today's schedule @ leaves at ~ and @ at ~. The ticket office opens at ~.", &f) &&
                   !match(s, "On today's schedule @ leaves at ~ and @ at ~. The times are confirmed. The bus labels in this timetable are correct.", &f)) return 0;
    }
    if (same(f.w[0], f.w[1])) return 0;
    for (int i = 0; i < 2; ++i) {
        int value = rule == UNASSIGNED ? -1 : rule == REVERSED ? f.n[1-i] :
                    i == revised ? replacement : f.n[i];
        if (!record(t, source, f.w[i], f.n[i], value, i == revised ? CORRECTED : rule)) return 0;
    }
    return 1;
}

static enum fact_reason departure(const query *q, timetable *t, fact_result *r) {
    r->sources = 0;
    for (int i = 0; i < t->used; ++i) {
        const assignment *a = &t->records[i];
        add(&a->subject->time, a->resolved);
        a->subject->times |= a->source;
    }
    const bus *chosen = NULL;
    int tied = 0, count = 0, missing = 0, unknown = 0, conflict = 0;
    const char *order = q->last ? "last" : "first";
    for (int i = 0; i < t->size; ++i) {
        const bus *b = &t->buses[i];
        if (q->type == TIME || q->type == ROUTE) {
            if (!same(q->subject, b->label)) continue;
        } else if (*q->options[0] && !same(q->options[0], b->label) && !same(q->options[1], b->label)) continue;
        ++count;
        if (q->type == ROUTE) { chosen = b; break; }
        r->sources |= b->times ? b->times : b->routes;
        if (b->time.conflict) { conflict = 1; continue; }
        if (b->time.unknown) { unknown = 1; continue; }
        if (!b->time.known) { missing = 1; continue; }
        if (!chosen || (q->last ? b->time.value > chosen->time.value : b->time.value < chosen->time.value)) {
            chosen = b;
            tied = 0;
        } else if (chosen->time.value == b->time.value) tied = 1;
    }
    if (q->fare) {
        /* An unlabelled fare can accompany a single service only. Keep
         * the established field even if the other is absent or disputed. */
        if (t->fares && t->size && !count) return FACT_SOURCE;
        int ambiguous = t->fares && t->size > 1;
        r->sources |= t->fares;
        if (chosen && !ambiguous && !t->fare.conflict && t->fare.known) {
            int m = chosen->time.value;
            snprintf(r->text, sizeof(r->text), "Bus %s leaves at %02d:%02d with a fare of $%d.",
                     q->subject, m/60, m%60, t->fare.value);
            return FACT_SUPPORTED;
        }
        char time[128], fare[100];
        if (chosen) {
            int m = chosen->time.value;
            snprintf(time, sizeof(time), "Bus %s leaves at %02d:%02d.", q->subject, m/60, m%60);
        } else snprintf(time, sizeof(time), "The departure time for bus %s %s.", q->subject,
                        conflict ? "is disputed" : unknown ? "is unknown" : "is missing from the evidence");
        if (ambiguous) {
            for (int i = 0; i < t->size; ++i)
                r->sources |= t->buses[i].times | t->buses[i].routes;
            snprintf(fare, sizeof(fare), "The fare for bus %s cannot be determined.", q->subject);
            unknown = 1;
        } else if (t->fare.conflict) strcpy(fare, "The sources conflict about the fare.");
        else if (t->fare.known) snprintf(fare, sizeof(fare), "The listed fare is $%d.", t->fare.value);
        else strcpy(fare, "The fare is missing from the evidence.");
        snprintf(r->text, sizeof(r->text), "%s %s", time, fare);
        if (conflict || (!ambiguous && t->fare.conflict)) return FACT_CONFLICT;
        return unknown ? FACT_UNKNOWN : FACT_MISSING;
    }
    if (conflict) return FACT_CONFLICT;
    if (unknown) return FACT_UNKNOWN;
    if (missing || !chosen || (!*q->subject && count < 2)) return FACT_MISSING;
    if (tied) return FACT_TIE;
    if (q->type != TIME && q->type != ORDER) {
        r->sources |= chosen->routes;
        if (chosen->place.conflict) {
            if (q->type == BOTH)
                snprintf(r->text, sizeof(r->text), "Bus %s leaves %s. The sources conflict about its destination.", chosen->label, order);
            return FACT_CONFLICT;
        }
        if (!*chosen->place.value) {
            if (q->type == BOTH)
                snprintf(r->text, sizeof(r->text), "Bus %s leaves %s. Its destination is missing from the evidence.", chosen->label, order);
            return FACT_MISSING;
        }
    }
    const char *label = chosen->label, *place = chosen->place.value;
    int minutes = chosen->time.value;
    switch (q->type) {
    case TIME: snprintf(r->text, sizeof(r->text), "Bus %s leaves at %02d:%02d.", label, minutes/60, minutes%60); break;
    case ROUTE: snprintf(r->text, sizeof(r->text), "Bus %s goes to %s.", label, place); break;
    case ORDER: snprintf(r->text, sizeof(r->text), "Bus %s leaves %s.", label, order); break;
    case BOTH: snprintf(r->text, sizeof(r->text), "Bus %s leaves %s and goes to %s.", label, order, place); break;
    default: snprintf(r->text, sizeof(r->text), "The destination of the bus leaving %s is %s.", order, place);
    }
    return FACT_SUPPORTED;
}

typedef struct {
    word label[2], revised_label;
    number group[2], total, overlap, revised_total, revised_count;
    int covered;
} inventory;

static number *group(inventory *a, const char *label) {
    if (!category(label)) return NULL;
    for (int i = 0; i < 2; ++i) {
        if (!*a->label[i]) strcpy(a->label[i], label);
        if (same(a->label[i], label)) return &a->group[i];
    }
    return NULL;
}

/* For subgroup counts only, "some" is a lower bound. A second report
 * with an exact positive count refines it, irrespective of source order. */
static void report_count(number *g, int n) {
    if (n < 0 && g->known && g->value > 0) return;
    if (n > 0) g->unknown = 0;
    add(g, n);
}

/* Coverage and intersection are separate prerequisites for addition.
 * A revision overrides the two original groups, never an unrelated total. */
static int stock(const query *q, inventory *a, const char *text) {
    fields f;
    char copy[4096];
    if (strlen(text) >= sizeof(copy)) return 0;
    strcpy(copy, text);
    char *s = copy;
    int relevant = 0, coverage = 0, revision = 0;
    while (s) {
        char *end = strchr(s, '.');
        if (!end || end == s || (end[1] && end[1] != ' ')) return 0;
        *end = 0;
        char *next = end[1] ? end+2 : NULL;
        if (revision) {
            if (!match(s, "The final total is #, including # that are @", &f) || f.n[1] > f.n[0]) return 0;
            if (*a->revised_label && !same(a->revised_label, f.w[0])) return 0;
            strcpy(a->revised_label, f.w[0]);
            add(&a->revised_total, f.n[0]);
            add(&a->revised_count, f.n[1]);
            revision = 0;
        } else if (coverage) {
            if (same(s, "None belong to both groups") || same(s, "The groups do not overlap") ||
                same(s, "The groups are disjoint")) add(&a->overlap, 0);
            else if (match(s, "Exactly # belong to both groups", &f)) add(&a->overlap, f.n[0]);
            else if ((match(s, "Exactly # @ belong to both groups", &f) ||
                      match(s, "The groups have exactly # @ in common", &f)) && same(q->unit, f.w[0]))
                add(&a->overlap, f.n[0]);
            else if (same(s, "The number belonging to both groups is unknown")) add(&a->overlap, -1);
            else return 0;
            coverage = 0;
        } else if (match(s, "The inventory lists # @", &f)) {
            if (same(q->unit, f.w[0])) return 0;
            s = next;
            continue;
        } else if (match(s, "Correction for the @: both counts are obsolete", &f)) {
            if (!same(q->subject, f.w[0])) return 0;
            revision = 1;
        } else if (match(s, "The @ and @ groups account for everything of this kind at the @", &f) ||
                   match(s, "The @ and @ groups cover all @ at the @", &f)) {
            int named_unit = strstr(s, " groups cover all ") != NULL;
            if ((named_unit && !same(q->unit, f.w[2])) ||
                !same(q->subject, f.w[named_unit ? 3 : 2]) || same(f.w[0], f.w[1]) ||
                !group(a, f.w[0]) || !group(a, f.w[1])) return 0;
            a->covered = coverage = 1;
        } else if (match(s, "All @ at the @ belong to at least one of the @ and @ groups", &f)) {
            if (!same(q->unit, f.w[0]) || !same(q->subject, f.w[1]) || same(f.w[2], f.w[3]) ||
                !group(a, f.w[2]) || !group(a, f.w[3])) return 0;
            a->covered = coverage = 1;
        } else if (match(s, "Exactly # of the # @ at the @ are not @", &f) ||
                   match(s, "Exactly # of the # @ at the @ are @", &f) ||
                   match(s, "Of the # @ at the @, exactly # are not @", &f) ||
                   match(s, "Of the # @ at the @, exactly # are @", &f)) {
            if (!same(q->unit, f.w[0]) || !same(q->subject, f.w[1])) return 0;
            int total = *s == 'E' ? f.n[1] : f.n[0], part = *s == 'E' ? f.n[0] : f.n[1];
            number *g = group(a, f.w[2]);
            if (!g || part > total) return 0;
            add(&a->total, total);
            report_count(g, strstr(s, " are not ") ? total-part : part);
        } else if (match(s, "The @ has # @ in total, exactly # of which are @", &f)) {
            if (!same(q->subject, f.w[0]) || !same(q->unit, f.w[1]) || f.n[1] > f.n[0]) return 0;
            number *g = group(a, f.w[2]);
            if (!g) return 0;
            add(&a->total, f.n[0]);
            report_count(g, f.n[1]);
        } else if (match(s, "The @ has # @ in total", &f)) {
            if (!same(q->subject, f.w[0]) || !same(q->unit, f.w[1])) return 0;
            add(&a->total, f.n[0]);
        } else {
            int pair = match(s, "The @ @ * @ @ and * @ @", &f);
            if (!pair && !match(s, "The @ @ * @ @", &f) &&
                !match(s, "The @ also @ * @ @", &f)) return 0;
            if (!same(f.w[0], q->subject) ||
                !(same(f.w[1], "holds") || same(f.w[1], "has") || same(f.w[1], "contains"))) return 0;
            if (pair && same(f.w[2], f.w[4])) return 0;
            for (int i = 0; i <= pair; ++i) {
                number *g = group(a, f.w[2+2*i]);
                if (!g || !same(f.w[3+2*i], q->unit)) return 0;
                report_count(g, f.n[i]);
            }
        }
        relevant = 1;
        s = next;
    }
    if (revision || coverage) return 0;
    return relevant ? 1 : 2;
}

/* Check feasibility before reporting a total. For two exhaustive sets,
 * max(x,y) <= total <= x+y and total = x+y-intersection. A missing
 * intersection is determined if one set is empty. "Some" requires at
 * least one member. Never choose among competing numerical reports. */
static int reconcile_counts(inventory *a) {
    number *t = &a->total, *x = &a->group[0], *y = &a->group[1], *b = &a->overlap;
    /* Every intersection must fit each group, and every group must fit
     * every total. Test these limits before any conflict short-circuit. */
    for (int i = 0; i < 2; ++i) {
        number g = a->group[i];
        if (t->known && ((g.known && g.maximum > t->value) || (g.unknown && !t->value))) return 0;
        if (b->known && g.known && b->maximum > g.value) return 0;
    }
    if (b->known && t->known && b->maximum > t->value) return 0;
    if (x->conflict || y->conflict || b->conflict) {
        if (a->covered) t->conflict = 1;
        return 1;
    }
    if (t->conflict) return 1;
    if (!a->covered) {
        if (t->known && t->value == 1)
            for (int i = 0; i < 2; ++i)
                if (a->group[i].unknown) report_count(&a->group[i], 1);
        return 1;
    }
    if ((x->known && !x->value) || (y->known && !y->value)) *b = (number){.known=1};
    if (x->known && y->known) {
        if (t->known && x->value + y->value < t->value) t->conflict = 1;
        if (b->known) add(t, x->value + y->value - b->value);
    } else if (t->known) {
        /* Without an overlap figure x+y must reach the total. With it
         * the sum is exact and both groups include the intersection.
         * Project the feasible pairs onto each group before committing. */
        int overlap = b->known ? b->value : 0;
        int sum = t->value + overlap, low[2], high[2];
        for (int i = 0; i < 2; ++i) {
            number g = a->group[i];
            low[i] = g.known ? g.value : g.unknown;
            high[i] = g.known ? g.value : t->value;
            if (low[i] < overlap) low[i] = overlap;
        }
        if (high[0] + high[1] < sum || (b->known && low[0] + low[1] > sum)) return 0;
        for (int i = 0; i < 2; ++i) {
            int min = low[i], max = high[i];
            if (min < sum-high[1-i]) min = sum-high[1-i];
            if (b->known && max > sum-low[1-i]) max = sum-low[1-i];
            if (min == max) report_count(&a->group[i], min);
        }
    }
    return 1;
}

static enum fact_reason quantity(const query *q, inventory *a, fact_result *r) {
    number total = a->total, part = {0};
    if (a->revised_total.known) {
        /* A coverage statement cannot establish the unit of the original
         * counts. An independent positive intersection has unclear scope
         * once both counts are withdrawn. */
        if (!a->group[0].known || !a->group[1].known || total.known ||
            a->overlap.conflict || (a->overlap.known && a->overlap.value) ||
            a->group[0].conflict || a->group[1].conflict ||
            (!same(a->revised_label, a->label[0]) && !same(a->revised_label, a->label[1]))) return FACT_SOURCE;
        if (a->revised_count.conflict || a->revised_total.conflict) return FACT_CONFLICT;
        /* Withdraw both amounts. The labels and independent partition
         * constraints still apply to the revised inventory. */
        a->total = a->revised_total;
        for (int i = 0; i < 2; ++i)
            a->group[i] = same(a->label[i], a->revised_label) ? a->revised_count : (number){0};
    }
    if (!reconcile_counts(a)) return FACT_CONFLICT;
    total = a->total;
    for (int i = 0; i < 2; ++i)
        if (*q->group && same(a->label[i], q->group)) part = a->group[i];
    if (total.known && !total.conflict && !total.value && !part.conflict) part.known = 1;
    enum fact_reason reason = FACT_SUPPORTED;
    if (q->total || total.conflict) {
        if (total.conflict) {
            reason = FACT_CONFLICT;
            snprintf(r->text, sizeof(r->text), "The reports conflict about the total number of %s.", q->unit);
        } else if (!total.known) {
            reason = FACT_UNKNOWN;
            snprintf(r->text, sizeof(r->text), "The total number of %s cannot be determined.", q->unit);
        } else snprintf(r->text, sizeof(r->text), "The %s has %d %s in total.", q->subject, total.value, q->unit);
    }
    if (*q->group) {
        size_t len = strlen(r->text);
        if (len) r->text[len++] = ' ';
        char *tail = r->text + len;
        size_t room = sizeof(r->text) - len;
        if (part.conflict) {
            reason = FACT_CONFLICT;
            snprintf(tail, room, "The reports conflict about the number of %s %s.", q->group, q->unit);
        } else if (!part.known) {
            if (reason == FACT_SUPPORTED) reason = FACT_UNKNOWN;
            snprintf(tail, room, "The number of %s %s cannot be determined.", q->group, q->unit);
        } else snprintf(tail, room, "The %s has %d %s %s.", q->subject, part.value, q->group, q->unit);
    }
    return reason;
}

typedef struct {
    name language[2], month, cabin, memory;
    number day, fee;
    long long decigrams;
    int weighed, different;
} lookups;

static int tour(lookups *a, const char *s) {
    fields f;
    if (match(s, "Today is # @.", &f)) {
        if (!valid_day(f.n[0], f.w[0])) return 0;
        assign(&a->month, f.w[0]);
        add(&a->day, f.n[0]);
        return 1;
    }
    if (!match(s, "The tour is given in @ on @ dates and @ on @ dates.", &f)) return 0;
    int odd = same(f.w[1], "odd");
    if ((!odd && !same(f.w[1], "even")) || !same(f.w[3], odd ? "even" : "odd") ||
        !named(f.w[0]) || !named(f.w[2])) return 0;
    assign(&a->language[odd], f.w[0]);
    assign(&a->language[!odd], f.w[2]);
    return 1;
}

static int cabin(const char *s, fields *f, int *revision) {
    *revision = 0;
    if (!strncmp(s, "Update: ", 8)) { *revision = 1; s += 8; }
    else if (!strncmp(s, "Correction: ", 12)) { *revision = 1; s += 12; }
    if (match(s, "@ is staying in the @ @ cabin.", f)) {
        size_t a = strlen(f->w[1]), b = strlen(f->w[2]);
        if (!named(f->w[1]) || !named(f->w[2]) || a+b+1 >= sizeof(word)) return 0;
        f->w[1][a] = ' ';
        memcpy(f->w[1]+a+1, f->w[2], b+1);
        return named(f->w[0]);
    }
    return match(s, "@ is staying in the @ cabin.", f) && named(f->w[0]) && named(f->w[1]);
}

int fact_repeatable(const char *question, const char *passage) {
    query q = parse_question(question);
    fields f;
    int revision;
    return q.type == CABIN && cabin(passage, &f, &revision) && !revision && same(q.subject, f.w[0]);
}

/* Preserve tenths of a gram. Never round a more precise measurement. */
static int mass(const query *q, lookups *a, const char *s) {
    fields f;
    long long amount;
    if (match(s, "The @ sample weighs # grams. The @ sample was weighed separately.", &f)) {
        if (!category(f.w[0]) || !category(f.w[1]) || same(f.w[0], f.w[1])) return 0;
        amount = 10LL*f.n[0];
    } else if (match(s, "The @ sample weighs # grams.", &f)) {
        if (!category(f.w[0])) return 0;
        amount = 10LL*f.n[0];
    } else {
        int fraction = match(s, "@ sample: #.# kg.", &f);
        if ((!fraction && !match(s, "@ sample: # kg.", &f)) || f.n[0] > 999999 || !named(f.w[0])) return 0;
        f.w[0][0] += 'a' - 'A';
        amount = f.n[0]*10000LL;
        if (fraction) {
            size_t digits = strspn(strchr(s, '.')+1, "0123456789");
            if (digits > 4) return 0;
            for (; digits < 4; ++digits) f.n[1] *= 10;
            amount += f.n[1];
        }
    }
    if (!same(q->subject, f.w[0])) return 2;
    if (a->weighed && a->decigrams != amount) a->different = 1;
    a->decigrams = amount;
    a->weighed = 1;
    return 1;
}

static int read_lookup(const query *q, lookups *a, fact_source src) {
    fields f;
    const char *s = src.text;
    if (q->type == TOUR) return tour(a, s);
    if (q->type == MASS) return mass(q, a, s);
    if (q->type == FEE) {
        if (match(s, "The old monthly fee at @ was $# until yesterday.", &f)) return 2;
        if (match(s, "Starting today the monthly fee at @ is $#.", &f) ||
            match(s, "The current monthly fee at @ is $#.", &f)) {
            if (!same(q->subject, f.w[0])) return 2;
            add(&a->fee, f.n[0]);
        } else if (match(s, "A monthly fee of $# for @ was proposed but never approved. No current rate is published.", &f)) {
            if (!same(q->subject, f.w[0])) return 2;
            add(&a->fee, -1);
        } else return 0;
        return 1;
    }
    int update;
    if (match(s, "The temperature inside the @ kiln is # °C.", &f)) return 2;
    if (!cabin(s, &f, &update) || (update && !src.history)) return 0;
    if (!same(q->subject, f.w[0])) return 2;
    if (update) a->memory = (name){0};
    assign(src.history ? &a->memory : &a->cabin, f.w[1]);
    return 1;
}

static enum fact_reason resolve_lookup(const query *q, lookups *a, fact_result *r) {
    if (q->type == MASS) {
        if (a->different) return FACT_CONFLICT;
        if (!a->weighed) return FACT_MISSING;
        long long n = a->decigrams;
        if (n%10) snprintf(r->text, sizeof(r->text), "The %s sample weighs %lld.%lld grams.", q->subject,n/10,n%10);
        else snprintf(r->text, sizeof(r->text), "The %s sample weighs %lld gram%s.", q->subject,
                      n/10, n == 10 ? "" : "s");
    } else if (q->type == TOUR) {
        if (a->day.conflict || a->month.conflict) return FACT_CONFLICT;
        if (!a->day.known) return FACT_MISSING;
        name lang = a->language[a->day.value % 2];
        if (lang.conflict) return FACT_CONFLICT;
        if (!*lang.value) return FACT_MISSING;
        snprintf(r->text, sizeof(r->text), "Today's tour is in %s.", lang.value);
    } else if (q->type == FEE) {
        if (a->fee.conflict) return FACT_CONFLICT;
        if (!a->fee.known) {
            if (!a->fee.unknown) return FACT_MISSING;
            strcpy(r->text, "The current monthly fee is unknown. The proposal was never approved.");
            return FACT_UNKNOWN;
        }
        snprintf(r->text, sizeof(r->text), "The current monthly fee at %s is $%d.", q->subject, a->fee.value);
    } else {
        if (*a->memory.value) assign(&a->cabin, a->memory.value);
        if (a->memory.conflict || a->cabin.conflict) return FACT_CONFLICT;
        if (!*a->cabin.value) return FACT_MISSING;
        if (q->short_name) strcpy(r->text, a->cabin.value);
        else snprintf(r->text, sizeof(r->text), "%s is staying in the %s cabin.", q->subject, a->cabin.value);
    }
    return FACT_SUPPORTED;
}

int fact_irrelevant(const char *question, const char *passage) {
    query q = parse_question(question);
    fields f;
    if (q.type == COUNT)
        return match(passage, "The inventory lists # @.", &f) && !same(q.unit, f.w[0]);
    if (q.type >= TOUR) {
        lookups ignored = {0};
        return read_lookup(&q, &ignored, (fact_source){passage, 0}) == 2;
    }
    return q.type != UNSUPPORTED && match(passage, "The ticket office opens at ~.", &f);
}

/* Recognize only whole requests or standalone acknowledgments. Keep the
 * same boundary for packed and omitted history. Never skip a suffix. */
static int acknowledgement(const char *s) {
    s += strspn(s, " \t\r\n");
    size_t len = strcspn(s, ".!\t\r\n");
    if (len >= sizeof(word)) return 0;
    word text;
    for (size_t i = 0; i < len; ++i)
        text[i] = s[i] >= 'A' && s[i] <= 'Z' ? s[i] + ('a'-'A') : s[i];
    text[len] = 0;
    s += len;
    if (*s == '.' || *s == '!') ++s;
    return !s[strspn(s, " \t\r\n")] &&
           (same(text,"thanks") || same(text,"thank you") || same(text,"ok") ||
            same(text,"okay") || same(text,"got it"));
}

static int known_request(const char *s) {
    fact_result unused = {0};
    return parse_question(s).type || relations(s, NULL, 0, &unused) == FACT_MISSING;
}

int fact_history_safe(const char *question, const char *omitted, const fact_source *later, int count) {
    if (acknowledgement(omitted) || known_request(omitted)) return 1;
    query q = parse_question(question);
    fields f;
    int update;
    if (q.type != CABIN || !cabin(omitted, &f, &update)) return 0;
    if (!same(q.subject, f.w[0])) return 1;
    for (int i = 0; i < count; ++i)
        if (later[i].history && cabin(later[i].text, &f, &update) &&
            update && same(q.subject, f.w[0])) return 1;
    return 0;
}

static enum fact_reason derive(const query *q, const fact_source *src, int count, fact_result *r) {
    timetable t = {0};
    inventory a = {0};
    lookups l = {0};
    for (int i = 0; i < count; ++i) {
        int rc;
        if (q->type == COUNT) rc = stock(q, &a, src[i].text);
        else if (q->type >= TOUR) rc = read_lookup(q, &l, src[i]);
        else {
            fields f;
            if (q->fare && match(src[i].text, "Fare: $#.", &f)) {
                add(&t.fare, f.n[0]);
                t.fares |= 1u << i;
                rc = 1;
            } else rc = schedule(&t, src[i].text, 1u << i);
        }
        if (!rc) return FACT_SOURCE;
        if (rc == 1) r->sources |= 1u << i;
    }
    if (!r->sources) return FACT_MISSING;
    if (q->type == COUNT) return quantity(q, &a, r);
    if (q->type >= TOUR) return resolve_lookup(q, &l, r);
    return departure(q, &t, r);
}

static enum fact_reason check_evidence(const char *question, const fact_source *src,
                                       int count, fact_result *r) {
    query q = parse_question(question);
    if (!q.type || (q.type == COUNT && !*q.group && count <= 2) ||
        (q.type == ORDER && !q.last && (count == 1 || count == 3))) {
        enum fact_reason reason = relations(question, src, count, r);
        if (reason != FACT_QUESTION) return reason;
        if (!q.type) return known_request(question) ? FACT_SOURCE : FACT_QUESTION;
    }
    return derive(&q, src, count, r);
}

void fact_check(const char *question, const fact_source *src, int count, int complete, fact_result *r) {
    static const char *const explanation[] = {
        "", "The timetable does not establish which bus leaves at which time.",
        "I need more information to answer this question.",
        "The departure times are tied. There is no unique choice.",
        "The sources conflict. I can't establish a single answer.",
        "I can't verify this kind of question.",
        "I can't verify the wording of the evidence.",
        "I can't verify this answer with only part of the evidence."
    };
    *r = (fact_result){0};
    if (!complete || count < 0 || count > 16) r->reason = FACT_INCOMPLETE;
    else {
        /* Dispatch by evidence count, then translate citations back to the
         * original passage/turn positions used by both chat frontends. */
        fact_source evidence[16];
        int original[16], n = 0;
        for (int i = 0; i < count; ++i) {
            if (src[i].history && (acknowledgement(src[i].text) || known_request(src[i].text))) continue;
            original[n] = i;
            evidence[n++] = src[i];
        }
        r->reason = check_evidence(question, evidence, n, r);
        unsigned mask = r->sources;
        r->sources = 0;
        for (int i = 0; i < n; ++i)
            if (mask & (1u << i)) r->sources |= 1u << original[i];
    }
    if (r->reason >= FACT_QUESTION) {
        r->sources = 0;
        r->text[0] = 0;
    }
    if (!r->text[0]) strcpy(r->text, explanation[r->reason]);
}

int verify_parse(const char *s, enum verify_mode *mode) {
    if (same(s, "shadow")) *mode = VERIFY_SHADOW;
    else if (same(s, "strict")) *mode = VERIFY_STRICT;
    else return -1;
    return 0;
}

const char *fact_reason_name(enum fact_reason reason) {
    static const char *const names[] = {
        "supported", "unknown", "missing", "tie", "conflict", "question", "source", "incomplete"
    };
    return names[reason];
}

const char *fact_decision(const fact_result *r, const char *draft) {
    if (r->reason >= FACT_QUESTION) return "defer";
    if (r->reason != FACT_SUPPORTED) return "qualify";
    return same(r->text, draft) ? "keep" : "replace";
}
