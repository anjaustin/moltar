#include "recall.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

_Static_assert(MAX_TURNS % 64 == 0, "one complete bit set per term");

/* ASCII case folding, keeping non-ASCII UTF-8 bytes in words. The small
 * signed feature vector breaks ties; term overlap drives ranking. */
static int word(unsigned char c) { return c >= 128 || isalnum(c); }

static const char *next_term(const char *text, uint64_t *key) {
    const unsigned char *p = (const unsigned char *)text;
    while (*p && !word(*p)) ++p;
    if (!*p) return NULL;
    const unsigned char *start = p;
    while (word(*p)) ++p;
    const unsigned char *end = p;
    /* A small plural/third-person fold for English: flies -> fly, lives -> live. */
    int ies = p-start > 4 && !strncasecmp((const char *)p-3, "ies", 3);
    if (ies) end -= 3;
    else if (p-start > 3 && tolower(p[-1]) == 's' && !strchr("sui", tolower(p[-2]))) --end;
    *key = UINT64_C(14695981039346656037);
    for (; start < end; ++start)
        *key = (*key ^ tolower(*start)) * UINT64_C(1099511628211);
    if (ies) *key = (*key ^ 'y') * UINT64_C(1099511628211);
    if (!*key) *key = 1;
    return (const char *)p;
}

void recall_vector(const char *text, int8_t out[LCVDB_VEC_DIM]) {
    int sums[LCVDB_VEC_DIM] = {0};
    uint64_t key;
    while ((text = next_term(text, &key)))
        sums[key % LCVDB_VEC_DIM] += key >> 63 ? 1 : -1;
    double norm = 0;
    for (int i = 0; i < LCVDB_VEC_DIM; ++i) norm += (double)sums[i] * sums[i];
    double scale = norm ? 127.0 / sqrt(norm) : 0;
    for (int i = 0; i < LCVDB_VEC_DIM; ++i) out[i] = (int8_t)lround(sums[i] * scale);
}

typedef struct recall_term {
    uint64_t key;
    uint64_t matches[MAX_TURNS / 64];
} term_t;

static int compare_key(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static term_t *find(term_t *table, size_t capacity, uint64_t key) {
    size_t i = key & (capacity-1);
    while (table[i].key && table[i].key != key) i = (i+1) & (capacity-1);
    return &table[i];
}

/* Function words otherwise retrieve unrelated questions and instructions
 * such as "answer in one word". Keep these terms in the original text. */
static int function_word(const char *start, const char *end) {
    static const char *const words[] = {
        "a", "an", "and", "are", "at", "did", "do", "does", "for", "has", "how",
        "i", "in", "is", "it", "my", "of", "on", "or", "our", "s", "the", "to",
        "was", "were", "what", "when", "where", "which", "who", "whose", "why", "with"
    };
    size_t len = (size_t)(end - start);
    if (len > 5) return 0;
    for (size_t i = 0; i < sizeof(words)/sizeof(words[0]); ++i)
        if (tolower((unsigned char)*start) == words[i][0] && strlen(words[i]) == len &&
            !strncasecmp(start, words[i], len)) return 1;
    return 0;
}

size_t recall_bytes(const session_t *s) { return s->capacity * sizeof(term_t); }

int recall_reserve(session_t *s, const char *text) {
    size_t need = s->used, capacity = s->capacity ? s->capacity : 16;
    uint64_t key;
    while ((text = next_term(text, &key))) ++need;
    while (need > capacity * 3 / 4) capacity *= 2;
    if (capacity == s->capacity) return 0;
    term_t *table = calloc(capacity, sizeof(*table));
    if (!table) return -1;
    for (size_t i = 0; i < s->capacity; ++i) {
        term_t *old = &s->terms[i];
        if (old->key) *find(table, capacity, old->key) = *old;
    }
    free(s->terms);
    s->terms = table;
    s->capacity = capacity;
    return 0;
}

static const char *revision(const char *text) {
    text += strspn(text, " \t\r\n");
    if (!strncasecmp(text, "update:", 7)) return text + 7;
    if (!strncasecmp(text, "correction:", 11)) return text + 11;
    return NULL;
}

/* An explicit reply such as "Correction: Its name is ..." may omit the
 * subject entirely. Use adjacency only for the same literal question. */
static int direct_correction(const char *p) {
    p += strspn(p, " \t\r\n");
    static const char *const pronouns[] = {"it", "its", "he", "his", "she", "her", "they", "their"};
    for (size_t i = 0; i < sizeof(pronouns)/sizeof(*pronouns); ++i) {
        size_t n = strlen(pronouns[i]);
        if (!strncasecmp(p, pronouns[i], n) && isspace((unsigned char)p[n])) return 1;
    }
    return 0;
}

void recall_index(session_t *s, unsigned id) {
    turn_t *turn = &s->turns[id];
    if (!turn->valid || (s->topo[id].flags & LCVDB_FLAG_DELETED)) return;
    const char *p = turn->user, *edit = revision(p);
    turn->kind = strchr(p, '?') ? QUESTION : !edit ? STATEMENT :
                 direct_correction(edit) ? DIRECT_CORRECTION : REVISION;
    uint64_t key;
    while ((p = next_term(p, &key))) {
        term_t *t = find(s->terms, s->capacity, key);
        if (!t->key) { t->key = key; ++s->used; }
        t->matches[id/64] |= UINT64_C(1) << (id%64);
    }
}

/* Be conservative about replacing statements. Require a
 * repeated statement with at most one changed word after a shared topic.
 * E.g. a change to the blue bike needn't affect the red bike. */
static int replaces(const char *update, const char *older) {
    const char *previous = revision(older);
    if (previous) older = previous;
    int subject = 0, changes = 0;
    for (;;) {
        while (*update && !word((unsigned char)*update)) ++update;
        const char *start = update;
        uint64_t a, b;
        update = next_term(update, &a);
        older = next_term(older, &b);
        if (!update || !older) return !update && !older && subject;
        if (a != b) {
            if (!subject || ++changes > 1) return 0;
        } else if (changes) {
            /* "The office door is red" and "The office wall is red"
             * differ in the subject, despite sharing a topic and value. */
            size_t n = (size_t)(update-start);
            static const char *const predicates[] = {"is", "are", "was", "were", "has", "have"};
            for (size_t i = 0; i < sizeof(predicates)/sizeof(*predicates); ++i)
                if (strlen(predicates[i]) == n && !strncasecmp(start, predicates[i], n)) return 0;
        } else if (!function_word(start, update)) subject = 1;
    }
}

static int historical(const char *input) {
    uint64_t key;
    while (input && *input && *input != '?') {
        if (!word((unsigned char)*input)) { ++input; continue; }
        const char *start = input;
        input = next_term(input, &key);
        size_t len = (size_t)(input-start);
        static const char *const words[] = {
            "previous", "previously", "former", "original", "originally", "before", "used"
        };
        for (size_t i = 0; i < sizeof(words)/sizeof(*words); ++i)
            if (len == strlen(words[i]) && !strncasecmp(start, words[i], len)) return 1;
    }
    return 0;
}

static int eligible(const session_t *s, int id) {
    const turn_t *t = &s->turns[id];
    if (!t->valid || (s->topo[id].flags & LCVDB_FLAG_DELETED)) return 0;
    /* Even an ordinary lexical match must not promote a pronoun referring
     * to one of several questions to a fact about the first one. */
    if (t->kind == DIRECT_CORRECTION && id && s->turns[id-1].kind == QUESTION) {
        const char *mark = strchr(s->turns[id-1].user, '?');
        if (mark && strchr(mark+1, '?')) return 0;
    }
    return 1;
}

typedef struct {
    const char *subject, *candidate;
    size_t length, candidate_len;
    enum { NAME_CURRENT, NAME_PREVIOUS, NAME_ORIGINAL } when;
} name_request;

static const char name_letters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

static int missing_name(const char *value) {
    static const char *const markers[] = {
        "unknown.", "none.", "missing.", "unspecified.", "unconfirmed.", "unnamed.",
        "unavailable.", "undecided.", "pending.", "tbd.", "tba.", "withheld.", "redacted."
    };
    for (size_t i = 0; i < sizeof(markers)/sizeof(*markers); ++i)
        if (!strcasecmp(value, markers[i])) return 1;
    return 0;
}

static int name_question(const char *input, name_request *q) {
    const char *p = input;
    int ask = !strncasecmp(p, "what was ", 9);
    int past = ask || !strncasecmp(p, "was ", 4);
    if (!past && strncasecmp(p, "is ", 3)) return 0;
    p += ask ? 9 : past ? 4 : 3;
    q->subject = p;
    if (!strncasecmp(p, "my ", 3)) p += 3;
    else if (!strncasecmp(p, "our ", 4) || !strncasecmp(p, "the ", 4)) p += 4;
    else return 0;
    size_t n = strspn(p, name_letters);
    if (!n || n > 32 || p[n] != ' ') return 0;
    p += n;
    q->length = (size_t)(p - q->subject);
    if (past) {
        if (!strncasecmp(p, " originally", 11)) q->when = NAME_ORIGINAL;
        else if (!strncasecmp(p, " previously", 11)) q->when = NAME_PREVIOUS;
        else return 0;
        p += 11;
    }
    if (ask) return !strcasecmp(p, " called?") || !strcasecmp(p, " named?");
    if (!strncasecmp(p, " named ", 7)) p += 7;
    else if (!strncasecmp(p, " called ", 8)) p += 8;
    else return 0;
    q->candidate = p;
    q->candidate_len = strspn(p, name_letters);
    return q->candidate_len && q->candidate_len <= 32 && !strcmp(p+q->candidate_len, "?");
}

/* The word that distinguishes an old name in a search is often absent
 * from "What was ... previously called?". Track changes to one literal
 * subject. Only the user can supply a value. */
int recall_name(const session_t *s, const char *input, char *note, size_t capacity) {
    name_request q = {0};
    if (!name_question(input, &q)) return -1;
    const char *noun = strchr(q.subject, ' ') + 1;
    size_t noun_len = q.length - (size_t)(noun - q.subject);
    struct record { int id; const char *value; } first = {-1, NULL}, previous = first, current = first;
    for (int i = 0; i < (int)s->db.node_count; ++i) {
        const turn_t *t = &s->turns[i];
        if (!t->valid || (s->topo[i].flags & LCVDB_FLAG_DELETED)) continue;
        if (t->kind == QUESTION) {
            /* A question mark can also follow an assertion or correction. */
            const char *mark = strchr(t->user, '?');
            if (!mark || mark[1] || revision(t->user) || strpbrk(t->user, ".!\n")) return -1;
            continue;
        }
        const char *edit = revision(t->user);
        const char *line = edit ? edit : t->user;
        line += strspn(line, " \t\r\n");
        if (direct_correction(line)) return -1;
        if (strncasecmp(line, q.subject, q.length) || line[q.length] != ' ') {
            /* An unbound edit, or a mention with a different determiner,
             * could be a rename or a denial. */
            if (edit) return -1;
            for (const char *p = line; *p; ++p)
                if ((p == line || !word((unsigned char)p[-1])) && !strncasecmp(p, noun, noun_len) &&
                    !word((unsigned char)p[noun_len])) return -1;
            continue;
        }
        if (edit && !current.value) return -1;
        line += q.length;
        if (strncasecmp(line, " is named ", 10)) return -1;
        const char *value = line + 10;
        size_t len = strspn(value, name_letters);
        if (!len || len > 32 || strcmp(value+len, ".") || missing_name(value)) return -1;
        if (current.value && strcasecmp(value, current.value)) {
            if (!edit) return -1;  /* Two unqualified statements disagree. */
            previous = current;
        }
        current = (struct record){i, value};
        if (!first.value) first = current;
    }
    if (!previous.value) return -1;
    struct record selected = q.when == NAME_ORIGINAL ? first : q.when == NAME_PREVIOUS ? previous : current;
    const char *answer = "";
    if (q.candidate) {
        int same = strlen(selected.value) == q.candidate_len+1 &&
                   !strncasecmp(q.candidate, selected.value, q.candidate_len);
        /* "Previously" could also mean any of several former names. */
        if (!same && q.when == NAME_PREVIOUS && first.id != previous.id) return -1;
        answer = same ? "Yes. " : "No. ";
    }
    const char *label = q.when == NAME_ORIGINAL ? "original" : q.when == NAME_PREVIOUS ? "previous" : "current";
    int used = snprintf(note, capacity, "%sThe %s name on record %s %s", answer, label,
                        q.when == NAME_CURRENT ? "is" : "was", selected.value);
    return used > 0 && (size_t)used < capacity ? selected.id : -1;
}

#define MAX_TERMS ((MAX_USER_BYTES+1)/2)

static int query_terms(const char *input, const char *mark, uint64_t terms[MAX_TERMS]) {
    int used = 0;
    uint64_t key;
    const char *p = input;
    /* Do not retrieve an unrelated fact about a "word" because the user
     * requested a one-word reply. Keep multi-question messages intact. */
    for (;;) {
        while (*p && !word((unsigned char)*p)) ++p;
        if (mark && p > mark) break;
        const char *start = p;
        if (!(p = next_term(p, &key))) break;
        if (function_word(start, p)) continue;
        if (used == MAX_TERMS) return -1;
        terms[used++] = key;
    }
    qsort(terms, used, sizeof(*terms), compare_key);
    return used;
}

int recall_rank(const session_t *s, const char *input, int ids[MAX_HISTORY], int *matched) {
    *matched = 0;
    int n = (int)s->db.node_count;
    if (!n) return 0;
    uint64_t terms[MAX_TERMS];
    const char *mark = strchr(input, '?');
    if (mark && strchr(mark+1, '?')) mark = NULL;
    int used = query_terms(input, mark, terms);
    if (used < 0) return -1;
    double scores[MAX_TURNS] = {0};
    const term_t *matches[MAX_TERMS];
    int match_count = 0, common = 0;
    for (int i = 0; i < used; ++i) {
        if (i && terms[i] == terms[i-1]) continue;
        const term_t *t = find(s->terms, s->capacity, terms[i]);
        if (!t->key) continue;
        int df = 0;
        for (int j = 0; j < MAX_TURNS/64; ++j) df += __builtin_popcountll(t->matches[j]);
        if (df == n && n > 1) { common = 1; continue; }
        matches[match_count++] = t;
        double weight = n == 1 ? 1 : log((double)n / df);
        for (int j = 0; j < MAX_TURNS/64; ++j) {
            for (uint64_t bits = t->matches[j]; bits; bits &= bits-1)
                scores[j*64 + __builtin_ctzll(bits)] += weight;
        }
    }
    /* Keep the score and its matching terms together for subset pruning.
     * An old value may be the only distinguishing search term. Transfer
     * its relevance to the live statement, even across a chain of edits. */
    int origin[MAX_TURNS];
    for (int id = 0; id < n; ++id) origin[id] = id;
    if (!historical(input)) {
        for (int id = 1; id < n; ++id) {
            if (s->turns[id].kind < REVISION || !eligible(s, id)) continue;
            const char *edit = revision(s->turns[id].user);
            int direct = s->turns[id].kind == DIRECT_CORRECTION;
            for (int j = direct ? id-1 : 0; j < id; ++j) {
                if (!scores[j] || s->turns[j].kind == QUESTION || !eligible(s, j) ||
                    (direct != (s->turns[j].kind == DIRECT_CORRECTION)) ||
                    !replaces(edit, s->turns[j].user)) continue;
                if (scores[id] < scores[j]) {
                    scores[id] = scores[j];
                    origin[id] = origin[j];
                }
                scores[j] = 0;
            }
        }
    }
    /* A shared topic has zero IDF. Remember the latest statement in case
     * only the questions have distinguishing terms. */
    int latest = -1;
    if (common) {
        for (int id = n-1; id >= 0; --id) {
            if (!eligible(s, id) || s->turns[id].kind == QUESTION) continue;
            latest = id;
            break;
        }
    }
    /* An earlier question often matches every word, including instructions
     * about answer format. Prefer user statements before subset pruning.
     * Keep questions available when they are the only matching context. */
    int candidates[MAX_TURNS], available = 0, statements = 0;
    for (int id = n-1; id >= 0; --id) {
        const turn_t *t = &s->turns[id];
        if (!scores[id] && t->kind != DIRECT_CORRECTION) continue;
        if (!eligible(s, id)) continue;
        if (t->kind == DIRECT_CORRECTION && mark && !statements && id && id >= latest &&
            s->turns[id-1].kind == QUESTION && s->turns[id-1].valid &&
            !(s->topo[id-1].flags & LCVDB_FLAG_DELETED) &&
            !strcasecmp(s->turns[id-1].user, input)) {
            ids[0] = id;
            *matched = 1;
            return 1;
        }
        if (!scores[id]) continue;
        if (t->kind != QUESTION) {
            if (!statements) available = 0;  /* Drop the newer questions. */
            statements = 1;
        } else if (statements) continue;
        candidates[available++] = id;
    }
    if (!statements && latest >= 0) {
        ids[0] = latest;
        *matched = 1;
        return 1;
    }
    int8_t query[LCVDB_VEC_DIM];
    recall_vector(input, query);
    int count = 0;
    while (count < MAX_HISTORY) {
        int best = -1, similarity = INT32_MIN;
        for (int i = 0; i < available; ++i) {
            int id = candidates[i];
            if (scores[id] <= 0) continue;
            int dot = lcvdb_dot_i8(query, s->vecs[id].vector);
            if (best < 0 || scores[id] > scores[best] ||
                (scores[id] == scores[best] &&
                 s->turns[best].kind < REVISION && (s->turns[id].kind >= REVISION || dot > similarity))) {
                best = id;
                similarity = dot;
            }
        }
        if (best < 0) break;
        ids[count++] = best;
        double best_score = scores[best];
        scores[best] = 0;
        /* Skip strict subsets. */
        if (match_count > 1) {
            uint64_t other[MAX_TURNS/64] = {0};
            int source = origin[best];
            for (int i = 0; i < match_count; ++i) {
                const uint64_t *bits = matches[i]->matches;
                if ((bits[source/64] >> (source%64)) & 1) continue;
                for (int j = 0; j < MAX_TURNS/64; ++j) other[j] |= bits[j];
            }
            for (int i = 0; i < available; ++i) {
                int id = candidates[i], from = origin[id];
                if (!scores[id] || ((other[from/64] >> (from%64)) & 1)) continue;
                if (scores[id] < best_score) scores[id] = 0;
            }
        }
    }
    /* A follow-up with no distinguishing terms still has conversational context. */
    *matched = count;
    if (!count) {
        for (int id = n-1; id >= 0; --id) {
            if (!eligible(s, id)) continue;
            ids[count++] = id;
            break;
        }
    }
    return count;
}
