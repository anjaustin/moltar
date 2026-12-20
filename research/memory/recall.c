#include "recall.h"
#include <ctype.h>
#include <math.h>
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

void recall_index(session_t *s, unsigned id) {
    if (!s->turns[id].valid || (s->topo[id].flags & LCVDB_FLAG_DELETED)) return;
    const char *p = s->turns[id].user;
    uint64_t key;
    while ((p = next_term(p, &key))) {
        term_t *t = find(s->terms, s->capacity, key);
        if (!t->key) { t->key = key; ++s->used; }
        t->matches[id/64] |= UINT64_C(1) << (id%64);
    }
}

int recall_rank(const session_t *s, const char *input, int ids[MAX_HISTORY], int *matched) {
    *matched = 0;
    int n = (int)s->db.node_count;
    if (!n) return 0;
    uint64_t terms[(MAX_USER_BYTES+1)/2];
    int used = 0;
    uint64_t key;
    const char *p = input;
    for (;;) {
        while (*p && !word((unsigned char)*p)) ++p;
        const char *start = p;
        if (!(p = next_term(p, &key))) break;
        if (function_word(start, p)) continue;
        if (used == (int)(sizeof(terms)/sizeof(*terms))) return -1;
        terms[used++] = key;
    }
    qsort(terms, used, sizeof(*terms), compare_key);
    double scores[MAX_TURNS] = {0};
    const term_t *matches[(MAX_USER_BYTES+1)/2];
    int match_count = 0;
    for (int i = 0; i < used; ++i) {
        if (i && terms[i] == terms[i-1]) continue;
        const term_t *t = find(s->terms, s->capacity, terms[i]);
        if (!t->key) continue;
        int df = 0;
        for (int j = 0; j < MAX_TURNS/64; ++j) df += __builtin_popcountll(t->matches[j]);
        if (df == n && n > 1) continue;
        matches[match_count++] = t;
        double weight = n == 1 ? 1 : log((double)n / df);
        for (int j = 0; j < MAX_TURNS/64; ++j) {
            for (uint64_t bits = t->matches[j]; bits; bits &= bits-1)
                scores[j*64 + __builtin_ctzll(bits)] += weight;
        }
    }
    int8_t query[LCVDB_VEC_DIM];
    recall_vector(input, query);
    int count = 0;
    while (count < MAX_HISTORY) {
        int best = -1, similarity = INT32_MIN;
        for (int id = n-1; id >= 0; --id) {
            if (scores[id] <= 0 || !s->turns[id].valid ||
                (s->topo[id].flags & LCVDB_FLAG_DELETED)) continue;
            int dot = lcvdb_dot_i8(query, s->vecs[id].vector);
            if (best < 0 || scores[id] > scores[best] ||
                (scores[id] == scores[best] && dot > similarity)) {
                best = id;
                similarity = dot;
            }
        }
        if (best < 0) break;
        ids[count++] = best;
        double best_score = scores[best];
        scores[best] = 0;
        /* Keep equally specific matches and independent subjects, but skip
         * turns matching a strict subset of the best turn's query terms. */
        if (match_count > 1) {
            uint64_t other[MAX_TURNS/64] = {0};
            for (int i = 0; i < match_count; ++i) {
                const uint64_t *bits = matches[i]->matches;
                if ((bits[best/64] >> (best%64)) & 1) continue;
                for (int j = 0; j < MAX_TURNS/64; ++j) other[j] |= bits[j];
            }
            for (int id = 0; id < n; ++id)
                if (scores[id] < best_score && !((other[id/64] >> (id%64)) & 1))
                    scores[id] = 0;
        }
    }
    /* A follow-up with no distinguishing terms still has conversational context. */
    *matched = count;
    if (!count) {
        for (int id = n-1; id >= 0; --id) {
            if (!s->turns[id].valid || (s->topo[id].flags & LCVDB_FLAG_DELETED)) continue;
            ids[count++] = id;
            break;
        }
    }
    return count;
}
