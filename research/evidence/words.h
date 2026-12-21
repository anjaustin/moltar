#ifndef MOLTAR_EVIDENCE_WORDS_H
#define MOLTAR_EVIDENCE_WORDS_H
#include "moltar_evidence.h"
#include <string.h>

/* Small English measurement vocabulary. A compatible unit is one feature,
 * not sufficient evidence that the measurement belongs to this subject. */
enum quantity { NONE, TEMPERATURE, PRICE, DURATION, MASS, DISTANCE, COUNT };

typedef struct { const char *p; size_t n; } word;

/* English word boundaries must be independent of the embedding app's locale. */
static int digit(char c) { return c >= '0' && c <= '9'; }
static char lower(char c) { return c >= 'A' && c <= 'Z' ? (char)(c + 'a' - 'A') : c; }
static int letter(char c) { return lower(c) >= 'a' && lower(c) <= 'z'; }

static int equal(word a, word b) {
    if (a.n != b.n) return 0;
    for (size_t i = 0; i < a.n; ++i)
        if (lower(a.p[i]) != lower(b.p[i])) return 0;
    return 1;
}

static int next_word(const char **at, const char *end, word *w) {
    const char *p = *at;
    while (p < end && !letter(*p) && !digit(*p)) ++p;
    if (p == end) return 0;
    const char *start = p;
    int numeric = digit(*p);
    while (p < end && (numeric ? digit(*p) : letter(*p))) ++p;
    *at = p;
    *w = (word){start, (size_t)(p-start)};
    return 1;
}

static int among(word w, const char *list) {
    while (*list) {
        size_t n = strcspn(list, " ");
        if (equal(w, (word){list, n})) return 1;
        list += n;
        if (*list) ++list;
    }
    return 0;
}

static word stem(word w) {
    if (w.n > 3 && lower(w.p[w.n-1]) == 's' && lower(w.p[w.n-2]) != 's') --w.n;
    return w;
}

static enum quantity unit(word w) {
    if (among(w, "celsius")) return TEMPERATURE;
    w = stem(w);
    if (among(w, "degree fahrenheit kelvin")) return TEMPERATURE;
    if (among(w, "dollar euro pound usd cent gbp eur")) return PRICE;
    if (among(w, "second minute hour day week month year min hr")) return DURATION;
    if (among(w, "kg gram kilogram tonne ton lb mg")) return MASS;
    if (among(w, "km meter metre mile kilometer kilometre foot feet cm mm")) return DISTANCE;
    return NONE;
}

typedef struct {
    word terms[MEV_MAX_MATCHES];
    int n, past;
    enum quantity type;
} request;

static request parse_question(const char *s) {
    request q = {0};
    const char *end = s + strcspn(s, "?");
    int after_many = 0, much = 0, how = 0, what = 0;
    word w;
    while (next_word(&s, end, &w)) {
        if (among(w, "how")) how = 1;
        if (among(w, "what which")) what = 1;
        if (among(w, "much")) much = 1;
        if (among(w, "previously originally former before earlier used")) q.past = 1;
        /* A unit elsewhere in the sentence ("Which day ...?") does not
         * necessarily mean the question asks for a measured quantity. */
        enum quantity type = after_many ? unit(w) : NONE;
        if (after_many && !type) q.type = COUNT;
        after_many = how && among(w, "many");
        if (among(w, "temperature") || (how && among(w, "hot cold"))) type = TEMPERATURE;
        if (among(w, "price cost fee fare")) type = PRICE;
        if (among(w, "weight heavy weigh weighs mass")) type = MASS;
        if (among(w, "duration") || (how && among(w, "long time"))) type = DURATION;
        if (among(w, "distance far length tall high")) type = DISTANCE;
        if (among(w, "number count")) type = COUNT;
        if (type && !q.type) q.type = type;
        if (type || unit(w) || among(w, "a an the and or how what which when where many much does did do "
                             "is are was were be it has have its to of by from in on at for can "
                             "will my our now current currently previously originally former before "
                             "earlier used please tell me s each per")) continue;
        if (q.n == MEV_MAX_MATCHES) return (request){0};
        q.terms[q.n++] = stem(w);
    }
    if (how && much && !q.type) q.type = PRICE;
    if (!(how || what) || !q.n) q.type = NONE;
    return q;
}

static inline int contains(const char *s, const char *end, const char *needle) {
    /* Limit each scan to this sentence, even on a long multi-sentence input. */
    size_t n = strlen(needle);
    while ((size_t)(end - s) >= n) {
        if (*s == *needle && !memcmp(s, needle, n)) return 1;
        ++s;
    }
    return 0;
}

static const char *sentence_end(const char *s) {
    while (*s && !strchr("\r\n!?;", *s) && !(*s == '.' && !digit(s[1]))) ++s;
    return s;
}
#endif
