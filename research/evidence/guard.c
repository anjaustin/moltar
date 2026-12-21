#include "moltar_evidence.h"
#include "text.h"
#include "words.h"

/* These checks are separate from the frozen feature extraction. Preserve
 * explicit unit requests without trying to convert the reported number. */
static word canonical_unit(word w) {
    if (among(w, "c celsius")) return (word){"c", 1};
    if (among(w, "f fahrenheit")) return (word){"f", 1};
    w = stem(w);
    if (among(w, "dollar usd")) return (word){"usd", 3};
    if (among(w, "euro eur")) return (word){"eur", 3};
    if (among(w, "pound gbp")) return (word){"gbp", 3};
    if (among(w, "kilogram kg")) return (word){"kg", 2};
    if (among(w, "hour hr")) return (word){"hr", 2};
    if (among(w, "minute min")) return (word){"min", 3};
    if (among(w, "meter metre")) return (word){"m", 1};
    if (among(w, "kilometer kilometre km")) return (word){"km", 2};
    if (among(w, "foot feet")) return (word){"foot", 4};
    return w;
}

/* The fitted word tokenizer skips punctuation. Interpret currency symbols
 * identically on both sides of the guard, without changing those features. */
static int currency_symbol(const char *p, word *unit) {
    if (*p == '$') { *unit = (word){"usd", 3}; return 1; }
    if (!strncmp(p, "£", 2)) { *unit = (word){"gbp", 3}; return 2; }
    if (!strncmp(p, "€", 3)) { *unit = (word){"eur", 3}; return 3; }
    return 0;
}

static int optional_term(enum quantity type, word term) {
    switch (type) {
        case TEMPERATURE: return among(term, "maintain kept set");
        case DURATION: return among(term, "take last needed require");
        case DISTANCE: return among(term, "span measure");
        case COUNT: return among(term, "there");
        default: return 0;
    }
}

/* The fitted vectors discard most of a passage, including later sentences.
 * Accept a small language of simple, single-measurement statements. */
static int simple_claim(const request *q, int vertical, word requested, const char *s) {
    const char *end = sentence_end(s);
    if (*end && (*end != '.' || end[1 + strspn(end+1, " \t\r\n")])) return 0;
    /* The lexical tokenizer skips punctuation. Do not let that turn
     * inequalities, approximations or fractions into exact values. */
    word measured = {0};
    int degrees = 0;
    for (const char *p = s; p < end; ++p) {
        if (letter(*p) || digit(*p) || strchr(" \t,:", *p)) continue;
        if (*p == '.' && p > s && digit(p[-1]) && digit(p[1])) continue;
        if ((*p == '+' || (*p == '-' && q->type == TEMPERATURE)) && digit(p[1])) continue;
        if (!strncmp(p, "°", 2) && !degrees && q->type == TEMPERATURE) {
            degrees = 1;
            ++p;
            continue;
        }
        if (measured.n || q->type != PRICE) return 0;
        int bytes = currency_symbol(p, &measured);
        if (!bytes) return 0;
        p += bytes - 1;
    }
    int numbers = 0, past = 0, current = 0, height = 0;
    int matched[MEV_MAX_MATCHES] = {0};
    word w;
    while (next_word(&s, end, &w)) {
        if (digit(w.p[0])) {
            if (++numbers > 1) return 0;
            if (end-s >= 2 && *s == '.' && digit(s[1])) {
                if (q->type == COUNT) return 0;
                do { ++s; } while (s < end && digit(*s));
            }
            if (q->type == COUNT) {
                const char *next = s;
                word noun;
                if (!next_word(&next, end, &noun) || !equal(stem(noun), q->terms[0])) return 0;
            }
            continue;
        }
        if (among(w, "no not never unknown false withdrawn incorrect unverified")) return 0;
        if (among(w, "was were previously originally formerly earlier prior")) { past = 1; continue; }
        if (among(w, "correction currently now updated latest")) { current = 1; continue; }
        enum quantity kind = unit(w);
        if (kind == q->type || (degrees && among(w, "c f"))) {
            if (among(stem(w), "degree")) continue; /* Angles also have degrees. */
            if (measured.n || among(stem(w), "pound")) return 0;
            measured = canonical_unit(w);
            continue;
        }
        if (kind && numbers) return 0;
        word term = stem(w);
        if (q->type == DISTANCE && among(term, "height high tall rise")) {
            if (!vertical) return 0;
            height = 1;
            continue;
        }
        if (vertical && among(term, "length distance long from span")) return 0;
        int hit = 0;
        for (int i = 0; i < q->n; ++i) {
            if (equal(term, q->terms[i])) hit = matched[i] = 1;
        }
        if (hit || among(w, "a an the is are at of in on has have there")) continue;
        if (q->type == TEMPERATURE && among(term, "temperature kept set maintain to run")) continue;
        if (q->type == PRICE && among(term, "cost price fee fare sell for to listed priced")) continue;
        if (q->type == MASS && among(term, "weigh weight mass recorded")) continue;
        if (q->type == DURATION && among(term, "take last duration for require")) continue;
        if (q->type == DISTANCE && among(term, "length distance measure span long from")) continue;
        if (q->type == COUNT && among(term, "contain include equipped with")) continue;
        return 0;
    }
    if (q->type != COUNT && (!measured.n || (requested.n && !equal(requested, measured)))) return 0;
    if (numbers != 1 || past != q->past || (past && current) || height != vertical) return 0;
    int hits = 0;
    for (int i = 0; i < q->n; ++i) {
        if (optional_term(q->type, q->terms[i])) continue;
        if (q->type == TEMPERATURE && requested.n == 1 && equal(q->terms[i], requested)) continue;
        if (matched[i]) ++hits;
        else return 0;
    }
    return hits > 0;
}

int mev_decide_guarded(int profile, const char *question, const char *const *passages,
                       const int32_t *margins, size_t count, size_t *selected) {
    if (!selected || !passages || !mev_valid_text(question)) return MEV_ERROR;
    size_t best;
    int action = mev_decide(profile, margins, count, &best);
    if (action == MEV_ERROR) return action;
    for (size_t i = 0; i < count; ++i)
        if (!mev_valid_text(passages[i])) return MEV_ERROR;
    const char *mark = strchr(question, '?');
    request q = parse_question(question);
    if (!q.type || (mark && strchr(mark+1, '?'))) return MEV_BYPASS;
    if (action != MEV_SELECT) return action;
    int vertical = 0;
    const char *cursor = question, *stop = mark ? mark : question + strlen(question);
    word token, requested = {0};
    if (q.type == PRICE) {
        /* A formatting instruction can also request a conversion. Reject
         * unknown non-ASCII symbols in this small English price grammar. */
        for (const char *p = question; *p; ++p) {
            if (*p != '$' && (unsigned char)*p < 128) continue;
            if (requested.n) return MEV_ABSTAIN;
            int bytes = currency_symbol(p, &requested);
            if (!bytes) return MEV_ABSTAIN;
            p += bytes - 1;
        }
        if (mark) {
            const char *suffix = mark + 1, *end = suffix + strlen(suffix);
            while (next_word(&suffix, end, &token)) {
                if (unit(token) != PRICE) continue;
                if (requested.n) return MEV_ABSTAIN;
                requested = canonical_unit(token);
            }
        }
    }
    while (next_word(&cursor, stop, &token)) {
        if (among(token, "and or")) return MEV_ABSTAIN;
        if (q.type == DISTANCE) vertical |= among(token, "tall high height");
        if (among(token, "was were did")) q.past = 1;
        enum quantity type = unit(token);
        if (type && type != q.type) {
            /* A unit can qualify the subject, as in "day pass". Require it
             * to match before the value, just like the other subject words. */
            if (q.n == MEV_MAX_MATCHES) return MEV_ABSTAIN;
            q.terms[q.n++] = stem(token);
        } else if ((type && !among(stem(token), "degree")) ||
                   (q.type == TEMPERATURE && among(token, "c f") &&
                    token.p - question >= 2 && !memcmp(token.p - 2, "°", 2))) {
            if (requested.n) return MEV_ABSTAIN;
            requested = canonical_unit(token);
        }
    }
    if (!simple_claim(&q, vertical, requested, passages[best])) return MEV_ABSTAIN;
    /* A second high score, another simple claim even at low confidence,
     * or a separate retraction precludes picking one text by rank alone. */
    for (size_t i = 0; i < count; ++i) {
        const char *s = passages[i];
        if (i == best || !strcmp(s, passages[best])) continue;
        size_t unused;
        if (mev_decide(profile, margins+i, 1, &unused) == MEV_SELECT ||
            simple_claim(&q, vertical, requested, s)) return MEV_ABSTAIN;
        const char *end = s + strlen(s);
        word w;
        while (next_word(&s, end, &w))
            if (among(w, "withdrawn retracted retraction rescinded invalidated incorrect false"))
                return MEV_ABSTAIN;
    }
    *selected = best;
    return MEV_SELECT;
}
