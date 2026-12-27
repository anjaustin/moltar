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

static int degree_letter(const char *start, word w) {
    if (!among(w, "c f")) return 0;
    const char *p = w.p;
    while (p > start && (p[-1] == ' ' || p[-1] == '\t')) --p;
    return p - start >= 2 && !memcmp(p - 2, "°", 2);
}

/* Expand abbreviations only in unit requests, never in subject names. */
static word instruction_word(word w) {
    if (among(w, "k")) return (word){"kelvin", 6};
    if (among(w, "s sec secs")) return (word){"second", 6};
    if (among(w, "h")) return (word){"hr", 2};
    if (among(w, "g")) return (word){"gram", 4};
    if (among(w, "milligram milligrams")) return (word){"mg", 2};
    if (among(w, "ft")) return (word){"foot", 4};
    if (among(w, "m")) return (word){"meter", 5};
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
        default: return 0;
    }
}

/* The scorer discards word order, auxiliaries and prepositions. For counts
 * preserve the surface roles instead: one integer replaces the interrogative
 * phrase. Only a few explicit constructions move that phrase elsewhere. */
enum { CLAIM_WORDS = MEV_MAX_MATCHES + 8 };

static int count_tokens(const char *s, const char *end, word *out, int *number) {
    int n = 0;
    while (s < end) {
        if (*s == ' ' || *s == '\t') { ++s; continue; }
        if (n == CLAIM_WORDS || (!letter(*s) && !digit(*s))) return 0;
        if (digit(*s)) {
            if (!number || *number >= 0) return 0;
            *number = n;
        }
        if (!next_word(&s, end, out+n)) return 0;
        if (s != end && *s != ' ' && *s != '\t') return 0;
        if (among(out[n], "no not never unknown false withdrawn incorrect unverified")) return 0;
        ++n;
    }
    return n;
}

static int same_words(const word *a, const word *b, int n) {
    for (int i = 0; i < n; ++i)
        if (!equal(a[i], b[i])) return 0;
    return 1;
}

static int count_claim(const char *question, int past, const char *s, const char *end) {
    word head[CLAIM_WORDS], d[CLAIM_WORDS];
    int n = count_tokens(question, question + strcspn(question, "?"), head, NULL);
    int many = n >= 3 && among(head[0], "how") && among(head[1], "many");
    if (!many && !(n >= 6 && among(head[0], "what") && among(head[1], "is") &&
                   among(head[2], "the") && among(head[3], "count number") && among(head[4], "of")))
        return 0;
    word *q = head + (many ? 2 : 5);
    n -= (int)(q - head);
    const char *p = s;
    word prefix;
    if (!past && next_word(&p, end, &prefix) && prefix.p == s && p < end &&
        ((among(prefix, "correction") && *p == ':') ||
         (among(prefix, "currently now") && *p == ','))) s = p + 1;
    int at = -1, m = count_tokens(s, end, d, &at);
    if (m < 2 || at < 0) return 0;

    for (int i = 1; i < n; ++i) {
        if (!among(q[i], "do does did")) continue;
        /* Object question: "How many X do Y train?" -> "Y train N X".
         * Recognize possession explicitly; don't guess verb inflections. */
        if (!many || i + 2 >= n || m != n || at != n - i - 1 ||
            !same_words(q, d + at + 1, i) || !same_words(q+i+1, d, at-1)) return 0;
        if (among(q[n-1], "have")) {
            if (among(q[i], "did")) return among(d[at-1], "had");
            return among(d[at-1], among(q[i], "does") ? "has contains includes" : "have contain include");
        }
        return among(q[i], "do") && equal(q[n-1], d[at-1]);
    }
    /* Subject questions preserve the entire predicate, including passive
     * voice, modifiers and tense. A number on the object cannot pass. */
    if (many && !at && m == n+1 && same_words(q, d+1, n)) return 1;

    /* Inventory: bind the counted phrase and its container separately.
     * "There are N X in Y" and "Y contains N X" have different word order. */
    int items = 1;
    while (items < n && !among(q[items], "are were in on")) ++items;
    if (items == n && many && n > 1) return 0;
    int k = items;
    if (k < n && among(q[k], "are were")) {
        ++k;
        if (k < n && among(q[k], "there")) ++k;
    }
    if (k < n && (!among(q[k], "in on") || k+1 == n)) return 0;
    if (at == 2 && among(d[0], "there") && among(d[1], past ? "were" : "are") &&
        m == 3 + items + n-k && same_words(q, d+3, items) && same_words(q+k, d+3+items, n-k))
        return 1;
    if (past || k == n || at + 1 + items != m || !same_words(q, d+at+1, items)) return 0;
    int owner = n-k-1;
    if (at <= owner || !same_words(q+k+1, d, owner)) return 0;
    if (at == owner+1)
        return among(d[owner], "has have includes include") ||
               (among(q[k], "in") && among(d[owner], "contains contain"));
    return at == owner+3 && among(d[owner], "is are") && among(d[owner+1], "equipped") &&
           among(d[owner+2], "with");
}

/* Match the complete subject span, including intervening function words.
 * The feature terms can be out of order: the guard restores e.g. "day" in
 * "day pass" and subject labels dropped as articles by the tokenizer. */
static int has_phrase(const char *s, const char *end, const word *phrase, int n) {
    word w;
    while (next_word(&s, end, &w)) {
        if (!equal(w, phrase[0])) continue;
        const char *p = s;
        int i = 1;
        while (i < n && next_word(&p, end, &w) && equal(w, phrase[i])) ++i;
        if (i == n) return 1;
    }
    return 0;
}

static int take_word(const char **s, const char *end, const char *options) {
    const char *p = *s;
    word w;
    if (!next_word(&p, end, &w) || !among(w, options)) return 0;
    *s = p;
    return 1;
}

/* Keep the relation on both sides: weight on or in a crate is not the
 * crate's own mass. The scoring tokenizer drops these prepositions. */
static int mass_claim(const char *question, const char *s, const char *end, const word *phrase, int n) {
    const char *first = phrase[0].p;
    const char *relation = NULL;
    word w;
    while (next_word(&question, first, &w)) {
        if (!among(w, "weight mass")) continue;
        if (take_word(&question, first, "on")) relation = "on";
        else if (take_word(&question, first, "in")) relation = "in";
        else if (!take_word(&question, first, "of")) return 0;
        take_word(&question, first, "the a an");
        if (next_word(&question, first, &w)) return 0;
        break;
    }
    take_word(&s, end, "correction currently now updated latest previously originally formerly");
    take_word(&s, end, "a an the");
    take_word(&s, end, "recorded");
    int property = take_word(&s, end, "mass weight");
    if (relation && !property) return 0;
    if (property) {
        if (!take_word(&s, end, relation ? relation : "of")) return 0;
        take_word(&s, end, "a an the");
    }
    for (int i = 0; i < n; ++i)
        if (!next_word(&s, end, &w) || !equal(w, phrase[i])) return 0;
    take_word(&s, end, "currently now previously");
    if (!property && take_word(&s, end, "has have")) {
        take_word(&s, end, "a");
        if (!take_word(&s, end, "mass weight") || !take_word(&s, end, "of")) return 0;
    } else if (!take_word(&s, end, property ? "is was" : "weigh weighs is are was were")) return 0;
    if (!next_word(&s, end, &w) || !digit(*w.p)) return 0;
    if (end-s >= 2 && *s == '.' && digit(s[1])) {
        ++s;
        while (s < end && digit(*s)) ++s;
    }
    return next_word(&s, end, &w) && unit(w) == MASS && !next_word(&s, end, &w);
}

static int subject_matches(const request *q, const char *question, const char *s, const char *end) {
    const char *first = NULL, *last = NULL;
    for (int i = 0; i < q->n; ++i) {
        word w = q->terms[i];
        if (optional_term(q->type, w)) continue;
        if (!first || w.p < first) first = w.p;
        if (!last || w.p > last) last = w.p;
    }
    if (!first) return 0;
    const char *stop = last;
    while (letter(*stop) || digit(*stop)) ++stop;
    word phrase[CLAIM_WORDS], w;
    int symmetric = 0;
    if (q->type == DISTANCE) {
        while (next_word(&question, first, &w))
            if (among(w, "far distance")) symmetric = 1;
    }
    int n = 0, from = -1;
    while (next_word(&first, stop, &w)) {
        if (n == CLAIM_WORDS) return 0;
        if (symmetric && among(w, "from")) from = n;
        phrase[n++] = w;
    }
    if (q->type == MASS) return n && mass_claim(question, s, end, phrase, n);
    if (from < 0) return has_phrase(s, end, phrase, n);
    /* Distance between two endpoints is symmetric. Keep each endpoint
     * intact and require one on either side of "from". */
    const char *p = s;
    while (next_word(&p, end, &w)) {
        if (!among(w, "from")) continue;
        int b = from + 1;
        if (b < n && among(phrase[b], "the a an")) ++b;
        if (!from || b == n) return 0;
        return (has_phrase(s, w.p, phrase, from) && has_phrase(p, end, phrase+b, n-b)) ||
               (has_phrase(s, w.p, phrase+b, n-b) && has_phrase(p, end, phrase, from));
    }
    return 0;
}

/* The fitted vectors discard most of a passage, including later sentences.
 * Accept a small language of simple, single-measurement statements. */
static int simple_claim(const request *q, const char *question, int vertical, word requested, const char *s) {
    const char *start = s + strspn(s, " \t");
    const char *end = sentence_end(s);
    if (*end && (*end != '.' || end[1 + strspn(end+1, " \t\r\n")])) return 0;
    if (q->type == COUNT) return count_claim(question, q->past, start, end);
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
    int numbers = 0, past = 0, current = 0, height = 0, subject = 0;
    int matched[MEV_MAX_MATCHES] = {0};
    word w;
    while (next_word(&s, end, &w)) {
        if (digit(w.p[0])) {
            if (++numbers > 1) return 0;
            if (end-s >= 2 && *s == '.' && digit(s[1])) {
                do { ++s; } while (s < end && digit(*s));
            }
            continue;
        }
        if (among(w, "no not never unknown false withdrawn incorrect unverified")) return 0;
        if (among(w, "was were previously originally formerly earlier prior")) { past = 1; continue; }
        if (among(w, "correction currently now updated latest")) { current = 1; continue; }
        enum quantity kind = unit(w);
        if (kind == q->type || (degrees && degree_letter(start, w))) {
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
        /* "Correction: A tank ..." has an article, unlike "tank A". */
        if (among(w, "a") && (!subject || *w.p == 'a')) continue;
        int hit = 0;
        for (int i = 0; i < q->n; ++i) {
            if (equal(term, q->terms[i])) hit = matched[i] = 1;
        }
        if (hit) { subject = 1; continue; }
        if (among(w, "an the is are at of in on has have there")) continue;
        if (q->type == TEMPERATURE && among(term, "temperature kept set maintain to run")) continue;
        if (q->type == PRICE && among(term, "cost price fee fare sell for listed priced")) continue;
        if (q->type == MASS && among(term, "weigh weight mass recorded")) continue;
        if (q->type == DURATION && among(term, "take last duration for require")) continue;
        if (q->type == DISTANCE && among(term, "length distance measure span long from")) continue;
        return 0;
    }
    if (!measured.n || (requested.n && !equal(requested, measured))) return 0;
    if (numbers != 1 || past != q->past || (past && current) || height != vertical) return 0;
    int hits = 0;
    for (int i = 0; i < q->n; ++i) {
        if (optional_term(q->type, q->terms[i])) continue;
        if (matched[i]) ++hits;
        else return 0;
    }
    return hits > 0 && subject_matches(q, question, start, end);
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
    int vertical = 0, unit_follows = 0;
    const char *cursor = question, *stop = question + strlen(question);
    const char *unit_at = NULL;
    word raw, requested = {0};
    /* A formatting instruction can also request a conversion. Reject
     * unknown non-ASCII symbols in this small English price grammar. */
    for (const char *p = question; *p; ++p) {
        if (*p != '$' && (unsigned char)*p < 128) continue;
        word symbol;
        int bytes = currency_symbol(p, &symbol);
        if (!bytes && q.type != PRICE) {
            if (!mark || p < mark) continue;
            if (q.type != TEMPERATURE || strncmp(p, "°", 2)) return MEV_ABSTAIN;
            ++p;
            continue;
        }
        if (!bytes || q.type != PRICE || requested.n) return MEV_ABSTAIN;
        requested = symbol;
        p += bytes - 1;
    }
    while (next_word(&cursor, stop, &raw)) {
        /* Instructions can constrain the unit but never contribute subject
         * words, tense or geometry ("return a number or UNKNOWN"). */
        int suffix = mark && raw.p > mark;
        int unit_context = suffix || unit_follows;
        unit_follows = among(raw, "in degree degrees");
        word token = unit_context ? instruction_word(raw) : raw;
        if (!suffix) {
            if (among(token, "and or")) return MEV_ABSTAIN;
            if (q.type == DISTANCE) vertical |= among(token, "tall high height");
            if (among(token, "was were did")) q.past = 1;
            /* Restore fare direction and standalone capital labels dropped
             * by the feature tokenizer, even for a single endpoint. */
            if ((q.type == PRICE && among(raw, "from to")) ||
                (token.n == 1 && (*raw.p == 'A' || *raw.p == 'S') &&
                 raw.p > q.terms[0].p && raw.p[-1] != '\'')) {
                if (q.n == MEV_MAX_MATCHES) return MEV_ABSTAIN;
                q.terms[q.n++] = raw;
            }
        }
        enum quantity type = unit(token);
        if ((unit_context && among(raw, "c f")) || degree_letter(question, raw))
            type = TEMPERATURE;
        /* Do not silently discard an unrecognized unit or qualifier. */
        if (suffix && !type && !among(token,
            "a an the answer reply return give report provide respond use please in with it only "
            "as just one single number numeric value confirmed digits words alone or otherwise "
            "say unknown if missing conflicting isn t stated")) return MEV_ABSTAIN;
        if (type && type != q.type) {
            if (unit_context) return MEV_ABSTAIN;
            /* A unit can qualify the subject, as in "day pass". Require it
             * to match before the value, just like the other subject words. */
            if (q.n == MEV_MAX_MATCHES) return MEV_ABSTAIN;
            q.terms[q.n++] = stem(token);
        } else if (type && !among(stem(token), "degree")) {
            if (requested.n) return MEV_ABSTAIN;
            requested = canonical_unit(token);
            unit_at = raw.p;
        }
    }
    /* The fitted tokenizer keeps some unit abbreviations as subject words.
     * Remove just that occurrence, e.g. the second C in "tank C in °C". */
    int n = 0;
    for (int i = 0; i < q.n; ++i)
        if (q.terms[i].p != unit_at) q.terms[n++] = q.terms[i];
    q.n = n;
    if (!simple_claim(&q, question, vertical, requested, passages[best])) return MEV_ABSTAIN;
    /* A second high score, another simple claim even at low confidence,
     * or a separate retraction precludes picking one text by rank alone. */
    for (size_t i = 0; i < count; ++i) {
        const char *s = passages[i];
        if (i == best || !strcmp(s, passages[best])) continue;
        size_t unused;
        if (mev_decide(profile, margins+i, 1, &unused) == MEV_SELECT ||
            simple_claim(&q, question, vertical, requested, s)) return MEV_ABSTAIN;
        const char *end = s + strlen(s);
        word w;
        while (next_word(&s, end, &w))
            if (among(w, "withdrawn retracted retraction rescinded invalidated incorrect false"))
                return MEV_ABSTAIN;
    }
    *selected = best;
    return MEV_SELECT;
}
