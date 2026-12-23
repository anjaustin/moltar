/* Private to facts.c. Chronology exists within one passage. Ranking two
 * independent documents cannot establish which movement happened last. */
typedef struct {
    word id, place;
    int owner; /* Index plus one, or zero for a stationary object. */
} location;

static int locate(location *items, const char *id) {
    for (int i = 0; i < 24; ++i) {
        if (!*items[i].id) strcpy(items[i].id, id);
        if (same(items[i].id, id)) return i+1;
    }
    return 0;
}

static int motion_question(const char *s, fields *f) {
    if (match(s, "Where is @?", f) && named(f->w[0])) return 1;
    if (match(s, "Where is the @?", f) && category(f->w[0])) return 2;
    if (match(s, "Is @ in the @?", f) && named(f->w[0]) && category(f->w[1])) return 3;
    return 0;
}

static const char *after_words(const char *s, const char *const *prefix) {
    for (; *prefix; ++prefix) {
        size_t n = strlen(*prefix);
        if (!strncmp(s, *prefix, n)) return s+n;
    }
    return NULL;
}

static int take_id(const char **p, word id) {
    const char *s = *p;
    while (letter(**p)) ++*p;
    size_t n = (size_t)(*p-s);
    if (!n || n >= sizeof(word) || **p != ' ') return 0;
    memcpy(id,s,n);
    id[n] = 0;
    ++*p;
    return 1;
}

static enum fact_reason movement(const fields *q, int kind, const char *story, fact_result *r) {
    static const char *const connect[] = {"Then ", "After that ", "Afterwards ", "Following that ", NULL};
    static const char *const move[] = {"went to the ", "went back to the ", "travelled to the ",
        "traveled to the ", "moved to the ", "journeyed to the ", "walked to the ", "returned to the ", NULL};
    static const char *const pick[] = {"got the ", "picked up the ", "grabbed the ", "took the ", NULL};
    static const char *const drop[] = {"left the ", "put down the ", "dropped the ", "discarded the ", NULL};
    location people[24] = {0}, items[24] = {0};
    int one = 0, two = 0;
    for (const char *p = story; *p;) {
        const char *next = strchr(p,'.');
        if (!next || next-p >= 256 || (next[1] && (next[1] != ' ' || !next[2]))) return FACT_SOURCE;
        char sentence[256];
        memcpy(sentence,p,(size_t)(next-p));
        sentence[next-p] = 0;
        p = next[1] ? next+2 : next+1;
        const char *s = after_words(sentence,connect);
        word who;
        if (s) {
            if (!one || !take_id(&s,who)) return FACT_SOURCE;
            if (two ? !same(who,"they") : (!same(who,"she") && !same(who,"he"))) return FACT_SOURCE;
        } else {
            s = sentence;
            if (!take_id(&s,who) || !named(who) || !(one = locate(people,who))) return FACT_SOURCE;
            two = 0;
            if (!strncmp(s,"and ",4)) {
                s += 4;
                if (!take_id(&s,who) || !named(who) || !(two = locate(people,who)) || two == one)
                    return FACT_SOURCE;
            }
        }
        const char *to = after_words(s,move);
        fields f;
        if (to) {
            if (!match(to,"@",&f) || !category(f.w[0])) return FACT_SOURCE;
            strcpy(people[one-1].place,f.w[0]);
            if (two) strcpy(people[two-1].place,f.w[0]);
            continue;
        }
        const char *object = after_words(s,pick);
        int pickup = object != NULL;
        if (!object) object = after_words(s,drop);
        if (two || !object || (!match(object,"@",&f) && !match(object,"@ there",&f)) ||
            !category(f.w[0])) return FACT_SOURCE;
        int id = locate(items,f.w[0]);
        if (!id) return FACT_SOURCE;
        location *item = &items[id-1], *person = &people[one-1];
        if (item->owner && item->owner != one) return FACT_CONFLICT;
        if (pickup) {
            if (item->owner || (*item->place && *person->place && !same(item->place,person->place)))
                return FACT_CONFLICT;
            item->owner = one;
            item->place[0] = 0;
        } else {
            if (!item->owner) return FACT_SOURCE;
            strcpy(item->place,person->place);
            item->owner = 0;
        }
    }
    location *pool = kind == 2 ? items : people;
    for (int i = 0; i < 24; i++) {
        if (!same(pool[i].id,q->w[0])) continue;
        const char *room = pool[i].owner ? people[pool[i].owner-1].place : pool[i].place;
        if (!*room) return FACT_MISSING;
        strcpy(r->text,kind == 3 ? (same(room,q->w[1]) ? "yes" : "no") : room);
        return FACT_SUPPORTED;
    }
    return FACT_MISSING;
}
