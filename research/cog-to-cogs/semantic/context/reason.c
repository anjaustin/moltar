#include "context.h"

question parse(const char *s) {
    question q={0};
    int is_bridge=!strncmp(s,"Bridge ",7);
    if (is_bridge || !strncmp(s,"Game ",5)) {
        s+=is_bridge ? 7 : 5;
        size_t n=strcspn(s,":");
        if (!n || n>=ID_SIZE || strncmp(s+n,": ",2)) return (question){0};
        memcpy(q.scope,s,n);
        if (!identifier(q.scope)) return (question){0};
        s+=n+2;
    }
    if (is_bridge) {
        if (!strcmp(s,"Did the last inspection pass?")) q.op=INSPECTION;
        if (!strcmp(s,"Is there current clearance?")) q.op=CLEARANCE;
        return q;
    }
    if (!strcmp(s,"Were any field goals made?")) {
        q.op=AT_LEAST;
        q.limit=1;
    } else if (!strncmp(s,"Were at least ",14)) {
        s+=14;
        size_t n=strspn(s,"0123456789");
        if (!n || n>3 || *s=='0' || strcmp(s+n," field goals made?")) return (question){0};
        q.op=AT_LEAST;
        while (n--) q.limit=10*q.limit+(*s++-'0');
    } else {
        query old=interpret(s);
        if (old.op<=RANGE) q.op=old.op;
    }
    return q;
}

static int named(const entry *e, unsigned j, question q) {
    if (!*q.scope) return 1;
    char name[ID_SIZE];
    scope_name(e,j,name);
    return !strcmp(q.scope,name);
}

/* Reconsider only changes to a premise. Unqualified questions also
 * depend on the absence of a second game. The inspection result does
 * not depend on whether an earthquake occurred after the inspection. */
int relevant(const journal *s, unsigned index, question q) {
    proof p=s->items[index].saved;
    const char *id=s->items[p.source].id;
    for (unsigned i=index+1; i<s->count; ++i) {
        const entry *e=s->items+i;
        if (strcmp(id,e->id)) continue;
        for (unsigned j=0; j<e->count; j=boundary(e,j)) {
            unsigned k=e->rows[j].kind;
            if (k==OPAQUE) return 1;
            if (game_header(k)==bridge(q) || !named(e,j,q)) continue;
            if (k!=PAINT && !(k==QUAKE && q.op==INSPECTION)) return 1;
        }
    }
    return 0;
}

static const char *resolve(const journal *s, const char *id, question q, proof *p) {
    char chosen[ID_SIZE]={0};
    for (unsigned i=s->count; i--;) {
        const entry *e=s->items+i;
        if (strcmp(id,e->id) || e->format==CLAIM) continue;
        if (!p->through) p->through=e->revision;
        for (unsigned j=0; j<e->count; j=boundary(e,j)) {
            unsigned k=e->rows[j].kind;
            if (k==OPAQUE) {
                p->source=i;
                p->head=j;
                return "unreadable";
            }
            if (game_header(k)==bridge(q) || !named(e,j,q)) continue;
            if (k==PAINT || (k==QUAKE && q.op==INSPECTION)) continue;
            if (*chosen) {
                char name[ID_SIZE];
                scope_name(e,j,name);
                if (strcmp(chosen,name)) {
                    p->source=UINT32_MAX;
                    return "choose_game";
                }
                continue;
            }
            p->source=i;
            p->head=j;
            if (*q.scope || e->format==SINGLE) return NULL;
            scope_name(e,j,chosen);
        }
    }
    return *chosen ? NULL : "absent";
}

typedef struct {
    int value;
    uint64_t mask;
} candidate;

/* Reuse the frozen arithmetic. The mask is in source row coordinates. */
static candidate evaluate(const entry *e, unsigned head, unsigned op, uint64_t eligible) {
    fact events[MAX_FACTS];
    unsigned n=0, end=boundary(e,head);
    for (unsigned i=head+1; i<end; ++i)
        if (eligible&bit(i)) events[n++]=(fact){.state=MADE,.value=e->rows[i].value};
    int value=calculate(op,events,n);
    uint64_t mask=eligible;
    if (op==MINIMUM || op==MAXIMUM) {
        for (unsigned i=0; i<e->count; ++i)
            if ((int)e->rows[i].value!=value) mask&=~bit(i);
    }
    if (op==FIRST && mask) mask=bit(__builtin_ctzll(mask));
    if (op==LAST && mask) mask=bit(63-__builtin_clzll(mask));
    return (candidate){value,mask};
}

static const char *game(const entry *e, proof *p) {
    unsigned k=e->rows[p->head].kind, end=boundary(e,p->head);
    int closed=k==CLOSED || k==IMPORTED;
    uint64_t made=0, pending=0;
    for (unsigned i=p->head+1; i<end; ++i) {
        row r=e->rows[i];
        if (r.kind==HIT) made|=bit(i);
        if (r.kind==VOIDED || r.kind==PENDING) made&=~bit(r.ref);
        if (r.kind==PENDING) pending|=bit(r.ref);
    }
    uint64_t mask=0;
    if (p->op==AT_LEAST) {
        if ((unsigned)__builtin_popcountll(made)>=p->limit) {
            p->value=1;
            for (unsigned i=0; i<p->limit; ++i) {
                mask|=bit(__builtin_ctzll(made));
                made&=made-1;
            }
        } else if (!closed) return "open";
        else if ((unsigned)__builtin_popcountll(made|pending)>=p->limit) return "pending";
    } else {
        if (!closed) return "open";
        candidate lo=evaluate(e,p->head,p->op,made);
        candidate hi=evaluate(e,p->head,p->op,made|pending);
        if (lo.value!=hi.value || lo.mask!=hi.mask) return "pending";
        if (lo.value<0) return "no_score";
        p->value=lo.value;
        mask=lo.mask;
    }
    p->lo=(uint32_t)mask;
    p->hi=(uint32_t)(mask>>32);
    return NULL;
}

decision decide(const journal *s, const char *id, question q) {
    decision d={.p={.source=UINT32_MAX,.op=q.op,.limit=q.limit}};
    if (!q.op) { d.reason="question"; return d; }
    d.reason=resolve(s,id,q,&d.p);
    if (d.reason) return d;
    const entry *e=s->items+d.p.source;
    unsigned k=e->rows[d.p.head].kind;
    if (k==BAD_GAME || k==BAD_BRIDGE) d.reason="unreadable";
    else if (k==QUAKE) d.reason="reinspect";
    else if (bridge(q)) d.p.value=k==PASSED;
    else d.reason=game(e,&d.p);
    return d;
}
