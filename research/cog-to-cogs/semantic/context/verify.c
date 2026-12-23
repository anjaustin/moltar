/* Independent pre-output check. Scan history forward, resolve status
 * from the linked rows, and try every permitted ruling. Do not call
 * decide(), calculate() or the sentence extractor. */
#include "context.h"
#include <limits.h>

static int current(const journal *s, const char *id, question q, proof p) {
    unsigned source=UINT_MAX, head=0;
    char unique[ID_SIZE]={0};
    for (unsigned i=0; i<s->count; ++i) {
        const entry *e=s->items+i;
        if (e->format==CLAIM || strcmp(e->id,id)) continue;
        for (unsigned j=0; j<e->count; ++j) {
            unsigned k=e->rows[j].kind;
            if (k==OPAQUE) {
                if (!*q.scope && e->format!=SINGLE) return 0;
                source=UINT_MAX;
                continue;
            }
            if (!header(k) || (bridge(q) ? game_header(k) : !game_header(k))) continue;
            char name[ID_SIZE];
            scope_name(e,j,name);
            if (*q.scope && strcmp(q.scope,name)) continue;
            if (*unique && strcmp(unique,name)) return 0;
            strcpy(unique,name);
            if (k==PASSED || k==FAILED || game_header(k)) {
                source=i;
                head=j;
            } else if (k==BAD_BRIDGE || (k==QUAKE && q.op==CLEARANCE)) source=UINT_MAX;
        }
    }
    return source!=UINT_MAX && source==p.source && head==p.head;
}

static int outcome(const entry *e, proof p, uint64_t scores) {
    unsigned n=0, total=0, min=UINT_MAX, max=0, first=0, last=0;
    uint64_t low=0, high=0;
    for (unsigned i=0; i<e->count; ++i) {
        if (!(scores & bit(i))) continue;
        row a=e->rows[i];
        unsigned v=0;
        for (unsigned b=0; b<a.n; ++b) v=10*v+e->text[a.at+b]-'0';
        if (a.kind!=HIT || v!=a.value) return 0;
        if (!n++) first=i;
        last=i;
        total+=v;
        if (v<min) { min=v; low=0; }
        if (v>max) { max=v; high=0; }
        if (v==min) low|=bit(i);
        if (v==max) high|=bit(i);
    }
    uint64_t mask=bits(p);
    if (p.op==COUNT) return p.value==n && mask==scores;
    if (!n) return 0;
    switch (p.op) {
        case MINIMUM: return p.value==min && mask==low;
        case MAXIMUM: return p.value==max && mask==high;
        case FIRST: return p.value==e->rows[first].value && mask==bit(first);
        case LAST: return p.value==e->rows[last].value && mask==bit(last);
        case SUM: return p.value==total && mask==scores;
        case RANGE: return p.value==max-min && mask==scores;
        default: return 0;
    }
}

int verify(const journal *s, const char *id, question q, proof p) {
    if (!q.op || p.op!=q.op || p.limit!=q.limit || !current(s,id,q,p)) return 0;
    const entry *e=s->items+p.source;
    unsigned k=e->rows[p.head].kind;
    if (bridge(q)) return (k==PASSED || k==FAILED) && !bits(p) && p.value==(k==PASSED);
    if (k==BAD_GAME) return 0;
    int closed=k==CLOSED || k==IMPORTED;
    uint64_t sure=0, maybe=0;
    unsigned end=boundary(e,p.head);
    for (unsigned i=p.head+1; i<end; ++i) {
        if (e->rows[i].kind!=HIT) continue;
        unsigned status=HIT;
        for (unsigned j=i+1; j<end; ++j) {
            row a=e->rows[j];
            if (a.ref==i && a.kind>=COUNTS && a.kind<=PENDING) status=a.kind;
        }
        if (status==PENDING) maybe|=bit(i);
        else if (status!=VOIDED) sure|=bit(i);
    }
    if (p.op==AT_LEAST) {
        if (p.value==1) return !(bits(p)&~sure) && (unsigned)__builtin_popcountll(bits(p))==p.limit;
        return closed && !p.value && !bits(p) && (unsigned)__builtin_popcountll(sure|maybe)<p.limit;
    }
    if (!closed || __builtin_popcountll(maybe)>MAX_PENDING) return 0;
    for (uint64_t subset=maybe;; subset=(subset-1)&maybe) {
        if (!outcome(e,p,sure|subset)) return 0;
        if (!subset) return 1;
    }
}
