/* Only publication reads sentences. Queries use typed rows, source
 * locations and the recorded fields at those locations. */
#include "context.h"
#include <ctype.h>

static int take(const char **p, const char *s) {
    size_t n=strlen(s);
    if (strncmp(*p,s,n)) return 0;
    *p+=n;
    return 1;
}

static int word(const char **p) {
    if (!isupper((unsigned char)**p)) return 0;
    do ++*p; while (isalpha((unsigned char)**p) || **p=='-' || **p=='\'');
    return 1;
}

static int append(entry *e, row r) {
    if (e->count==MAX_FACTS) return 0;
    e->rows[e->count++]=r;
    return 1;
}

void scope_name(const entry *e, unsigned i, char *dst) {
    if (e->format==SINGLE) { strcpy(dst,e->id); return; }
    row h=e->rows[i];
    memcpy(dst,e->text+h.at,h.n);
    dst[h.n]=0;
}

/* Exact grammar for a play log. Repeated labels refer back even when
 * nonadjacent. Unlabeled Same/Next and rulings refer to the last play. */
static int plays(entry *e, const char *p, const char *end) {
    const char *s=e->text;
    const char empty[]="No field goals were attempted.";
    if ((size_t)(end-p)==sizeof(empty)-1 && !memcmp(p,empty,sizeof(empty)-1))
        return append(e,(row){.kind=EMPTY_LOG,.begin=p-s,.end=end-s});
    int ids[100]={0}, last=-1, labeled=-1;
    unsigned pending=0;
    uint64_t ruled=0;
    const char *actor[MAX_FACTS]={0};
    while (p<end) {
        const char *start=p;
        if (take(&p,"The kick ")) {
            unsigned k=take(&p,"counted.") ? COUNTS : take(&p,"is void.") ? VOIDED :
                       take(&p,"is under review.") ? PENDING : 0;
            if (!k || last<0 || e->rows[last].kind!=HIT || (ruled&bit(last)) ||
                (k==PENDING && ++pending>MAX_PENDING)) return 0;
            ruled|=bit(last);
            if (!append(e,(row){.kind=k,.begin=start-s,.end=p-s,.ref=last})) return 0;
        } else {
            int same=take(&p,"Same play: "), next=!same && take(&p,"Next play: ");
            int id=-1, prior=-1;
            if ((same || next) && last<0) return 0;
            if (same) prior=last;
            if (!same && !next && take(&p,"Play ")) {
                if (strspn(p,"0123456789")!=2) return 0;
                id=10*(p[0]-'0')+(p[1]-'0');
                prior=ids[id]-1;
                p+=2;
                if (!take(&p,": ")) return 0;
            }
            if (labeled<0) labeled=id>=0;
            if (labeled!=(id>=0)) return 0;
            const char *name=p;
            if (!word(&p) || !take(&p," ") || !word(&p)) return 0;
            unsigned k=take(&p," made a ") ? HIT : take(&p," missed a ") ? MISS : 0;
            const char *at=p;
            size_t n=strspn(p,"0123456789");
            if (!k || !n || n>2 || *p=='0') return 0;
            p+=n;
            if (!take(&p,"-yard field goal.") || p>end || e->count==MAX_FACTS) return 0;
            if (prior>=0) {
                if (s+e->rows[prior].end-actor[prior]!=p-name ||
                    memcmp(actor[prior],name,p-name)) return 0;
                k=REPEAT;
                last=prior;
            } else {
                /* Two identical unmarked sentences could be an echo.
                 * Require a label or an explicit relation in that case. */
                if (!next && id<0) {
                    for (unsigned i=0; i<e->count; ++i)
                        if (actor[i] && s+e->rows[i].end-actor[i]==p-name &&
                            !memcmp(actor[i],name,p-name)) return 0;
                }
                last=(int)e->count;
                if (id>=0) ids[id]=last+1;
                actor[last]=name;
            }
            unsigned value=at[0]-'0';
            if (n==2) value=value*10+(at[1]-'0');
            if (!append(e,(row){k,start-s,p-s,at-s,n,last,value})) return 0;
        }
        if (p!=end && (!take(&p," ") || p>=end)) return 0;
    }
    return last>=0 && p==end;
}

static int section(entry *e, const char *p, const char *end) {
    const char *s=e->text, *start=p;
    int game=take(&p,"Game ");
    if (!game && !take(&p,"Bridge ")) return 0;
    const char *name=p;
    p+=strspn(p,"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-");
    size_t n=p-name;
    if (!n || n>=ID_SIZE || !take(&p,". ") || p>end) return 0;
    for (unsigned i=0; i<e->count; ++i) {
        row h=e->rows[i];
        if (header(h.kind) && game_header(h.kind)==game && n==h.n && !memcmp(s+h.at,name,n))
            return 0;
    }
    row h={BAD_BRIDGE,start-s,end-s,name-s,n,0,0};
    if (!game) {
        unsigned k=take(&p,"The inspection passed.") ? PASSED :
                   take(&p,"The inspection failed.") ? FAILED :
                   take(&p,"An earthquake occurred.") ? QUAKE :
                   take(&p,"The bridge was repainted.") ? PAINT : BAD_BRIDGE;
        if (p==end) h.kind=k;
        return append(e,h);
    }
    h.kind=take(&p,"Halftime. ") ? HALF : PARTIAL;
    if (h.kind==PARTIAL && take(&p,"Final. ") && take(&p,"All attempts are listed. "))
        h.kind=CLOSED;
    unsigned i=e->count;
    h.end=p-s;
    if (!append(e,h)) return 0;
    if (!plays(e,p,end)) {
        e->count=i+1;
        e->rows[i].kind=BAD_GAME;
        e->rows[i].end=end-s;
    }
    return 1;
}

/* Legacy compatibility experiment. The caller asserts one complete
 * game by using "game". Never fall back to this on a failed "record". */
static int single(entry *e) {
    document d={.relation=GAME,.text=e->text,.size=e->size};
    extract(&d);
    if (d.incomplete || !d.count) return 0;
    append(e,(row){.kind=IMPORTED,.end=e->size});
    for (unsigned i=0; i<d.count; ++i) {
        fact f=d.facts[i];
        unsigned j=e->count;
        if (!append(e,(row){f.state==MADE ? HIT : MISS,f.begin,f.end,f.number,1+(f.value>=10),j,f.value}))
            return 0;
        if (f.length && !append(e,(row){REPEAT,f.name,f.name+f.length,f.name,f.length,j,f.value}))
            return 0;
    }
    return 1;
}

void read_evidence(entry *e) {
    if (e->format==SINGLE) {
        if (single(e)) return;
    } else {
        const char *p=e->text;
        for (;;) {
            const char *end=strchr(p,'\n');
            if (!section(e,p,end ? end : e->text+e->size)) break;
            if (!end) return;
            p=end+1;
        }
    }
    /* An unreadable update with unknown scope can affect any prior answer. */
    e->count=1;
    e->rows[0]=(row){.kind=OPAQUE,.end=e->size};
}

int valid_rows(const entry *e) {
    if (!e->count || !header(e->rows[0].kind)) return 0;
    unsigned h=0, pending=0;
    uint64_t ruled=0;
    for (unsigned i=0; i<e->count; ++i) {
        row a=e->rows[i];
        if (a.kind>EMPTY_LOG || a.begin>=a.end || a.end>e->size) return 0;
        if (a.n && (a.at<a.begin || a.at>=a.end || a.n>a.end-a.at)) return 0;
        if (header(a.kind)) {
            h=i;
            pending=0;
            ruled=0;
            if (a.kind==OPAQUE) return e->count==1 && !a.n && !a.begin && a.end==e->size;
            if (e->format==SINGLE) {
                if (i || a.kind!=IMPORTED || a.n) return 0;
            } else {
                if (!a.n || a.n>=ID_SIZE || a.kind==IMPORTED) return 0;
                char buf[ID_SIZE];
                scope_name(e,i,buf);
                if (!identifier(buf)) return 0;
            }
        } else {
            unsigned k=e->rows[h].kind;
            if (k<HALF || k>IMPORTED) return 0;
            if (a.kind==EMPTY_LOG) {
                if (i!=h+1 || boundary(e,h)!=i+1) return 0;
                continue;
            }
            if (a.ref<=h || a.ref>i || (e->rows[a.ref].kind!=HIT && e->rows[a.ref].kind!=MISS))
                return 0;
            if (a.kind==HIT || a.kind==MISS) {
                if (a.ref!=i) return 0;
            }
            if (a.kind<=REPEAT) {
                if (!a.n || a.n>2 || e->text[a.at]=='0' ||
                    strspn(e->text+a.at,"0123456789")!=a.n) return 0;
                unsigned value=e->text[a.at]-'0';
                if (a.n==2) value=10*value+(e->text[a.at+1]-'0');
                if (a.value!=value) return 0;
                row primary=e->rows[a.ref];
                if (primary.n!=a.n || memcmp(e->text+primary.at,e->text+a.at,a.n)) return 0;
            } else {
                if (a.n || e->rows[a.ref].kind!=HIT || (ruled&bit(a.ref)) ||
                    (a.kind==PENDING && ++pending>MAX_PENDING)) return 0;
                ruled|=bit(a.ref);
            }
        }
    }
    return 1;
}
