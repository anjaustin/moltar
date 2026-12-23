/* One report, at most two accounts per play. Resolve identities before
 * looking at yards. No question, answer, prior revision or reference labels. */
#include "semantic.h"
#include <ctype.h>
#include <string.h>
#include <strings.h>

void read_mentions(document *);

/* A span points into the immutable report. Empty means no evidence. */
typedef struct { const char *s; size_t n; } span;
typedef struct { span first, last; } actor;

static int equal(span x, span y) {
    return x.n==y.n && !memcmp(x.s,y.s,x.n);
}

static int compatible(actor x, actor y) {
    return x.last.n && equal(x.last,y.last) &&
           (!x.first.n || !y.first.n || equal(x.first,y.first));
}

static int word_char(char c) { return isalpha((unsigned char)c) || c=='\'' || c=='-'; }

static span name(const char **p) {
    const char *s=*p;
    if (!isupper((unsigned char)*s)) return (span){0};
    do ++*p; while (word_char(**p));
    return (span){s,*p-s};
}

static int consume(const char **p, const char *literal) {
    size_t n=strlen(literal);
    if (strncmp(*p,literal,n)) return 0;
    *p+=n;
    return 1;
}

static actor full_name(const char **p) {
    span first=name(p);
    if (!first.n || !consume(p," ")) return (actor){0};
    return (actor){first,name(p)};
}

static int attach(fact *primary, const fact *other) {
    if (primary->length || primary->number>=other->number ||
        primary->value!=other->value || primary->state!=other->state) return 0;
    primary->name=other->number;
    primary->length=1+(other->value>=10);
    return 1;
}

/* Explicit IDs: one attempt per sentence, with a two-digit play ID.
 * Different IDs remain distinct even when all payload fields agree. */
static int labeled(document *d) {
    const char *p=d->text;
    int index[100]={0};
    actor who[MAX_FACTS];
    unsigned out=0;
    for (unsigned i=0; i<d->count; ++i) {
        fact f=d->facts[i];
        if (p!=d->text+f.begin || !consume(&p,"Play ") ||
            !isdigit((unsigned char)p[0]) || !isdigit((unsigned char)p[1])) return 0;
        unsigned id=10*(p[0]-'0')+(p[1]-'0');
        p+=2;
        if (!consume(&p,": ")) return 0;
        actor a=full_name(&p);
        if (!a.last.n || !consume(&p,f.state==MADE?" made a ":" missed a ") ||
            p!=d->text+f.number) return 0;
        p+=1+(f.value>=10);
        if (!consume(&p,"-yard field goal.") || p!=d->text+f.end+1) return 0;
        p+=strspn(p," \n\t");
        if (index[id]) {
            int j=index[id]-1;
            if (!compatible(who[j],a) || !attach(&d->facts[j],&f)) return 0;
        } else {
            index[id]=(int)out+1;
            who[out]=a;
            d->facts[out++]=f;
        }
    }
    if (*p) return 0;
    d->count=out;
    return 1;
}

/* Restrict the narrative actor to the subject adjacent to the scoring verb
 * or a by/from phrase attached to the goal. Never search the whole report
 * for a convenient surname. */
static span previous(const char *start, const char *end) {
    const char *p=end;
    while (p>start && word_char(p[-1])) --p;
    if (p==end || !isupper((unsigned char)*p) || (p>start && p[-1]!=' ')) return (span){0};
    return (span){p,end-p};
}

static actor subject(const document *d, fact f) {
    static const char *const verbs[]={
        " made a ", " kicked a ", " got a ", " nailed a ", " hit a ", " added a ",
        " making a ", " kicking a ", " getting a ", " nailing a ", " hitting a ",
        " adding a ", " converted a ", " converting a ", "'s ", "’s ", NULL
    };
    const char *start=d->text+f.begin, *num=d->text+f.number;
    for (int i=0; verbs[i]; ++i) {
        size_t n=strlen(verbs[i]);
        if (n>(size_t)(num-start) || memcmp(num-n,verbs[i],n)) continue;
        span last=previous(start,num-n);
        if (!last.n) continue;
        span first=last.s>start ? previous(start,last.s-1) : (span){0};
        return (actor){first,last};
    }
    const char *p=num+strspn(num,"0123456789");
    if (consume(&p,"-yard field goal ") && (consume(&p,"by ") || consume(&p,"from "))) {
        consume(&p,"kicker ");
        span first=name(&p);
        if (first.n && consume(&p," ")) {
            span last=name(&p);
            if (last.n) return (actor){first,last};
        }
        return (actor){.last=first};
    }
    return (actor){0};
}

static unsigned quarter(const char *p) {
    static const char *const periods[]={"first","second","third","fourth","1st","2nd","3rd","4th"};
    for (unsigned i=0; i<8; ++i) {
        const char *q=p;
        if (consume(&q,periods[i]) && consume(&q," quarter") &&
            !isalnum((unsigned char)*q)) return i%4+1;
    }
    return 0;
}

/* A table header starts a separate account, even when its first row is a TD. */
static const char *header(const char *s) {
    for (const char *p=s; (p=strchr(p,'Q')); ++p)
        if ((p==s || isspace((unsigned char)p[-1])) &&
            isdigit((unsigned char)p[1]) && !strncmp(p+2," - ",3)) return p;
    return NULL;
}

static int number_token(const char **p, unsigned *x) {
    size_t n=strspn(*p,"0123456789");
    if (!n || n>2) return 0;
    *x=(*p)[0]-'0';
    if (n==2) *x=10*(*x)+(*p)[1]-'0';
    *p+=n;
    return 1;
}

static int team(const char **p) {
    size_t n=strspn(*p,"ABCDEFGHIJKLMNOPQRSTUVWXYZ");
    if (n!=2 && n!=3) return 0;
    *p+=n;
    return 1;
}

static int score(const char **p) {
    unsigned a,b;
    if (!consume(p," (")) return 0;
    if (team(p) && !consume(p," ")) return 0;
    return number_token(p,&a) && consume(p,"-") && number_token(p,&b) && consume(p,")");
}

/* A successful join requires one narrative candidate per row and one
 * row per made kick. Reordered records are fine; no order tie-break.
 * The key is deliberately insufficient for two kicks by the same
 * kicker in the same quarter. No guess on a nonunique match. */
static int table(document *d, const char *rows) {
    const char *p=d->text;
    actor who[MAX_FACTS];
    unsigned period[MAX_FACTS], current=0;
    for (unsigned i=0; i<d->count; ++i) {
        fact f=d->facts[i];
        for (; p<d->text+f.number; ++p) {
            if (p!=d->text && isalnum((unsigned char)p[-1])) continue;
            unsigned q=quarter(p);
            if (q) current=q;
        }
        period[i]=current;
        who[i]=subject(d,f);
        if (f.state==MADE && (!current || !who[i].last.n)) return 0;
    }
    unsigned matches=0;
    for (p=rows; p; ) {
        const char *next=header(p+1);
        const char *end=next ? next : d->text+d->size;
        unsigned q=p[1]-'0', minutes, seconds;
        p+=5;
        if (q<1 || q>4 || !team(&p) || !consume(&p," - ") ||
            !number_token(&p,&minutes) || !consume(&p,":") || strspn(p,"0123456789")!=2 ||
            !number_token(&p,&seconds) || minutes>15 || seconds>=60 ||
            (minutes==15 && seconds) || !consume(&p," - ") || p>=end) return 0;
        const char *body=p;
        actor a=full_name(&p);
        if (a.last.n && consume(&p," ") && isdigit((unsigned char)*p)) {
            fact f={.number=p-d->text,.state=MADE};
            if (number_token(&p,&f.value) && (consume(&p,"-yard FG") || consume(&p," yd FG"))) {
                if (!score(&p) || p>end || p+strspn(p," \t\n")!=end) return 0;
                int j=-1;
                for (unsigned i=0; i<d->count; ++i) {
                    if (d->facts[i].state!=MADE || q!=period[i] || !compatible(a,who[i])) continue;
                    if (j>=0) return 0;
                    j=(int)i;
                }
                if (j<0 || !attach(&d->facts[j],&f)) return 0;
                ++matches;
                p=next;
                continue;
            }
        }
        /* Only an unambiguous non-FG touchdown row may be skipped. */
        const char *td=strstr(body," TD"), *trailer=NULL;
        if (!td || td>=end || isalnum((unsigned char)td[3])) return 0;
        for (const char *s=body; s<end; ++s) {
            if (!strncasecmp(s,"fg",2) || !strncasecmp(s,"field",5) ||
                !strncasecmp(s,"yarder",6) || !strncasecmp(s,"goal",4)) return 0;
            if (*s==' ' && s[1]=='(') trailer=s;
        }
        if (!trailer || trailer<td || !score(&trailer) || trailer>end ||
            trailer+strspn(trailer," \t\n")!=end) return 0;
        p=next;
    }
    for (unsigned i=0; i<d->count; ++i)
        if (d->facts[i].state==MADE && !d->facts[i].length) return 0;
    return matches>0;
}

void extract(document *d) {
    if (d->relation!=GAME) { read_mentions(d); return; }
    const char *rows=header(d->text);
    if (!rows) {
        read_mentions(d);
        if (!d->incomplete && !strncmp(d->text,"Play ",5) && !labeled(d)) {
            d->count=0;
            d->incomplete=1;
        }
        return;
    }
    /* Use a bounded copy. The archived text and all byte positions stay intact. */
    char narrative[SOURCE_SIZE];
    unsigned n=rows-d->text;
    memcpy(narrative,d->text,n);
    narrative[n]=0;
    document prefix={.text=narrative,.size=n,.relation=GAME};
    read_mentions(&prefix);
    d->count=prefix.count;
    memcpy(d->facts,prefix.facts,d->count*sizeof(fact));
    d->incomplete=prefix.incomplete || !table(d,rows);
}
