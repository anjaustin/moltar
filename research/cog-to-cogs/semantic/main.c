/* Standalone JSON Lines interface. A process owns one private snapshot.
 * Only learn() calls the text extractor. */
#include "semantic.h"
#include "../../memory/api_json.h"
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static store memory;
static const char *states[] = {"made","missed","current","expired","unapproved"};
static const char *ops[] = {"unsupported","min","max","first","last","count","sum","range",
                            "current","expired","unapproved"};

static long long now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) abort();
    return 1000000000LL*t.tv_sec+t.tv_nsec;
}

static long long peak(void) {
    struct rusage r;
    if (getrusage(RUSAGE_SELF,&r)) abort();
#ifdef __APPLE__
    return r.ru_maxrss;
#else
    return 1024LL*r.ru_maxrss;
#endif
}

static void learn(const char *path, const char *id, const char *base, const char *text, int relation) {
    int old = latest(&memory,id);
    unsigned version = old < 0 ? 0 : memory.docs[old].revision;
    char expected[24];
    snprintf(expected,sizeof(expected),"%u",version);
    if (strcmp(base,expected) || (old >= 0 && memory.docs[old].relation != (unsigned)relation)) {
        puts("{\"error\":\"conflict\"}");
        return;
    }
    if (memory.count == MAX_REVISIONS) { puts("{\"error\":\"full\"}"); return; }
    document *d = memory.docs+memory.count;
    *d = (document){.relation=relation,.revision=version+1,.size=strlen(text),.text=strdup(text)};
    if (!d->text) abort();
    strcpy(d->id,id);
    long long begin = now();
    extract(d);
    long long read = now()-begin;
    ++memory.count;
    if (!publish(&memory,path)) {
        free(d->text);
        --memory.count;
        puts("{\"error\":\"write\"}");
        return;
    }
    long long total = now()-begin;
    printf("{\"revision\":%u,\"facts\":%u,\"incomplete\":%u,\"read_ns\":%lld,\"save_ns\":%lld}\n",
           d->revision,d->count,d->incomplete,read,total-read);
}

static void inspect(const char *id) {
    int j = latest(&memory,id);
    if (j < 0) { puts("{\"error\":\"absent\"}"); return; }
    document *d = memory.docs+j;
    char text[SOURCE_SIZE*6];
    api_json_escape(d->text,text);
    printf("{\"id\":\"%s\",\"revision\":%u,\"relation\":\"%s\",\"incomplete\":%u,"
           "\"source\":\"%s\",\"facts\":[",d->id,d->revision,
           d->relation == GAME ? "field_goal_yards" : "monthly_fee_usd",d->incomplete,text);
    for (unsigned i=0; i<d->count; ++i) {
        fact f = d->facts[i];
        printf("%s[\"%s\",%u,%u,%u,%u,%u,%u]",i ? "," : "",states[f.state],
               f.value,f.begin,f.end,f.number,f.name,f.length);
    }
    puts("]}");
}

typedef struct {
    const char *decision;
    char answer[128];
    struct { const document *doc; uint64_t selected; } sources[MAX_REVISIONS];
    unsigned count;
} result;

static void cite(result *r, const document *d, uint64_t mask) {
    r->sources[r->count].doc = d;
    r->sources[r->count++].selected = mask;
}

static void decide_game(result *r, const char *id, enum operation op) {
    int i = latest(&memory,id);
    if (i < 0) return;
    const document *d = &memory.docs[i];
    if (d->relation != GAME || d->incomplete) return;
    int value = calculate(op,d->facts,d->count);
    if (value < 0) return;
    uint64_t selected = 0;
    for (unsigned k=0; k<d->count; ++k) {
        if (d->facts[k].state != MADE) continue;
        if ((op == MINIMUM || op == MAXIMUM) && d->facts[k].value != (unsigned)value) continue;
        if (op == LAST) selected = 0;
        selected |= UINT64_C(1)<<k;
        if (op == FIRST) break;
    }
    cite(r,d,selected);
    r->decision = "supported";
    snprintf(r->answer,sizeof(r->answer),"%d",value);
}

static void decide_fee(result *r, const query *q) {
    int answer = -1, conflict = 0;
    unsigned wanted = q->op == NOW ? CURRENT : q->op == OLD ? EXPIRED : UNAPPROVED;
    for (unsigned i=0; i<memory.count; ++i) {
        const document *d = &memory.docs[i];
        if (d->relation != FEES || latest(&memory,d->id) != (int)i) continue;
        /* An unreadable active fee source may contradict any other one. */
        if (d->incomplete) { r->count = 0; return; }
        uint64_t mask = 0;
        for (unsigned k=0; k<d->count; ++k) {
            const fact *f = d->facts+k;
            if (strlen(q->subject) != f->length || memcmp(d->text+f->name,q->subject,f->length)) continue;
            mask |= UINT64_C(1)<<k;
            if (f->state != wanted) continue;
            if (answer >= 0 && answer != (int)f->value) conflict = 1;
            answer = (int)f->value;
        }
        if (mask) cite(r,d,mask);
    }
    if (!r->count) return;
    if (conflict) {
        r->decision = "conflict";
        strcpy(r->answer,"The recorded amounts conflict.");
    } else if (answer < 0) {
        r->decision = "unknown";
        strcpy(r->answer,"The records do not establish that amount.");
    } else {
        r->decision = "supported";
        snprintf(r->answer,sizeof(r->answer),"$%d",answer);
    }
}

static void ask(const char *id, const char *question, long long start) {
    long long begin = now();
    query q = interpret(question);
    long long parsed = now();
    result r = {.decision="defer",.answer="I need more information."};
    if (q.op >= NOW && !strcmp(id,"*")) decide_fee(&r,&q);
    if (q.op > UNSUPPORTED && q.op < NOW) decide_game(&r,id,q.op);
    long long end = now();
    printf("{\"answer\":\"%s\"}\n",r.answer);
    fflush(stdout);
    printf("{\"decision\":\"%s\",\"op\":\"%s\",\"subject\":\"%s\",\"sources\":[",
           r.decision,ops[q.op],q.op >= NOW ? q.subject : id);
    for (unsigned i=0; i<r.count; ++i) {
        const document *d = r.sources[i].doc;
        printf("%s[\"%s\",%u,[",i ? "," : "",d->id,d->revision);
        int first = 1;
        for (unsigned k=0; k<d->count; ++k) if ((r.sources[i].selected>>k)&1) {
            printf("%s%u",first ? "" : ",",k);
            first = 0;
        }
        printf("]]");
    }
    printf("],\"parse_ns\":%lld,\"reason_ns\":%lld,\"native_ns\":%lld,\"peak_bytes\":%lld}\n",
           parsed-begin,end-parsed,end-start,peak());
}

static void dispatch(const char *path, char *line) {
    long long start = now();
    char op[16]={0}, id[ID_SIZE]={0}, base[16]={0}, text[SOURCE_SIZE]={0};
    api_json_field fields[] = {
        {.name="op",.text=op,.capacity=sizeof(op)}, {.name="id",.text=id,.capacity=sizeof(id)},
        {.name="base",.text=base,.capacity=sizeof(base)}, {.name="text",.text=text,.capacity=sizeof(text)}
    };
    if (!api_json_read(line,fields,4) && (valid_id(id) || !strcmp(id,"*"))) {
        if (!strcmp(op,"ask") && !fields[2].present && *text) { ask(id,text,start); return; }
        if (!strcmp(op,"inspect") && !fields[2].present && !fields[3].present) { inspect(id); return; }
        if ((!strcmp(op,"game") || !strcmp(op,"fees")) && valid_id(id) && *base && *text) {
            learn(path,id,base,text,!strcmp(op,"game") ? GAME : FEES);
            return;
        }
    }
    puts("{\"error\":\"invalid\"}");
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr,"usage: semantic STORE < requests.jsonl\n"); return 2; }
    char lock[PATH_MAX];
    if (snprintf(lock,sizeof(lock),"%s.lock",argv[1]) >= (int)sizeof(lock)) return 2;
    int fd = open(lock,O_CREAT|O_RDWR|O_NOFOLLOW|O_NONBLOCK,0600);
    if (fd < 0 || flock(fd,LOCK_EX|LOCK_NB)) { fprintf(stderr,"store unavailable\n"); return 3; }
    long long start = now();
    if (!restore(&memory,argv[1])) {
        release(&memory);
        fprintf(stderr,"invalid snapshot\n");
        return 4;
    }
    printf("{\"revisions\":%u,\"load_ns\":%lld,\"peak_bytes\":%lld}\n",memory.count,now()-start,peak());
    fflush(stdout);
    char *line = NULL;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&line,&cap,stdin)) != -1) {
        if (len > 6*SOURCE_SIZE+256 || memchr(line,0,(size_t)len) || line[len-1] != '\n')
            puts("{\"error\":\"invalid\"}");
        else dispatch(argv[1],line);
        if (fflush(stdout)) break;
    }
    free(line);
    release(&memory);
    close(fd);
    return ferror(stdin) || ferror(stdout);
}
