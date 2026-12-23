/* Standalone two-frame JSON Lines protocol. No generated text or I/O
 * between interpretation and verification. */
#include "context.h"
#include "../../../memory/api_json.h"
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static journal book;
static const char *ops[]={"unsupported","min","max","first","last","count","sum","range",
                          "","","","at_least","inspection","clearance"};
static const char *kinds[]={"opaque","bad_game","half","partial","closed","imported",
                            "bad_bridge","passed","failed","quake","paint","made","missed",
                            "repeat","counts","void","pending","empty"};

long long now(void) {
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

static int matches(const char *base, unsigned revision) {
    char expected[16];
    snprintf(expected,sizeof(expected),"%u",revision);
    return !strcmp(base,expected);
}

static void basis(proof p) {
    if (p.source==UINT32_MAX) { printf("null"); return; }
    const entry *src=book.items+p.source;
    unsigned end=boundary(src,p.head);
    printf("[\"%s\",%u,%u,%u,[",src->id,src->revision,p.head,end);
    int first=1;
    for (unsigned j=p.head; j<end; ++j) {
        if (!(bits(p)&bit(j))) continue;
        printf("%s%u",first ? "" : ",",j);
        first=0;
    }
    printf("]]");
}

static void original(proof p) {
    printf("{\"through\":%u,\"op\":\"%s\",\"limit\":%u,\"value\":%u,\"basis\":",
           p.through,ops[p.op],p.limit,p.value);
    basis(p);
    putchar('}');
}

static void inspect(const char *id, const char *base) {
    for (unsigned i=book.count; i--;) {
        entry *e=book.items+i;
        if (strcmp(id,e->id) || (*base && !matches(base,e->revision))) continue;
        char buf[6*SOURCE_SIZE];
        api_json_escape(e->text,buf);
        printf("{\"id\":\"%s\",\"revision\":%u,\"source\":\"%s\",",id,e->revision,buf);
        if (e->format==CLAIM) {
            printf("\"claim\":");
            original(e->saved);
            puts("}");
            return;
        }
        printf("\"rows\":[");
        for (unsigned j=0; j<e->count; ++j) {
            row r=e->rows[j];
            printf("%s[\"%s\",%u,%u,%u,%u,%u,%u]",j ? "," : "",kinds[r.kind],r.begin,r.end,
                   r.at,r.n,r.ref,r.value);
        }
        puts("]}");
        return;
    }
    puts("{\"error\":\"absent\"}");
}

static void write_entry(const char *path, unsigned format, const char *id, const char *base,
                        const char *text, const char *key) {
    int last=find_entry(&book,id);
    unsigned rev=last<0 ? 0 : book.items[last].revision;
    if (!matches(base,rev) || (format==CLAIM ?
            (last<0 || book.items[last].format==CLAIM || find_entry(&book,key)>=0) :
            (last>=0 && book.items[last].format!=format))) {
        puts("{\"error\":\"conflict\"}");
        return;
    }
    if (book.count==MAX_REVISIONS) { puts("{\"error\":\"full\"}"); return; }
    entry *e=book.items+book.count;
    *e=(entry){.format=format,.revision=format==CLAIM ? 1 : rev+1,.size=strlen(text)};
    strcpy(e->id,format==CLAIM ? key : id);
    long long start=now();
    if (format==CLAIM) {
        question q=parse(text);
        decision d=decide(&book,id,q);
        if (d.reason || !verify(&book,id,q,d.p)) {
            puts("{\"error\":\"unsupported\"}");
            return;
        }
        e->saved=d.p;
    }
    e->text=strdup(text);
    if (!e->text) abort();
    if (format!=CLAIM) {
        read_evidence(e);
        if (!valid_rows(e)) {
            free(e->text);
            puts("{\"error\":\"invalid rows\"}");
            return;
        }
    }
    long long read=now();
    ++book.count;
    if (!save_file(&book,path)) {
        --book.count;
        free(e->text);
        puts("{\"error\":\"write\"}");
        return;
    }
    printf("{\"revision\":%u,\"rows\":%u,\"read_ns\":%lld,\"save_ns\":%lld,\"peak_bytes\":%lld}\n",
           e->revision,e->count,read-start,now()-read,peak());
}

static void render(char *buf, decision d, int sentence) {
    if (d.reason) {
        const char *msg="I need more information.";
        if (!strcmp(d.reason,"open")) msg="The record does not cover the entire game.";
        if (!strcmp(d.reason,"pending")) msg="An unresolved ruling could change the answer or its evidence.";
        if (!strcmp(d.reason,"choose_game")) msg="Which game do you mean?";
        if (!strcmp(d.reason,"reinspect")) msg="Clearance needs a new inspection after the earthquake.";
        if (!strcmp(d.reason,"unreadable")) msg="I cannot establish that from the updated record.";
        if (!strcmp(d.reason,"no_score")) msg="There is no made field goal to measure.";
        strcpy(buf,msg);
        return;
    }
    unsigned op=d.p.op, v=d.p.value;
    if (op==AT_LEAST) strcpy(buf,v ? "Yes." : "No.");
    else if (op==INSPECTION) strcpy(buf,v ? "The last inspection passed." : "The last inspection failed.");
    else if (op==CLEARANCE) strcpy(buf,v ? "The register shows current clearance." :
                                         "The register denies clearance.");
    else if (!sentence) snprintf(buf,128,"%u",v);
    else if (op==COUNT) snprintf(buf,128,"%u field goal%s made.",v,v==1 ? " was" : "s were");
    else {
        const char *unit=v==1 ? "yard" : "yards";
        const char *desc[]={"","shortest","longest","first","last"};
        if (op==SUM) snprintf(buf,128,"The made field goals totaled %u %s.",v,unit);
        else if (op==RANGE) snprintf(buf,128,"The difference was %u %s.",v,unit);
        else snprintf(buf,128,"The %s field goal was %u %s.",desc[op],v,unit);
    }
}

static void reply(const char *id, const char *text, int review, int sentence, long long start) {
    const entry *old=NULL;
    int index=-1;
    if (review) {
        index=find_entry(&book,id);
        if (index<0 || book.items[index].format!=CLAIM) { puts("{\"error\":\"absent\"}"); return; }
        old=book.items+index;
        id=book.items[old->saved.source].id;
        text=old->text;
    }
    long long begin=now();
    question q=parse(text);
    long long parsed=now();
    int reuse=old && !relevant(&book,(unsigned)index,q);
    decision d;
    if (reuse) {
        d=(decision){.p=old->saved};
        d.p.through=book.items[find_entry(&book,id)].revision;
    } else d=decide(&book,id,q);
    long long decided=now();
    if (!d.reason && !verify(&book,id,q,d.p)) {
        d.reason="verification";
        d.p.source=UINT32_MAX;
    }
    long long checked=now();
    char answer[128];
    render(answer,d,sentence);
    const char *status=!old ? "fresh" : d.reason ? "suspended" : reuse ? "retained" :
                       d.p.value==old->saved.value ? "renewed" : "changed";
    long long ready=now();
    printf("{\"answer\":\"%s\"}\n",answer);
    fflush(stdout);
    printf("{\"decision\":\"%s\",\"reason\":\"%s\",\"status\":\"%s\",\"op\":\"%s\","
           "\"limit\":%u,\"through\":%u,\"value\":",d.reason ? "defer" : "supported",
           d.reason ? d.reason : "",status,ops[q.op],q.limit,d.p.through);
    if (d.reason) printf("null"); else printf("%u",d.p.value);
    printf(",\"basis\":");
    basis(d.p);
    if (old) { printf(",\"prior\":"); original(old->saved); }
    printf(",\"parse_ns\":%lld,\"reason_ns\":%lld,\"verify_ns\":%lld,"
           "\"native_ns\":%lld,\"peak_bytes\":%lld}\n",
           parsed-begin,decided-parsed,checked-decided,ready-start,peak());
}

static void dispatch(const char *path, const char *line) {
    long long t=now();
    char op[16]={0}, id[ID_SIZE]={0}, base[16]={0}, key[ID_SIZE]={0}, text[SOURCE_SIZE]={0};
    api_json_field f[]={
        {.name="op",.text=op,.capacity=sizeof(op)}, {.name="id",.text=id,.capacity=sizeof(id)},
        {.name="base",.text=base,.capacity=sizeof(base)}, {.name="key",.text=key,.capacity=sizeof(key)},
        {.name="text",.text=text,.capacity=sizeof(text)}
    };
    if (!api_json_read(line,f,5) && identifier(id) && utf8_valid(text) &&
        (!f[2].present || *base) && (!f[3].present || identifier(key)) && (!f[4].present || *text)) {
        if (!*key && !*text && !strcmp(op,"inspect")) { inspect(id,base); return; }
        if (!*key && !*base) {
            if (!*text && !strcmp(op,"review")) { reply(id,NULL,1,1,t); return; }
            if (*text && (!strcmp(op,"ask") || !strcmp(op,"explain"))) {
                reply(id,text,0,!strcmp(op,"explain"),t);
                return;
            }
        }
        if (*base && *text) {
            if (*key && !strcmp(op,"remember")) { write_entry(path,CLAIM,id,base,text,key); return; }
            if (!*key && (!strcmp(op,"record") || !strcmp(op,"game"))) {
                write_entry(path,!strcmp(op,"record") ? REPORT : SINGLE,id,base,text,key);
                return;
            }
        }
    }
    puts("{\"error\":\"invalid\"}");
}

int main(int argc, char **argv) {
    if (argc!=2) { fprintf(stderr,"usage: context STORE < requests.jsonl\n"); return 2; }
    char lock[PATH_MAX];
    if (snprintf(lock,sizeof(lock),"%s.lock",argv[1])>=(int)sizeof(lock)) return 2;
    int fd=open(lock,O_CREAT|O_RDWR|O_NOFOLLOW|O_NONBLOCK,0600);
    if (fd<0 || flock(fd,LOCK_EX|LOCK_NB)) return 3;
    long long start=now();
    int ok=load_file(&book,argv[1]);
    if (ok) {
        printf("{\"entries\":%u,\"load_ns\":%lld,\"peak_bytes\":%lld}\n",book.count,now()-start,peak());
        fflush(stdout);
        char *line=NULL;
        size_t cap=0;
        ssize_t n;
        while ((n=getline(&line,&cap,stdin))!=-1) {
            if (n>6*SOURCE_SIZE+512 || memchr(line,0,(size_t)n) || line[n-1]!='\n')
                puts("{\"error\":\"invalid\"}");
            else dispatch(argv[1],line);
            if (fflush(stdout)) break;
        }
        free(line);
    }
    while (book.count) free(book.items[--book.count].text);
    close(fd);
    return ok ? (ferror(stdin) || ferror(stdout)) : 4;
}
