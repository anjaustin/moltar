/* Single-game narratives, in order of mention. A suffix identifies a
 * candidate. Work left to recover shared units, then classify the outcome
 * once for the whole phrase. All offsets refer to the unmodified source. */
#include "semantic.h"
#include <ctype.h>
#include <string.h>

void initial_read(document *);

static int has(const char *s, const char *const *terms) {
    for (int i=0; terms[i]; ++i) if (strstr(s,terms[i])) return 1;
    return 0;
}

static int word(const char *p, const char *term) {
    size_t n=strlen(term);
    return !strncmp(p,term,n) && !isalnum((unsigned char)p[n]);
}

static int ends(const char *left, const char *p, const char *term) {
    size_t n=strlen(term);
    return n<=(size_t)(p-left) && !memcmp(p-n,term,n);
}

static const char *number(const char *left, const char *end, fact *f) {
    const char *p=end;
    while (p>left && isdigit((unsigned char)p[-1])) --p;
    if (p==end || end-p>2 || *p=='0') return NULL;
    if (p>left && !isspace((unsigned char)p[-1]) && p[-1]!='(') return NULL;
    f->value=*p-'0';
    if (end-p==2) f->value=f->value*10+p[1]-'0';
    return p;
}

/* Parse e.g. “25, 39 and a 34-yard”, “38- and a 42-yard”, “28 then
 * a 19-yard”. A comma alone can also precede a new play. Only continue
 * through commas inside a list containing an explicit conjunction. */
static int distances(const char *text, const char *left, const char *end,
                     fact *items, unsigned capacity) {
    static const char *const links[]={
        ", and a ",", and ",", and an "," and a "," and an "," and "," then a "," then ",NULL
    };
    unsigned n=0;
    for (;;) {
        if (n==capacity) return 0;
        const char *pos=number(left,end,&items[n]);
        if (!pos || (pos>text && pos[-1]=='.')) return 0;
        items[n++].number=pos-text;
        const char *q=pos;
        for (int j=0; links[j]; ++j)
            if (ends(left,pos,links[j])) { q=pos-strlen(links[j]); break; }
        if (q==pos && n>1 && ends(left,q,", ")) q-=2;
        if (q==pos) break;
        int unit=ends(left,q,"-yard") || ends(left,q," yard");
        if (unit) q-=5;
        else if (q>left && q[-1]=='-') --q;
        if (q==left || !isdigit((unsigned char)q[-1])) {
            if (unit) return 0;
            break;
        }
        end=q;
    }
    return (int)n;
}

/* Scope cancellation to this sentence or to an explicit later
 * retraction. A preceding nullified touchdown is a different play. */
static int outcome(char *text, char *left, char *right, char *start,
                   char *after, unsigned *end, int preceding) {
    static const char *const deny[]={
        "would have","would've","would need","could have","could kick","could make",
        "might ","should ","if ","did not ","didn't ","didn’t ","never ","not a ",
        "not make","not made","not score","no good","no field","no such","was not ",
        "wasn't made","wasn’t made","without a ","nearly ","almost ","imagined",
        "imaginary","fictional","hypothetical","fake ","fake-","practice","alleged",
        "reportedly","claimed he","claimed that","denied","instead of","tomorrow",
        "planned","plans to ","would try a ","trying to kick","wanted","hoping","hoped ",
        "would be enough","expected to ","declined to ","talked about ","no one ",
        "made no ","couldn't","could not make","not making","might've","told to kick",
        "about to kick","says ","asked ","another game","other game","other season",
        "would attempt","aimed to ","expected a ","set to kick","training ","last year",
        "will ","propos","projected","predicted","failed to kick","rumor","was supposed",
        "appearing to","earlier game","previous game","last week","needed a ",
        "opportunity for","potential ","possible field","overturn","nullif","called back",
        "ruled out","disallow","negated","canceled","cancelled","failed to make",
        "goal would","would win","unsuccessful","goal try","just short","was blocked by mistake",
        NULL
    };
    static const char *const positive[]={
        "kicked ","kick a ","kick the ","kicking ","kicker ","converted ","scored ",
        "score ","scoring ","made ","making ","added ","adding ","add ","struck ",
        "got ","getting ","nailed ","nailing ","hit ","hitting ","booted ","booting ",
        "respond","answer","connect","tied ","tie ","with ","from ","gave ","by ",
        "lead","trail","comeback","won ","win","followed ","following ","was good",
        "successful ","good for ","settled ","increased ","retook ","closed ","gave ",
        "via ","rallied ","cut ","'s ","’s ","on a ","on an ","started ","finished ",NULL
    };
    char stop=*right;
    *right=0;
    char *begin=left;
    for (char *c=left; c<start; ++c) if (*c==',' || *c==';') begin=c+1;
    /* A second predicate can change eligibility within a single sentence. */
    static const char *const links[]={" and "," before "," after "," then "," but "," while ",NULL};
    for (char *c=begin; c<start; ++c) {
        if (!word(c,"field goal") && !word(c,"fg")) continue;
        for (char *p=c; p<start; ++p)
            for (int i=0; links[i]; ++i)
                if (!strncmp(p,links[i],strlen(links[i]))) begin=p+1;
    }
    int bad=stop=='?' || strstr(left,"if ") || strstr(left,"would have") ||
        strstr(left,"there was no ") || strstr(left,"denied ") || strstr(left,"hypothetical") ||
        strstr(left,"no good") || strstr(left,"without making") || strstr(after,"nullif") ||
        strstr(after,"called back") || strstr(after,"disallow") || strstr(after,"overturn") ||
        strstr(after,"was invalid") || strstr(after,"canceled") || strstr(after,"cancelled");
    char *new_play=strstr(begin,"missed a tackle and ");
    if (new_play && new_play<start) begin=new_play+strlen("missed a tackle and ");
    char *next=strpbrk(after,",;");
    if (strstr(after,"field goal") || strstr(after," fg")) {
        for (int i=0; links[i]; ++i) {
            char *join=strstr(after,links[i]);
            if (join && (!next || join<next)) next=join;
        }
    }
    char keep=0;
    if (next) { keep=*next; *next=0; }
    bad |= has(begin,deny);
    int miss=strstr(begin,"missed ") || strstr(begin,"missing ") || strstr(begin,"short on a ") ||
        strstr(after,"wide left") || strstr(after,"wide right") || strstr(after,"was blocked") ||
        strstr(after,"fell short") || strstr(after,"was short") || strstr(after,"went wide") ||
        strstr(after,"was wide") || strstr(after,"came up short");
    int attempt=strstr(begin,"attempt") || strstr(begin,"blocked ") || strstr(begin,"try for ") ||
        strstr(begin,"tried a ") || strstr(begin,"tried to kick");
    int success=strstr(begin,"successful ") || strstr(begin,"succeeded on ") ||
        strstr(after,"was good") || strstr(after,"went through");
    int score=has(begin,positive) || (start-left==2 && ends(left,start,"a ") && !*after);
    if (preceding>=0 && (ends(begin,start,"and a ") || ends(begin,start,"then a ")) &&
        (start-begin==6 || start-begin==7)) {
        score |= preceding==MADE;
        miss |= preceding==MISSED;
    }
    if (next) *next=keep;
    miss |= !strncmp(after,", but missed",12) || !strncmp(after,", but he missed",15) ||
            !strncmp(after,", but the kick was blocked",26);
    score |= strstr(left,"score,")!=NULL || strstr(left,"game-winning,")!=NULL;
    *right=stop;
    if (bad || (miss && success)) return -1;
    if (stop && right==after) {
        char *next_line=right+1;
        char *timeout=strstr(next_line,"timeout before the kick");
        if (timeout && timeout<next_line+strcspn(next_line,".!?\n")) {
            char *retry=strstr(timeout,"second try");
            char *failed=retry ? strstr(retry,"no good") : NULL;
            if (!failed || failed>=retry+strcspn(retry,".!?\n")) return -1;
            *end=(unsigned)(failed+7-text);
            miss=1;
        }
    }
    if (miss) return MISSED;
    return (attempt ? success : score) ? MADE : -1;
}

/* A bare “yarder” may be a pass. Look for the governing scoring
 * predicate, and deliberately reject an orphan distance. */
static int short_form(char *left, char *right, const char *after) {
    char keep=*right;
    *right=0;
    char *comma=strchr(after,',');
    if (comma) *comma=0;
    int pass=strstr(left,"touchdown pass") || strstr(left,"td pass") ||
        !strncmp(after," to wide receiver",17) || !strncmp(after," to tight end",13);
    int goal=strstr(left,"kicking ") || strstr(left,"kicked ") || strstr(left,"converted ") ||
        strstr(left,"added to the score") || (strstr(left,"adding ") && !strncmp(after," from ",6));
    if (comma) *comma=',';
    *right=keep;
    if (pass==goal) return -1;
    return goal;
}

/* Separate check starting at distance tokens. This catches an omitted
 * anchor even when the rest of the report has a sound interpretation. */
static int coverage(const char *s, const document *d) {
    unsigned i=0;
    for (const char *p=s; *p; ++p) {
        if (!isdigit((unsigned char)*p)) continue;
        const char *end=p+strspn(p,"0123456789");
        const char *unit=end+strspn(end,"- \t\n");
        if (word(unit,"yard") || word(unit,"yards")) {
            const char *q=unit+strspn(unit,"yards");
            q+=strspn(q,"- \t\n");
            if (word(q,"fg") || word(q,"fgs") || word(q,"field") || word(q,"goal") ||
                word(q,"attempt") || word(q,"try") || word(q,"kick")) {
                while (i<d->count && d->facts[i].number<(unsigned)(p-s)) ++i;
                if (i==d->count || d->facts[i].number!=(unsigned)(p-s)) return 0;
            }
        }
        p=end-1;
    }
    return 1;
}

static int report(document *d) {
    char text[SOURCE_SIZE]={0};
    for (unsigned i=0; i<d->size; ++i) text[i]=(char)tolower((unsigned char)d->text[i]);
    static const char *const veto[]={
        "field-goal","fieldgoal","field  goal","field\ngoal","field\tgoal","correction",
        "retract","did not count","didn't count","ignore ","was reversed","was waved off",
        "was waived off","rescinded","ruled invalid","it was overturned","kick was overturned",
        "it was called back","kick was called back","was a mistake","never counted",
        "incorrect","misreported","kick from ","kicked from ","yard kick.","didn't happen","f.g.",
        "later disallowed","later overturned","it was disallowed","later ruled out",
        "yard and missed","yard and made","yard but missed","yard, but missed",NULL
    };
    if (has(text,veto)) return 0;
    for (char *p=text; *p; ++p) {
        if (p!=text && isalnum((unsigned char)p[-1])) continue;
        int full=!strncmp(p,"field goal",10);
        int abbr=word(p,"fg") || word(p,"fgs");
        int abbreviated=word(p,"yarder");
        int partial=(word(p,"goal") || (!full && word(p,"field"))) &&
                    (ends(text,p,"-yard ") || ends(text,p," yard "));
        int attempt=word(p,"attempt") && (ends(text,p,"-yard ") || ends(text,p," yard "));
        if (!full && !abbr && !abbreviated && !attempt && !partial) continue;
        int plural=(full && p[10]=='s') || (abbr && p[2]=='s');
        char *after=p+(full ? 10 : abbr ? 2 : abbreviated ? 6 : partial ? (p[0]=='f'?5:4) : 7)+plural;
        if (isalnum((unsigned char)*after)) return 0;
        char *left=p;
        while (left>text && !strchr(".!?\n",left[-1])) --left;
        while (isspace((unsigned char)*left)) ++left;
        char *right=after+strcspn(after,".!?\n");
        if (partial) {
            char keep=*p;
            *p=0;
            int context=strstr(left,"field goal") || strstr(left,"nailing ") || strstr(left,"kicked ");
            *p=keep;
            if (!context) return 0;
        }
        if (abbreviated) {
            int kind=short_form(left,right,after);
            if (kind<0) return 0;
            if (!kind) continue;
            if (p==left || (p[-1]!='-' && p[-1]!=' ')) return 0;
        } else if (!ends(left,p,"-yard ") && !ends(left,p," yard ")) return 0;
        fact items[MAX_FACTS]={0};
        int n=distances(text,left,p-(abbreviated ? 1 : 6),items,MAX_FACTS-d->count);
        if (!n || (plural && n<2)) return 0;
        unsigned end=(unsigned)(right-text);
        int previous=-1;
        if (d->count && d->facts[d->count-1].begin==(unsigned)(left-text))
            previous=(int)d->facts[d->count-1].state;
        int state=outcome(text,left,right,text+items[n-1].number,after,&end,previous);
        if (state<0 || (attempt && state!=MISSED) || (n>1 && state!=MADE)) return 0;
        while (n) {
            fact f=items[--n];
            f.begin=left-text;
            f.end=end;
            f.state=state;
            d->facts[d->count++]=f;
        }
    }
    return d->count && coverage(text,d);
}

void extract(document *d) {
    if (d->relation==FEES) {
        initial_read(d);
        return;
    }
    d->count=0;
    d->incomplete=!report(d);
}
