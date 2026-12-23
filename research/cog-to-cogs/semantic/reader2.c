/* Reuse the frozen fee grammar, query parser and calculations. The
 * original game reader remains available for independent replay. */
#define extract first_extract
#include "reader.c"
#undef extract

/* All offsets remain byte-for-byte aligned with the original. */
static int contains(const char *s, const char *const *terms) {
    for (int i=0; terms[i]; ++i) if (strstr(s,terms[i])) return 1;
    return 0;
}

static int distance(const char *start, const char *end, const char **num, unsigned *yards) {
    const char *a = end;
    while (a>start && isdigit((unsigned char)a[-1])) --a;
    if (a>start && !isspace((unsigned char)a[-1]) && a[-1]!='(') return 0;
    *num = a;
    return decimal(&a,yards) && a==end && *yards && *yards<=99;
}

/* A distance without "field goal" has two accepted continuations:
 * a pass to a receiver (skip it), or another score from a kicker
 * identified earlier in this report. Refuse unclear identities. */
static int known_kicker(const char *s, const char *end, const char *last) {
    size_t len = strspn(last,"abcdefghijklmnopqrstuvwxyz");
    if (!len) return 0;
    const char *p = s;
    while ((p = strstr(p,"kicker ")) && p<end) {
        p += 7;
        size_t first = strspn(p,"abcdefghijklmnopqrstuvwxyz");
        if (first && p[first]==' ') {
            const char *surname = p+first+1;
            if (surname<end && !strncmp(last,surname,len) && !isalpha((unsigned char)surname[len])) return 1;
        }
    }
    return 0;
}

/* A football narrative licenses past scores expressed with "would"
 * (e.g. "would respond with"). Bound status changes to the relevant
 * clause. Retain evidence beyond the sentence for an interrupted kick. */
static int outcome(const char *text, const char *num, char *left, char *right, char *after, fact *f) {
    const char *const unsafe[] = {
        "never ", "not ", "n't ", "n’t ", "if ", "would have", "would've",
        "could have", "almost ", "nearly ", "propos", "planned", "practice",
        "fake ", "fake-", "instead of", "tomorrow", "would try a ", "might ",
        "should ", "rumor", "wanted", "hoping", "imagined", "previous game",
        "last week", "will ", "would need", "projected", "predicted", "earlier game",
        "possible ", "may have", "needed a ", "without a ", "opportunity for a ",
        "denied", "appearing to", "potential ", "if only", "tried to kick",
        "no ", "imaginary", "failed kick", "couldn't", "would be a ", "was supposed to", NULL
    };
    char *begin = left;
    for (char *q=left; q<num; ++q)
        if (*q==',' || *q==';') begin=q+1;
    char *end = after;
    while (end<right && *end!=',' && *end!=';') ++end;
    char keep = *end;
    *end = 0;
    int bad = contains(begin,unsafe);
    int failed = strstr(begin,"missed ") || strstr(begin,"missing ") ||
        strstr(begin,"short on a ") || strstr(after,"wide left") ||
        strstr(after,"wide right") || strstr(after,"was blocked") ||
        strstr(after,"fell short") || strstr(after,"was short");
    int uncertain = strstr(begin,"attempt") || strstr(begin,"blocked ") ||
        strstr(begin,"unsuccessful") || strstr(begin,"failed to ") ||
        strstr(begin,"try for ") || strstr(after," try") || strstr(begin,"could kick") ||
        strstr(after,"might") || strstr(after,"would be") || strstr(after,"would win");
    const char *const evidence[] = {
        "score", "lead", "tied", "trail", "kick", "made ", "making ", "added ",
        "adding ", "got ", "getting ", "nailed ", "nailing ", "hit ", "hitting ",
        "booted ", "booting ", "with ", "from ", "by ", "respond", "followed ",
        "via ", "connect", "answer", "win", "sealed ", "was good", "gave ", "add ",
        "comeback", "rallied", "retook ", "close out", "converted ", "increased ", NULL
    };
    int positive = contains(begin,evidence) ||
                   (num==begin+2 && ends(begin,num,"a ") && !*after);
    *end = keep;
    char prev = *right;
    *right = 0;
    const char *const broader[] = {"if ", "would have", "claimed ", "alleged ", "no good",
        "overturn", "denied", "without ", "wasn't", "was not", "didn't count", "never ",
        "mistaken", "should have", "invalid", NULL};
    positive |= strstr(left,"score,")!=NULL;
    bad |= contains(left,broader) || prev=='?';
    *right = prev;
    if (bad) return 0;
    if (!strncmp(after,", but the kick was blocked",26) || !strncmp(after,", but missed",12))
        failed = 1;
    /* A timeout can undo an apparent game-winning setup. Require both
     * the cancellation and the subsequent unsuccessful kick. */
    if (*right && !strncmp(after,".",1)) {
        const char *next = right+1;
        const char *timeout = strstr(next,"timeout before the kick");
        if (timeout && timeout < next+strcspn(next,".!?\n")) {
            const char *retry = strstr(timeout,"second try");
            if (!retry || !strstr(retry,"no good")) return 0;
            f->end = (uint32_t)(strstr(retry,"no good")+7-text);
            failed = 1;
        }
    }
    if ((uncertain || !positive) && !failed) return 0;
    f->state = failed ? MISSED : MADE;
    return 1;
}

static int report(document *d) {
    char text[SOURCE_SIZE] = {0};
    lower(text,d->text);
    const char *const veto[] = {
        "field-goal","fieldgoal"," fg "," fgs ","field  goal","field\ngoal",
        "correction","retract","did not count","called back","disallow","ignore ",
        "nullif","cancel","ruled out","hypothetical","negated","ruled invalid",
        "rescinded","kick was overturned","it was overturned","goal was overturned",
        "incorrect","was reversed","was waved off","would have been","was waived off",
        "was a mistake","yard kick","field\tgoal","never counted",NULL
    };
    if (contains(text,veto)) return 0;
    for (char *p=text; *p; ++p) {
        int shorthand = !strncmp(p,"-yarder",7);
        if (shorthand && !strncmp(p+7," to ",4)) continue;
        if (!shorthand && strncmp(p,"field goal",10)) continue;
        int plural = !shorthand && p[10]=='s';
        if (shorthand) {
            if (strncmp(p+7," from ",6) || !known_kicker(text,p,p+13)) return 0;
        } else if (p-text<7 || strncmp(p-5,"yard ",5) || (p[-6]!='-' && p[-6]!=' ') ||
                   isalnum((unsigned char)p[10+plural])) return 0;
        char *left = p;
        while (left>text && !strchr(".!?\n",left[-1])) --left;
        while (isspace((unsigned char)*left)) ++left;
        char *after = p+(shorthand ? 7 : 10+plural);
        char *right = after+strcspn(after,".!?\n");
        fact f = {.begin=left-text,.end=right-text};
        const char *num;
        if (!distance(left,shorthand ? p : p-6,&num,&f.value) ||
            (num>text && num[-1]=='.')) return 0;
        f.number = num-text;
        if (!outcome(text,num,left,right,after,&f)) return 0;
        int pair = coordinated(d,f,left,num,text);
        if (!pair && (ends(left,num," and a ") || ends(left,num," then a "))) {
            const char *end = num-(ends(left,num," and a ") ? 7 : 8);
            if (end>left && isdigit((unsigned char)end[-1])) {
                fact prev = f;
                const char *a;
                if (f.state!=MADE || !distance(left,end,&a,&prev.value) ||
                    d->count+1>=MAX_FACTS) return 0;
                prev.number = a-text;
                d->facts[d->count++] = prev;
                pair = 1;
            }
        }
        if (!pair && (plural || ends(left,num,"yard and a ") || ends(left,num,"yard and "))) return 0;
        if (d->count==MAX_FACTS) return 0;
        d->facts[d->count++] = f;
    }
    return d->count>0;
}

void extract(document *d) {
    d->count = 0;
    d->incomplete = !(d->relation==FEES ? fee(d) : report(d));
}
