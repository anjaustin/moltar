/* Question-independent extraction. A partial inventory may be inspected
 * but cannot support a calculation. No consultation of model or draft. */
#include "semantic.h"
#include <ctype.h>
#include <stdlib.h>
#include <string.h>

static int decimal(const char **p, unsigned *v) {
    const char *a = *p;
    *v = 0;
    while (**p >= '0' && **p <= '9') {
        if (*p - a == 6) return 0;
        *v = 10 * *v + (unsigned)(*(*p)++ - '0');
    }
    return *p > a && (*p == a+1 || *a != '0');
}

static int take(const char **p, const char *literal) {
    size_t n = strlen(literal);
    if (strncmp(*p, literal, n)) return 0;
    *p += n;
    return 1;
}

static int name_length(const char *p) {
    if (!isupper((unsigned char)*p)) return 0;
    int n = 1;
    while (isalpha((unsigned char)p[n])) ++n;
    return n < ID_SIZE ? n : 0;
}

static int fee(document *d) {
    const char *p = d->text;
    unsigned subject = 0, length = 0;
    while (*p) {
        if (d->count == MAX_FACTS) return 0;
        fact f = {.begin = p - d->text};
        int replacement = take(&p, "A $");
        if (replacement) {
            if (!d->count || d->facts[d->count-1].state != EXPIRED) return 0;
            f.state = UNAPPROVED;
        } else {
            int old = take(&p, "The old monthly fee at ");
            if (!old && !take(&p, "The monthly fee at ")) return 0;
            subject = p - d->text;
            length = name_length(p);
            if (!length) return 0;
            p += length;
            if (!take(&p, old ? " was $" : " is $")) return 0;
            f.state = old ? EXPIRED : CURRENT;
        }
        f.name = subject;
        f.length = length;
        f.number = p - d->text;
        if (!decimal(&p, &f.value)) return 0;
        if (f.state == EXPIRED && !take(&p, " until yesterday")) return 0;
        if (replacement && !take(&p, " replacement was proposed but never approved")) return 0;
        if (!take(&p, ".")) return 0;
        f.end = p - d->text;
        d->facts[d->count++] = f;
        if (*p && (!take(&p, " ") || !*p)) return 0;
    }
    return d->count > 0;
}

static void lower(char *dst, const char *p) {
    do *dst++ = (char)tolower((unsigned char)*p); while (*p++);
}

static int ends(const char *start, const char *end, const char *needle) {
    size_t n = strlen(needle);
    return (size_t)(end-start) >= n && !memcmp(end-n,needle,n);
}

/* Include the first conjunct of "a 30-yard and a 40-yard field goal".
 * Treat the two kicks as two events even when the distances coincide. */
static int coordinated(document *d, fact f, const char *left, const char *a, const char *text) {
    const char *links[] = {"-yard and a ", "-yard and an ", "-yard and "};
    for (unsigned i=0; i<sizeof(links)/sizeof(*links); ++i) {
        if (!ends(left,a,links[i])) continue;
        const char *end = a-strlen(links[i]), *num = end;
        while (num > left && isdigit((unsigned char)num[-1])) --num;
        if ((num > left && !isspace((unsigned char)num[-1])) || f.state != MADE ||
            d->count+1 >= MAX_FACTS) return 0;
        f.number = num-text;
        if (!decimal(&num,&f.value) || num != end || !f.value || f.value > 99) return 0;
        d->facts[d->count++] = f;
        return 1;
    }
    return 0;
}

/* A report describes a single game in narrative order. Require every
 * field-goal mention to have an explicit yardage. */
static int game(document *d) {
    char text[SOURCE_SIZE];
    lower(text, d->text);
    if (strstr(text, "field-goal") || strstr(text, "fieldgoal") ||
        strstr(text, " fg ") || strstr(text, " fgs ") || strstr(text, "-yarder") ||
        strstr(text, "field  goal") || strstr(text, "field\ngoal") ||
        strstr(text, "correction") || strstr(text, "retract") || strstr(text, "did not count")) return 0;
    char *p = text;
    while ((p = strstr(p, "field goal"))) {
        int plural = p[10] == 's';
        if (d->count == MAX_FACTS || p - text < 7 || strncmp(p-5, "yard ", 5) ||
            (p[-6] != '-' && p[-6] != ' ') || isalnum((unsigned char)p[10+plural])) return 0;
        const char *a = p - 6;
        while (a > text && isdigit((unsigned char)a[-1])) --a;
        if (a > text && !isspace((unsigned char)a[-1]) && a[-1] != '(') return 0;
        const char *v = a;
        fact f = {.number = a - text, .state = MADE};
        if (!decimal(&v, &f.value) || v != p-6 || !f.value || f.value > 99) return 0;
        char *left = p, *right = p + 10;
        while (left > text && !strchr(".!?\n", left[-1])) --left;
        while (isspace((unsigned char)*left)) ++left;
        right += strcspn(right, ".!?\n");
        f.begin = left - text;
        f.end = right - text;
        char stop = *right;
        *right = 0;
        const char *unsafe[] = {"no good", "would have", "almost ", "not ", "never ",
            "n't ", "could ", "if ", "fake ", "cancel", "overturn", "would've",
            "nullif", "negat", "instead of", "called back", "on a penalty", "would need",
            "failed to kick", "earlier game", "practice", "last week", "projected", "propos",
            "incorrect", "disallow", "ignore ", "hypothetical", "planned", "might ", "ruled out",
            "wanted", "hoping", "no field", "nearly ", "won't ", "would be ", "unsuccessful",
            "would try", "failed to make a field", "didn’t", "goal try", "will kick",
            "will attempt", "tomorrow", "would make", "rumor", "denied", "wasn't",
            "just short", "fell short", "came up short", "was short", "imagined"};
        for (size_t i=0; i<sizeof(unsafe)/sizeof(*unsafe); ++i)
            if (strstr(left, unsafe[i])) return 0;
        if (ends(left,a,"missed a ") || ends(left,a,"missed an ") || ends(left,a,"missed the ") ||
            ends(left,a,"missed on a ") || !strncmp(p+10," was blocked",12) ||
            !strncmp(p+10," attempt was blocked",20) || !strncmp(p+10,", but the kick was blocked",26) ||
            !strncmp(p+10,", but missed",12)) {
            f.state = MISSED;
        } else {
            if (strstr(left,"missed") || strstr(left,"missing") || strstr(left,"wide left") ||
                strstr(left,"wide right") || strstr(left,"failed to make") ||
                (strstr(left,"block") && !strstr(left,"blocked punt")) ||
                (strstr(left,"attempt") && !strstr(left,"punt attempt") &&
                 !strstr(left,"attempted to recover") && !ends(left,a,"succeeded on a "))) return 0;
        }
        int two = coordinated(d,f,left,a,text);
        if (!two && (plural || ends(left,a,"yard and a ") || ends(left,a,"yard and "))) return 0;
        *right = stop;
        d->facts[d->count++] = f;
        p += 10;
    }
    return d->count > 0;
}

void extract(document *d) {
    d->count = 0;
    d->incomplete = !(d->relation == FEES ? fee(d) : game(d));
}

static enum operation game_query(const char *q) {
    if (!strcmp(q, "how many field goals were made?") ||
        !strcmp(q, "how many field goals were made in the game?") ||
        !strcmp(q, "how many field goals were scored in the game?")) return COUNT;
    if (!strcmp(q, "how many total yards of field goals were made in the game?")) return SUM;
    if (!strcmp(q, "how many yards longer was the longest field goal than the shortest?") ||
        !strcmp(q, "how many yards longer was the longest field goal compared to the shortest?")) return RANGE;
    if (!take(&q, "how many yards was the ") && !take(&q, "how long was the ") &&
        !take(&q, "what was the length of the ") && !take(&q, "what was the ")) return UNSUPPORTED;
    enum operation op;
    if (take(&q, "longest ")) op = MAXIMUM;
    else if (take(&q, "shortest ")) op = MINIMUM;
    else if (take(&q, "first ")) op = FIRST;
    else if (take(&q, "last ")) op = LAST;
    else return UNSUPPORTED;
    if (!take(&q, "field goal")) return UNSUPPORTED;
    if (!take(&q, " of the game")) take(&q, " in the game");
    return !strcmp(q, "?") ? op : UNSUPPORTED;
}

query interpret(const char *question) {
    query q = {0};
    const char *p = question;
    if (take(&p, "What is the current monthly fee at ") || take(&p, "What is the monthly fee at "))
        q.op = NOW;
    else if (take(&p, "What was the old monthly fee at ")) q.op = OLD;
    else if (take(&p, "What unapproved monthly fee was proposed at ")) q.op = PROPOSAL;
    if (q.op) {
        int n = name_length(p);
        if (!n || strcmp(p+n, "?")) return (query){0};
        memcpy(q.subject, p, n);
    } else if (strlen(p) < 256) {
        char buf[256];
        lower(buf, p);
        size_t n = strlen(buf);
        while (n && isspace((unsigned char)buf[n-1])) buf[--n] = 0;
        q.op = game_query(buf + strspn(buf, " \t\r\n"));
    }
    return q;
}

int calculate(enum operation op, const fact *facts, unsigned n) {
    int low = 100, high = -1, first = -1, last = -1, total = 0, count = 0;
    for (unsigned i=0; i<n; ++i) {
        if (facts[i].state != MADE) continue;
        int x = (int)facts[i].value;
        if (!count++) first = x;
        last = x;
        if (x < low) low = x;
        if (x > high) high = x;
        total += x;
    }
    if (!count && op != COUNT) return -1;
    switch (op) {
        case MINIMUM: return low;
        case MAXIMUM: return high;
        case FIRST: return first;
        case LAST: return last;
        case COUNT: return count;
        case SUM: return total;
        case RANGE: return high-low;
        default: return -1;
    }
}
