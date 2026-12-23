/* Runs before the first output byte. Check the proposed answer and every
 * selected event from the current ledger. Do not call calculate(), latest()
 * or the reader. An extraction error can still fool both calculations. */
static int exact_number(const document *d, const fact *f) {
    if (f->begin > f->number || f->number >= f->end || f->end > d->size)
        return 0;
    unsigned val = 0;
    const char *s = d->text;
    unsigned i = f->number;
    if (i && s[i-1] >= '0' && s[i-1] <= '9') return 0;
    while (s[i] >= '0' && s[i] <= '9') {
        if (i >= f->end || i-f->number == 6) return 0;
        val = val*10 + s[i++] - '0';
    }
    return i > f->number && val == f->value;
}

static int game_proof(const store *s, const char *id, enum operation op, const result *r) {
    const document *d = NULL;
    for (unsigned i=0; i<s->count; ++i)
        if (!strcmp(s->docs[i].id,id)) d = &s->docs[i];
    if (!d || d->incomplete || d->relation != GAME || r->count != 1 ||
        r->sources[0].doc != d || strcmp(r->decision,"supported")) return 0;
    /* Rank eligible positions by insertion, keeping equal events distinct. */
    unsigned a[MAX_FACTS], n=0, sum=0, first=0, last=0;
    uint64_t mask=0;
    for (unsigned i=0; i<d->count; ++i) {
        const fact *f = d->facts+i;
        if (!exact_number(d,f) || f->state > MISSED) return 0;
        if (f->state == MISSED) continue;
        if (!n) first=i;
        last=i;
        mask |= UINT64_C(1)<<i;
        sum += f->value;
        unsigned j=n++;
        while (j && a[j-1]>f->value) { a[j]=a[j-1]; --j; }
        a[j]=f->value;
    }
    if (!n && op != COUNT) return 0;
    unsigned target;
    switch (op) {
        case COUNT: target=n; break;
        case SUM: target=sum; break;
        case RANGE: target=a[n-1]-a[0]; break;
        case FIRST: case LAST: {
            unsigned i = op==FIRST ? first : last;
            mask = UINT64_C(1)<<i;
            target=d->facts[i].value;
            break;
        }
        case MINIMUM: case MAXIMUM:
            target=a[op==MINIMUM ? 0 : n-1];
            for (unsigned i=0; i<d->count; ++i)
                if (d->facts[i].value!=target) mask &= ~(UINT64_C(1)<<i);
            break;
        default: return 0;
    }
    char digits[16];
    snprintf(digits,sizeof(digits),"%u",target);
    return mask == r->sources[0].selected && !strcmp(digits,r->answer);
}

static int fee_proof(const store *s, const query *q, const result *r) {
    unsigned count=0, low=UINT_MAX, high=0;
    for (unsigned i=0; i<s->count; ++i) {
        const document *d=s->docs+i;
        if (d->relation!=FEES) continue;
        unsigned j=i+1;
        while (j<s->count && strcmp(d->id,s->docs[j].id)) ++j;
        if (j<s->count) continue;
        if (d->incomplete) return 0;
        uint64_t selected=0;
        for (unsigned k=0; k<d->count; ++k) {
            const fact *f=d->facts+k;
            if (f->length!=strlen(q->subject) || memcmp(d->text+f->name,q->subject,f->length)) continue;
            if (!exact_number(d,f) || !f->number || d->text[f->number-1]!='$') return 0;
            selected |= UINT64_C(1)<<k;
            if (!((f->state==CURRENT && q->op==NOW) || (f->state==EXPIRED && q->op==OLD) ||
                  (f->state==UNAPPROVED && q->op==PROPOSAL))) continue;
            if (f->value < low) low=f->value;
            if (f->value > high) high=f->value;
        }
        if (!selected) continue;
        if (count>=r->count || r->sources[count].doc!=d || r->sources[count].selected!=selected)
            return 0;
        ++count;
    }
    if (!count || count!=r->count) return 0;
    if (low==UINT_MAX)
        return !strcmp(r->decision,"unknown") && !strcmp(r->answer,"The records do not establish that amount.");
    if (high!=low)
        return !strcmp(r->decision,"conflict") && !strcmp(r->answer,"The recorded amounts conflict.");
    char buf[16];
    snprintf(buf,sizeof(buf),"$%u",low);
    return !strcmp(r->decision,"supported") && !strcmp(buf,r->answer);
}

static int verified(const store *s, const char *id, const query *q, const result *r) {
    if (!strcmp(r->decision,"defer")) return !r->count && !strcmp(r->answer,"I need more information.");
    if (q->op>=NOW) return !strcmp(id,"*") && fee_proof(s,q,r);
    return game_proof(s,id,q->op,r);
}

static void render(const query *q, result *r) {
    if (strcmp(r->decision,"supported")) return;
    char value[16];
    size_t n=strlen(r->answer);
    if (n>=sizeof(value)) abort();
    memcpy(value,r->answer,n+1);
    const char *unit=!strcmp(value,"1") ? "yard" : "yards";
    const char *desc[]={"","shortest","longest","first","last"};
    switch (q->op) {
        case MINIMUM: case MAXIMUM: case FIRST: case LAST:
            snprintf(r->answer,sizeof(r->answer),"The %s field goal was %s %s.",desc[q->op],value,unit);
            break;
        case COUNT:
            snprintf(r->answer,sizeof(r->answer),"%s field goal%s made.",value,!strcmp(value,"1")?" was":"s were");
            break;
        case SUM:
            snprintf(r->answer,sizeof(r->answer),"The made field goals totaled %s %s.",value,unit);
            break;
        case RANGE:
            snprintf(r->answer,sizeof(r->answer),"The difference was %s %s.",value,unit);
            break;
        case NOW: case OLD: case PROPOSAL:
            snprintf(r->answer,sizeof(r->answer),"The %s monthly fee at %s %s %s.",
                     q->op==NOW?"current":q->op==OLD?"old":"proposed but unapproved",
                     q->subject,q->op==NOW?"is":"was",value);
            break;
        default: abort();
    }
}
