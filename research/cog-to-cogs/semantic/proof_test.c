/* Fault injection for the pre-output verifier. Include the generated CLI
 * in the same translation unit to access its private proposal structure. */
#define main semantic_cli
#include "main3.c"
#undef main
#include <assert.h>

#ifdef NDEBUG
#error "This test requires assertions"
#endif

int main(void) {
    document *d=memory.docs;
    *d=(document){.id="s",.relation=GAME,.revision=1,
        .text="He kicked a 36-yard and a 36-yard field goal. He missed a 56-yard field goal."};
    d->size=strlen(d->text);
    extract(d);
    memory.count=1;
    query q=interpret("How many yards was the longest field goal?");
    result r={0};
    decide_game(&r,d->id,q.op);
    assert(!strcmp(r.answer,"36") && verified(&memory,"s",&q,&r));
    result original=r;
    for (unsigned mask=0; mask<8; ++mask) {
        r.sources[0].selected=mask;
        assert(verified(&memory,"s",&q,&r)==(mask==3));
    }
    r=original;
    strcpy(r.answer,"56");
    assert(!verified(&memory,"s",&q,&r));
    r=original;
    assert(!verified(&memory,"other",&q,&r));
    d->facts[0].number++;
    assert(!verified(&memory,"s",&q,&r));
    d->facts[0].number--;
    d->facts[2].state=MADE;
    assert(!verified(&memory,"s",&q,&r));
    d->facts[2].state=MISSED;
    d->incomplete=1;
    assert(!verified(&memory,"s",&q,&r));
    d->incomplete=0;
    d[1]=*d;
    d[1].revision=2;
    memory.count=2;
    assert(!verified(&memory,"s",&q,&r));
    *d=(document){.id="rates",.relation=FEES,.revision=1,
        .text="The monthly fee at Ridge is $11."};
    d->size=strlen(d->text);
    extract(d);
    q=interpret("What is the current monthly fee at Ridge?");
    r=(result){0};
    decide_fee(&r,&q);
    assert(verified(&memory,"*",&q,&r));
    r.sources[0].selected=0;
    assert(!verified(&memory,"*",&q,&r));
    r.sources[0].selected=1;
    strcpy(r.answer,"$12");
    assert(!verified(&memory,"*",&q,&r));
    strcpy(r.answer,"$11");
    d[1]=*d;
    strcpy(d[1].id,"other");
    d[1].text="The monthly fee at Ridge is $31.";
    extract(d+1);
    assert(!verified(&memory,"*",&q,&r));
    r=(result){0};
    decide_fee(&r,&q);
    assert(verified(&memory,"*",&q,&r) && !strcmp(r.decision,"conflict"));
    d[1].incomplete=1;
    assert(!verified(&memory,"*",&q,&r));
    puts("PASS: ties, misses, values, stale sources, fees and conflicts");
    return 0;
}
