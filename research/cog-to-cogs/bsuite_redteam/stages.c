/* Use the reader's private types in this diagnostic translation unit only. */
#include "../../memory/facts.c"
#include <assert.h>

static void trial(query q, const fact_source *docs, const char *draft, int printed_only,
                  const fact_result *reference) {
    /* Each record points into this table. Reparse instead of shallow copying. */
    timetable table = {0};
    for (int i = 0; i < 2; i++) assert(schedule(&table, docs[i].text, 1u << i) == 1);
    assert(table.size == 2 && table.used == 2);
    for (int i = 0; i < table.used; i++) {
        assignment *a = &table.records[i];
        assert(a->rule == PRINTED || a->rule == REVERSED);
        if (printed_only) a->resolved = a->printed;
        printf("%s\t%s\t%d\t%d\t%d\t%u\t%u\n", a->subject->label, a->subject->place.value,
               a->printed, a->resolved, a->rule == REVERSED, a->source, a->subject->routes);
    }
    fact_result r = {0};
    r.reason = departure(&q, &table, &r);
    const char *action = fact_decision(&r, draft);
    if (!printed_only) {
        assert(reference->reason == r.reason && reference->sources == r.sources);
        assert(!strcmp(reference->text, r.text) && !strcmp(fact_decision(reference, draft), action));
    }
    printf("%d\t%u\t%s\t%s\t%s\n", q.last, r.sources, fact_reason_name(r.reason), action, r.text);
}

int main(int argc, char **argv) {
    assert(argc == 5);
    query q = parse_question(argv[1]);
    assert(q.type == DESTINATION);
    fact_source docs[] = {{argv[2], 0}, {argv[3], 0}};
    fact_result reference;
    fact_check(argv[1], docs, 2, 1, &reference);
    trial(q, docs, argv[4], 0, &reference);
    trial(q, docs, argv[4], 1, &reference);
    return 0;
}
