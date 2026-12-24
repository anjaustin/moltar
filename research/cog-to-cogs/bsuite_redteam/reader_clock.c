/* The copied schedule() has exactly one successful match per document
 * on this panel. Timestamp the return of that match, before assignment. */
#define _POSIX_C_SOURCE 200809L
#include "../../memory/facts.c"
#include <assert.h>
#include <stdint.h>
#include <time.h>

#ifndef READER_CLOCK
#define READER_CLOCK CLOCK_MONOTONIC
#endif

static uint64_t stamp(void) {
    struct timespec ts;
    assert(clock_gettime(READER_CLOCK, &ts) == 0);
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static uint64_t captured[2];
static int hits;

static int capture(const char *s, const char *pattern, fields *f) {
    if (!match(s, pattern, f)) return 0;
    assert(hits < 2);
    captured[hits++] = stamp();
    return 1;
}

#define match capture
#define schedule timed_schedule
#include "schedule.inc"
#undef schedule
#undef match

/* Keep each measured call inside the loop, including the short decision. */
static query (*volatile ask)(const char *) = parse_question;
static int (*volatile read_doc)(timetable *, const char *, unsigned) = timed_schedule;
static enum fact_reason (*volatile solve)(const query *, timetable *, fact_result *) = departure;
static const char *(*volatile decide)(const fact_result *, const char *) = fact_decision;

int main(int argc, char **argv) {
    assert(argc == 5);
    fact_source docs[] = {{argv[2], 0}, {argv[3], 0}};
    fact_result ref;
    fact_check(argv[1], docs, 2, 1, &ref);
    assert(ref.reason == FACT_SUPPORTED && ref.sources == 3);
    for (int i = 0; i < 1024; ++i) {
        timetable t = {0};
        fact_result result = {0};
        hits = 0;
        uint64_t control = stamp();
        uint64_t start = stamp();
        query q = ask(argv[1]);
        uint64_t question = stamp();
        int first = read_doc(&t, argv[2], 1);
        uint64_t middle = stamp();
        int second = read_doc(&t, argv[3], 2);
        uint64_t sources = stamp();
        result.reason = solve(&q, &t, &result);
        uint64_t answer = stamp();
        const char *action = decide(&result, argv[4]);
        uint64_t end = stamp();

        assert(q.type == DESTINATION && first == 1 && second == 1 && hits == 2);
        assert(result.reason == ref.reason && result.sources == ref.sources);
        assert(!strcmp(result.text, ref.text) && !strcmp(action, fact_decision(&ref, argv[4])));
        uint64_t times[] = {control, start, question, captured[0], middle,
                            captured[1], sources, answer, end};
        for (int j = 1; j <= 8; ++j) {
            assert(times[j] >= times[j-1]);
            printf("%llu%c", (unsigned long long)(times[j]-times[j-1]), j < 8 ? ',' : '\n');
        }
    }
    return 0;
}
